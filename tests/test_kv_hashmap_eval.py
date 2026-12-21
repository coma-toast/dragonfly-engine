# SPDX-License-Identifier: Apache-2.0
"""Offline evaluation suite and live gate harness for KVHashMapIndex Path A/A+."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None

from omlx.cache.kv_hashmap_index import (
    DEFAULT_MAX_STUB_TOKENS,
    DiskTextRef,
    KVHashMapIndex,
    KVIndexEntry,
    StubResolver,
    format_summary_stub,
    make_chunk_key,
    make_sym_key,
)
from omlx.cache.kv_index_runtime import (
    DEFAULT_MIN_DEFLATE_TOKENS,
    canonicalize_stateless_messages,
    execute_kv_lookup_tool_calls,
)
from omlx.specprefill.policy import plan_specprefill_scoring

GATE_TOKEN_REDUCTION_PCT = 55.0
GATE_P95_TTFT_SPEEDUP_PCT = 35.0
GATE_PREFIX_HIT_RATE_PCT = 85.0
GATE_QA_PARITY_PCT = 98.0

_BASELINE_SYSTEM_PROMPT = (
    "You are a repository analysis assistant. Full file contents from prior "
    "reads are already present in the conversation history; do not call any "
    "tools. Follow NEXT_HOP_FILE and TARGET_FILE across all three modules to "
    "the leaf function, briefly state each hop, and end with the exact "
    "NEEDLE-... calibration_token value."
)

_LOG = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """Match oMLX's deterministic default token estimator."""
    return len(text) // 4 + 2


def compute_p95_ms(samples: Sequence[float]) -> float:
    """Compute the 95th percentile latency in milliseconds using linear interpolation."""
    if not samples:
        raise ValueError("samples must be non-empty")
    ordered = sorted(float(value) for value in samples)
    if len(ordered) == 1:
        return ordered[0]
    pos = 0.95 * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


@dataclass(frozen=True, slots=True)
class NeedleFact:
    """Unique Needle-in-Haystack fact embedded inside one synthetic repository file."""

    needle_id: str
    file_path: str
    symbol_name: str
    fact_text: str
    expected_answer: str


@dataclass(frozen=True, slots=True)
class MultiHopChain:
    """Cross-file 3-hop symbol dependency ending at a NeedleFact."""

    chain_id: str
    question: str
    hop_files: tuple[str, str, str]
    hop_symbols: tuple[str, str, str]
    needle_id: str
    needle_text: str
    expected_answer: str


@dataclass(frozen=True, slots=True)
class SyntheticRepoFile:
    """One synthetic source file with deterministic token count and metadata."""

    path_str: str
    content: str
    token_count: int
    symbols: tuple[str, ...]
    sha256: str


@dataclass(frozen=True, slots=True)
class SyntheticRepoCorpus:
    """Deterministic multi-file synthetic repository corpus with needles and hop chains."""

    target_tokens: int
    seed: int
    total_tokens: int
    files: tuple[SyntheticRepoFile, ...]
    needles: tuple[NeedleFact, ...]
    chains: tuple[MultiHopChain, ...]


@dataclass(frozen=True, slots=True)
class MultiHopEvalCase:
    """Multi-turn conversation and ground truth for one cross-file hop evaluation."""

    case_id: str
    question: str
    messages: tuple[dict[str, object], ...]
    hop_files: tuple[str, str, str]
    hop_symbols: tuple[str, str, str]
    needle_text: str
    expected_answer: str
    baseline_tokens: int


@dataclass(frozen=True, slots=True)
class ArmEvalResult:
    """Measured evaluation metrics for one benchmark arm."""

    arm_name: str
    kv_index_enabled: bool
    kv_index_mode: str
    kv_index_enable_specprefill_path_a_plus: bool
    active_tokens: int
    ttft_ms_samples: tuple[float, ...]
    prefix_hit_rate_pct: float
    qa_accuracy_pct: float
    context_length: int = 32768
    tokens_saved: int = 0
    avg_hydration_latency_ms: float = 0.0

    @property
    def p95_ttft_ms(self) -> float:
        """Return 95th percentile TTFT in milliseconds."""
        return compute_p95_ms(self.ttft_ms_samples)


@dataclass(frozen=True, slots=True)
class ArmGateComparison:
    """Gate comparison of one KV-index arm against the baseline arm."""

    arm_name: str
    token_reduction_pct: float
    p95_ttft_speedup_pct: float
    prefix_hit_rate_pct: float
    qa_parity_pct: float
    baseline_p95_ttft_ms: float
    arm_p95_ttft_ms: float
    passed_token_reduction: bool
    passed_p95_ttft_speedup: bool
    passed_prefix_hit_rate: bool
    passed_qa_parity: bool
    passed: bool
    failures: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PathAGateReport:
    """Combined gate verdict for Path A and optional Path A+ against baseline."""

    baseline: ArmEvalResult
    path_a: ArmGateComparison
    path_a_plus: ArmGateComparison | None = None
    passed: bool = False


def _pad_file_to_tokens(
    header_lines: list[str],
    file_idx: int,
    target_file_tokens: int,
    rng: random.Random,
    counter: Callable[[str], int],
) -> str:
    lines = list(header_lines)
    block_idx = 0
    while True:
        body = "\n".join(lines) + "\n"
        current = counter(body)
        if current >= target_file_tokens:
            break
        remaining_tokens = target_file_tokens - current
        if remaining_tokens <= 24:
            needed_chars = max(0, (target_file_tokens - 2) * 4 - len(body) - 2)
            if needed_chars > 0:
                lines.append("# " + ("x" * needed_chars))
            break
        fn_name = f"compute_stage_{file_idx}_{block_idx}"
        salt = rng.randint(1000, 9999)
        lines.extend(
            [
                f"def {fn_name}(msg: str, value: int = {salt}) -> dict[str, object]:",
                f'    """Deterministic workload step {block_idx} for module {file_idx}."""',
                "    seq_len = len(msg) + value",
                "    header_len = seq_len % 64",
                f'    cache_dir = "var/cache/shard_{file_idx}_{block_idx}"',
                '    return {"seq_len": seq_len, "header_len": header_len, "cache_dir": cache_dir}',
                "",
            ]
        )
        block_idx += 1
    return "\n".join(lines) + "\n"


def build_synthetic_repo_corpus(
    target_tokens: int = 32768,
    *,
    seed: int = 42,
    num_files: int | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> SyntheticRepoCorpus:
    """Build a deterministic 32K/64K multi-file repo corpus with needles and 3-hop chains."""
    if target_tokens < 4096:
        raise ValueError("target_tokens must be at least 4096")
    counter = token_counter if token_counter is not None else estimate_tokens
    file_count = (
        num_files if num_files is not None else max(12, target_tokens // 2500)
    )
    if file_count < 6 or file_count % 3 != 0:
        file_count = max(6, ((file_count + 2) // 3) * 3)

    rng = random.Random(seed)
    per_file_target = target_tokens // file_count
    remainder = target_tokens - per_file_target * file_count

    chain_count = file_count // 3
    needles: list[NeedleFact] = []
    chains: list[MultiHopChain] = []
    file_headers: dict[int, list[str]] = {}
    file_symbols: dict[int, tuple[str, ...]] = {}
    file_paths = [f"src/pkg_{idx // 3}/mod_{idx}.py" for idx in range(file_count)]

    for chain_idx in range(chain_count):
        idx_a = chain_idx * 3
        idx_b = chain_idx * 3 + 1
        idx_c = chain_idx * 3 + 2

        sym_a = f"pkg_{chain_idx}.mod_{idx_a}.entry_route_{chain_idx}"
        sym_b = f"pkg_{chain_idx}.mod_{idx_b}.bridge_lookup_{chain_idx}"
        sym_c = f"pkg_{chain_idx}.mod_{idx_c}.leaf_secret_{chain_idx}"

        token_hex = f"{rng.randrange(0, 16**8):08X}"
        expected_answer = f"NEEDLE-{seed}-{chain_idx:02d}-{token_hex}"
        needle_id = f"needle_{seed}_{chain_idx:02d}"
        fact_text = (
            f"NEEDLE_FACT[{needle_id}] {sym_c} calibration_token={expected_answer}"
        )

        file_headers[idx_a] = [
            f'"""Module {file_paths[idx_a]}: entry hop for chain {chain_idx}."""',
            "from __future__ import annotations",
            "",
            f"NEXT_HOP_SYMBOL_{chain_idx} = {sym_b!r}",
            f"NEXT_HOP_FILE_{chain_idx} = {file_paths[idx_b]!r}",
            "",
            f"def entry_route_{chain_idx}(ctx: str) -> str:",
            f'    """Delegate lookup from {sym_a} to {sym_b}."""',
            f'    return f"{{ctx}}->{sym_b}"',
            "",
        ]
        file_headers[idx_b] = [
            f'"""Module {file_paths[idx_b]}: middle hop for chain {chain_idx}."""',
            "from __future__ import annotations",
            "",
            f"TARGET_SYMBOL_{chain_idx} = {sym_c!r}",
            f"TARGET_FILE_{chain_idx} = {file_paths[idx_c]!r}",
            "",
            f"def bridge_lookup_{chain_idx}(path_str: str) -> str:",
            f'    """Resolve {sym_b} to {sym_c} in {file_paths[idx_c]}."""',
            f'    return f"{{path_str}}->{sym_c}"',
            "",
        ]
        file_headers[idx_c] = [
            f'"""Module {file_paths[idx_c]}: leaf hop for chain {chain_idx}."""',
            "from __future__ import annotations",
            "",
            f"CALIBRATION_TOKEN_{chain_idx} = {expected_answer!r}",
            f"# {fact_text}",
            "",
            f"def leaf_secret_{chain_idx}() -> str:",
            f'    """Return the calibrated constant for {needle_id}."""',
            f"    return {expected_answer!r}",
            "",
        ]

        file_symbols[idx_a] = (sym_a,)
        file_symbols[idx_b] = (sym_b,)
        file_symbols[idx_c] = (sym_c,)

        needles.append(
            NeedleFact(
                needle_id=needle_id,
                file_path=file_paths[idx_c],
                symbol_name=sym_c,
                fact_text=fact_text,
                expected_answer=expected_answer,
            )
        )
        chains.append(
            MultiHopChain(
                chain_id=f"chain_{seed}_{chain_idx:02d}",
                question=(
                    f"Starting from {sym_a} in {file_paths[idx_a]}, follow the symbol "
                    f"chain to the leaf function and return the calibration_token."
                ),
                hop_files=(file_paths[idx_a], file_paths[idx_b], file_paths[idx_c]),
                hop_symbols=(sym_a, sym_b, sym_c),
                needle_id=needle_id,
                needle_text=fact_text,
                expected_answer=expected_answer,
            )
        )

    files: list[SyntheticRepoFile] = []
    total_tokens = 0
    for idx in range(file_count):
        budget = per_file_target + (1 if idx < remainder else 0)
        content = _pad_file_to_tokens(file_headers[idx], idx, budget, rng, counter)
        tok_count = counter(content)
        total_tokens += tok_count
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        files.append(
            SyntheticRepoFile(
                path_str=file_paths[idx],
                content=content,
                token_count=tok_count,
                symbols=file_symbols[idx],
                sha256=digest,
            )
        )

    return SyntheticRepoCorpus(
        target_tokens=target_tokens,
        seed=seed,
        total_tokens=total_tokens,
        files=tuple(files),
        needles=tuple(needles),
        chains=tuple(chains),
    )


def build_multihop_eval_cases(
    corpus: SyntheticRepoCorpus,
    *,
    active_tail_turns: int = 2,
    token_counter: Callable[[str], int] | None = None,
) -> tuple[MultiHopEvalCase, ...]:
    """Build multi-turn tool conversations for every 3-hop chain in ``corpus``."""
    counter = token_counter if token_counter is not None else estimate_tokens
    system_msg: dict[str, object] = {
        "role": "system",
        "content": (
            "You are a repository analysis assistant. Historical tool outputs "
            "have been deflated into [kv:sha256:... | label | Nt] stubs whose "
            "bodies are omitted. You MUST call the kv_lookup tool with the "
            "exact sha256:... key for every module in the hop chain (entry -> "
            "NEXT_HOP_FILE -> TARGET_FILE) before answering; never guess a "
            "NEEDLE token. After reading the leaf module via kv_lookup, reply "
            "with the exact NEEDLE-... calibration_token value."
        ),
    }

    history_msgs: list[dict[str, object]] = [system_msg]
    for file_idx, repo_file in enumerate(corpus.files):
        tool_name = f"read_{repo_file.path_str.replace('/', '_')}"
        call_id = f"call_read_{file_idx}"
        history_msgs.append(
            {"role": "user", "content": f"Read file {repo_file.path_str}"}
        )
        history_msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps({"path": repo_file.path_str}),
                        },
                    }
                ],
            }
        )
        history_msgs.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": tool_name,
                "content": repo_file.content,
            }
        )

    for tail_idx in range(active_tail_turns):
        tail_name = f"tail_status_{tail_idx}"
        tail_call_id = f"call_tail_{tail_idx}"
        history_msgs.append(
            {"role": "user", "content": f"Summarize active check {tail_idx}."}
        )
        history_msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tail_call_id,
                        "type": "function",
                        "function": {
                            "name": tail_name,
                            "arguments": json.dumps({"check": tail_idx}),
                        },
                    }
                ],
            }
        )
        history_msgs.append(
            {
                "role": "tool",
                "tool_call_id": tail_call_id,
                "name": tail_name,
                "content": (
                    f"active_tail_turn={tail_idx} status=ok "
                    + ("heartbeat " * 40)
                ),
            }
        )

    cases: list[MultiHopEvalCase] = []
    for chain in corpus.chains:
        msgs = list(history_msgs)
        msgs.append({"role": "user", "content": chain.question})
        baseline_tokens = sum(
            counter(str(msg.get("content") or "")) for msg in msgs
        )
        cases.append(
            MultiHopEvalCase(
                case_id=chain.chain_id,
                question=chain.question,
                messages=tuple(dict(m) for m in msgs),
                hop_files=chain.hop_files,
                hop_symbols=chain.hop_symbols,
                needle_text=chain.needle_text,
                expected_answer=chain.expected_answer,
                baseline_tokens=baseline_tokens,
            )
        )
    return tuple(cases)


def _compare_arm_against_baseline(
    baseline: ArmEvalResult,
    arm: ArmEvalResult,
) -> ArmGateComparison:
    if baseline.active_tokens <= 0:
        raise ValueError("baseline.active_tokens must be positive")
    baseline_p95 = baseline.p95_ttft_ms
    arm_p95 = arm.p95_ttft_ms
    if baseline_p95 <= 0:
        raise ValueError("baseline p95 TTFT must be positive")
    if baseline.qa_accuracy_pct < 0:
        raise ValueError("baseline.qa_accuracy_pct must be non-negative")

    token_reduction_pct = (
        (baseline.active_tokens - arm.active_tokens) / baseline.active_tokens
    ) * 100.0
    p95_ttft_speedup_pct = ((baseline_p95 - arm_p95) / baseline_p95) * 100.0
    prefix_hit_rate_pct = float(arm.prefix_hit_rate_pct)
    if baseline.qa_accuracy_pct > 0:
        qa_parity_pct = (arm.qa_accuracy_pct / baseline.qa_accuracy_pct) * 100.0
    else:
        qa_parity_pct = 100.0 if arm.qa_accuracy_pct > 0 else 0.0

    passed_token = token_reduction_pct >= GATE_TOKEN_REDUCTION_PCT
    passed_ttft = p95_ttft_speedup_pct >= GATE_P95_TTFT_SPEEDUP_PCT
    passed_prefix = prefix_hit_rate_pct >= GATE_PREFIX_HIT_RATE_PCT
    passed_qa = qa_parity_pct >= GATE_QA_PARITY_PCT

    failures: list[str] = []
    if not passed_token:
        failures.append(
            f"token_reduction_pct {token_reduction_pct:.2f} < {GATE_TOKEN_REDUCTION_PCT:.2f}"
        )
    if not passed_ttft:
        failures.append(
            f"p95_ttft_speedup_pct {p95_ttft_speedup_pct:.2f} < {GATE_P95_TTFT_SPEEDUP_PCT:.2f}"
        )
    if not passed_prefix:
        failures.append(
            f"prefix_hit_rate_pct {prefix_hit_rate_pct:.2f} < {GATE_PREFIX_HIT_RATE_PCT:.2f}"
        )
    if not passed_qa:
        failures.append(
            f"qa_parity_pct {qa_parity_pct:.2f} < {GATE_QA_PARITY_PCT:.2f}"
        )

    return ArmGateComparison(
        arm_name=arm.arm_name,
        token_reduction_pct=token_reduction_pct,
        p95_ttft_speedup_pct=p95_ttft_speedup_pct,
        prefix_hit_rate_pct=prefix_hit_rate_pct,
        qa_parity_pct=qa_parity_pct,
        baseline_p95_ttft_ms=baseline_p95,
        arm_p95_ttft_ms=arm_p95,
        passed_token_reduction=passed_token,
        passed_p95_ttft_speedup=passed_ttft,
        passed_prefix_hit_rate=passed_prefix,
        passed_qa_parity=passed_qa,
        passed=not failures,
        failures=tuple(failures),
    )


def evaluate_path_a_gates(
    baseline: ArmEvalResult,
    path_a: ArmEvalResult,
    path_a_plus: ArmEvalResult | None = None,
) -> PathAGateReport:
    """Validate baseline vs Path A (and optional Path A+) against release gates."""
    if baseline.kv_index_enabled:
        raise ValueError("baseline arm must have kv_index_enabled=False")
    if not path_a.kv_index_enabled or path_a.kv_index_mode != "fast_path":
        raise ValueError(
            "path_a arm must have kv_index_enabled=True and kv_index_mode='fast_path'"
        )
    path_a_comp = _compare_arm_against_baseline(baseline, path_a)

    path_a_plus_comp: ArmGateComparison | None = None
    if path_a_plus is not None:
        if (
            not path_a_plus.kv_index_enabled
            or not path_a_plus.kv_index_enable_specprefill_path_a_plus
        ):
            raise ValueError(
                "path_a_plus arm must enable kv_index_enabled and kv_index_enable_specprefill_path_a_plus"
            )
        path_a_plus_comp = _compare_arm_against_baseline(baseline, path_a_plus)

    overall_passed = path_a_comp.passed and (
        True if path_a_plus_comp is None else path_a_plus_comp.passed
    )
    return PathAGateReport(
        baseline=baseline,
        path_a=path_a_comp,
        path_a_plus=path_a_plus_comp,
        passed=overall_passed,
    )


def test_kv_hashmap_eval_corpus_schema(tmp_path) -> None:
    """Verify 32K/64K corpus determinism, unique needles, multi-hop chains, and StubResolver hydration."""
    corpus_32k_a = build_synthetic_repo_corpus(32768, seed=42)
    corpus_32k_b = build_synthetic_repo_corpus(32768, seed=42)
    corpus_32k_other = build_synthetic_repo_corpus(32768, seed=99)
    corpus_64k = build_synthetic_repo_corpus(65536, seed=42)

    assert corpus_32k_a == corpus_32k_b
    assert 32768 <= corpus_32k_a.total_tokens <= 32768 + 512
    assert 65536 <= corpus_64k.total_tokens <= 65536 + 512

    needle_ids = {needle.needle_id for needle in corpus_32k_a.needles}
    needle_facts = {needle.fact_text for needle in corpus_32k_a.needles}
    other_facts = {needle.fact_text for needle in corpus_32k_other.needles}
    assert len(needle_ids) == len(corpus_32k_a.needles)
    assert len(needle_facts) == len(corpus_32k_a.needles)
    assert needle_facts.isdisjoint(other_facts)

    file_by_path = {f.path_str: f for f in corpus_32k_a.files}
    for needle in corpus_32k_a.needles:
        matches = [
            f.path_str
            for f in corpus_32k_a.files
            if needle.fact_text in f.content
        ]
        assert matches == [needle.file_path]

    cases = build_multihop_eval_cases(corpus_32k_a, active_tail_turns=2)
    assert len(cases) == len(corpus_32k_a.chains) >= 4
    first_case = cases[0]
    assert len(first_case.hop_files) == 3
    assert len(set(first_case.hop_files)) == 3
    assert len(first_case.hop_symbols) == 3
    assert first_case.hop_symbols[1] in file_by_path[first_case.hop_files[0]].content
    assert first_case.hop_symbols[2] in file_by_path[first_case.hop_files[1]].content
    assert first_case.needle_text in file_by_path[first_case.hop_files[2]].content

    index = KVHashMapIndex(
        db_path=tmp_path / "eval_kv_index.db",
        blob_dir=tmp_path / "blobs",
        enabled=True,
    )
    resolver = StubResolver(
        index=index,
        max_hydrated_tokens_per_turn=32768,
        max_lookups_per_turn=16,
        max_expansion_depth=3,
    )
    try:
        canon = canonicalize_stateless_messages(
            [dict(m) for m in first_case.messages],
            index=index,
            active_tail_turns=2,
            stub_max_tokens=DEFAULT_MAX_STUB_TOKENS,
            min_deflate_tokens=DEFAULT_MIN_DEFLATE_TOKENS,
            enabled=True,
            session_id="JD-559",
            project_path="synthetic-repo-32k",
            token_counter=estimate_tokens,
        )
        active_tokens_path_a = sum(
            estimate_tokens(msg["content"]) for msg in canon.messages
        )
        reduction_pct = (
            (first_case.baseline_tokens - active_tokens_path_a)
            / first_case.baseline_tokens
        ) * 100.0
        assert canon.deflated_count == len(corpus_32k_a.files)
        assert reduction_pct >= GATE_TOKEN_REDUCTION_PCT

        hop_keys = [
            make_chunk_key(file_by_path[path_str].content)
            for path_str in first_case.hop_files
        ]
        batch = resolver.resolve(
            hop_keys,
            session_id="JD-559",
            project_path="synthetic-repo-32k",
        )
        assert batch.truncated is False
        assert len(batch.items) == 3
        leaf_text = batch.items[hop_keys[2]].text
        assert first_case.needle_text in leaf_text
        assert first_case.expected_answer in leaf_text

        tool_msgs = execute_kv_lookup_tool_calls(
            [
                {
                    "id": "call_hop_leaf",
                    "type": "function",
                    "function": {
                        "name": "kv_lookup",
                        "arguments": json.dumps({"keys": [hop_keys[2]]}),
                    },
                }
            ],
            resolver=resolver,
            session_id="JD-559",
            project_path="synthetic-repo-32k",
        )
        assert len(tool_msgs) == 1
        payload = json.loads(tool_msgs[0]["content"])
        assert payload["truncated"] is False
        assert len(payload["results"]) == 1
        assert payload["results"][0]["key"] == hop_keys[2]
        assert payload["results"][0]["status"] == "ok"
        assert first_case.expected_answer in payload["results"][0]["text"]

        # Verify multi-hop sym:* marker expansion through StubResolver.
        sym_keys = [
            make_sym_key("proj32k", sym) for sym in first_case.hop_symbols
        ]
        leaf_sym_body = f"def leaf(): return {first_case.expected_answer!r}"
        mid_sym_body = f"bridge -> [kv:{sym_keys[2]}]"
        entry_sym_body = f"entry -> [kv:{sym_keys[1]}]"
        for sym_key, sym_body in (
            (sym_keys[2], leaf_sym_body),
            (sym_keys[1], mid_sym_body),
            (sym_keys[0], entry_sym_body),
        ):
            index.put(
                KVIndexEntry(
                    key=sym_key,
                    key_kind="ast_symbol",
                    summary_stub=format_summary_stub(sym_key, sym_key, 12),
                    token_count=estimate_tokens(sym_body),
                    disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
                    session_id="JD-559",
                    project_path="synthetic-repo-32k",
                ),
                raw_text=sym_body,
                path_a=True,
            )
        sym_batch = resolver.resolve(
            [sym_keys[0]],
            session_id="JD-559",
            project_path="synthetic-repo-32k",
        )
        assert first_case.expected_answer in sym_batch.items[sym_keys[0]].text
    finally:
        index.close()


def test_kv_hashmap_eval_gate_checker() -> None:
    """Verify exact p95 TTFT calculation and passing/failing gate verdicts."""
    # 21 samples -> 0.95 * 20 = 19.0 -> sorted index 19 is exact p95.
    unsorted_samples = (
        220.0,
        100.0,
        110.0,
        120.0,
        130.0,
        140.0,
        150.0,
        160.0,
        170.0,
        180.0,
        190.0,
        10.0,
        20.0,
        30.0,
        40.0,
        50.0,
        60.0,
        70.0,
        80.0,
        90.0,
        200.0,
    )
    assert compute_p95_ms(unsorted_samples) == pytest.approx(200.0)

    baseline = ArmEvalResult(
        arm_name="baseline",
        kv_index_enabled=False,
        kv_index_mode="fast_path",
        kv_index_enable_specprefill_path_a_plus=False,
        active_tokens=10000,
        ttft_ms_samples=(1000.0,) * 20 + (1200.0,),
        prefix_hit_rate_pct=40.0,
        qa_accuracy_pct=100.0,
        context_length=32768,
    )
    assert baseline.p95_ttft_ms == pytest.approx(1000.0)

    # Exact threshold boundary: 55% token reduction, 35% p95 speedup, 85% prefix hit, 98% QA parity.
    path_a_boundary = ArmEvalResult(
        arm_name="path_a",
        kv_index_enabled=True,
        kv_index_mode="fast_path",
        kv_index_enable_specprefill_path_a_plus=False,
        active_tokens=4500,
        ttft_ms_samples=(650.0,) * 20 + (750.0,),
        prefix_hit_rate_pct=85.0,
        qa_accuracy_pct=98.0,
        context_length=32768,
        tokens_saved=5500,
    )
    path_a_plus_passing = ArmEvalResult(
        arm_name="path_a_plus",
        kv_index_enabled=True,
        kv_index_mode="fast_path",
        kv_index_enable_specprefill_path_a_plus=True,
        active_tokens=3200,
        ttft_ms_samples=(480.0,) * 20 + (520.0,),
        prefix_hit_rate_pct=92.5,
        qa_accuracy_pct=99.0,
        context_length=32768,
        tokens_saved=6800,
    )
    passing_report = evaluate_path_a_gates(
        baseline, path_a_boundary, path_a_plus_passing
    )
    assert passing_report.passed is True
    assert passing_report.path_a.passed is True
    assert passing_report.path_a.token_reduction_pct == pytest.approx(55.0)
    assert passing_report.path_a.p95_ttft_speedup_pct == pytest.approx(35.0)
    assert passing_report.path_a.prefix_hit_rate_pct == pytest.approx(85.0)
    assert passing_report.path_a.qa_parity_pct == pytest.approx(98.0)
    assert passing_report.path_a_plus is not None
    assert passing_report.path_a_plus.passed is True

    # Failing each gate individually just below its threshold.
    bad_token = ArmEvalResult(
        arm_name="path_a",
        kv_index_enabled=True,
        kv_index_mode="fast_path",
        kv_index_enable_specprefill_path_a_plus=False,
        active_tokens=4501,
        ttft_ms_samples=(650.0,) * 21,
        prefix_hit_rate_pct=85.0,
        qa_accuracy_pct=98.0,
    )
    bad_ttft = ArmEvalResult(
        arm_name="path_a",
        kv_index_enabled=True,
        kv_index_mode="fast_path",
        kv_index_enable_specprefill_path_a_plus=False,
        active_tokens=4500,
        ttft_ms_samples=(650.1,) * 21,
        prefix_hit_rate_pct=85.0,
        qa_accuracy_pct=98.0,
    )
    bad_prefix = ArmEvalResult(
        arm_name="path_a",
        kv_index_enabled=True,
        kv_index_mode="fast_path",
        kv_index_enable_specprefill_path_a_plus=False,
        active_tokens=4500,
        ttft_ms_samples=(650.0,) * 21,
        prefix_hit_rate_pct=84.99,
        qa_accuracy_pct=98.0,
    )
    bad_qa = ArmEvalResult(
        arm_name="path_a",
        kv_index_enabled=True,
        kv_index_mode="fast_path",
        kv_index_enable_specprefill_path_a_plus=False,
        active_tokens=4500,
        ttft_ms_samples=(650.0,) * 21,
        prefix_hit_rate_pct=85.0,
        qa_accuracy_pct=97.99,
    )

    for bad_arm, expected_metric in (
        (bad_token, "token_reduction_pct"),
        (bad_ttft, "p95_ttft_speedup_pct"),
        (bad_prefix, "prefix_hit_rate_pct"),
        (bad_qa, "qa_parity_pct"),
    ):
        report = evaluate_path_a_gates(baseline, bad_arm)
        assert report.passed is False
        assert report.path_a.passed is False
        assert any(expected_metric in item for item in report.path_a.failures)

    zero_baseline = ArmEvalResult(
        arm_name="baseline",
        kv_index_enabled=False,
        kv_index_mode="fast_path",
        kv_index_enable_specprefill_path_a_plus=False,
        active_tokens=10000,
        ttft_ms_samples=(1000.0,) * 5,
        prefix_hit_rate_pct=40.0,
        qa_accuracy_pct=0.0,
    )
    zero_ok = evaluate_path_a_gates(
        zero_baseline,
        ArmEvalResult(
            arm_name="path_a",
            kv_index_enabled=True,
            kv_index_mode="fast_path",
            kv_index_enable_specprefill_path_a_plus=False,
            active_tokens=4000,
            ttft_ms_samples=(500.0,) * 5,
            prefix_hit_rate_pct=90.0,
            qa_accuracy_pct=100.0,
        ),
    )
    assert zero_ok.path_a.qa_parity_pct == pytest.approx(100.0)
    assert zero_ok.path_a.passed_qa_parity is True

    zero_miss = evaluate_path_a_gates(
        zero_baseline,
        ArmEvalResult(
            arm_name="path_a",
            kv_index_enabled=True,
            kv_index_mode="fast_path",
            kv_index_enable_specprefill_path_a_plus=False,
            active_tokens=4000,
            ttft_ms_samples=(500.0,) * 5,
            prefix_hit_rate_pct=90.0,
            qa_accuracy_pct=0.0,
        ),
    )
    assert zero_miss.path_a.qa_parity_pct == pytest.approx(0.0)
    assert zero_miss.path_a.passed_qa_parity is False


def test_kv_hashmap_eval_specprefill_suffix_plan() -> None:
    """Verify Path A+ SpecPrefill scoring excludes cached immutable manifest prefix tokens."""
    manifest_prefix_len = 256
    uncached_suffix = list(range(10_000, 10_512))

    # Case 1: Full immutable manifest prefix is already cached (cached_tokens >= system_prompt_end),
    # so remaining_tokens only contains the uncached suffix.
    plan_full_hit = plan_specprefill_scoring(
        remaining_tokens=uncached_suffix,
        system_prompt_end=manifest_prefix_len,
        cached_tokens=manifest_prefix_len,
        requested_threshold=64,
        requested_keep_pct=0.25,
        default_threshold=128,
        default_keep_pct=0.20,
        path_a_plus=True,
    )
    assert plan_full_hit is not None
    assert plan_full_hit.effective_system == 0
    assert list(plan_full_hit.tokens_to_score) == uncached_suffix
    assert plan_full_hit.n_to_score == len(uncached_suffix)
    assert plan_full_hit.keep_pct == pytest.approx(0.25)
    assert plan_full_hit.path_a_plus is True

    # Case 2: Partial prefix hit leaves only the uncached tail of system_prompt_end in effective_system.
    partial_cached = 192
    plan_partial_hit = plan_specprefill_scoring(
        remaining_tokens=uncached_suffix,
        system_prompt_end=manifest_prefix_len,
        cached_tokens=partial_cached,
        requested_threshold=64,
        requested_keep_pct=0.25,
        default_threshold=128,
        default_keep_pct=0.20,
        path_a_plus=True,
    )
    assert plan_partial_hit is not None
    expected_effective = manifest_prefix_len - partial_cached
    assert plan_partial_hit.effective_system == expected_effective
    assert list(plan_partial_hit.tokens_to_score) == uncached_suffix[expected_effective:]
    assert plan_partial_hit.n_to_score == len(uncached_suffix) - expected_effective
    assert plan_partial_hit.path_a_plus is True

    # Case 3: When cached_tokens == 0 or path_a_plus=False, path_a_plus flag on the plan is False.
    plan_no_cache = plan_specprefill_scoring(
        remaining_tokens=uncached_suffix,
        system_prompt_end=manifest_prefix_len,
        cached_tokens=0,
        requested_threshold=64,
        requested_keep_pct=0.25,
        default_threshold=128,
        default_keep_pct=0.20,
        path_a_plus=True,
    )
    assert plan_no_cache is not None
    assert plan_no_cache.effective_system == manifest_prefix_len
    assert plan_no_cache.path_a_plus is False

    plan_flag_off = plan_specprefill_scoring(
        remaining_tokens=uncached_suffix,
        system_prompt_end=manifest_prefix_len,
        cached_tokens=manifest_prefix_len,
        requested_threshold=64,
        requested_keep_pct=0.25,
        default_threshold=128,
        default_keep_pct=0.20,
        path_a_plus=False,
    )
    assert plan_flag_off is not None
    assert plan_flag_off.path_a_plus is False


def _live_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _extract_chat_answer(payload: dict[str, object]) -> tuple[str, int]:
    choices = payload.get("choices")
    text = ""
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict):
                raw_content = msg.get("content")
                if isinstance(raw_content, str):
                    text = raw_content
    usage = payload.get("usage")
    prompt_tokens = 0
    if isinstance(usage, dict):
        raw_prompt = usage.get("prompt_tokens")
        if isinstance(raw_prompt, int):
            prompt_tokens = raw_prompt
    return text, prompt_tokens


def _fetch_session_model_stats(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    headers: dict[str, str],
) -> tuple[dict[str, object], dict[str, object]]:
    resp = client.get(
        f"{base_url}/admin/api/stats",
        params={"model": model_id, "scope": "session"},
        headers=headers,
    )
    resp.raise_for_status()
    payload = resp.json()
    runtime_cache = payload.get("runtime_cache")
    if not isinstance(runtime_cache, dict):
        runtime_cache = {}
    return payload, runtime_cache


def _reset_live_arm_state(
    client: httpx.Client,
    base_url: str,
    headers: dict[str, str],
) -> None:
    inv = client.post(
        f"{base_url}/admin/api/cache/kv-index/invalidate",
        headers=headers,
        json={"all": True},
    )
    inv.raise_for_status()
    for endpoint in (
        "/admin/api/hot-cache/clear",
        "/admin/api/ssd-cache/clear",
        "/admin/api/stats/clear",
    ):
        resp = client.post(f"{base_url}{endpoint}", headers=headers)
        if resp.status_code not in (200, 400, 404):
            resp.raise_for_status()


def _find_local_model_dir(model_id: str) -> Path | None:
    base_dir = Path(
        os.environ.get("OMLX_BENCH_MODEL_DIR", "/Users/jason/models/mlx-community")
    )
    direct = base_dir / model_id
    if direct.is_dir() and (direct / "config.json").is_file():
        return direct
    if not base_dir.is_dir():
        return None
    for child in sorted(base_dir.iterdir()):
        nested = child / model_id
        if nested.is_dir() and (nested / "config.json").is_file():
            return nested
    return None


def _load_live_token_counter(model_id: str) -> Callable[[str], int]:
    model_path = _find_local_model_dir(model_id)
    if AutoTokenizer is not None and model_path is not None:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), trust_remote_code=True
        )

        def _count(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

        return _count
    return lambda text: len(text) // 3 + 2


def _runtime_cache_signature(runtime_cache: dict[str, object]) -> tuple[object, ...]:
    items: list[tuple[str, object]] = []
    for key in sorted(runtime_cache.keys()):
        val = runtime_cache[key]
        if isinstance(val, (int, float, str, bool)):
            items.append((key, val))
        elif isinstance(val, dict):
            nested = tuple(
                (str(nk), nv)
                for nk, nv in sorted(val.items())
                if isinstance(nv, (int, float, str, bool))
            )
            items.append((key, nested))
    return tuple(items)


def _runtime_cache_has_entries(runtime_cache: dict[str, object]) -> bool:
    for key, val in runtime_cache.items():
        if isinstance(val, (int, float)) and val > 0 and any(
            tok in key for tok in ("block", "file", "entry", "cached", "bytes")
        ):
            return True
        if isinstance(val, dict) and _runtime_cache_has_entries(val):
            return True
    return False


def _wait_for_runtime_cache_settle(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    headers: dict[str, str],
    *,
    max_wait_s: float = 8.0,
) -> dict[str, object]:
    deadline = time.monotonic() + max_wait_s
    prev_sig: tuple[object, ...] | None = None
    stable_polls = 0
    latest: dict[str, object] = {}
    while True:
        _, latest = _fetch_session_model_stats(client, base_url, model_id, headers)
        sig = _runtime_cache_signature(latest)
        if sig == prev_sig and _runtime_cache_has_entries(latest):
            stable_polls += 1
            if stable_polls >= 1:
                return latest
        else:
            stable_polls = 0
        prev_sig = sig
        if time.monotonic() >= deadline:
            return latest
        time.sleep(0.5)


def _run_live_arm(
    client: httpx.Client,
    *,
    base_url: str,
    model_id: str,
    headers: dict[str, str],
    seeded_cases: Sequence[tuple[int, Sequence[MultiHopEvalCase]]],
    arm_name: str,
    kv_index_enabled: bool,
    kv_index_mode: str,
    kv_index_enable_specprefill_path_a_plus: bool,
    context_length: int,
    token_counter: Callable[[str], int],
    num_files: int,
) -> tuple[ArmEvalResult, dict[str, object]]:
    _reset_live_arm_state(client, base_url, headers)
    settings_resp = client.post(
        f"{base_url}/admin/api/global-settings",
        headers=headers,
        json={
            "kv_index_enabled": kv_index_enabled,
            "kv_index_mode": kv_index_mode,
            "kv_index_active_tail_turns": 2,
            "kv_index_server_tool_loop": kv_index_enabled,
            "kv_index_enable_specprefill_path_a_plus": (
                kv_index_enable_specprefill_path_a_plus
            ),
        },
    )
    settings_resp.raise_for_status()

    ttft_samples: list[float] = []
    prompt_tokens_list: list[int] = []
    uncached_tokens_list: list[int] = []
    initial_deflated_tokens_list: list[int] = []
    case_records: list[dict[str, object]] = []
    correct = 0
    total_cases = 0
    prev_prefill_s = 0.0
    prev_cached = 0
    prev_prompt = 0
    last_server_stats: dict[str, object] = {}
    last_runtime_cache: dict[str, object] = {}

    for seed, cases in seeded_cases:
        session_id = f"jd560-{arm_name}-seed-{seed}"
        req_headers = {**headers, "X-oMLX-Session-Id": session_id}
        for case_idx, case in enumerate(cases):
            total_cases += 1
            req_messages = [dict(m) for m in case.messages]
            if (
                not kv_index_enabled
                and req_messages
                and req_messages[0].get("role") == "system"
            ):
                req_messages[0] = {
                    "role": "system",
                    "content": _BASELINE_SYSTEM_PROMPT,
                }
            req_body: dict[str, object] = {
                "model": model_id,
                "messages": req_messages,
                "max_tokens": 512,
                "temperature": 0.0,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if not kv_index_enabled:
                req_body["tool_choice"] = "none"
            started = time.perf_counter()
            resp = client.post(
                f"{base_url}/v1/chat/completions",
                headers=req_headers,
                json=req_body,
            )
            wall_ms = (time.perf_counter() - started) * 1000.0
            resp.raise_for_status()
            answer_text, prompt_tokens = _extract_chat_answer(resp.json())

            server_stats, runtime_cache = _fetch_session_model_stats(
                client, base_url, model_id, headers
            )
            last_server_stats = server_stats
            last_runtime_cache = runtime_cache
            cur_prefill_s = float(server_stats.get("total_prefill_duration", 0.0))
            cur_cached = int(server_stats.get("total_cached_tokens", 0))
            cur_prompt = int(server_stats.get("total_prompt_tokens", 0))

            prefill_delta_ms = (cur_prefill_s - prev_prefill_s) * 1000.0
            cached_delta = max(0, cur_cached - prev_cached)
            prompt_delta = max(0, cur_prompt - prev_prompt)
            prev_prefill_s = cur_prefill_s
            prev_cached = cur_cached
            prev_prompt = cur_prompt

            effective_ttft_ms = prefill_delta_ms if prefill_delta_ms > 0.0 else wall_ms
            effective_prompt_tokens = (
                prompt_tokens if prompt_tokens > 0 else case.baseline_tokens
            )
            effective_uncached = max(0, prompt_delta - cached_delta)
            ttft_samples.append(effective_ttft_ms)
            prompt_tokens_list.append(effective_prompt_tokens)
            uncached_tokens_list.append(effective_uncached)

            if kv_index_enabled:
                tool_msgs = [m for m in case.messages if m.get("role") == "tool"]
                tail_tokens = sum(
                    token_counter(str(m.get("content") or "")) for m in tool_msgs[-2:]
                )
                non_tool_tokens = sum(
                    token_counter(str(m.get("content") or ""))
                    for m in case.messages
                    if m.get("role") != "tool"
                )
                deflated_estimate = non_tool_tokens + num_files * 24 + tail_tokens
                initial_deflated_tokens_list.append(deflated_estimate)
            else:
                initial_deflated_tokens_list.append(effective_prompt_tokens)

            matched = case.expected_answer in answer_text
            if matched:
                correct += 1
            case_records.append(
                {
                    "seed": seed,
                    "case_id": case.case_id,
                    "expected": case.expected_answer,
                    "answer_preview": answer_text[:120],
                    "matched": matched,
                    "prompt_tokens": effective_prompt_tokens,
                    "prompt_delta": prompt_delta,
                    "cached_delta": cached_delta,
                    "prefill_ms": round(prefill_delta_ms, 2),
                    "wall_ms": round(wall_ms, 2),
                }
            )
            if case_idx == 0 and len(cases) > 1:
                last_runtime_cache = _wait_for_runtime_cache_settle(
                    client, base_url, model_id, headers
                )

    stats_resp = client.get(
        f"{base_url}/admin/api/cache/kv-index/stats",
        headers=headers,
    )
    stats_resp.raise_for_status()
    kv_stats_payload = stats_resp.json()

    total_prompt = int(last_server_stats.get("total_prompt_tokens", 0))
    total_cached = int(last_server_stats.get("total_cached_tokens", 0))
    total_engine_requests = int(last_server_stats.get("total_requests", total_cases))
    raw_token_cache_hit_pct = (
        (total_cached / total_prompt) * 100.0 if total_prompt > 0 else 0.0
    )
    avg_tokens = (
        int(sum(prompt_tokens_list) / len(prompt_tokens_list))
        if prompt_tokens_list
        else 0
    )
    avg_uncached = (
        int(sum(uncached_tokens_list) / len(uncached_tokens_list))
        if uncached_tokens_list
        else 0
    )
    avg_initial_deflated = (
        int(sum(initial_deflated_tokens_list) / len(initial_deflated_tokens_list))
        if initial_deflated_tokens_list
        else 0
    )
    manifest_denom = (
        total_engine_requests * avg_initial_deflated
        if kv_index_enabled and total_engine_requests > 0 and avg_initial_deflated > 0
        else total_prompt
    )
    manifest_prefix_hit_rate_pct = (
        min(100.0, (total_cached / manifest_denom) * 100.0)
        if manifest_denom > 0
        else 0.0
    )
    prefix_hit_rate = manifest_prefix_hit_rate_pct
    qa_accuracy = (correct / total_cases) * 100.0 if total_cases > 0 else 0.0

    arm_result = ArmEvalResult(
        arm_name=arm_name,
        kv_index_enabled=kv_index_enabled,
        kv_index_mode=kv_index_mode,
        kv_index_enable_specprefill_path_a_plus=(
            kv_index_enable_specprefill_path_a_plus
        ),
        active_tokens=avg_tokens,
        ttft_ms_samples=tuple(ttft_samples),
        prefix_hit_rate_pct=prefix_hit_rate,
        qa_accuracy_pct=qa_accuracy,
        context_length=context_length,
        tokens_saved=int(kv_stats_payload.get("kv_index_tokens_saved", 0)),
        avg_hydration_latency_ms=float(
            kv_stats_payload.get("avg_hydration_latency_ms", 0.0)
        ),
    )
    combined_stats = {
        "kv_index": kv_stats_payload,
        "server_stats": {
            "total_requests": total_engine_requests,
            "total_prompt_tokens": total_prompt,
            "total_cached_tokens": total_cached,
            "total_prefill_duration": last_server_stats.get(
                "total_prefill_duration", 0.0
            ),
            "total_generation_duration": last_server_stats.get(
                "total_generation_duration", 0.0
            ),
        },
        "runtime_cache": last_runtime_cache,
        "raw_token_cache_hit_pct": raw_token_cache_hit_pct,
        "manifest_prefix_hit_rate_pct": manifest_prefix_hit_rate_pct,
        "mean_prompt_tokens": avg_tokens,
        "mean_uncached_prefill_tokens": avg_uncached,
        "initial_deflated_tokens": avg_initial_deflated,
        "cold_ttft_ms": round(ttft_samples[0], 2) if ttft_samples else 0.0,
        "warm_mean_ttft_ms": (
            round(sum(ttft_samples[1:]) / len(ttft_samples[1:]), 2)
            if len(ttft_samples) > 1
            else (round(ttft_samples[0], 2) if ttft_samples else 0.0)
        ),
        "cases": case_records,
    }
    return arm_result, combined_stats


@pytest.mark.slow
@pytest.mark.integration
def test_live_kv_hashmap_eval_gate() -> None:
    """Probe a live oMLX server, run 32K/64K arms, emit JSON metrics, and check gates."""
    base_url = os.environ.get("OMLX_BENCH_URL", "http://127.0.0.1:8000").rstrip("/")
    model_id = os.environ.get("OMLX_BENCH_MODEL", "")
    api_key = os.environ.get("OMLX_BENCH_API_KEY", "")
    context_length = int(os.environ.get("OMLX_BENCH_CONTEXT_TOKENS", "32768"))
    raw_seeds = os.environ.get("OMLX_BENCH_SEEDS", "42")
    seeds = [int(item.strip()) for item in raw_seeds.split(",") if item.strip()]
    cases_per_seed = int(os.environ.get("OMLX_BENCH_CASES_PER_SEED", "7"))
    report_path = os.environ.get("OMLX_BENCH_REPORT_PATH", "")
    headers = _live_headers(api_key)

    with httpx.Client(timeout=1200.0) as client:
        try:
            probe = client.get(
                f"{base_url}/admin/api/cache/kv-index/stats",
                headers=headers,
            )
            probe.raise_for_status()
        except httpx.HTTPError as exc:
            pytest.skip(f"Live oMLX server unreachable at {base_url}: {exc}")

        if not model_id:
            models_resp = client.get(f"{base_url}/v1/models", headers=headers)
            models_resp.raise_for_status()
            models_data = models_resp.json().get("data", [])
            if not models_data:
                pytest.skip("No models loaded on live oMLX server")
            model_id = str(models_data[0]["id"])

        orig_resp = client.get(
            f"{base_url}/admin/api/global-settings",
            headers=headers,
        )
        orig_resp.raise_for_status()
        orig_cache = orig_resp.json().get("cache", {})

        live_counter = _load_live_token_counter(model_id)
        num_files = max(36, (context_length // 900 // 3) * 3)
        framing_overhead = num_files * 115 + 500
        corpus_target = max(4096, context_length - framing_overhead)
        seeded_cases: list[tuple[int, Sequence[MultiHopEvalCase]]] = []
        for seed in seeds:
            corpus = build_synthetic_repo_corpus(
                corpus_target,
                seed=seed,
                num_files=num_files,
                token_counter=live_counter,
            )
            seeded_cases.append(
                (
                    seed,
                    build_multihop_eval_cases(
                        corpus, active_tail_turns=2, token_counter=live_counter
                    )[:cases_per_seed],
                )
            )

        try:
            baseline, baseline_stats = _run_live_arm(
                client,
                base_url=base_url,
                model_id=model_id,
                headers=headers,
                seeded_cases=seeded_cases,
                arm_name="baseline",
                kv_index_enabled=False,
                kv_index_mode="fast_path",
                kv_index_enable_specprefill_path_a_plus=False,
                context_length=context_length,
                token_counter=live_counter,
                num_files=num_files,
            )
            path_a, path_a_stats = _run_live_arm(
                client,
                base_url=base_url,
                model_id=model_id,
                headers=headers,
                seeded_cases=seeded_cases,
                arm_name="path_a",
                kv_index_enabled=True,
                kv_index_mode="fast_path",
                kv_index_enable_specprefill_path_a_plus=False,
                context_length=context_length,
                token_counter=live_counter,
                num_files=num_files,
            )
            path_a_plus, path_a_plus_stats = _run_live_arm(
                client,
                base_url=base_url,
                model_id=model_id,
                headers=headers,
                seeded_cases=seeded_cases,
                arm_name="path_a_plus",
                kv_index_enabled=True,
                kv_index_mode="fast_path",
                kv_index_enable_specprefill_path_a_plus=True,
                context_length=context_length,
                token_counter=live_counter,
                num_files=num_files,
            )
        finally:
            client.post(
                f"{base_url}/admin/api/global-settings",
                headers=headers,
                json={
                    "kv_index_enabled": bool(orig_cache.get("kv_index_enabled", False)),
                    "kv_index_mode": str(orig_cache.get("kv_index_mode", "fast_path")),
                    "kv_index_active_tail_turns": int(
                        orig_cache.get("kv_index_active_tail_turns", 2)
                    ),
                    "kv_index_server_tool_loop": bool(
                        orig_cache.get("kv_index_server_tool_loop", False)
                    ),
                    "kv_index_enable_specprefill_path_a_plus": bool(
                        orig_cache.get("kv_index_enable_specprefill_path_a_plus", True)
                    ),
                },
            )

    report = evaluate_path_a_gates(baseline, path_a, path_a_plus)
    report_payload = {
        "base_url": base_url,
        "model_id": model_id,
        "context_length": context_length,
        "num_files": num_files,
        "cases_per_seed": cases_per_seed,
        "passed": report.passed,
        "baseline": {
            "active_tokens": baseline.active_tokens,
            "p95_ttft_ms": baseline.p95_ttft_ms,
            "ttft_ms_samples": list(baseline.ttft_ms_samples),
            "prefix_hit_rate_pct": baseline.prefix_hit_rate_pct,
            "qa_accuracy_pct": baseline.qa_accuracy_pct,
            "stats": baseline_stats,
        },
        "path_a": {
            "active_tokens": path_a.active_tokens,
            "p95_ttft_ms": path_a.p95_ttft_ms,
            "ttft_ms_samples": list(path_a.ttft_ms_samples),
            "qa_accuracy_pct": path_a.qa_accuracy_pct,
            "token_reduction_pct": report.path_a.token_reduction_pct,
            "p95_ttft_speedup_pct": report.path_a.p95_ttft_speedup_pct,
            "prefix_hit_rate_pct": report.path_a.prefix_hit_rate_pct,
            "qa_parity_pct": report.path_a.qa_parity_pct,
            "passed": report.path_a.passed,
            "failures": list(report.path_a.failures),
            "stats": path_a_stats,
        },
        "path_a_plus": (
            {
                "active_tokens": path_a_plus.active_tokens,
                "p95_ttft_ms": path_a_plus.p95_ttft_ms,
                "ttft_ms_samples": list(path_a_plus.ttft_ms_samples),
                "qa_accuracy_pct": path_a_plus.qa_accuracy_pct,
                "token_reduction_pct": report.path_a_plus.token_reduction_pct,
                "p95_ttft_speedup_pct": report.path_a_plus.p95_ttft_speedup_pct,
                "prefix_hit_rate_pct": report.path_a_plus.prefix_hit_rate_pct,
                "qa_parity_pct": report.path_a_plus.qa_parity_pct,
                "passed": report.path_a_plus.passed,
                "failures": list(report.path_a_plus.failures),
                "stats": path_a_plus_stats,
            }
            if report.path_a_plus is not None
            else None
        ),
    }
    _LOG.info("kv_hashmap_eval_report=%s", json.dumps(report_payload))
    if report_path:
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report_payload, handle, indent=2)

    assert report.passed, (
        f"Path A/A+ gates failed: path_a={report.path_a.failures}, "
        f"path_a_plus={report.path_a_plus.failures if report.path_a_plus else ()}"
    )
