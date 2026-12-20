# SPDX-License-Identifier: Apache-2.0
"""Tests for the dynamic per-repo multi-order N-gram speculative draft table."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.api.openai_models import ChatCompletionRequest, CompletionRequest
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import repo_ngram
from omlx.patches.mlx_lm_mtp.context_copy import ContextCopy
from omlx.patches.mlx_lm_mtp.repo_ngram import (
    RepoNgramConfig,
    RepoNgramManager,
    RepoNgramTable,
    compute_vocab_key,
)
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler
from omlx.server import _repo_ngram_kwargs


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class _FakeTokenizer:
    def __init__(self, vocab_size: int = 151936, offset: int = 0) -> None:
        self.vocab_size = vocab_size
        self.offset = offset
        self.name_or_path = f"fake-tok-{vocab_size}"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.offset + (ord(ch) % 97) + 10 for ch in text]


def test_multi_order_keys_and_longest_match_first(tmp_path: Path):
    clock = _FakeClock()
    cfg = RepoNgramConfig(min_n=3, max_n=12, max_continuation=15, persist=False, cache_dir=tmp_path)
    table = RepoNgramTable("repo-a", "vocab1", config=cfg, clock=clock)

    # Short 3-gram match [10, 20, 30] -> [101..106]
    table.ingest([10, 20, 30, 101, 102, 103, 104, 105, 106])
    # Boost [101..106] with a verify hit so (10, 20, 30) stays distinct from the 10-gram below.
    _, m_short_seed = table.propose([10, 20, 30], limit=8)
    assert m_short_seed is not None
    table.observe_hit(m_short_seed[0], m_short_seed[1], accepted=6, drafted=6)

    # Longer 10-gram ending in [10, 20, 30] -> [201..215]
    long_prefix = [1, 2, 3, 4, 5, 6, 7, 10, 20, 30]
    long_cont = list(range(201, 216))  # 15 tokens
    table.ingest(long_prefix + long_cont)

    stats = table.stats()
    assert 3 in stats["keys_by_order"]
    assert 10 in stats["keys_by_order"]
    assert 12 in stats["keys_by_order"]

    # Matching only the 3-token tail hits the 3-gram continuation.
    drafts_short, match_short = table.propose([999, 10, 20, 30], limit=15, wide_window=True)
    assert match_short is not None
    assert len(match_short[0]) == 3
    assert drafts_short == [101, 102, 103, 104, 105, 106]

    # Matching the full 10-token tail selects the longer 10-gram (higher priority) and full 15-token continuation.
    drafts_long, match_long = table.propose(long_prefix, limit=15, wide_window=True)
    assert match_long is not None
    assert len(match_long[0]) == 10
    assert drafts_long == long_cont


def test_continuation_window_narrow_vs_wide_and_hit_promotion(tmp_path: Path):
    clock = _FakeClock()
    cfg = RepoNgramConfig(min_n=3, max_n=8, max_continuation=15, narrow_copy=7, persist=False, cache_dir=tmp_path)
    table = RepoNgramTable("repo-b", "vocab1", config=cfg, clock=clock)

    seq = [50, 51, 52] + list(range(300, 315))
    table.ingest(seq)

    # Narrow target stays capped at 7 tokens.
    narrow_drafts, match = table.propose([50, 51, 52], limit=15, wide_window=False)
    assert len(narrow_drafts) == 7
    assert match is not None

    # Fresh 3-gram (hits=0, occurrences=1) on wide target starts at narrow_copy (7).
    wide_initial, match2 = table.propose([50, 51, 52], limit=15, wide_window=True)
    assert len(wide_initial) == 7
    assert match2 is not None

    # After an accepted verify hit, wide_window unlocks full 15-token continuation.
    table.observe_hit(match2[0], match2[1], accepted=7, drafted=7)
    wide_promoted, _ = table.propose([50, 51, 52], limit=15, wide_window=True)
    assert wide_promoted == list(range(300, 315))


def test_hit_frequency_outranks_newer_unverified_continuation(tmp_path: Path):
    clock = _FakeClock()
    cfg = RepoNgramConfig(min_n=3, max_n=8, persist=False, cache_dir=tmp_path)
    table = RepoNgramTable("repo-rank", "vocab1", config=cfg, clock=clock)

    key = (11, 12, 13)
    cont_a = [401, 402, 403, 404]
    cont_b = [501, 502, 503, 504]

    table.ingest(list(key) + cont_a)
    drafts, match = table.propose(list(key), limit=8)
    assert drafts == cont_a and match is not None

    # Promote cont_a with verify hits.
    for _ in range(3):
        table.observe_hit(match[0], match[1], accepted=4, drafted=4)

    clock.advance(50.0)
    # Ingest newer competing cont_b for the exact same key.
    table.ingest(list(key) + cont_b)

    picked, _ = table.propose(list(key), limit=8)
    assert picked == cont_a


def test_adaptive_ttl_and_expiration(tmp_path: Path):
    clock = _FakeClock(start=1000.0)
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=4,
        base_ttl_s=60.0,
        hit_ttl_boost_s=120.0,
        max_ttl_s=400.0,
        persist=False,
        cache_dir=tmp_path,
    )
    table = RepoNgramTable("repo-ttl", "vocab1", config=cfg, clock=clock)

    table.ingest([1, 2, 3, 10, 11, 12])  # unhit
    table.ingest([4, 5, 6, 20, 21, 22])  # hot

    drafts_hot, match_hot = table.propose([4, 5, 6], limit=8)
    assert drafts_hot == [20, 21, 22] and match_hot is not None

    # Three full-accept hits extend TTL up to max_ttl_s=400s.
    for _ in range(3):
        table.observe_hit(match_hot[0], match_hot[1], accepted=3, drafted=3)

    # Past base_ttl_s (60s): unhit entry expires, hot entry survives.
    clock.advance(80.0)
    expired_drafts, _ = table.propose([1, 2, 3], limit=8)
    assert expired_drafts == []
    assert table.expired_pruned > 0

    still_hot, _ = table.propose([4, 5, 6], limit=8)
    assert still_hot == [20, 21, 22]

    # Past max_ttl_s (400s): hot entry eventually expires too.
    clock.advance(401.0)
    now_expired, _ = table.propose([4, 5, 6], limit=8)
    assert now_expired == []


def test_consecutive_misses_prune_and_capacity_evicts_cold_entries(tmp_path: Path):
    clock = _FakeClock()
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=3,
        max_entries=24,
        max_consecutive_misses=3,
        persist=False,
        cache_dir=tmp_path,
    )
    table = RepoNgramTable("repo-evict", "vocab1", config=cfg, clock=clock)

    # Add noisy entry and reject it 3 times -> auto-pruned.
    table.ingest([90, 91, 92, 93, 94])
    _, noisy_match = table.propose([90, 91, 92], limit=8)
    assert noisy_match is not None
    for _ in range(3):
        table.observe_hit(noisy_match[0], noisy_match[1], accepted=0, drafted=2)
    assert table.propose([90, 91, 92], limit=8) == ([], None)

    # Add hot entry and boost it.
    table.ingest([1, 2, 3, 70, 71, 72])
    _, hot_match = table.propose([1, 2, 3], limit=8)
    assert hot_match is not None
    for _ in range(5):
        table.observe_hit(hot_match[0], hot_match[1], accepted=3, drafted=3)

    # Flood with 40 cold entries to force capacity eviction.
    for i in range(40):
        base = 1000 + i * 10
        table.ingest([base, base + 1, base + 2, base + 3, base + 4])

    assert len(table) <= cfg.max_entries
    assert table.evictions > 0
    assert table.propose([1, 2, 3], limit=8)[0] == [70, 71, 72]


def test_persistence_vocab_isolation_corruption_and_path_safety(tmp_path: Path):
    clock = _FakeClock(start=2000.0)
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=6,
        base_ttl_s=100.0,
        hit_ttl_boost_s=200.0,
        persist=True,
        cache_dir=tmp_path,
    )
    # Path traversal attempt stays inside cache_dir.
    table = RepoNgramTable("../../etc/passwd", "vk_qwen", config=cfg, clock=clock)
    assert table.snapshot_path.parent == tmp_path

    table.ingest([10, 20, 30, 40, 50, 60, 70, 80, 90])
    _, match = table.propose([10, 20, 30, 40, 50, 60], limit=8)
    assert match is not None
    table.observe_hit(match[0], match[1], accepted=3, drafted=3)

    # Unhit short-TTL entry expires before reload.
    table.ingest([800, 801, 802, 803, 804])

    saved = table.save()
    assert saved is not None and saved.exists()
    assert not list(tmp_path.glob(".*.tmp"))

    # Advance past base_ttl_s=100, but within boosted hot TTL (~500s).
    clock.advance(150.0)
    reloaded = RepoNgramTable.load("../../etc/passwd", "vk_qwen", config=cfg, clock=clock)
    assert reloaded.propose([10, 20, 30, 40, 50, 60], limit=8)[0] == [70, 80, 90]
    assert reloaded.propose([800, 801, 802], limit=8) == ([], None)

    # Different tokenizer produces a different vocab_key and isolated snapshot.
    vk_qwen = compute_vocab_key(_FakeTokenizer(151936, offset=10))
    vk_gemma = compute_vocab_key(_FakeTokenizer(262144, offset=500))
    assert vk_qwen != vk_gemma

    # Corrupt snapshot degrades gracefully to an empty table.
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    recovered = RepoNgramTable.load("repo-corrupt", "vk_qwen", config=cfg, path=corrupt_path, clock=clock)
    assert len(recovered) == 0


def test_context_copy_integration_and_streaming_no_double_count(tmp_path: Path):
    clock = _FakeClock()
    cfg = RepoNgramConfig(min_n=3, max_n=8, max_continuation=15, persist=False, cache_dir=tmp_path)
    table = RepoNgramTable("repo-cc", "vocab1", config=cfg, clock=clock)

    # Turn 1 learns code tokens via streaming ContextCopy.extend.
    copier1 = ContextCopy(wide_window=True, repo_table=table)
    base_history = [10, 11, 12, 13, 14, 15]
    copier1.extend(base_history, [201])
    for tok in range(202, 218):
        copier1.extend(list(copier1._ids), [tok])

    # Boundary at [10..15] -> [201..215] should be extended to 15 tokens without 15x occurrence inflation.
    drafts, match = table.propose([10, 11, 12, 13, 14, 15], limit=15, wide_window=True)
    assert drafts == list(range(201, 216))
    assert match is not None
    bucket = table._buckets[match[0]]
    assert bucket[0].occurrences == 1

    # Turn 2 (new request, short prompt tail <= 12) falls back to repo_table.
    copier2 = ContextCopy(wide_window=True, repo_table=table)
    copier2.extend([10, 11, 12, 13, 14, 15], [])
    proposed = copier2.propose(15)
    assert proposed == list(range(201, 216))
    assert copier2.last_source == "repo"

    copier2.observe(accepted=15, drafted=15)
    assert table.total_hits == 1
    assert table.total_accepted_tokens == 15

    # Intra-request verbatim match (>=12 tokens) takes precedence over repo_table.
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 901, 902, 903]
    tail_repeat = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    copier3 = ContextCopy(wide_window=False, repo_table=table)
    copier3.extend(prompt + tail_repeat, [])
    intra_draft = copier3.propose(8)
    assert intra_draft[:3] == [901, 902, 903]
    assert copier3.last_source == "context"


@pytest.mark.parametrize("adaptive_draft,expected_len", [(False, 4), (True, 3)])
def test_batch_generator_mtp_cycle_records_repo_ngram_stats(
    monkeypatch, tmp_path: Path, adaptive_draft: bool, expected_len: int
):
    clock = _FakeClock()
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=6,
        max_continuation=15,
        persist=False,
        adaptive_draft=adaptive_draft,
        cache_dir=tmp_path,
    )
    table = RepoNgramTable("repo-mtp", "vocab1", config=cfg, clock=clock)
    table.ingest([10, 11, 12, 13, 14, 15, 21, 22, 23, 24])

    cache = SimpleNamespace(offset=5)
    model = SimpleNamespace(_omlx_mtp_commit_align=0, _omlx_mtp_row_exact_verify=True)
    repo_ngram.bind_uid(model, 1, table)
    try:
        state = bg._MtpState(
            uid=1,
            chain=True,
            depth=3,
            mtp_cache=[],
            next_main=mx.array([15], dtype=mx.uint32),
            drafts=mx.array([1, 2, 3], dtype=mx.uint32),
            draft_lps=[mx.zeros((32,)) for _ in range(3)],
        )

        # Pre-seed ContextCopy via _context_copy_drafts and verify it pulls from repo_table.
        batch = SimpleNamespace(
            model=model,
            uids=[1],
            prompt_cache=[cache],
            tokens=[[10, 11, 12, 13, 14]],
            samplers=[None],
            fallback_sampler=lambda lp: mx.argmax(lp, axis=-1).astype(mx.uint32),
            logits_processors=[],
            _token_context=[],
            max_tokens=[100],
            _num_tokens=[0],
            _matchers=[SimpleNamespace(advance=lambda _tok: False)],
        )

        copied = bg._context_copy_drafts(batch, state, [15])
        assert copied == [21, 22, 23, 24][:expected_len]
        assert state.context_copy.last_source == "repo"

        # Now run a verify cycle whose drafts came from repo_table.
        state.drafts = mx.array(copied, dtype=mx.uint32)
        state.draft_lps = [mx.zeros((32,)) for _ in copied]
        state.copy_drafts = True

        def logits_for(targets):
            rows = []
            for target in targets:
                row = [-100.0] * 32
                row[target] = 0.0
                rows.append(row)
            return mx.array([rows], dtype=mx.float32)

        def fake_backbone(_model, inputs, _cache, **_kwargs):
            width = int(inputs.shape[1])
            cache.offset += width
            targets = copied + [25]
            return logits_for(targets), mx.zeros((1, width, 8), dtype=mx.float32), None

        monkeypatch.setattr(bg, "_call_backbone", fake_backbone)
        monkeypatch.setattr(bg, "_chain_rollback", lambda *_args: True)
        monkeypatch.setattr(bg, "_chain_next_drafts", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(bg, "_clear_rollback", lambda _cache: None)

        bg._run_verify_cycle_chain(batch, state)

        assert state.stats.copy_cycles == 1
        assert state.stats.repo_ngram_cycles == 1
        assert state.stats.repo_ngram_drafted == expected_len
        assert state.stats.repo_ngram_accepted == expected_len
        assert table.total_hits == 1
        assert table.total_accepted_tokens == expected_len
    finally:
        repo_ngram.release_model(model)


def test_api_models_server_headers_and_scheduler_lifecycle(monkeypatch, tmp_path: Path):
    # Validation checks on OpenAI request schemas.
    valid = ChatCompletionRequest(
        model="qwen4",
        messages=[{"role": "user", "content": "hi"}],
        ngram_repo_id="skytale",
        ngram_min_n=3,
        ngram_max_n=10,
        ngram_max_continuation=15,
        ngram_base_ttl_s=600.0,
        ngram_max_ttl_s=3600.0,
        ast_draft_texts=["def foo(): return 1"],
    )
    assert valid.ngram_max_n == 10

    with pytest.raises(ValueError, match="ngram_max_n"):
        ChatCompletionRequest(
            model="qwen4",
            messages=[{"role": "user", "content": "hi"}],
            ngram_min_n=8,
            ngram_max_n=4,
        )

    with pytest.raises(ValueError, match="ngram_max_ttl_s"):
        CompletionRequest(
            model="qwen4",
            prompt="hi",
            ngram_base_ttl_s=1000.0,
            ngram_max_ttl_s=500.0,
        )

    # Server header fallback.
    req_no_body = SimpleNamespace(ngram_repo_id=None, ngram_max_n=12)
    http_req = SimpleNamespace(headers={"X-AST-Repo-Id": "ast-context-cache"})
    extracted = _repo_ngram_kwargs(req_no_body, http_req)
    assert extracted["ngram_repo_id"] == "ast-context-cache"
    assert extracted["ngram_max_n"] == 12

    # SamplingParams defaults untouched for backwards compatibility.
    defaults = SamplingParams()
    assert defaults.ngram_repo_id is None
    assert defaults.ngram_min_n == 3
    assert defaults.ngram_max_n == 8
    assert defaults.ngram_max_continuation == 15
    assert defaults.ngram_adaptive_draft is True
    assert defaults.ngram_start_draft_tokens == 3

    # Scheduler bind + release lifecycle with isolated manager & temp cache_dir.
    mgr = RepoNgramManager()
    orig_default = repo_ngram.DEFAULT_CACHE_DIR
    monkeypatch.setattr(repo_ngram, "get_repo_ngram_manager", lambda: mgr)
    monkeypatch.setattr(
        repo_ngram,
        "RepoNgramConfig",
        lambda **kw: RepoNgramConfig(**{**kw, "cache_dir": tmp_path}),
    )
    try:
        tok = _FakeTokenizer()
        model = SimpleNamespace()
        sched = Scheduler.__new__(Scheduler)
        sched.model = model
        sched.tokenizer = tok
        sched.config = SimpleNamespace()
        params = SamplingParams(
            ngram_repo_id="skytale",
            ngram_min_n=3,
            ngram_max_n=8,
            ngram_persist=True,
            ast_draft_texts=["fn_alpha_beta_gamma"],
        )
        req = Request(
            request_id="req-1",
            prompt="hello",
            sampling_params=params,
            prompt_token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        )
        req.output_token_ids = [9, 10, 11, 12, 13, 14]

        Scheduler._bind_repo_ngram_uid(sched, req, uid=42)
        bound = repo_ngram.get_uid_table(model, 42)
        assert bound is not None
        assert bound.propose([1, 2, 3, 4], limit=8)[0] == [5, 6, 7, 8]

        # AST draft snippet was ingested with boosted weight=2.
        ast_ids = tok.encode("fn_alpha_beta_gamma")
        ast_drafts, ast_match = bound.propose(ast_ids[:5], limit=8)
        assert ast_drafts == ast_ids[5 : 5 + 7]
        assert ast_match is not None
        assert bound._buckets[ast_match[0]][0].occurrences == 2

        Scheduler._release_repo_ngram_uid(sched, uid=42, request=req)
        assert repo_ngram.get_uid_table(model, 42) is None
        assert bound.propose([9, 10, 11], limit=8)[0] == [12, 13, 14]
        assert bound.snapshot_path.exists()
    finally:
        repo_ngram.release_model(model)
        mgr.clear()
        monkeypatch.setattr(repo_ngram, "DEFAULT_CACHE_DIR", orig_default)


def test_adaptive_repo_ngram_short_turn_cap_and_cold_short_suppression(tmp_path: Path):
    from omlx.patches.mlx_lm_mtp.context_copy import ContextCopy

    clock = _FakeClock()
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=8,
        min_n_short=5,
        max_continuation=15,
        persist=False,
        adaptive_draft=True,
        start_draft_tokens=3,
        cache_dir=tmp_path,
    )
    table = RepoNgramTable("repo-short", "vk1", config=cfg, clock=clock)
    # Cold 3-gram (key length 3, never seen >2 occurrences)
    table.ingest([100, 101, 102, 201, 202, 203, 204, 205])
    # 6-gram with 16 continuation tokens
    table.ingest(
        [10, 11, 12, 13, 14, 15] + list(range(300, 316)),
        weight=2,
    )

    copier = ContextCopy(
        wide_window=False,
        repo_table=table,
        skip_initial_repo_ingest=True,
        adaptive_repo_draft=True,
    )
    copier.extend([100, 101], [102])
    # Cold 3-gram is suppressed on tier 0 (short/early turn)
    assert copier.propose(15) == []

    copier2 = ContextCopy(
        wide_window=False,
        repo_table=table,
        skip_initial_repo_ingest=True,
        adaptive_repo_draft=True,
    )
    copier2.extend([10, 11, 12, 13, 14], [15])
    # 6-gram matches on tier 0, but draft length is capped at start_draft_tokens=3
    drafts = copier2.propose(15)
    assert drafts == [300, 301, 302]
    assert copier2.last_source == "repo"


def test_adaptive_repo_ngram_progressive_streak_ramp_and_miss_cooldown(tmp_path: Path):
    from omlx.patches.mlx_lm_mtp.context_copy import ContextCopy

    clock = _FakeClock()
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=8,
        min_n_short=5,
        max_continuation=15,
        narrow_copy=7,
        persist=False,
        adaptive_draft=True,
        start_draft_tokens=3,
        cache_dir=tmp_path,
    )
    table = RepoNgramTable("repo-ramp", "vk1", config=cfg, clock=clock)
    cont = list(range(400, 420))
    prefixes = [[10 + step * 10 + i for i in range(6)] for step in range(9)]
    for prefix in prefixes:
        table.ingest(prefix + cont)

    copier = ContextCopy(
        wide_window=True,
        repo_table=table,
        skip_initial_repo_ingest=True,
        adaptive_repo_draft=True,
    )
    copier.extend(prefixes[0][:-1], [prefixes[0][-1]])

    observed_lens = []
    # Ramp through ladder: 3 -> 5 -> 7 -> 11 -> 15 on consecutive full accepts
    for step in range(5):
        if step > 0:
            copier.extend(list(copier._ids), prefixes[step])
        drafts = copier.propose(15)
        observed_lens.append(len(drafts))
        assert drafts == cont[: len(drafts)]
        copier.observe(len(drafts), len(drafts))

    assert observed_lens == [3, 5, 7, 11, 15]

    # Miss decays budget (15 -> 11), resets streak to 0
    copier.extend(list(copier._ids), prefixes[5])
    d = copier.propose(15)
    assert len(d) == 15
    copier.observe(0, len(d))  # misses = 1, budget = 11, streak = 0
    assert copier._repo_draft_budget == 11
    assert copier._repo_streak == 0

    # Rebuild on a fresh short turn to verify short-turn reset returns cap to start_draft_tokens=3,
    # then observe two more consecutive misses to trigger repo-only cooldown.
    copier_short = ContextCopy(
        wide_window=True,
        repo_table=table,
        skip_initial_repo_ingest=True,
        adaptive_repo_draft=True,
    )
    copier_short.extend(prefixes[6][:-1], [prefixes[6][-1]])
    d_short = copier_short.propose(15)
    assert len(d_short) == 3

    for miss_idx in range(6, 8):
        copier.extend(list(copier._ids), prefixes[miss_idx])
        d = copier.propose(15)
        assert len(d) <= 7
        copier.observe(0, len(d))

    # After 3rd miss in a row, repo_quiet cooldown is armed (6 cycles)
    assert copier._repo_quiet == 6
    copier.extend(list(copier._ids), prefixes[8])
    assert copier.propose(15) == []

    # Intra-request context_copy STILL works during repo cooldown!
    repeated = list(range(50, 70))
    copier.extend(list(copier._ids), repeated + [999] + repeated[:14])
    intra = copier.propose(15)
    assert intra[:3] == [64, 65, 66]
    assert copier.last_source == "context"


def test_ingest_dedup_text_and_prompt_incremental_prefix(tmp_path: Path):
    clock = _FakeClock()
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=8,
        max_continuation=15,
        persist=False,
        cache_dir=tmp_path,
    )
    table = RepoNgramTable("repo-dedup", "vk1", config=cfg, clock=clock)

    encode_calls = []

    def fake_encode(text: str, add_special_tokens: bool = False):
        encode_calls.append(text)
        return [10 + i for i in range(12)]

    snippet = "def helper_value():\n    return 42\n"
    added_first = table.ingest_dedup_text(snippet, fake_encode, weight=2)
    added_second = table.ingest_dedup_text(snippet, fake_encode, weight=2)
    assert added_first > 0
    assert added_second == 0
    assert len(encode_calls) == 1
    assert table._buckets[(10, 11, 12)][0].occurrences == 2

    # Incremental prompt ingestion should only index new chunks on shared prefix
    base_prompt = list(range(1000, 1600))
    first_prompt_added = table.ingest_prompt_incremental(base_prompt, chunk_size=256)
    assert first_prompt_added > 0
    occ_before = table._buckets[(1000, 1001, 1002)][0].occurrences

    extended_prompt = base_prompt + list(range(2000, 2300))
    second_prompt_added = table.ingest_prompt_incremental(
        extended_prompt, chunk_size=256
    )
    assert second_prompt_added > 0
    occ_after = table._buckets[(1000, 1001, 1002)][0].occurrences
    assert occ_after == occ_before


def test_api_adaptive_fields_and_scheduler_ast_dedup(tmp_path: Path):
    from omlx.api.openai_models import ChatCompletionRequest, CompletionRequest
    from omlx.request import SamplingParams
    from omlx.scheduler import Scheduler
    from omlx.server import _repo_ngram_kwargs
    from omlx.patches.mlx_lm_mtp import repo_ngram

    chat_req = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        ngram_repo_id="repo-api-adaptive",
        ngram_adaptive_draft=False,
        ngram_start_draft_tokens=5,
        ast_draft_texts=["def repeated_ast_helper_symbol(): return 99"],
    )
    comp_req = CompletionRequest(
        model="test-model",
        prompt="hi",
        ngram_repo_id="repo-api-adaptive",
        ngram_adaptive_draft=True,
        ngram_start_draft_tokens=4,
    )
    assert chat_req.ngram_adaptive_draft is False
    assert chat_req.ngram_start_draft_tokens == 5
    assert comp_req.ngram_adaptive_draft is True
    assert comp_req.ngram_start_draft_tokens == 4

    extracted = _repo_ngram_kwargs(chat_req)
    assert extracted["ngram_adaptive_draft"] is False
    assert extracted["ngram_start_draft_tokens"] == 5

    class _FakeTok:
        def __init__(self):
            self.encoded_texts: list[str] = []

        def encode(self, text: str, add_special_tokens: bool = False):
            self.encoded_texts.append(text)
            return [301, 302, 303, 304, 305, 306, 307, 308]

    tok = _FakeTok()
    sched = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=tok,
        config=SimpleNamespace(model_path=str(tmp_path)),
    )
    params = SamplingParams(
        ngram_repo_id="repo-sched-dedup",
        ngram_persist=False,
        ngram_adaptive_draft=False,
        ngram_start_draft_tokens=5,
        ast_draft_texts=["def repeated_ast_helper_symbol(): return 99"],
    )
    req1 = SimpleNamespace(prompt_token_ids=[1, 2, 3, 4, 5, 6], sampling_params=params)
    req2 = SimpleNamespace(prompt_token_ids=[1, 2, 3, 4, 5, 6], sampling_params=params)

    try:
        Scheduler._bind_repo_ngram_uid(sched, req1, 91)
        Scheduler._bind_repo_ngram_uid(sched, req2, 92)
        bound = repo_ngram.get_uid_table(sched.model, 92)
        assert bound is not None
        assert bound.config.adaptive_draft is False
        assert bound.config.start_draft_tokens == 5
        # ast_draft_texts was identical across req1 and req2 -> encoded once only
        assert (
            tok.encoded_texts.count("def repeated_ast_helper_symbol(): return 99")
            == 1
        )
        bucket = bound._buckets[(301, 302, 303)]
        assert bucket[0].occurrences == 2
    finally:
        repo_ngram.release_uid(sched.model, 91)
        repo_ngram.release_uid(sched.model, 92)


def test_adaptive_repo_ngram_block_drafter_gating_and_wide_ramp(tmp_path: Path):
    from omlx.patches.mlx_lm_mtp.context_copy import ContextCopy

    clock = _FakeClock()
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=8,
        min_n_short=5,
        max_continuation=15,
        narrow_copy=7,
        persist=False,
        adaptive_draft=True,
        start_draft_tokens=3,
        cache_dir=tmp_path,
    )
    table = RepoNgramTable("repo-dflash-block", "vk1", config=cfg, clock=clock)

    short_prefix = [10, 11, 12, 13, 14, 15]
    short_cont = [201, 202, 203, 204]  # len=4 < min_block=7
    table.ingest(short_prefix + short_cont)

    long_cont = list(range(500, 520))
    long_prefixes = [[20 + s * 10 + i for i in range(6)] for s in range(6)]
    for p in long_prefixes:
        table.ingest(p + long_cont)

    copier = ContextCopy(
        wide_window=True,
        repo_table=table,
        skip_initial_repo_ingest=True,
        adaptive_repo_draft=True,
    )
    # Seed intra-request _wide=True beforehand to ensure repo outcomes never overwrite it.
    copier._wide = True
    copier.extend([900, 901, 902, 903], long_prefixes[0])

    # (a) Tier 0 short/early turn with min_block=7 returns [] with zero table lookups
    assert copier.propose(7, wide_limit=64, min_block=7) == []
    assert table.total_lookups == 0

    # Advance generated tokens past 24 so Tier 1 unlocks for block drafter
    copier.extend(list(copier._ids), list(range(800, 820)))
    assert copier._generated_tokens >= 24

    # (b) Match whose continuation length is < min_block (4 < 7) is skipped with 0 proposals
    copier.extend(list(copier._ids), short_prefix)
    assert copier.propose(7, wide_limit=64, min_block=7) == []
    assert table.analytics()["by_order"][6]["proposals"] == 0

    # (c) Progressive ramp 7 -> 11 -> 15 on consecutive full accepts
    observed = []
    for step in range(3):
        copier.extend(list(copier._ids), long_prefixes[step])
        drafts = copier.propose(7, wide_limit=64, min_block=7)
        observed.append(len(drafts))
        assert drafts == long_cont[: len(drafts)]
        assert copier.last_source == "repo"
        copier.observe(len(drafts), len(drafts))
    assert observed == [7, 11, 15]
    assert copier._wide is True

    # (d) 2 weak cycles (< 60% accept) trigger repo cooldown _repo_quiet=10 without clobbering _wide
    for step in range(3, 5):
        copier.extend(list(copier._ids), long_prefixes[step])
        drafts = copier.propose(7, wide_limit=64, min_block=7)
        assert len(drafts) >= 7
        copier.observe(1, len(drafts))  # < 60%
        assert copier._wide is True

    assert copier._repo_quiet == 10
    copier.extend(list(copier._ids), long_prefixes[5])
    assert copier.propose(7, wide_limit=64, min_block=7) == []


def test_session_suffix_overlay_manager_ttl_lru_ring_buffer_and_snapshot(tmp_path: Path):
    from omlx.patches.mlx_lm_mtp.session_suffix import (
        SessionSuffixOverlay,
        SessionSuffixOverlayManager,
    )

    clock = _FakeClock(start=10000.0)
    repo_cfg = RepoNgramConfig(
        min_n=3,
        max_n=8,
        max_continuation=15,
        base_ttl_s=900.0,
        hit_ttl_boost_s=600.0,
        max_ttl_s=14400.0,
        persist=False,
        cache_dir=tmp_path,
    )
    repo_table = RepoNgramTable("repo-compaction", "vk1", config=repo_cfg, clock=clock)
    repo_table.ingest([10, 20, 30, 40, 50, 60, 70, 80, 90])
    _, repo_match = repo_table.propose([10, 20, 30, 40], limit=8)
    assert repo_match is not None
    repo_table.observe_hit(repo_match[0], repo_match[1], accepted=5, drafted=5)
    repo_ttl_before = repo_table.ttl_health()["max_active_ttl_s"]
    assert repo_ttl_before > 900.0

    mgr = SessionSuffixOverlayManager(max_sessions=16, clock=clock)
    ov = mgr.get_or_create(
        "repo-compaction",
        "vk1",
        "sess-hot",
        persist=True,
        cache_dir=tmp_path,
    )

    # Distinct spans separated by -1 sentinels never match or copy across boundaries.
    span_a = list(range(1000, 1020))
    span_b = list(range(2000, 2030))
    assert ov.ingest_tokens(span_a, weight=1) == len(span_a)
    assert ov.ingest_tokens(span_a, weight=1) == 0  # digest dedup
    assert ov.ingest_tokens(span_b, weight=1) == len(span_b)
    assert ov.propose(span_a[-3:] + span_b[:3], limit=15) == ([], 0)

    # Weight=2 span matches at >=6 tokens; weight=1 requires >=12 tokens.
    weighted_span = list(range(3000, 3020))
    ov.ingest_tokens(weighted_span, weight=2)
    assert ov.propose(span_b[:8], limit=15) == ([], 0)
    w_drafts, w_len = ov.propose(weighted_span[:6], limit=15, wide_window=True)
    assert w_len == 6
    assert w_drafts == weighted_span[6:13]

    # >=12-token match boosts TTL on observe_hit and survives past base_ttl_s=900s.
    d12, l12 = ov.propose(span_b[:12], limit=15, wide_window=True)
    assert l12 == 12
    assert d12 == span_b[12:27]
    ov.observe_hit(accepted=15, drafted=15)
    assert ov.stats_dict()["ttl_s"] == 1200.0
    assert ov.stats_dict()["full_accepts"] == 1

    # Save and reload atomic snapshot; advance past 900s (hot overlay survives, cold expires).
    cold = mgr.get_or_create(
        "repo-compaction", "vk1", "sess-cold", persist=True, cache_dir=tmp_path
    )
    cold.ingest_tokens(list(range(4000, 4030)), weight=1)
    saved_path = ov.save()
    assert saved_path is not None and saved_path.exists()
    assert not list(tmp_path.glob(".*.tmp"))

    clock.advance(950.0)
    assert mgr.prune_expired() == 1
    assert mgr.get("repo-compaction", "vk1", "sess-cold") is None
    assert mgr.get("repo-compaction", "vk1", "sess-hot") is ov

    reloaded = SessionSuffixOverlay.load(
        "repo-compaction", "vk1", "sess-hot", cache_dir=tmp_path, clock=clock
    )
    assert reloaded.propose(span_b[:12], limit=15, wide_window=True)[0] == span_b[12:27]

    # Fill manager beyond max_sessions=16 -> oldest LRU session is evicted cleanly.
    for idx in range(16):
        s_ov = mgr.get_or_create(
            "repo-compaction", "vk1", f"sess-lru-{idx}", persist=False
        )
        s_ov.ingest_tokens(list(range(5000 + idx * 100, 5040 + idx * 100)))
    assert mgr.summary("repo-compaction")["session_count"] == 16
    assert mgr.get("repo-compaction", "vk1", "sess-hot") is None

    # Ring buffer caps at 256K tokens (262144) when exceeding max_tokens.
    big_ov = SessionSuffixOverlay(
        "repo-compaction", "vk1", "sess-256k", persist=False, clock=clock
    )
    chunk_a = list(range(10000, 140000))
    chunk_b = list(range(200000, 340000))
    big_ov.ingest_tokens(chunk_a)
    big_ov.ingest_tokens(chunk_b)
    assert big_ov.stats_dict()["token_count"] <= 262144
    assert big_ov.propose(chunk_a[:12], limit=15) == ([], 0)
    assert big_ov.propose(chunk_b[-27:-15], limit=15, wide_window=True)[0] == chunk_b[-15:]

    # Parent RepoNgramTable entries and boosted TTL remain completely intact.
    assert repo_table.propose([10, 20, 30, 40], limit=8)[0] == [50, 60, 70, 80, 90]
    assert repo_table.ttl_health()["max_active_ttl_s"] == repo_ttl_before


def test_context_copy_dual_tree_resolution_turn1_wide_and_uid_attribution(
    monkeypatch, tmp_path: Path
):
    from omlx.patches.mlx_lm_mtp.session_suffix import SessionSuffixOverlay

    clock = _FakeClock(start=20000.0)
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=8,
        max_continuation=15,
        persist=False,
        adaptive_draft=True,
        cache_dir=tmp_path,
    )
    repo_table = RepoNgramTable("repo-dual", "vk1", config=cfg, clock=clock)
    overlay = SessionSuffixOverlay(
        "repo-dual", "vk1", "sess-compact", persist=False, clock=clock
    )

    # Simulated 40K pre-compaction span ingested into Tier 1b overlay.
    compacted_tail = list(range(7000, 7014))
    compacted_cont = list(range(7100, 7120))
    filler = [100 + (i % 50) for i in range(40000)]
    overlay.ingest_tokens(filler + compacted_tail + compacted_cont, weight=1)

    # Populate RepoNgramTable with overlapping 6-gram suffix -> different continuation.
    repo_only_prefix = [8001, 8002, 8003, 8004, 8005, 8006]
    repo_only_cont = [8101, 8102, 8103, 8104, 8105]
    repo_table.ingest(compacted_tail[-6:] + [9901, 9902, 9903, 9904])
    repo_table.ingest(repo_only_prefix + repo_only_cont)

    # Compacted 2K prompt has intra-request match, session_suffix tail, and repo-only tail.
    intra_match_tail = list(range(6000, 6014))
    intra_cont = [6101, 6102, 6103, 6104, 6105]
    compacted_prompt = (
        [1 + (i % 30) for i in range(1900)]
        + intra_match_tail
        + intra_cont
        + list(range(6200, 6250))
    )

    copier = ContextCopy(
        wide_window=True,
        repo_table=repo_table,
        session_overlay=overlay,
        skip_initial_repo_ingest=True,
        adaptive_repo_draft=True,
    )

    # 1. Intra-request context wins over both session_suffix and repo.
    copier.extend(compacted_prompt + intra_match_tail, [])
    d_ctx = copier.propose(15)
    assert d_ctx[: len(intra_cont)] == intra_cont
    assert copier.last_source == "context"
    copier.observe(accepted=len(d_ctx), drafted=len(d_ctx))

    # 2. SessionSuffixOverlay wins over RepoNgramTable and unlocks turn-1 wide_limit (15 tokens).
    copier.extend(list(copier._ids), [9999] + compacted_tail)
    d_sess = copier.propose(7, wide_limit=32)
    assert d_sess == compacted_cont[:15]
    assert copier.last_source == "session_suffix"
    assert copier.last_session_match_len == len(compacted_tail)
    copier.observe(accepted=15, drafted=15)
    assert overlay.stats_dict()["accepted_tokens"] == 15
    assert repo_table.total_hits == 0

    # 3. RepoNgramTable handles non-session-matched prefix.
    copier.extend(list(copier._ids), [9998] + repo_only_prefix)
    d_repo = copier.propose(15)
    assert d_repo == repo_only_cont[:3]
    assert copier.last_source == "repo"
    copier.observe(accepted=len(d_repo), drafted=len(d_repo))

    # 3b. Session quiet cooldown (3 consecutive 0-accept misses -> quiet 6 cycles) skips overlay without altering _wide.
    miss_tails = []
    for idx in range(3):
        t_seq = list(range(7200 + idx * 40, 7214 + idx * 40))
        c_seq = list(range(7300 + idx * 40, 7320 + idx * 40))
        overlay.ingest_tokens(t_seq + c_seq, weight=1)
        miss_tails.append((t_seq, c_seq))
    copier_cd = ContextCopy(
        wide_window=True,
        repo_table=repo_table,
        session_overlay=overlay,
        skip_initial_repo_ingest=True,
        adaptive_repo_draft=True,
    )
    copier_cd._wide = True
    for t_seq, c_seq in miss_tails:
        copier_cd.extend(list(copier_cd._ids), [9997] + t_seq)
        d_miss = copier_cd.propose(15)
        assert d_miss == c_seq[:15]
        assert copier_cd.last_source == "session_suffix"
        copier_cd.observe(accepted=0, drafted=len(d_miss))
    assert copier_cd._session_quiet == 6
    assert copier_cd._wide is True
    copier_cd.extend(list(copier_cd._ids), [9996] + compacted_tail)
    d_fallback = copier_cd.propose(15)
    assert copier_cd.last_source != "session_suffix"
    assert d_fallback == [9998, 8001, 8002]
    assert copier_cd.last_source == "repo"

    # 4. End-to-end batch_generator + UidRequestStats attribution for session_suffix.
    cache = SimpleNamespace(offset=len(compacted_tail))
    model = SimpleNamespace(_omlx_mtp_commit_align=0, _omlx_mtp_row_exact_verify=True)
    repo_ngram.bind_uid(model, 55, repo_table)
    repo_ngram.bind_uid_session_overlay(model, 55, overlay)
    try:
        assert repo_ngram.get_uid_session_overlay(model, 55) is overlay
        state = bg._MtpState(
            uid=55,
            chain=True,
            depth=3,
            mtp_cache=[],
            next_main=mx.array([compacted_tail[-1]], dtype=mx.uint32),
            drafts=mx.array([1, 2, 3], dtype=mx.uint32),
            draft_lps=[mx.zeros((32,)) for _ in range(3)],
        )
        batch = SimpleNamespace(
            model=model,
            uids=[55],
            prompt_cache=[cache],
            tokens=[compacted_tail[:-1]],
            samplers=[None],
            fallback_sampler=lambda lp: mx.argmax(lp, axis=-1).astype(mx.uint32),
            logits_processors=[],
            _token_context=[],
            max_tokens=[200],
            _num_tokens=[0],
            _matchers=[SimpleNamespace(advance=lambda _tok: False)],
        )
        copied = bg._context_copy_drafts(batch, state, [compacted_tail[-1]])
        assert copied == compacted_cont[:15]
        assert state.context_copy.last_source == "session_suffix"

        state.drafts = mx.array(copied, dtype=mx.uint32)
        state.draft_lps = [mx.zeros((32,)) for _ in copied]
        state.copy_drafts = True
        vocab_sz = max(copied) + 50

        def fake_backbone(_model, inputs, _cache, **_kwargs):
            width = int(inputs.shape[1])
            cache.offset += width
            rows = []
            for target in copied + [vocab_sz - 1]:
                row = [-100.0] * vocab_sz
                row[target] = 0.0
                rows.append(row)
            return mx.array([rows], dtype=mx.float32), mx.zeros((1, width, 8), dtype=mx.float32), None

        monkeypatch.setattr(bg, "_call_backbone", fake_backbone)
        monkeypatch.setattr(bg, "_chain_rollback", lambda *_args: True)
        monkeypatch.setattr(bg, "_chain_next_drafts", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(bg, "_clear_rollback", lambda _cache: None)

        bg._run_verify_cycle_chain(batch, state)
        repo_ngram.record_uid_cycle(
            model, 55, source="repo", drafted=3, accepted=3, key_len=6, full_accept=True
        )
        repo_ngram.record_uid_cycle(model, 55, source="mtp", drafted=2, accepted=1)

        summary = repo_ngram.finalize_uid_request_stats(
            model, 55, completion_tokens=30, prompt_tokens=14, generation_duration=0.5
        )
        assert summary is not None
        assert summary["session_suffix_cycles"] == 1
        assert summary["session_suffix_drafted"] == 15
        assert summary["session_suffix_accepted"] == 15
        assert summary["session_suffix_full_accepts"] == 1
        assert summary["session_suffix_accept_rate"] == 1.0
        assert summary["session_suffix_token_share"] == 0.5
        assert summary["delta_session_tok_per_cycle_vs_mtp"] == 14.0
        assert summary["repo_ngram_accepted"] == 3
        assert overlay.stats_dict()["accepted_tokens"] == 30
    finally:
        repo_ngram.release_uid(model, 55)
        assert repo_ngram.get_uid_session_overlay(model, 55) is None

