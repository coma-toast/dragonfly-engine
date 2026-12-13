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


def test_batch_generator_mtp_cycle_records_repo_ngram_stats(monkeypatch, tmp_path: Path):
    clock = _FakeClock()
    cfg = RepoNgramConfig(min_n=3, max_n=6, max_continuation=15, persist=False, cache_dir=tmp_path)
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
        assert copied == [21, 22, 23, 24]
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
        assert state.stats.repo_ngram_drafted == 4
        assert state.stats.repo_ngram_accepted == 4
        assert table.total_hits == 1
        assert table.total_accepted_tokens == 4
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
