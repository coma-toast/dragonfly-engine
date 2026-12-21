# SPDX-License-Identifier: Apache-2.0
"""Analytics, Usage telemetry, Admin API, and CLI tests for RepoNgramTable."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx.admin.auth import require_admin
from omlx.admin.routes import router as admin_router
from omlx.api.openai_models import Usage
from omlx.engine.base import GenerationOutput
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import repo_ngram
from omlx.patches.mlx_lm_mtp.repo_ngram import (
    RepoNgramConfig,
    RepoNgramManager,
    RepoNgramTable,
    format_analytics_report,
)
from omlx.request import RequestOutput
from omlx.server_metrics import ServerMetrics


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def test_per_order_analytics_and_proposal_rates(tmp_path: Path):
    clock = _FakeClock()
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=10,
        max_continuation=15,
        narrow_copy=7,
        persist=False,
        cache_dir=tmp_path,
    )
    table = RepoNgramTable("repo-orders", "vk1", config=cfg, clock=clock)

    table.ingest([10, 20, 30, 101, 102, 103, 104, 105])
    # Boost 3-gram [10,20,30] -> [101..105] once so it stays distinct on 3-gram lookup.
    d3, m3 = table.propose([999, 10, 20, 30], limit=15, wide_window=True)
    assert d3 == [101, 102, 103, 104, 105] and m3 is not None
    table.observe_hit(m3[0], m3[1], accepted=5, drafted=5)  # full accept, order 3

    long_prefix = [1, 2, 3, 4, 5, 10, 20, 30]
    long_cont = list(range(201, 216))  # 15 tokens
    table.ingest(long_prefix + long_cont)

    # Order 8 wide proposal (>=6-gram triggers wide 15-token draft).
    d8, m8 = table.propose(long_prefix, limit=15, wide_window=True)
    assert d8 == long_cont and m8 is not None and len(m8[0]) == 8
    table.observe_hit(m8[0], m8[1], accepted=10, drafted=15)  # partial accept, order 8

    # Another order 8 proposal that misses completely.
    d8_miss, m8_miss = table.propose(long_prefix, limit=15, wide_window=True)
    assert d8_miss == long_cont and m8_miss is not None
    table.observe_hit(m8_miss[0], m8_miss[1], accepted=0, drafted=15)

    # Lookup miss on unknown tail.
    assert table.propose([777, 778, 779], limit=15) == ([], None)

    rep = table.analytics(top_k=5)
    assert rep["total_lookups"] == 4
    assert rep["lookup_matches"] == 3
    assert rep["lookup_hit_rate"] == 0.75
    assert rep["verify_cycles"] == 3
    assert rep["total_hits"] == 2
    assert rep["full_accepts"] == 1
    assert rep["partial_accepts"] == 1
    assert rep["total_misses"] == 1
    assert round(rep["verify_hit_rate"], 4) == round(2 / 3, 4)
    assert rep["narrow_proposals"] == 1
    assert rep["wide_proposals"] == 2
    assert rep["total_proposed_tokens"] == 35
    assert rep["total_accepted_tokens"] == 15
    assert rep["saved_decode_steps"] == 15
    assert round(rep["token_accept_rate"], 4) == round(15 / 35, 4)

    o3 = rep["by_order"][3]
    assert o3["proposals"] == 1
    assert o3["hits"] == 1
    assert o3["full_accepts"] == 1
    assert o3["accepted_tokens"] == 5
    assert o3["accept_rate"] == 1.0

    o8 = rep["by_order"][8]
    assert o8["proposals"] == 2
    assert o8["hits"] == 1
    assert o8["misses"] == 1
    assert o8["proposed_tokens"] == 30
    assert o8["accepted_tokens"] == 10
    assert o8["avg_accepted_length"] == 10.0


def test_ttl_health_miss_pruning_and_top_entries(tmp_path: Path):
    clock = _FakeClock(start=2000.0)
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=3,
        base_ttl_s=60.0,
        hit_ttl_boost_s=120.0,
        max_ttl_s=400.0,
        max_consecutive_misses=3,
        persist=False,
        cache_dir=tmp_path,
    )
    table = RepoNgramTable("repo-health", "vk1", config=cfg, clock=clock)

    table.ingest([10, 20, 30, 101, 102])  # entry A (hot, 1 boundary)
    table.ingest([40, 50, 60, 201, 202])  # entry B (miss-pruned, 1 boundary)
    table.ingest([70, 80, 90, 301, 302])  # entry C (cold, 1 boundary)

    _, m_a = table.propose([10, 20, 30], limit=8)
    assert m_a is not None
    table.observe_hit(m_a[0], m_a[1], accepted=2, drafted=2)
    table.observe_hit(m_a[0], m_a[1], accepted=2, drafted=2)

    _, m_b = table.propose([40, 50, 60], limit=8)
    assert m_b is not None
    for _ in range(3):
        table.observe_hit(m_b[0], m_b[1], accepted=0, drafted=2)

    health = table.ttl_health()
    assert health["live_entries"] == 2
    assert health["boosted_entries"] == 1
    assert health["boosted_share"] == 0.5
    assert health["ttl_extensions"] == 2
    assert health["miss_pruned"] == 1
    assert health["max_active_ttl_s"] > 60.0

    top = table.top_entries(top_k=5)
    assert len(top) == 2
    assert top[0]["key_tokens"] == [10, 20, 30]
    assert top[0]["hits"] == 2
    assert top[0]["accepted_tokens"] == 4
    assert top[1]["key_tokens"] == [70, 80, 90]


def test_analytics_persistence_and_legacy_v1_backcompat(tmp_path: Path):
    clock = _FakeClock(start=3000.0)
    cfg = RepoNgramConfig(min_n=3, max_n=6, persist=True, cache_dir=tmp_path)
    table = RepoNgramTable("repo-persist", "vk1", config=cfg, clock=clock)
    table.ingest([1, 2, 3, 4, 5, 6, 7])
    _, m = table.propose([1, 2, 3, 4], limit=8)
    assert m is not None
    table.observe_hit(m[0], m[1], accepted=3, drafted=3)
    table.record_request_summary(
        {
            "completion_tokens": 10,
            "context_copy_cycles": 1,
            "context_copy_accepted": 2,
            "mtp_head_cycles": 2,
            "mtp_head_accepted": 4,
            "repo_ngram_cycles": 1,
            "repo_ngram_accepted": 3,
        }
    )
    saved = table.save()
    assert saved is not None

    reloaded = RepoNgramTable.load("repo-persist", "vk1", config=cfg, clock=clock)
    rep = reloaded.analytics(top_k=5)
    assert rep["lookup_matches"] == 1
    assert rep["total_hits"] == 1
    assert rep["full_accepts"] == 1
    assert rep["requests_served"] == 1
    assert rep["total_completion_tokens"] == 10
    assert rep["comparison"]["context_copy_accepted"] == 2
    assert rep["comparison"]["mtp_head_accepted"] == 4
    assert rep["by_order"][4]["accepted_tokens"] == 3
    assert len(rep["recent_requests"]) == 1

    # Legacy snapshot without "analytics" block loads cleanly with zeros.
    legacy_path = tmp_path / "legacy.json"
    legacy_payload = json.loads(saved.read_text(encoding="utf-8"))
    legacy_payload.pop("analytics", None)
    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    legacy = RepoNgramTable.load(
        "repo-persist", "vk1", config=cfg, path=legacy_path, clock=clock
    )
    assert len(legacy) == len(reloaded)
    assert legacy.analytics()["total_hits"] == 0


def test_uid_cycle_tracking_mtp_chain_and_usage_serialization(monkeypatch, tmp_path: Path):
    clock = _FakeClock()
    cfg = RepoNgramConfig(
        min_n=3,
        max_n=6,
        max_continuation=15,
        persist=False,
        adaptive_draft=False,
        cache_dir=tmp_path,
    )
    table = RepoNgramTable("repo-uid", "vk1", config=cfg, clock=clock)
    table.ingest([10, 11, 12, 13, 14, 15, 21, 22, 23, 24])

    cache = SimpleNamespace(offset=5)
    model = SimpleNamespace(_omlx_mtp_commit_align=0, _omlx_mtp_row_exact_verify=True)
    repo_ngram.bind_uid(model, 7, table)
    try:
        state = bg._MtpState(
            uid=7,
            chain=True,
            depth=3,
            mtp_cache=[],
            next_main=mx.array([15], dtype=mx.uint32),
            drafts=mx.array([1, 2, 3], dtype=mx.uint32),
            draft_lps=[mx.zeros((32,)) for _ in range(3)],
        )
        batch = SimpleNamespace(
            model=model,
            uids=[7],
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
        state.drafts = mx.array(copied, dtype=mx.uint32)
        state.draft_lps = [mx.zeros((32,)) for _ in copied]
        state.copy_drafts = True

        def fake_backbone(_model, inputs, _cache, **_kwargs):
            width = int(inputs.shape[1])
            cache.offset += width
            rows = []
            for target in copied + [25]:
                row = [-100.0] * 32
                row[target] = 0.0
                rows.append(row)
            return mx.array([rows], dtype=mx.float32), mx.zeros((1, width, 8), dtype=mx.float32), None

        monkeypatch.setattr(bg, "_call_backbone", fake_backbone)
        monkeypatch.setattr(bg, "_chain_rollback", lambda *_args: True)
        monkeypatch.setattr(bg, "_chain_next_drafts", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(bg, "_clear_rollback", lambda _cache: None)

        bg._run_verify_cycle_chain(batch, state)
        assert state.stats.repo_ngram_full_accepts == 1

        # Simulate one MTP head cycle and one intra-context copy cycle on same UID.
        repo_ngram.record_uid_cycle(model, 7, source="mtp", drafted=2, accepted=1)
        repo_ngram.record_uid_cycle(
            model, 7, source="context", drafted=3, accepted=3, full_accept=True
        )

        summary = repo_ngram.finalize_uid_request_stats(
            model, 7, completion_tokens=16, prompt_tokens=6, generation_duration=0.4
        )
        assert summary is not None
        assert summary["cycles"] == 3
        assert summary["repo_ngram_accepted"] == 4
        assert summary["repo_ngram_full_accepts"] == 1
        assert summary["context_copy_accepted"] == 3
        assert summary["mtp_head_accepted"] == 1
        assert summary["repo_ngram_token_share"] == 0.25
        assert summary["by_order"][6]["accepted"] == 4

        # Second finalization must be idempotent for table.requests_served.
        repo_ngram.finalize_uid_request_stats(
            model, 7, completion_tokens=16, prompt_tokens=6, generation_duration=0.4
        )
        rep = table.analytics()
        assert rep["requests_served"] == 1
        assert rep["comparison"]["repo_ngram_accepted"] == 4
        assert rep["comparison"]["context_copy_accepted"] == 3
        assert rep["comparison"]["mtp_head_accepted"] == 1

        # RequestOutput / GenerationOutput / Usage serialization checks.
        req_out = RequestOutput(request_id="r1", repo_ngram_stats=summary)
        gen_out = GenerationOutput(text="ok", repo_ngram_stats=req_out.repo_ngram_stats)
        usage_with = Usage(
            prompt_tokens=6,
            completion_tokens=16,
            total_tokens=22,
            repo_ngram_stats=gen_out.repo_ngram_stats,
        )
        dumped_with = json.loads(usage_with.model_dump_json(exclude_none=True))
        assert dumped_with["repo_ngram_stats"]["repo_ngram_accepted"] == 4

        usage_without = Usage(prompt_tokens=6, completion_tokens=16, total_tokens=22)
        dumped_without = json.loads(usage_without.model_dump_json(exclude_none=True))
        assert "repo_ngram_stats" not in dumped_without
    finally:
        repo_ngram.release_model(model)


def test_admin_ngram_endpoints_and_auth(tmp_path: Path):
    clock = _FakeClock()
    mgr = RepoNgramManager(clock=clock)
    cfg_a = RepoNgramConfig(min_n=3, max_n=8, persist=True, cache_dir=tmp_path)
    cfg_b = RepoNgramConfig(min_n=3, max_n=8, persist=True, cache_dir=tmp_path)

    t_a = mgr.get_or_create("repo-alpha", "vk1", config=cfg_a)
    t_a.ingest([1, 2, 3, 4, 5, 6, 7])
    _, m_a = t_a.propose([1, 2, 3], limit=8)
    assert m_a is not None
    t_a.observe_hit(m_a[0], m_a[1], accepted=4, drafted=4)

    t_b = mgr.get_or_create("repo-beta", "vk1", config=cfg_b)
    t_b.ingest([20, 21, 22, 23, 24, 25])
    _, m_b = t_b.propose([20, 21, 22], limit=8)
    assert m_b is not None
    t_b.observe_hit(m_b[0], m_b[1], accepted=2, drafted=3)

    app = FastAPI()
    app.include_router(admin_router)
    app.dependency_overrides[require_admin] = lambda: True

    metrics = ServerMetrics()
    with (
        patch.object(repo_ngram, "get_repo_ngram_manager", return_value=mgr),
        patch.object(repo_ngram, "DEFAULT_CACHE_DIR", tmp_path),
        patch("omlx.server_metrics.get_server_metrics", return_value=metrics),
        patch("omlx.admin.routes._get_global_settings", return_value=None),
        patch("omlx.admin.routes._get_engine_pool", return_value=None),
        patch("omlx.admin.routes._get_server_state", return_value=None),
        patch("omlx.admin.routes._build_runtime_cache_observability", return_value={}),
        patch("omlx.admin.routes._get_engine_info", return_value={}),
        patch("omlx.utils.install.get_cli_prefix", return_value="omlx"),
        TestClient(app) as client,
    ):
        resp = client.get("/admin/api/ngram/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["totals"]["repo_count"] == 2
        assert data["totals"]["total_accepted_tokens"] == 6
        assert len(data["repos"]) == 2

        filtered = client.get("/admin/api/ngram/stats?repo_id=repo-alpha").json()
        assert filtered["totals"]["repo_count"] == 1
        assert filtered["repos"][0]["repo_id"] == "repo-alpha"

        server_stats = client.get("/admin/api/stats").json()
        assert server_stats["repo_ngram"]["repo_count"] == 2
        assert server_stats["repo_ngram"]["saved_decode_steps"] == 6

        reset_resp = client.post("/admin/api/ngram/stats/reset?repo_id=repo-alpha")
        assert reset_resp.status_code == 200
        assert reset_resp.json() == {"status": "ok", "tables_reset": 1}

        after_reset = client.get("/admin/api/ngram/stats").json()
        assert after_reset["totals"]["total_accepted_tokens"] == 2

    # Auth check without dependency override.
    app.dependency_overrides.clear()
    with (
        patch("omlx.admin.auth.verify_session", return_value=False),
        patch("omlx.admin.auth._get_global_settings", return_value=None),
        TestClient(app) as unauth_client,
    ):
        assert unauth_client.get("/admin/api/ngram/stats").status_code == 401
        assert unauth_client.post("/admin/api/ngram/stats/reset").status_code == 401


def test_cli_report_and_json_output(tmp_path: Path, capsys):
    clock = _FakeClock()
    cfg = RepoNgramConfig(min_n=3, max_n=8, persist=True, cache_dir=tmp_path)
    t = RepoNgramTable("repo-cli", "vk_cli", config=cfg, clock=clock)
    t.ingest([10, 20, 30, 40, 50, 60, 70, 80, 90])
    _, m = t.propose([10, 20, 30, 40, 50, 60], limit=8)
    assert m is not None
    t.observe_hit(m[0], m[1], accepted=3, drafted=3)
    t.save()

    rc_json = repo_ngram.main(["--cache-dir", str(tmp_path), "--json"])
    assert rc_json == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["totals"]["repo_count"] == 1
    assert out_json["totals"]["total_accepted_tokens"] == 3

    rc_txt = repo_ngram.main(["--cache-dir", str(tmp_path), "--repo", "repo-cli"])
    assert rc_txt == 0
    out_txt = capsys.readouterr().out
    assert "=== Repo N-Gram Effectiveness Analytics ===" in out_txt
    assert "Order  Entries  Proposals" in out_txt
    assert "TTL health:" in out_txt
    assert "Repo 'repo-cli'" in out_txt
    assert format_analytics_report(out_json)


def test_rich_performance_adaptive_verdict_and_top_text_decoding(tmp_path: Path):
    clock = _FakeClock(start=5000.0)
    cfg = RepoNgramConfig(min_n=3, max_n=8, persist=True, cache_dir=tmp_path)
    mgr = RepoNgramManager(clock=clock)
    tok = SimpleNamespace(
        name_or_path="mock-model",
        vocab_size=32000,
        encode=lambda s, **_kw: [ord(c) for c in s[:12]],
        decode=lambda ids, **_kw: "".join(f"t{i} " for i in ids).strip(),
    )
    vocab_key = repo_ngram.compute_vocab_key(tok, "mock-model")
    table = mgr.get_or_create("large-codebase", vocab_key, config=cfg)

    prompt_seq = list(range(100, 620))
    ing_stats: dict[str, int] = {}
    table.ingest_prompt_incremental(prompt_seq, chunk_size=256, stats_out=ing_stats)
    # Re-ingest same prompt chunks to verify dedup hit tracking.
    table.ingest_prompt_incremental(prompt_seq, chunk_size=256, stats_out=ing_stats)
    assert ing_stats["prompt_chunks_new"] == 4
    assert ing_stats["prompt_chunks_deduped"] == 2

    table.ingest_dedup_text("def handleEngineStats():", tok.encode, stats_out=ing_stats)
    table.ingest_dedup_text("def handleEngineStats():", tok.encode, stats_out=ing_stats)
    assert ing_stats["ast_drafts_new"] == 1
    assert ing_stats["ast_drafts_deduped"] == 1

    model = SimpleNamespace(_omlx_mtp_commit_align=0)
    repo_ngram.bind_uid(model, 42, table)
    repo_ngram.record_uid_ingest(
        model,
        42,
        ingest_ms=4.5,
        prompt_chunks_new=ing_stats["prompt_chunks_new"],
        prompt_chunks_deduped=ing_stats["prompt_chunks_deduped"],
        ast_drafts_new=ing_stats["ast_drafts_new"],
        ast_drafts_deduped=ing_stats["ast_drafts_deduped"],
        adaptive_draft=True,
    )
    repo_ngram.record_uid_adaptive_event(model, 42, short_skip=True, cooldown_skip=False)
    repo_ngram.record_uid_adaptive_event(model, 42, budget=11, streak=3)
    for _ in range(12):
        d, m = table.propose(prompt_seq[:8], limit=12, wide_window=True)
        if m is not None and d:
            table.observe_hit(m[0], m[1], accepted=6, drafted=len(d))
            repo_ngram.record_uid_cycle(model, 42, source="repo", drafted=len(d), accepted=6, key_len=len(m[0]))
        repo_ngram.record_uid_cycle(model, 42, source="mtp", drafted=2, accepted=1)

    req_summary = repo_ngram.finalize_uid_request_stats(
        model,
        42,
        completion_tokens=168,
        prompt_tokens=520,
        generation_duration=2.0,
        ttft_s=0.42,
        cached_tokens=400,
    )
    assert req_summary is not None
    assert req_summary["tps"] == 84.0
    assert req_summary["ttft_s"] == 0.42
    assert req_summary["cached_tokens"] == 400
    assert req_summary["ingest_ms"] == 4.5
    assert req_summary["prompt_chunks_deduped"] == 2
    assert req_summary["ast_drafts_deduped"] == 1
    assert req_summary["adaptive_short_skips"] == 1
    assert req_summary["peak_draft_budget"] == 11
    assert req_summary["max_streak"] == 3
    assert req_summary["delta_tok_per_cycle_vs_mtp"] == 5.0
    assert req_summary["net_tokens_vs_mtp"] == 60.0

    # Persist and reload to verify new performance & adaptive fields survive reload.
    table.save()
    reloaded = RepoNgramTable.load("large-codebase", vocab_key, config=cfg, clock=clock)
    rep = reloaded.analytics(top_k=5)
    assert rep["performance"]["avg_tps"] == 84.0
    assert rep["performance"]["avg_ttft_s"] == 0.42
    assert rep["performance"]["prompt_chunk_dedup_rate"] > 0
    assert rep["performance"]["ast_draft_dedup_rate"] == 0.5
    assert rep["adaptive"]["short_turn_skips"] == 1
    assert rep["adaptive"]["max_budget_reached"] == 11
    assert rep["adaptive"]["max_streak_reached"] == 3
    assert rep["comparison"]["verdict"] == "helping"
    assert rep["comparison"]["delta_tok_per_cycle_vs_mtp"] == 5.0

    # Verify /admin/api/ngram/stats decodes top_entries text and populates totals.recent_requests.
    app = FastAPI()
    app.include_router(admin_router)
    app.dependency_overrides[require_admin] = lambda: True
    fake_pool = SimpleNamespace(_entries={"mock-model": SimpleNamespace(engine=SimpleNamespace(tokenizer=tok))})
    with (
        patch.object(repo_ngram, "get_repo_ngram_manager", return_value=mgr),
        patch.object(repo_ngram, "DEFAULT_CACHE_DIR", tmp_path),
        patch("omlx.admin.routes._get_engine_pool", return_value=fake_pool),
        TestClient(app) as client,
    ):
        stats = client.get("/admin/api/ngram/stats?top_k=5&include_recent=true").json()
        assert len(stats["totals"]["recent_requests"]) == 1
        assert len(stats["totals"]["top_entries"]) >= 1
        assert stats["totals"]["top_entries"][0]["key_text"].startswith("t")
        assert stats["repos"][0]["top_entries"][0]["key_text"].startswith("t")
    repo_ngram.release_model(model)


def test_session_suffix_comparison_aggregation_persistence_and_reset(tmp_path):
    clock = _FakeClock()
    cfg = RepoNgramConfig(cache_dir=tmp_path, persist=True)
    mgr = RepoNgramManager(clock=clock)
    table = mgr.get_or_create("overlay-repo", "vk-sess", config=cfg)

    table.record_request_summary(
        {
            "completion_tokens": 120,
            "generation_duration": 1.5,
            "session_suffix_cycles": 4,
            "session_suffix_drafted": 60,
            "session_suffix_accepted": 24,
            "session_suffix_full_accepts": 1,
            "mtp_head_cycles": 10,
            "mtp_head_drafted": 70,
            "mtp_head_accepted": 20,
        }
    )

    comp = table.analytics()["comparison"]
    assert comp["session_suffix_cycles"] == 4
    assert comp["session_suffix_drafted"] == 60
    assert comp["session_suffix_accepted"] == 24
    assert comp["session_suffix_full_accepts"] == 1
    assert comp["session_suffix_accept_rate"] == 0.4
    assert comp["session_suffix_avg_per_cycle"] == 6.0
    assert comp["delta_session_tok_per_cycle_vs_mtp"] == 4.0

    table.save()
    reloaded = RepoNgramTable.load("overlay-repo", "vk-sess", config=cfg, clock=clock)
    reloaded_comp = reloaded.analytics()["comparison"]
    assert reloaded_comp["session_suffix_cycles"] == 4
    assert reloaded_comp["session_suffix_drafted"] == 60
    assert reloaded_comp["session_suffix_accepted"] == 24
    assert reloaded_comp["session_suffix_full_accepts"] == 1
    assert reloaded_comp["session_suffix_accept_rate"] == 0.4
    assert reloaded_comp["session_suffix_avg_per_cycle"] == 6.0
    assert reloaded_comp["delta_session_tok_per_cycle_vs_mtp"] == 4.0

    summary_comp = mgr.analytics_summary()["totals"]["comparison"]
    assert summary_comp["session_suffix_cycles"] == 4
    assert summary_comp["session_suffix_drafted"] == 60
    assert summary_comp["session_suffix_accepted"] == 24
    assert summary_comp["session_suffix_full_accepts"] == 1
    assert summary_comp["session_suffix_accept_rate"] == 0.4
    assert summary_comp["session_suffix_avg_per_cycle"] == 6.0
    assert summary_comp["delta_session_tok_per_cycle_vs_mtp"] == 4.0

    table.reset_analytics()
    reset_comp = table.analytics()["comparison"]
    assert reset_comp["session_suffix_cycles"] == 0
    assert reset_comp["session_suffix_drafted"] == 0
    assert reset_comp["session_suffix_accepted"] == 0
    assert reset_comp["session_suffix_full_accepts"] == 0
    assert reset_comp["session_suffix_accept_rate"] == 0.0
    assert reset_comp["session_suffix_avg_per_cycle"] == 0.0
    assert reset_comp["delta_session_tok_per_cycle_vs_mtp"] == 0.0
