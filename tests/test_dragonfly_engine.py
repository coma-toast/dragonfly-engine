# SPDX-License-Identifier: Apache-2.0
"""Tests for Dragonfly Engine overlay branding, loaded_vocabs, and HTTP prewarm."""

from __future__ import annotations

import inspect
import json
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import omlx
from omlx import server as omlx_server
from omlx.adapter.gemma4 import extract_gemma4_messages
from omlx.admin.auth import require_admin
from omlx.admin.routes import router as admin_router
from omlx.api.openai_models import ChatCompletionRequest, CompletionRequest
from omlx.cache.kv_hashmap_index import (
    BridgeResolveResult,
    DiskTextRef,
    KVHashMapIndex,
    KVIndexEntry,
    StubResolver,
)
from omlx.cache.kv_index_runtime import (
    KVIndexRuntime,
    canonicalize_stateless_messages,
    execute_kv_lookup_tool_calls,
    expand_inline_markers,
    get_kv_index_runtime,
    kv_lookup_tool_schema,
    set_kv_index_runtime,
)
from omlx.cache.paged_cache import compute_block_hash
from omlx import server as omlx_server
from omlx.engine.base import GenerationOutput
from omlx.engine.batched import BatchedEngine
from omlx.engine.vlm import VLMBatchedEngine
from omlx.model_settings import ModelSettings as PerModelSettings
from omlx.patches.mlx_lm_mtp import repo_ngram, session_suffix
from omlx.patches.mlx_lm_mtp.repo_ngram import (
    RepoNgramConfig,
    RepoNgramManager,
    RepoNgramTable,
    compute_vocab_key,
)
from omlx.patches.mlx_lm_mtp.session_suffix import SessionSuffixOverlayManager
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig
from omlx.settings import CacheSettings, CompactionDraftSettings, GlobalSettings
from omlx.specprefill.policy import plan_specprefill_scoring


class _FakeTokenizer:
    vocab_size = 32000
    name_or_path = "qwen4-test"

    def encode(self, text: str, add_special_tokens: bool = False):
        return [100 + (ord(ch) % 97) for ch in text]


def test_dragonfly_engine_entrypoint_and_metadata():
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    scripts = data["project"]["scripts"]
    assert scripts["omlx"] == "omlx.cli:main"
    assert scripts["dragonfly-engine"] == "omlx.cli:main"
    assert hasattr(omlx, "__file__")

    from omlx import server as omlx_server

    assert "Dragonfly Engine" in omlx_server.app.title
    with TestClient(omlx_server.app) as client:
        resp = client.get("/health")
        assert resp.headers.get("X-Dragonfly-Engine")


def test_admin_ngram_loaded_vocabs_and_non_destructive_prewarm(tmp_path: Path):
    tok = _FakeTokenizer()
    expected_vk = compute_vocab_key(tok, tok.name_or_path)
    mgr = RepoNgramManager()
    cfg = RepoNgramConfig(min_n=3, max_n=8, persist=True, cache_dir=tmp_path)

    # Seed existing table with verified hits and boosted TTL.
    table = mgr.get_or_create("repo-alpha", expected_vk, config=cfg)
    table.ingest([10, 20, 30, 40, 50, 60, 70, 80])
    _, match = table.propose([10, 20, 30], limit=8)
    assert match is not None
    for _ in range(12):
        table.observe_hit(match[0], match[1], accepted=4, drafted=4)
    # Pin boosted TTL to 4800.0s to verify prewarm preserves it.
    bucket = table._buckets[match[0]]
    bucket[0].ttl_s = 4800.0
    table.save()

    fake_pool = SimpleNamespace(
        _entries={
            "qwen4-test": SimpleNamespace(
                engine=SimpleNamespace(tokenizer=tok),
            )
        }
    )

    app = FastAPI()
    app.include_router(admin_router)
    app.dependency_overrides[require_admin] = lambda: True

    with (
        patch.object(repo_ngram, "get_repo_ngram_manager", return_value=mgr),
        patch.object(repo_ngram, "DEFAULT_CACHE_DIR", tmp_path),
        patch("omlx.admin.routes._get_engine_pool", return_value=fake_pool),
        TestClient(app) as client,
    ):
        stats_resp = client.get("/admin/api/ngram/stats")
        assert stats_resp.status_code == 200
        stats_data = stats_resp.json()
        assert stats_data["loaded_vocabs"]["qwen4-test"] == expected_vk

        prewarm_resp = client.post(
            "/admin/api/ngram/prewarm",
            json={
                "repo_id": "repo-alpha",
                "model": "qwen4-test",
                "texts": [
                    "def validate_config(cfg): return cfg.get('timeout', 30)\n",
                    "def load_config(cfg): return cfg.get('retries', 3)\n",
                ],
                "weight": 2,
            },
        )
        assert prewarm_resp.status_code == 200
        pw = prewarm_resp.json()
        assert pw["status"] == "ok"
        assert pw["vocab_key"] == expected_vk
        assert pw["entries_added"] > 0

        reloaded = RepoNgramTable.load("repo-alpha", expected_vk, config=cfg)
        assert reloaded.total_hits == 12
        preserved = reloaded._buckets[match[0]][0]
        assert preserved.hits == 12
        assert preserved.ttl_s == 4800.0


def test_vlm_repo_ngram_canonical_model_id_and_wiring():
    import inspect
    from omlx.engine.vlm import VLMBatchedEngine

    inner_lm = SimpleNamespace(name="inner_qwen4_lm")
    outer_vlm = SimpleNamespace(language_model=inner_lm)
    cfg = RepoNgramConfig()
    tbl = RepoNgramTable("vlm-repo", "vk-vlm", config=cfg)

    repo_ngram.bind_uid(outer_vlm, 77, tbl)
    try:
        assert repo_ngram.get_uid_table(inner_lm, 77) is tbl
        assert repo_ngram.get_uid_table(outer_vlm, 77) is tbl
        repo_ngram.record_uid_cycle(inner_lm, 77, source="repo", drafted=3, accepted=2, key_len=4)
        summary = repo_ngram.finalize_uid_request_stats(outer_vlm, 77, completion_tokens=10)
        assert summary is not None
        assert summary["repo_id"] == "vlm-repo"
        assert summary["repo_ngram_accepted"] == 2
    finally:
        repo_ngram.release_uid(outer_vlm, 77)

    gen_src = inspect.getsource(VLMBatchedEngine.generate)
    stream_src = inspect.getsource(VLMBatchedEngine.stream_generate)
    for src in (gen_src, stream_src):
        assert "ngram_repo_id=kwargs.get(\"ngram_repo_id\")" in src
        assert "ast_draft_texts=kwargs.get(\"ast_draft_texts\")" in src
        assert "repo_ngram_stats=getattr(output, \"repo_ngram_stats\", None)" in src


def test_prewarm_resolves_single_loaded_model_among_unloaded_entries(tmp_path):
    from omlx.admin.routes import require_admin, router as admin_router

    class _FakeTokenizer:
        name_or_path = "fake/gemma-4-test"

        def get_vocab(self):
            return {"def": 1, "foo": 2, "return": 3, "bar": 4}

        def encode(self, text, add_special_tokens=False):
            return [10 + (ord(ch) % 90) for ch in text[:40]]

    tok = _FakeTokenizer()
    expected_vk = compute_vocab_key(tok, tok.name_or_path)
    fake_pool = SimpleNamespace(
        _entries={
            "unloaded-1": SimpleNamespace(engine=None),
            "gemma-loaded": SimpleNamespace(engine=SimpleNamespace(tokenizer=tok)),
            "unloaded-2": SimpleNamespace(engine=None),
        }
    )

    mgr = RepoNgramManager()
    app = FastAPI()
    app.include_router(admin_router)
    app.dependency_overrides[require_admin] = lambda: True

    with (
        patch.object(repo_ngram, "get_repo_ngram_manager", return_value=mgr),
        patch.object(repo_ngram, "DEFAULT_CACHE_DIR", tmp_path),
        patch("omlx.admin.routes._get_engine_pool", return_value=fake_pool),
        TestClient(app) as client,
    ):
        resp = client.post(
            "/admin/api/ngram/prewarm",
            json={
                "repo_id": "repo-beta",
                "texts": ["def foo(): return bar\n"],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["vocab_key"] == expected_vk
        assert data["entries_added"] > 0


def test_analytics_summary_caches_unchanged_disk_snapshots(tmp_path):
    cfg = RepoNgramConfig(min_n=3, max_n=4, persist=True, cache_dir=tmp_path)
    table = RepoNgramTable("repo-cache", "vk-cache", config=cfg)
    table.ingest([1, 2, 3, 4, 5, 6, 7])
    table.save()

    mgr = RepoNgramManager()
    with patch.object(
        RepoNgramTable, "load", wraps=RepoNgramTable.load
    ) as spy_load:
        first = mgr.analytics_summary(include_disk=True, cache_dir=tmp_path)
        second = mgr.analytics_summary(include_disk=True, cache_dir=tmp_path)
        assert spy_load.call_count == 1
        assert len(first["repos"]) == 1
        assert first["repos"][0]["repo_id"] == "repo-cache"
        assert second["repos"][0]["repo_id"] == "repo-cache"


class _WordTokenizer:
    vocab_size = 32000
    name_or_path = "qwen4-compaction-test"

    def __init__(self) -> None:
        self.encoded_inputs: list[str] = []
        self._vocab = {
            "REDACTED": 9001,
            "api_key": 9002,
            "def": 101,
            "verify_token": 102,
            "return": 103,
            "True": 104,
            "session": 105,
            "summary": 106,
            "helper": 107,
        }

    def get_vocab(self):
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False):
        self.encoded_inputs.append(text)
        tokens = []
        for word in re.findall(r"[A-Za-z0-9_]+", text):
            tokens.append(self._vocab.get(word, 200 + (sum(ord(c) for c in word) % 500)))
        return tokens


def _make_admin_client():
    app = FastAPI()
    app.include_router(admin_router)
    app.dependency_overrides[require_admin] = lambda: True
    return app


def test_compaction_draft_settings_defaults_and_roundtrip(tmp_path: Path):
    cfg = CompactionDraftSettings()
    assert cfg.compaction_draft_enabled is False
    assert cfg.compaction_draft_tier2_enabled is False
    assert cfg.compaction_draft_scope == "session"
    assert cfg.compaction_draft_session_ttl_s == 900.0
    assert cfg.compaction_draft_max_disk_mb == 512
    assert cfg.compaction_draft_idle_delay_s == 30.0
    assert cfg.compaction_draft_min_gate_delta == 0.15

    custom = CompactionDraftSettings(
        compaction_draft_enabled=True,
        compaction_draft_tier2_enabled=True,
        compaction_draft_scope="repo",
        compaction_draft_session_ttl_s=1800.0,
        compaction_draft_max_disk_mb=256,
        compaction_draft_idle_delay_s=45.0,
        compaction_draft_min_gate_delta=0.25,
    )
    restored = CompactionDraftSettings.from_dict(custom.to_dict())
    assert restored == custom

    gs = GlobalSettings(base_path=tmp_path)
    assert gs.compaction_draft.compaction_draft_enabled is False
    gs.compaction_draft = custom
    gs.save()
    loaded = GlobalSettings.load(base_path=tmp_path)
    assert loaded.compaction_draft == custom

    ms = PerModelSettings(
        compaction_draft_enabled=True,
        compaction_draft_tier2_enabled=False,
    )
    ms_roundtrip = PerModelSettings.from_dict(ms.to_dict())
    assert ms_roundtrip.compaction_draft_enabled is True
    assert ms_roundtrip.compaction_draft_tier2_enabled is False


def test_ngram_session_id_schema_and_engine_wiring():
    chat_req = ChatCompletionRequest(
        model="qwen4-test",
        messages=[{"role": "user", "content": "hello"}],
        ngram_repo_id="repo-x",
        ngram_session_id="sess-abc-123",
    )
    assert chat_req.ngram_session_id == "sess-abc-123"

    comp_req = CompletionRequest(
        model="qwen4-test",
        prompt="hello",
        ngram_repo_id="repo-x",
        ngram_session_id="sess-abc-123",
    )
    assert comp_req.ngram_session_id == "sess-abc-123"

    sp = SamplingParams(ngram_repo_id="repo-x", ngram_session_id="sess-abc-123")
    assert sp.ngram_session_id == "sess-abc-123"

    for cls in (BatchedEngine, VLMBatchedEngine):
        gen_src = inspect.getsource(cls.generate)
        stream_src = inspect.getsource(cls.stream_generate)
        assert "ngram_session_id=kwargs.get(\"ngram_session_id\")" in gen_src
        assert "ngram_session_id=kwargs.get(\"ngram_session_id\")" in stream_src


def test_compaction_endpoint_returns_403_when_disabled(tmp_path: Path):
    gs = GlobalSettings(base_path=tmp_path)
    gs.compaction_draft.compaction_draft_enabled = False
    app = _make_admin_client()

    with (
        patch("omlx.admin.routes._get_global_settings", return_value=gs),
        patch("omlx.admin.routes._get_settings_manager", return_value=None),
        TestClient(app) as client,
    ):
        resp = client.post(
            "/admin/api/draft/compaction",
            json={
                "repo_id": "repo-sec",
                "session_id": "sess-1",
                "spans": [{"text": "def verify_token(): return True"}],
            },
        )
        assert resp.status_code == 403


def test_compaction_endpoint_returns_409_on_vocab_mismatch(tmp_path: Path):
    gs = GlobalSettings(base_path=tmp_path)
    gs.compaction_draft.compaction_draft_enabled = True
    tok = _WordTokenizer()
    fake_pool = SimpleNamespace(
        _entries={
            "qwen4-test": SimpleNamespace(engine=SimpleNamespace(tokenizer=tok)),
        }
    )
    app = _make_admin_client()

    with (
        patch("omlx.admin.routes._get_global_settings", return_value=gs),
        patch("omlx.admin.routes._get_settings_manager", return_value=None),
        patch("omlx.admin.routes._get_engine_pool", return_value=fake_pool),
        TestClient(app) as client,
    ):
        resp = client.post(
            "/admin/api/draft/compaction",
            json={
                "repo_id": "repo-sec",
                "session_id": "sess-1",
                "vocab_key": "wrong-vocab-key-000",
                "spans": [{"text": "def verify_token(): return True"}],
            },
        )
        assert resp.status_code == 409


def test_compaction_endpoint_strips_redacted_markers_and_reports_stats(tmp_path: Path):
    gs = GlobalSettings(base_path=tmp_path)
    gs.compaction_draft.compaction_draft_enabled = True
    gs.compaction_draft.compaction_draft_tier2_enabled = False
    tok = _WordTokenizer()
    expected_vk = compute_vocab_key(tok, tok.name_or_path)
    fake_pool = SimpleNamespace(
        _entries={
            "qwen4-test": SimpleNamespace(engine=SimpleNamespace(tokenizer=tok)),
        }
    )
    session_mgr = SessionSuffixOverlayManager()
    app = _make_admin_client()

    with (
        patch("omlx.admin.routes._get_global_settings", return_value=gs),
        patch("omlx.admin.routes._get_settings_manager", return_value=None),
        patch("omlx.admin.routes._get_engine_pool", return_value=fake_pool),
        patch.object(session_suffix, "get_session_suffix_manager", return_value=session_mgr),
        patch.object(session_suffix, "DEFAULT_SESSION_CACHE_DIR", tmp_path),
        TestClient(app) as client,
    ):
        resp = client.post(
            "/admin/api/draft/compaction",
            json={
                "repo_id": "repo-compact",
                "session_id": "sess-42",
                "vocab_key": expected_vk,
                "spans": [
                    {
                        "text": "def verify_token(): [REDACTED:api_key] return True",
                        "source_kind": "code",
                        "weight": 2,
                        "file_path_hash": "hash1",
                    },
                    {
                        "text": "  [REDACTED:token]  ",
                        "source_kind": "summary",
                    },
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["repo_id"] == "repo-compact"
        assert body["session_id"] == "sess-42"
        assert body["vocab_key"] == expected_vk
        assert body["spans_ingested"] == 1
        assert body["tokens_ingested"] > 0
        assert body["overlay_tokens"] == body["tokens_ingested"]
        assert body["active_overlays"] == 1

        for raw in tok.encoded_inputs:
            assert "REDACTED" not in raw
            assert "api_key" not in raw

        overlay = session_mgr.get("repo-compact", expected_vk, "sess-42")
        assert overlay is not None
        assert 9001 not in overlay._tokens
        assert 9002 not in overlay._tokens
        assert 101 in overlay._tokens

        stats_resp = client.get("/admin/api/draft/compaction/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["enabled"] is True
        assert stats["tier2_enabled"] is False
        assert stats["scope"] == "session"
        assert stats["active_overlays"] == 1
        assert len(stats["overlays"]) == 1
        assert stats["overlays"][0]["session_id"] == "sess-42"
        assert stats["totals"]["total_tokens"] == body["tokens_ingested"]
        assert stats["tier2"]["jobs_queued"] == 0


def test_prewarm_with_session_id_and_scheduler_overlay_binding(tmp_path: Path):
    gs = GlobalSettings(base_path=tmp_path)
    gs.compaction_draft.compaction_draft_enabled = True
    tok = _WordTokenizer()
    expected_vk = compute_vocab_key(tok, tok.name_or_path)
    fake_pool = SimpleNamespace(
        _entries={
            "qwen4-test": SimpleNamespace(engine=SimpleNamespace(tokenizer=tok)),
        }
    )
    session_mgr = SessionSuffixOverlayManager()
    ngram_mgr = RepoNgramManager()
    app = _make_admin_client()

    with (
        patch("omlx.admin.routes._get_global_settings", return_value=gs),
        patch("omlx.admin.routes._get_settings_manager", return_value=None),
        patch("omlx.admin.routes._get_engine_pool", return_value=fake_pool),
        patch.object(repo_ngram, "get_repo_ngram_manager", return_value=ngram_mgr),
        patch.object(repo_ngram, "DEFAULT_CACHE_DIR", tmp_path),
        patch.object(session_suffix, "get_session_suffix_manager", return_value=session_mgr),
        patch.object(session_suffix, "DEFAULT_SESSION_CACHE_DIR", tmp_path),
        TestClient(app) as client,
    ):
        pw_resp = client.post(
            "/admin/api/ngram/prewarm",
            json={
                "repo_id": "repo-prewarm",
                "model": "qwen4-test",
                "session_id": "sess-pw-1",
                "ttl_s": 600.0,
                "texts": ["def verify_token(): return True"],
            },
        )
        assert pw_resp.status_code == 200
        pw_data = pw_resp.json()
        assert pw_data["session_id"] == "sess-pw-1"
        assert pw_data["tokens_ingested"] > 0

    fake_model = SimpleNamespace(name="dummy-model")
    sched = Scheduler.__new__(Scheduler)
    sched.model = fake_model
    sched.tokenizer = tok
    sched.config = SchedulerConfig(compaction_draft_enabled=True)

    req = Request(
        request_id="req-1",
        prompt="hello",
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(
            ngram_repo_id="repo-prewarm",
            ngram_session_id="sess-pw-1",
        ),
    )

    with (
        patch.object(repo_ngram, "get_repo_ngram_manager", return_value=ngram_mgr),
        patch.object(session_suffix, "get_session_suffix_manager", return_value=session_mgr),
        patch("omlx.settings._global_settings", gs),
    ):
        sched._bind_repo_ngram_uid(req, 55)
        try:
            bound = repo_ngram.get_uid_session_overlay(fake_model, 55)
            assert bound is not None
            assert bound.session_id == "sess-pw-1"
        finally:
            sched._release_repo_ngram_uid(55, req)
        assert repo_ngram.get_uid_session_overlay(fake_model, 55) is None


def test_global_settings_api_compaction_draft_and_repo_scope(tmp_path: Path):
    gs = GlobalSettings(base_path=tmp_path)
    app = _make_admin_client()
    tok = _WordTokenizer()
    expected_vk = compute_vocab_key(tok, tok.name_or_path)
    fake_pool = SimpleNamespace(
        _entries={
            "qwen4-test": SimpleNamespace(engine=SimpleNamespace(tokenizer=tok)),
        }
    )
    session_mgr = SessionSuffixOverlayManager()

    with (
        patch("omlx.admin.routes._get_global_settings", return_value=gs),
        patch("omlx.admin.routes._get_settings_manager", return_value=None),
        patch("omlx.admin.routes._get_engine_pool", return_value=fake_pool),
        patch.object(session_suffix, "get_session_suffix_manager", return_value=session_mgr),
        patch.object(session_suffix, "DEFAULT_SESSION_CACHE_DIR", tmp_path),
        TestClient(app) as client,
    ):
        get_resp = client.get("/admin/api/global-settings")
        assert get_resp.status_code == 200
        assert get_resp.json()["compaction_draft"]["compaction_draft_enabled"] is False

        post_resp = client.post(
            "/admin/api/global-settings",
            json={
                "compaction_draft_enabled": True,
                "compaction_draft_tier2_enabled": True,
                "compaction_draft_scope": "repo",
                "compaction_draft_session_ttl_s": 1200.0,
                "compaction_draft_max_disk_mb": 256,
                "compaction_draft_idle_delay_s": 15.0,
                "compaction_draft_min_gate_delta": 0.2,
            },
        )
        assert post_resp.status_code == 200
        assert gs.compaction_draft.compaction_draft_enabled is True
        assert gs.compaction_draft.compaction_draft_scope == "repo"
        reloaded = GlobalSettings.load(base_path=tmp_path)
        assert reloaded.compaction_draft.compaction_draft_enabled is True
        assert reloaded.compaction_draft.compaction_draft_scope == "repo"
        assert reloaded.compaction_draft.compaction_draft_max_disk_mb == 256

        compact_resp = client.post(
            "/admin/api/draft/compaction",
            json={
                "repo_id": "repo-shared",
                "session_id": "ignored-in-repo-scope",
                "spans": [{"text": "def verify_token(): return True"}],
            },
        )
        assert compact_resp.status_code == 200
        assert compact_resp.json()["session_id"] == "__repo__"
        assert session_mgr.get("repo-shared", expected_vk, "__repo__") is not None


_EXPECTED_KV_INDEX_STATS_KEYS = {
    "enabled",
    "mode",
    "active_tail_turns",
    "specprefill_path_a_plus",
    "server_tool_loop",
    "inline_expand",
    "detached_ssd_fraction",
    "entries_count",
    "meta_bytes",
    "max_entries",
    "max_meta_bytes",
    "detached_ssd_bytes",
    "kv_index_hits_path_a",
    "kv_index_hits_path_a_plus",
    "kv_index_hits_path_b",
    "kv_index_misses",
    "kv_index_fallbacks_to_path_a",
    "kv_index_stale_invalidations",
    "kv_index_cycles_blocked",
    "kv_index_tokens_saved",
    "avg_hydration_latency_ms",
}


class _ExpiredBridge:
    def __init__(self, expired_keys: set[str]) -> None:
        self._expired_keys = set(expired_keys)

    def resolve(
        self,
        *,
        key: str,
        session_id: str = "",
        project_path: str = "",
        mode: str = "full",
        start_line: int = 0,
        end_line: int = 0,
        repair_reason: str = "",
    ) -> BridgeResolveResult:
        if key in self._expired_keys:
            return BridgeResolveResult(
                found=False,
                expired=True,
                expired_ref=key,
            )
        return BridgeResolveResult(found=False)


def _hash_messages_blocks(
    messages: list[dict], tokenizer: _WordTokenizer, block_size: int = 16
) -> list[bytes]:
    tokens: list[int] = []
    for msg in messages:
        tokens.extend(tokenizer.encode(f"{msg['role']}: {msg['content']}\n"))
    parent: bytes | None = None
    hashes: list[bytes] = []
    for start in range(0, len(tokens) - block_size + 1, block_size):
        block_hash = compute_block_hash(
            parent, tokens[start : start + block_size], model_name="qwen4-test"
        )
        hashes.append(block_hash)
        parent = block_hash
    return hashes


def test_kv_index_settings_defaults_and_admin_global_settings_roundtrip(
    tmp_path: Path,
):
    defaults = CacheSettings()
    assert defaults.kv_index_enabled is False
    assert defaults.kv_index_mode == "fast_path"
    assert defaults.kv_index_active_tail_turns == 2
    assert defaults.kv_index_server_tool_loop is False
    assert defaults.kv_index_inline_expand is False
    assert defaults.kv_index_enable_specprefill_path_a_plus is True
    assert defaults.kv_index_detached_ssd_fraction == 0.25
    assert defaults.kv_index_max_hydrated_tokens_per_turn == 8192
    assert defaults.kv_index_max_lookups_per_turn == 8
    assert defaults.kv_index_max_expansion_depth == 2
    assert defaults.kv_index_recompute_ratio == 0.15
    assert defaults.kv_index_stub_max_tokens == 64
    assert defaults.kv_index_ttl_seconds == 86400

    restored = CacheSettings.from_dict(defaults.to_dict())
    assert restored == defaults

    ms = PerModelSettings()
    assert ms.kv_index_enabled is None
    assert ms.kv_index_mode is None
    assert ms.kv_index_active_tail_turns is None
    assert ms.kv_index_server_tool_loop is None
    assert ms.kv_index_inline_expand is None
    assert ms.kv_index_enable_specprefill_path_a_plus is None
    assert ms.kv_index_detached_ssd_fraction is None
    assert ms.kv_index_max_hydrated_tokens_per_turn is None
    assert ms.kv_index_max_lookups_per_turn is None
    assert ms.kv_index_max_expansion_depth is None
    assert ms.kv_index_recompute_ratio is None
    assert ms.kv_index_stub_max_tokens is None
    assert ms.kv_index_ttl_seconds is None

    gs = GlobalSettings(base_path=tmp_path)
    app = _make_admin_client()
    with (
        patch("omlx.admin.routes._get_global_settings", return_value=gs),
        patch("omlx.admin.routes._get_settings_manager", return_value=None),
        TestClient(app) as client,
    ):
        get_resp = client.get("/admin/api/global-settings")
        assert get_resp.status_code == 200
        cache_data = get_resp.json()["cache"]
        assert cache_data["kv_index_enabled"] is False
        assert cache_data["kv_index_mode"] == "fast_path"
        assert cache_data["kv_index_active_tail_turns"] == 2
        assert cache_data["kv_index_enable_specprefill_path_a_plus"] is True
        assert cache_data["kv_index_ttl_seconds"] == 86400

        bad_mode = client.post(
            "/admin/api/global-settings",
            json={"kv_index_mode": "invalid_mode"},
        )
        assert bad_mode.status_code == 400

        bad_fraction = client.post(
            "/admin/api/global-settings",
            json={"kv_index_detached_ssd_fraction": 0.75},
        )
        assert bad_fraction.status_code == 400

        bad_ratio = client.post(
            "/admin/api/global-settings",
            json={"kv_index_recompute_ratio": 1.5},
        )
        assert bad_ratio.status_code == 400

        bad_tail = client.post(
            "/admin/api/global-settings",
            json={"kv_index_active_tail_turns": 0},
        )
        assert bad_tail.status_code == 400

        post_resp = client.post(
            "/admin/api/global-settings",
            json={
                "kv_index_enabled": True,
                "kv_index_mode": "research_rerope",
                "kv_index_active_tail_turns": 3,
                "kv_index_server_tool_loop": True,
                "kv_index_inline_expand": True,
                "kv_index_enable_specprefill_path_a_plus": False,
                "kv_index_detached_ssd_fraction": 0.4,
                "kv_index_max_hydrated_tokens_per_turn": 4096,
                "kv_index_max_lookups_per_turn": 4,
                "kv_index_max_expansion_depth": 3,
                "kv_index_recompute_ratio": 0.25,
                "kv_index_stub_max_tokens": 48,
                "kv_index_ttl_seconds": 3600,
            },
        )
        assert post_resp.status_code == 200
        reloaded = GlobalSettings.load(base_path=tmp_path)
        assert reloaded.cache.kv_index_enabled is True
        assert reloaded.cache.kv_index_mode == "research_rerope"
        assert reloaded.cache.kv_index_active_tail_turns == 3
        assert reloaded.cache.kv_index_server_tool_loop is True
        assert reloaded.cache.kv_index_inline_expand is True
        assert reloaded.cache.kv_index_enable_specprefill_path_a_plus is False
        assert reloaded.cache.kv_index_detached_ssd_fraction == 0.4
        assert reloaded.cache.kv_index_max_hydrated_tokens_per_turn == 4096
        assert reloaded.cache.kv_index_max_lookups_per_turn == 4
        assert reloaded.cache.kv_index_max_expansion_depth == 3
        assert reloaded.cache.kv_index_recompute_ratio == 0.25
        assert reloaded.cache.kv_index_stub_max_tokens == 48
        assert reloaded.cache.kv_index_ttl_seconds == 3600


def test_kv_index_tail2_canonicalizer_immutable_prefix_and_admin_api(
    tmp_path: Path,
):
    tok = _WordTokenizer()
    index = KVHashMapIndex(
        db_path=tmp_path / "kv_index.db",
        blob_dir=tmp_path / "blobs",
        enabled=True,
    )
    bridge = _ExpiredBridge({"ctx:ctx_note_exp"})
    resolver = StubResolver(index=index, bridge=bridge)
    runtime = KVIndexRuntime(index=index, resolver=resolver)

    def _tool_body(turn: int) -> str:
        return " ".join(
            f"turn_{turn}_record_{idx}_payload_alpha_beta_gamma" for idx in range(40)
        )

    messages: list[dict] = [
        {"role": "system", "content": "You are a precise coding assistant. " * 20},
    ]
    for turn in range(1, 6):
        messages.append({"role": "user", "content": f"Inspect output for turn {turn}"})
        messages.append({"role": "assistant", "content": f"Calling tool for turn {turn}"})
        messages.append(
            {
                "role": "tool",
                "name": f"read_turn_{turn}",
                "content": _tool_body(turn),
            }
        )
    # Seed a prior ctx stub that will be evicted mid-session via evictSessionLRU.
    messages.insert(
        2,
        {
            "role": "user",
            "content": "Context ref [kv:ctx:ctx_note_exp | design note | 200t]",
        },
    )

    first = canonicalize_stateless_messages(
        messages,
        index=index,
        active_tail_turns=2,
        stub_max_tokens=64,
        min_deflate_tokens=128,
        enabled=True,
        session_id="sess-tail2",
        project_path="repo-tail2",
    )
    assert first.deflated_count == 3
    assert first.tokens_saved > 0
    runtime.record_deflation(first.tokens_saved, first.deflated_count)

    tool_msgs = [m for m in first.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 5
    for old_msg in tool_msgs[:3]:
        assert old_msg["content"].startswith("[kv:sha256:")
        assert old_msg["content"].endswith("]")
    assert tool_msgs[3]["content"] == _tool_body(4)
    assert tool_msgs[4]["content"] == _tool_body(5)

    hashes_before = _hash_messages_blocks(first.messages, tok, block_size=16)

    # Simulate mid-session evictSessionLRU expiry on a deflated chunk and ctx note.
    index.invalidate(key=first.stub_keys[0])
    second = canonicalize_stateless_messages(
        messages,
        index=index,
        active_tail_turns=2,
        stub_max_tokens=64,
        min_deflate_tokens=128,
        enabled=True,
        session_id="sess-tail2",
        project_path="repo-tail2",
    )
    hashes_after = _hash_messages_blocks(second.messages, tok, block_size=16)
    shared_blocks = 0
    for before, after in zip(hashes_before, hashes_after):
        if before != after:
            break
        shared_blocks += 1
    assert shared_blocks / len(hashes_before) >= 0.85

    # Lazy ExpiredRef surfaces on kv_lookup without rewriting prefix blocks.
    lookup_msgs = execute_kv_lookup_tool_calls(
        [
            {
                "id": "call_exp_1",
                "type": "function",
                "function": {
                    "name": "kv_lookup",
                    "arguments": '{"keys": ["ctx:ctx_note_exp"]}',
                },
            }
        ],
        resolver=resolver,
        session_id="sess-tail2",
        project_path="repo-tail2",
    )
    assert len(lookup_msgs) == 1
    assert lookup_msgs[0]["role"] == "tool"
    assert '"status": "expired"' in lookup_msgs[0]["content"]
    assert '"expired_ref": "ctx:ctx_note_exp"' in lookup_msgs[0]["content"]

    # Path A+ SpecPrefill scores only uncached suffix tokens beyond cached_tokens.
    uncached_suffix = list(range(500, 520))
    plan = plan_specprefill_scoring(
        remaining_tokens=uncached_suffix,
        system_prompt_end=10,
        cached_tokens=14,
        requested_threshold=4,
        requested_keep_pct=0.25,
        default_threshold=8,
        default_keep_pct=0.20,
        path_a_plus=True,
    )
    assert plan is not None
    assert plan.effective_system == 0
    assert list(plan.tokens_to_score) == uncached_suffix
    assert plan.path_a_plus is True
    runtime.record_path_a_plus_hit()

    gs = GlobalSettings(base_path=tmp_path)
    gs.cache.kv_index_enabled = True
    app = _make_admin_client()
    set_kv_index_runtime(runtime)
    try:
        with (
            patch("omlx.admin.routes._get_global_settings", return_value=gs),
            patch("omlx.admin.routes._get_settings_manager", return_value=None),
            TestClient(app) as client,
        ):
            stats_resp = client.get("/admin/api/cache/kv-index/stats")
            assert stats_resp.status_code == 200
            stats = stats_resp.json()
            assert set(stats.keys()) == _EXPECTED_KV_INDEX_STATS_KEYS
            assert stats["enabled"] is True
            assert stats["entries_count"] == 3
            assert stats["kv_index_hits_path_a"] == 3
            assert stats["kv_index_hits_path_a_plus"] == 1
            assert stats["kv_index_tokens_saved"] >= first.tokens_saved
            assert isinstance(stats["kv_index_fallbacks_to_path_a"], dict)

            inv_resp = client.post(
                "/admin/api/cache/kv-index/invalidate",
                json={"session_id": "sess-tail2"},
            )
            assert inv_resp.status_code == 200
            inv = inv_resp.json()
            assert inv["status"] == "ok"
            assert inv["invalidated"] == 3
            assert inv["entries_remaining"] == 0
    finally:
        set_kv_index_runtime(None)
        index.close()


def test_kv_index_disabled_passthrough_and_inline_expand(tmp_path: Path):
    index = KVHashMapIndex(
        db_path=tmp_path / "kv_disabled.db",
        blob_dir=tmp_path / "blobs",
        enabled=True,
    )
    resolver = StubResolver(index=index)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "name": "t1", "content": "x" * 1000},
        {"role": "tool", "name": "t2", "content": "y" * 1000},
        {"role": "tool", "name": "t3", "content": "z" * 1000},
    ]

    disabled = canonicalize_stateless_messages(
        messages,
        index=index,
        active_tail_turns=2,
        enabled=False,
    )
    assert disabled.messages is messages
    assert disabled.deflated_count == 0
    assert disabled.tokens_saved == 0
    assert index.stats()["entries"] == 0

    schema = kv_lookup_tool_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "kv_lookup"

    index.put(
        KVIndexEntry(
            key="sha256:expand0000000001",
            key_kind="content_chunk",
            summary_stub="[kv:sha256:expand0000000001 | note | 10t]",
            token_count=10,
            disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
            session_id="sess-exp",
        ),
        raw_text="EXPANDED_VALUE",
        path_a=True,
    )
    expand_msgs = [
        {"role": "user", "content": "keep [expand:sha256:expand0000000001] raw"},
        {"role": "user", "content": "tail [expand:sha256:expand0000000001]"},
    ]
    expanded = expand_inline_markers(
        expand_msgs,
        resolver=resolver,
        session_id="sess-exp",
    )
    assert expanded[0]["content"] == "keep [expand:sha256:expand0000000001] raw"
    assert expanded[1]["content"] == "tail EXPANDED_VALUE"

    # Flattened VLM tool-result messages deflate while preserving wrapper and tail turns.
    old_body = "payload_word " * 160
    tail_a = "tail_alpha " * 160
    tail_b = "tail_beta " * 160
    flat_messages = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": f"[Tool Result (call_1)]: {old_body}",
            "_preserve_role_boundary": True,
        },
        {
            "role": "user",
            "content": f"[Tool Result (call_2)]: {tail_a}",
            "_preserve_role_boundary": True,
        },
        {
            "role": "user",
            "content": f"[Tool Result (call_3)]: {tail_b}",
            "_preserve_role_boundary": True,
        },
    ]
    flat_first = canonicalize_stateless_messages(
        flat_messages,
        index=index,
        active_tail_turns=2,
        min_deflate_tokens=64,
        enabled=True,
        session_id="sess-flat",
    )
    assert flat_first.deflated_count == 1
    assert flat_first.messages[1]["content"].startswith("[Tool Result (call_1)]: [kv:sha256:")
    assert flat_first.messages[1]["_preserve_role_boundary"] is True
    assert flat_first.messages[2]["content"] == f"[Tool Result (call_2)]: {tail_a}"
    assert flat_first.messages[3]["content"] == f"[Tool Result (call_3)]: {tail_b}"
    flat_repeat = canonicalize_stateless_messages(
        flat_first.messages,
        index=index,
        active_tail_turns=2,
        min_deflate_tokens=64,
        enabled=True,
        session_id="sess-flat",
    )
    assert flat_repeat.deflated_count == 0
    assert flat_repeat.messages[1]["content"] == flat_first.messages[1]["content"]
    str_msgs = execute_kv_lookup_tool_calls(
        [
            {
                "id": "call_str_1",
                "type": "function",
                "function": {
                    "name": "kv_lookup",
                    "arguments": '{"keys": "sha256:expand0000000001"}',
                },
            }
        ],
        resolver=resolver,
        session_id="sess-exp",
    )
    assert len(str_msgs) == 1
    assert "EXPANDED_VALUE" in str_msgs[0]["content"]
    index.close()


def test_kv_lookup_multihop_server_tool_loop_and_gemma4_dict_args(tmp_path: Path):
    index = KVHashMapIndex(
        db_path=tmp_path / "kv_multihop.db",
        blob_dir=tmp_path / "blobs",
        enabled=True,
    )
    for key, text in (
        ("sha256:hop1000000000001", "NEXT=sha256:hop2000000000002"),
        ("sha256:hop2000000000002", "NEXT=sha256:hop3000000000003"),
        ("sha256:hop3000000000003", "CALIBRATION=FINAL_NEEDLE"),
    ):
        index.put(
            KVIndexEntry(
                key=key,
                key_kind="content_chunk",
                summary_stub=f"[kv:{key} | hop | 8t]",
                token_count=8,
                disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
                session_id="sess-mh",
            ),
            raw_text=text,
            path_a=True,
        )
    runtime = KVIndexRuntime(index=index, resolver=StubResolver(index=index))
    gs = GlobalSettings(base_path=tmp_path)
    gs.auth.allow_unauthenticated_inference = True
    gs.cache.kv_index_enabled = True
    gs.cache.kv_index_server_tool_loop = True
    gs.cache.kv_index_max_lookups_per_turn = 4

    class _ToolTokenizer:
        has_tool_calling = True
        tool_call_start = None
        tool_call_end = None
        tool_parser = None
        chat_template = "{% if role == 'tool' %}{{ tool_calls }}{% endif %}"
        vocab_size = 32000
        name_or_path = "gemma-4-test"

        def encode(self, text: str, add_special_tokens: bool = False):
            return [10] * max(1, len(text.split()))

        def apply_chat_template(self, messages, tokenize=False, **_kwargs):
            return " ".join(str(m.get("content") or "") for m in messages)

    seen_messages: list[list[dict]] = []
    seen_request_ids: list[str | None] = []
    hop_keys = [
        "sha256:hop1000000000001",
        "sha256:hop2000000000002",
        "sha256:hop3000000000003",
    ]

    class _FakeMultiHopEngine:
        tokenizer = _ToolTokenizer()
        model_type = "gemma4_unified"
        supports_logprobs = False
        is_diffusion_model = False
        specprefill_draft_path = None
        is_running = True
        unsupported_request_fields = ()

        async def start(self):
            return None

        async def preflight_chat(self, _messages, **_kwargs):
            return None

        def count_tokens(self, _messages, **_kwargs):
            return 16

        def count_chat_tokens(self, *_args, **_kwargs):
            return 16

        async def chat(self, messages, **kwargs):
            seen_messages.append([dict(m) for m in messages])
            seen_request_ids.append(kwargs.get("_request_id"))
            hop_idx = len(seen_messages) - 1
            if hop_idx < len(hop_keys):
                return GenerationOutput(
                    text="Checking next hop" if hop_idx == 0 else "",
                    finish_reason="tool_calls",
                    prompt_tokens=32 + hop_idx * 8,
                    completion_tokens=10,
                    cached_tokens=16,
                    tool_calls=[
                        {
                            "id": f"call_{hop_idx}",
                            "name": "kv_lookup",
                            "arguments": json.dumps({"keys": [hop_keys[hop_idx]]}),
                        }
                    ],
                )
            return GenerationOutput(
                text="FINAL_NEEDLE",
                finish_reason="stop",
                prompt_tokens=64,
                completion_tokens=4,
                cached_tokens=48,
            )

    fake_engine = _FakeMultiHopEngine()
    async def _noop_async():
        return None

    fake_pool = SimpleNamespace(
        _entries={},
        get_entry=lambda _m: None,
        resolve_model_id=lambda m, *_a, **_kw: m,
        preload_pinned_models=_noop_async,
        shutdown=_noop_async,
    )

    async def _fake_get_engine(_model, lease=None, allow_embedding=False):
        return fake_engine

    prev_gs = omlx_server._server_state.global_settings
    prev_pool = omlx_server._server_state.engine_pool
    omlx_server._server_state.global_settings = gs
    omlx_server._server_state.engine_pool = fake_pool
    set_kv_index_runtime(runtime)
    try:
        with (
            patch.object(omlx_server, "get_engine_for_model", _fake_get_engine),
            patch.object(omlx_server, "validate_context_window", lambda *_a, **_kw: None),
            TestClient(omlx_server.app) as client,
        ):
            resp = client.post(
                "/v1/chat/completions",
                headers={"X-oMLX-Session-Id": "sess-mh"},
                json={
                    "model": "gemma-4-12B-it-oQ4e-mtp",
                    "messages": [{"role": "user", "content": "Follow hop chain"}],
                    "max_tokens": 64,
                    "stream": False,
                },
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["choices"][0]["message"]["content"] == "FINAL_NEEDLE"
            assert len(seen_messages) == 4
            assert len(seen_request_ids) == 4
            assert all(isinstance(rid, str) and rid for rid in seen_request_ids)
            assert len(set(seen_request_ids)) == 4
            for hop_num in range(1, 4):
                assistant_msg = seen_messages[hop_num][-2]
                assert assistant_msg["role"] == "assistant"
                assert assistant_msg["content"] == ""
                args = assistant_msg["tool_calls"][0]["function"]["arguments"]
                assert isinstance(args, dict)
                assert args == {"keys": [hop_keys[hop_num - 1]]}
    finally:
        omlx_server._server_state.global_settings = prev_gs
        omlx_server._server_state.engine_pool = prev_pool
        set_kv_index_runtime(None)
        index.close()


def test_gemma4_tool_responses_deflation_and_runtime_base_path(tmp_path: Path):
    raw_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Read file 1"},
        {"role": "assistant", "content": "Checking file 1"},
        {"role": "tool", "name": "read_mod_1", "content": "alpha_body " * 160},
        {"role": "user", "content": "Read file 2"},
        {"role": "assistant", "content": "Checking file 2"},
        {"role": "tool", "name": "read_mod_2", "content": "beta_body " * 160},
        {"role": "user", "content": "Read file 3"},
        {"role": "assistant", "content": "Checking file 3"},
        {"role": "tool", "name": "read_mod_3", "content": "gamma_body " * 160},
        {"role": "user", "content": "Read file 4"},
        {"role": "assistant", "content": "Checking file 4"},
        {"role": "tool", "name": "read_mod_4", "content": "delta_body " * 160},
    ]
    gemma_messages = extract_gemma4_messages(
        raw_messages, consolidate_system_messages=False
    )
    extracted_names = [
        item["name"]
        for msg in gemma_messages
        for item in (msg.get("tool_responses") or [])
    ]
    assert extracted_names == ["read_mod_1", "read_mod_2", "read_mod_3", "read_mod_4"]

    set_kv_index_runtime(None)
    try:
        runtime = get_kv_index_runtime(base_path=tmp_path)
        first = canonicalize_stateless_messages(
            gemma_messages,
            index=runtime.index,
            active_tail_turns=2,
            min_deflate_tokens=64,
            enabled=True,
            session_id="sess-gemma4",
        )
        assert first.deflated_count == 2
        assert first.tokens_saved > 0
        expected_db = tmp_path / "cache" / "kv_index.db"
        assert expected_db.exists()

        responses = [
            item["response"]
            for msg in first.messages
            for item in (msg.get("tool_responses") or [])
        ]
        assert responses[0].startswith("[kv:sha256:")
        assert "read_mod_1" in responses[0]
        assert responses[1].startswith("[kv:sha256:")
        assert "read_mod_2" in responses[1]
        assert responses[2] == ("gamma_body " * 160).strip()
        assert responses[3] == ("delta_body " * 160).strip()

        repeat = canonicalize_stateless_messages(
            first.messages,
            index=runtime.index,
            active_tail_turns=2,
            min_deflate_tokens=64,
            enabled=True,
            session_id="sess-gemma4",
        )
        assert repeat.deflated_count == 0
        repeat_responses = [
            item["response"]
            for msg in repeat.messages
            for item in (msg.get("tool_responses") or [])
        ]
        assert repeat_responses == responses
        runtime.index.close()
    finally:
        set_kv_index_runtime(None)


def test_canonicalize_append_only_oversized_preserves_prefix_across_turns(
    tmp_path: Path,
):
    from omlx.cache.kv_hashmap_index import KVHashMapIndex

    index = KVHashMapIndex(db_path=tmp_path / "kv_index.db", enabled=True)
    try:
        big_tool_1 = "oversized_payload_one " * 300
        big_tool_2 = "oversized_payload_two " * 300
        small_tool_3 = "compact_ok"

        turn2_msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "calling tool 1"},
            {"role": "tool", "name": "eval_1", "content": big_tool_1},
        ]
        canon_t2 = canonicalize_stateless_messages(
            turn2_msgs,
            index=index,
            active_tail_turns=2,
            min_deflate_tokens=128,
            append_only_oversized_tokens=512,
            deflate_budget_tokens=24576,
            enabled=True,
            session_id="sess-append",
        )
        assert canon_t2.deflated_count == 1
        assert canon_t2.messages[3]["content"].startswith("[kv:sha256:")

        turn4_msgs = turn2_msgs + [
            {"role": "assistant", "content": "calling tool 2"},
            {"role": "tool", "name": "eval_2", "content": big_tool_2},
            {"role": "assistant", "content": "calling tool 3"},
            {"role": "tool", "name": "eval_3", "content": small_tool_3},
        ]
        canon_t4 = canonicalize_stateless_messages(
            turn4_msgs,
            index=index,
            active_tail_turns=2,
            min_deflate_tokens=128,
            append_only_oversized_tokens=512,
            deflate_budget_tokens=24576,
            enabled=True,
            session_id="sess-append",
        )
        # Prefix through Turn 2 is byte-identical on Turn 4 (no cache invalidation).
        assert canon_t4.messages[:4] == canon_t2.messages
        assert canon_t4.messages[5]["content"].startswith("[kv:sha256:")
        assert canon_t4.messages[7]["content"] == small_tool_3
    finally:
        index.close()


def test_canonicalize_budget_gate_skips_rolling_deflation_below_threshold(
    tmp_path: Path,
):
    from omlx.cache.kv_hashmap_index import KVHashMapIndex

    index = KVHashMapIndex(db_path=tmp_path / "kv_index.db", enabled=True)
    try:
        mod_1 = "moderate_tool_body_one " * 40
        mod_2 = "moderate_tool_body_two " * 40
        mod_3 = "moderate_tool_body_three " * 40

        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "turn 1"},
            {"role": "tool", "name": "t1", "content": mod_1},
            {"role": "tool", "name": "t2", "content": mod_2},
            {"role": "tool", "name": "t3", "content": mod_3},
        ]
        # Below deflate_budget_tokens: rolling tail-2 deflation stays idle.
        below = canonicalize_stateless_messages(
            msgs,
            index=index,
            active_tail_turns=2,
            min_deflate_tokens=128,
            append_only_oversized_tokens=2048,
            deflate_budget_tokens=24576,
            enabled=True,
            session_id="sess-budget",
        )
        assert below.deflated_count == 0
        assert below.messages == msgs

        # At or above deflate_budget_tokens: rolling tail-2 deflation engages.
        above = canonicalize_stateless_messages(
            msgs,
            index=index,
            active_tail_turns=2,
            min_deflate_tokens=128,
            append_only_oversized_tokens=2048,
            deflate_budget_tokens=500,
            enabled=True,
            session_id="sess-budget",
        )
        assert above.deflated_count == 1
        assert above.messages[2]["content"].startswith("[kv:sha256:")
        assert above.messages[3]["content"] == mod_2
        assert above.messages[4]["content"] == mod_3
    finally:
        index.close()


def test_has_kv_stubs_gates_kv_lookup_tool_injection():
    from omlx.cache.kv_index_runtime import append_kv_lookup_tool, has_kv_stubs

    plain = [{"role": "user", "content": "Draw an SVG portrait."}]
    assert has_kv_stubs(plain) is False
    assert append_kv_lookup_tool(None, enabled=has_kv_stubs(plain)) is None

    with_stub = [
        {"role": "tool", "content": "[kv:sha256:abc123 | eval | 3000t]"},
    ]
    assert has_kv_stubs(with_stub) is True
    tools = append_kv_lookup_tool(None, enabled=has_kv_stubs(with_stub))
    assert tools is not None
    assert tools[0]["function"]["name"] == "kv_lookup"

    with_tr_stub = [
        {
            "role": "assistant",
            "tool_responses": [
                {"name": "read_file", "response": "[kv:sha256:def456 | foo | 1000t]"}
            ],
        }
    ]
    assert has_kv_stubs(with_tr_stub) is True
