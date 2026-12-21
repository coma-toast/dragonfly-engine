# SPDX-License-Identifier: Apache-2.0
"""Tests for Dragonfly Engine overlay branding, loaded_vocabs, and HTTP prewarm."""

from __future__ import annotations

import inspect
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import omlx
from omlx.admin.auth import require_admin
from omlx.admin.routes import router as admin_router
from omlx.api.openai_models import ChatCompletionRequest, CompletionRequest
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
from omlx.settings import CompactionDraftSettings, GlobalSettings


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
