# SPDX-License-Identifier: Apache-2.0
"""Tests for Dragonfly Engine overlay branding, loaded_vocabs, and HTTP prewarm."""

from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import omlx
from omlx.admin.auth import require_admin
from omlx.admin.routes import router as admin_router
from omlx.patches.mlx_lm_mtp import repo_ngram
from omlx.patches.mlx_lm_mtp.repo_ngram import (
    RepoNgramConfig,
    RepoNgramManager,
    RepoNgramTable,
    compute_vocab_key,
)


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
