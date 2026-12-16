# SPDX-License-Identifier: Apache-2.0
"""Tests for /admin/api/dragonfly-status and Dragonfly N-gram API activity tracking."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import omlx.admin.routes as admin_routes
from omlx.admin.auth import require_admin
from omlx.admin.routes import router as admin_router
from omlx.patches.mlx_lm_mtp import repo_ngram
from omlx.patches.mlx_lm_mtp.repo_ngram import RepoNgramConfig, RepoNgramManager


class _FakeUrlopenResponse:
    """Minimal context-manager mock for urllib.request.urlopen."""

    def __init__(self, status: int, payload: dict):
        self.status = status
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


@pytest.fixture(autouse=True)
def _reset_dragonfly_activity():
    admin_routes._last_dragonfly_api_at = 0.0
    yield
    admin_routes._last_dragonfly_api_at = 0.0


@pytest.fixture()
def admin_client():
    app = FastAPI()
    app.include_router(admin_router)
    app.dependency_overrides[require_admin] = lambda: True
    with TestClient(app) as client:
        yield client


def test_dragonfly_status_disconnected_when_unhealthy_and_no_activity(
    admin_client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("DRAGONFLY_MCP_URL", raising=False)
    monkeypatch.delenv("DRAGONFLY_DASHBOARD_URL", raising=False)

    with patch(
        "omlx.admin.routes.urllib.request.urlopen",
        side_effect=urllib.error.URLError("connection refused"),
    ):
        resp = admin_client.get("/admin/api/dragonfly-status")

    assert resp.status_code == 200
    assert resp.json() == {
        "connected": False,
        "local_healthy": False,
        "recent_api": False,
        "instance": "",
        "version": "",
        "last_seen_at": None,
        "dashboard_url": "http://127.0.0.1:7830",
    }


def test_dragonfly_status_connected_via_local_health(
    admin_client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("DRAGONFLY_MCP_URL", "http://127.0.0.1:7821/")
    monkeypatch.setenv("DRAGONFLY_DASHBOARD_URL", "http://127.0.0.1:7831")

    fake_resp = _FakeUrlopenResponse(
        200,
        {"status": "healthy", "instance": "MBP", "version": "5.0.51"},
    )
    with patch(
        "omlx.admin.routes.urllib.request.urlopen", return_value=fake_resp
    ) as mock_open:
        resp = admin_client.get("/admin/api/dragonfly-status")

    assert resp.status_code == 200
    data = resp.json()
    assert data["connected"] is True
    assert data["local_healthy"] is True
    assert data["recent_api"] is False
    assert data["instance"] == "MBP"
    assert data["version"] == "5.0.51"
    assert data["last_seen_at"] is None
    assert data["dashboard_url"] == "http://127.0.0.1:7831"
    req_arg = mock_open.call_args.args[0]
    assert req_arg.full_url == "http://127.0.0.1:7821/health"
    assert mock_open.call_args.kwargs["timeout"] == 0.8


def test_dragonfly_status_connected_via_recent_ngram_api_activity(
    admin_client: TestClient, tmp_path: Path
):
    mgr = RepoNgramManager()
    with (
        patch.object(repo_ngram, "get_repo_ngram_manager", return_value=mgr),
        patch.object(repo_ngram, "DEFAULT_CACHE_DIR", tmp_path),
        patch("omlx.admin.routes._get_engine_pool", return_value=None),
        patch(
            "omlx.admin.routes.urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ),
    ):
        stats_resp = admin_client.get("/admin/api/ngram/stats")
        assert stats_resp.status_code == 200

        status_resp = admin_client.get("/admin/api/dragonfly-status")

    assert status_resp.status_code == 200
    data = status_resp.json()
    assert data["connected"] is True
    assert data["local_healthy"] is False
    assert data["recent_api"] is True
    assert isinstance(data["last_seen_at"], float) and data["last_seen_at"] > 0


def test_dragonfly_activity_recorded_on_prewarm_and_reset_and_expires(
    admin_client: TestClient, tmp_path: Path
):
    mgr = RepoNgramManager()
    cfg = RepoNgramConfig(min_n=3, max_n=8, persist=False, cache_dir=tmp_path)
    mgr.get_or_create("demo-repo", "vk1", config=cfg)

    with (
        patch.object(repo_ngram, "get_repo_ngram_manager", return_value=mgr),
        patch.object(repo_ngram, "DEFAULT_CACHE_DIR", tmp_path),
        patch("omlx.admin.routes._get_engine_pool", return_value=None),
        patch(
            "omlx.admin.routes.urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ),
    ):
        prewarm_resp = admin_client.post(
            "/admin/api/ngram/prewarm",
            json={
                "repo_id": "demo-repo",
                "vocab_key": "vk1",
                "token_sequences": [[1, 2, 3, 4, 5]],
            },
        )
        assert prewarm_resp.status_code == 200
        assert admin_routes._last_dragonfly_api_at > 0

        admin_routes._last_dragonfly_api_at = 0.0
        reset_resp = admin_client.post("/admin/api/ngram/stats/reset?repo_id=demo-repo")
        assert reset_resp.status_code == 200
        assert admin_routes._last_dragonfly_api_at > 0

        # Stale activity (>= 300s old) should not keep recent_api True.
        admin_routes._last_dragonfly_api_at -= 301.0
        stale_resp = admin_client.get("/admin/api/dragonfly-status")
        assert stale_resp.status_code == 200
        assert stale_resp.json()["connected"] is False
        assert stale_resp.json()["recent_api"] is False
        assert stale_resp.json()["last_seen_at"] is not None


def test_dragonfly_status_requires_admin():
    app = FastAPI()
    app.include_router(admin_router)
    with (
        patch("omlx.admin.auth.verify_session", return_value=False),
        patch("omlx.admin.auth._get_global_settings", return_value=None),
        TestClient(app) as unauth_client,
    ):
        assert unauth_client.get("/admin/api/dragonfly-status").status_code == 401
