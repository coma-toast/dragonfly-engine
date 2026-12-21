# SPDX-License-Identifier: Apache-2.0
"""Regression tests for omlx-web Compaction Draft settings and status UI (JD-546)."""

import json
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from omlx.settings import CompactionDraftSettings

ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "omlx_web"
TEMPLATES = WEB_ROOT / "templates"
STATIC = WEB_ROOT / "static"
EN = json.loads((WEB_ROOT / "i18n/en.json").read_text(encoding="utf-8"))

COMPACTION_DRAFT_I18N_KEYS = {
    "settings.compaction_draft.section_label",
    "settings.compaction_draft.experimental_badge",
    "settings.compaction_draft.enabled",
    "settings.compaction_draft.enabled_hint",
    "settings.compaction_draft.tier2_enabled",
    "settings.compaction_draft.tier2_enabled_hint",
    "settings.compaction_draft.scope",
    "settings.compaction_draft.scope_hint",
    "settings.compaction_draft.scope_session",
    "settings.compaction_draft.scope_repo",
    "settings.compaction_draft.session_ttl_s",
    "settings.compaction_draft.session_ttl_s_hint",
    "settings.compaction_draft.ssd_wear_note",
    "status.compaction_draft.title",
    "status.compaction_draft.active_overlays",
    "status.compaction_draft.session_suffix_accepted",
    "status.compaction_draft.delta_vs_mtp",
    "status.compaction_draft.tier2_status",
    "status.compaction_draft.tier2_on",
    "status.compaction_draft.tier2_off",
}


def _render_template(template_name: str, compaction_settings: CompactionDraftSettings) -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals.update(
        t=lambda key: EN.get(key, key),
        static=lambda path: f"/admin/static/{path}",
        version="test",
        compaction_draft=compaction_settings.to_dict(),
    )
    return env.get_template(template_name).render()


def test_settings_template_renders_experimental_compaction_draft_section_off_and_on():
    off_cfg = CompactionDraftSettings(
        compaction_draft_enabled=False,
        compaction_draft_tier2_enabled=False,
        compaction_draft_scope="session",
        compaction_draft_session_ttl_s=900.0,
    )
    on_cfg = CompactionDraftSettings(
        compaction_draft_enabled=True,
        compaction_draft_tier2_enabled=True,
        compaction_draft_scope="repo",
        compaction_draft_session_ttl_s=1800.0,
    )

    for cfg in (off_cfg, on_cfg):
        rendered = _render_template("dashboard/_settings.html", cfg)
        assert 'href="#settings-compaction-draft"' in rendered
        assert 'id="settings-compaction-draft"' in rendered
        assert EN["settings.compaction_draft.section_label"] in rendered
        assert EN["settings.compaction_draft.experimental_badge"] in rendered
        assert "globalSettings.compaction_draft.compaction_draft_enabled" in rendered
        assert "globalSettings.compaction_draft.compaction_draft_tier2_enabled" in rendered
        assert "globalSettings.compaction_draft.compaction_draft_scope" in rendered
        assert 'value="session"' in rendered
        assert 'value="repo"' in rendered
        assert "globalSettings.compaction_draft.compaction_draft_session_ttl_s" in rendered
        assert "SSD wear:" in rendered
        assert "Hot Cache Only" in rendered


def test_status_template_binds_session_suffix_and_tier2_counters():
    rendered = _render_template("dashboard/_status.html", CompactionDraftSettings(compaction_draft_enabled=True))

    assert 'id="compaction-draft-status"' in rendered
    assert "session_suffix" in rendered
    assert "compactionDraftStats.active_overlays" in rendered
    assert "compactionDraftStats.totals?.accepted_tokens" in rendered
    assert "delta_tok_per_cycle_vs_mtp" in rendered
    assert "compactionDraftStats.tier2_enabled" in rendered
    assert "compactionDraftStats.tier2" in rendered


def test_dashboard_js_wires_compaction_draft_settings_and_stats_polling():
    js = (STATIC / "js/dashboard.js").read_text(encoding="utf-8")

    assert re.search(
        r"compaction_draft:\s*\{[^}]*compaction_draft_enabled:\s*false[^}]*compaction_draft_tier2_enabled:\s*false[^}]*compaction_draft_scope:\s*'session'[^}]*compaction_draft_session_ttl_s:\s*900",
        js,
        re.DOTALL,
    )
    assert re.search(
        r"compactionDraftStats:\s*\{[^}]*active_overlays:\s*0[^}]*accepted_tokens:\s*0",
        js,
        re.DOTALL,
    )

    init_body = js.split("async init() {", 1)[1].split("async handleMainTabChange(", 1)[0]
    assert "this.fetchCompactionDraftStats();" in init_body

    fetch_body = js.split("async fetchCompactionDraftStats() {", 1)[1].split("async ", 1)[0]
    assert "fetch('/admin/api/draft/compaction/stats')" in fetch_body
    assert "this.compactionDraftStats =" in fetch_body

    save_body = js.split("async saveGlobalSettings() {", 1)[1].split("async saveModelSettings(", 1)[0]
    assert "compaction_draft_enabled:" in save_body
    assert "compaction_draft_tier2_enabled:" in save_body
    assert "compaction_draft_scope:" in save_body
    assert "compaction_draft_session_ttl_s:" in save_body


def test_compaction_draft_i18n_keys_present():
    missing = COMPACTION_DRAFT_I18N_KEYS - EN.keys()
    assert not missing, f"en.json is missing {sorted(missing)}"
