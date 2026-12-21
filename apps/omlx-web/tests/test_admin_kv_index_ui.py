# SPDX-License-Identifier: Apache-2.0
"""Regression tests for omlx-web KV Hash-Map Index settings and status UI (JD-557)."""

import html
import json
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from omlx.settings import CacheSettings

ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "omlx_web"
TEMPLATES = WEB_ROOT / "templates"
STATIC = WEB_ROOT / "static"
EN = json.loads((WEB_ROOT / "i18n/en.json").read_text(encoding="utf-8"))

KV_INDEX_I18N_KEYS = {
    "settings.kv_index.section_label",
    "settings.kv_index.experimental_badge",
    "settings.kv_index.enabled",
    "settings.kv_index.enabled_hint",
    "settings.kv_index.mode",
    "settings.kv_index.mode_hint",
    "settings.kv_index.mode_fast_path",
    "settings.kv_index.mode_research_rerope",
    "settings.kv_index.active_tail_turns",
    "settings.kv_index.active_tail_turns_hint",
    "settings.kv_index.specprefill_path_a_plus",
    "settings.kv_index.specprefill_path_a_plus_hint",
    "settings.kv_index.ssd_wear_note",
    "status.kv_index.title",
    "status.kv_index.path_a_hits",
    "status.kv_index.path_a_plus_hits",
    "status.kv_index.path_b_hits",
    "status.kv_index.fallbacks_to_path_a",
    "status.kv_index.path_a_plus_on",
    "status.kv_index.path_a_plus_off",
}


def _render_template(template_name: str, cache_settings: CacheSettings) -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals.update(
        t=lambda key: EN.get(key, key),
        static=lambda path: f"/admin/static/{path}",
        version="test",
        cache=cache_settings.to_dict(),
    )
    return env.get_template(template_name).render()


def test_settings_template_renders_experimental_kv_index_section_off_and_on():
    off_cfg = CacheSettings(
        kv_index_enabled=False,
        kv_index_mode="fast_path",
        kv_index_active_tail_turns=2,
        kv_index_enable_specprefill_path_a_plus=True,
    )
    on_cfg = CacheSettings(
        kv_index_enabled=True,
        kv_index_mode="research_rerope",
        kv_index_active_tail_turns=4,
        kv_index_enable_specprefill_path_a_plus=False,
    )

    for cfg in (off_cfg, on_cfg):
        rendered = _render_template("dashboard/_settings.html", cfg)
        assert 'href="#settings-kv-index"' in rendered
        assert 'id="settings-kv-index"' in rendered
        assert EN["settings.kv_index.section_label"] in rendered
        assert EN["settings.kv_index.experimental_badge"] in rendered
        assert "globalSettings.cache.kv_index_enabled" in rendered
        assert "globalSettings.cache.kv_index_mode" in rendered
        assert 'value="fast_path"' in rendered
        assert 'value="research_rerope"' in rendered
        assert "globalSettings.cache.kv_index_active_tail_turns" in rendered
        assert "globalSettings.cache.kv_index_enable_specprefill_path_a_plus" in rendered
        assert "0 extra KV SSD writes" in rendered
        assert "<=25%" in html.unescape(rendered)


def test_status_template_binds_kv_index_path_hits_and_fallbacks():
    rendered = _render_template(
        "dashboard/_status.html",
        CacheSettings(kv_index_enabled=True),
    )

    assert 'id="kv-index-status"' in rendered
    assert "kvIndexStats.kv_index_hits_path_a" in rendered
    assert "kvIndexStats.kv_index_hits_path_a_plus" in rendered
    assert "kvIndexStats.kv_index_hits_path_b" in rendered
    assert "kvIndexStats.kv_index_fallbacks_to_path_a" in rendered


def test_dashboard_js_wires_kv_index_settings_and_stats_polling():
    js = (STATIC / "js/dashboard.js").read_text(encoding="utf-8")

    assert re.search(
        r"cache:\s*\{[^}]*kv_index_enabled:\s*false[^}]*kv_index_mode:\s*'fast_path'[^}]*kv_index_active_tail_turns:\s*2[^}]*kv_index_enable_specprefill_path_a_plus:\s*true",
        js,
        re.DOTALL,
    )
    assert re.search(
        r"kvIndexStats:\s*\{[^}]*kv_index_hits_path_a:\s*0[^}]*kv_index_hits_path_a_plus:\s*0[^}]*kv_index_hits_path_b:\s*0[^}]*kv_index_fallbacks_to_path_a:\s*\{\}",
        js,
        re.DOTALL,
    )

    init_body = js.split("async init() {", 1)[1].split("handleMainTabChange(", 1)[0]
    assert "this.fetchKvIndexStats();" in init_body

    tab_body = js.split("async handleMainTabChange(value) {", 1)[1].split("stopStatsRefresh(", 1)[0]
    assert "this.fetchKvIndexStats();" in tab_body

    fetch_body = js.split("async fetchKvIndexStats() {", 1)[1].split("async ", 1)[0]
    assert "fetch('/admin/api/cache/kv-index/stats')" in fetch_body
    assert "this.kvIndexStats =" in fetch_body

    save_body = js.split("async saveGlobalSettings() {", 1)[1].split("saveModelSettings(", 1)[0]
    assert "fetch('/admin/api/global-settings'" in save_body
    assert "kv_index_enabled:" in save_body
    assert "kv_index_mode:" in save_body
    assert "kv_index_active_tail_turns:" in save_body
    assert "kv_index_enable_specprefill_path_a_plus:" in save_body


def test_kv_index_i18n_keys_present():
    missing = KV_INDEX_I18N_KEYS - EN.keys()
    assert not missing, f"en.json is missing {sorted(missing)}"
