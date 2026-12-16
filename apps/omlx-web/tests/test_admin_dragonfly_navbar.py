# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the Dragonfly navbar logo and connected glow state."""

import json
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "omlx_web"
TEMPLATES = WEB_ROOT / "templates"
STATIC = WEB_ROOT / "static"
EN = json.loads((WEB_ROOT / "i18n/en.json").read_text(encoding="utf-8"))


def _render_navbar() -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals.update(
        t=lambda key: EN.get(key, key),
        static=lambda path: f"/admin/static/{path}",
        version="test",
    )
    return env.get_template("dashboard/_navbar.html").render()


def test_navbar_includes_dragonfly_svg_next_to_omlx_logo():
    rendered = _render_navbar()

    omlx_idx = rendered.index("navbar-logo-light.svg")
    dragonfly_idx = rendered.index('aria-label="Dragonfly"')
    center_nav_idx = rendered.index("<!-- Center Navigation -->")
    assert omlx_idx < dragonfly_idx < center_nav_idx

    # Clean Inn Plaque SVG geometry and palette
    assert 'viewBox="0 0 48 48"' in rendered
    assert 'fill="#142c26" stroke="#ddb968"' in rendered
    assert 'fill="#4cb8a8"' in rendered
    assert 'fill="#2e847c"' in rendered
    assert 'fill="#f0d898"' in rendered


def test_navbar_dragonfly_connected_glow_and_live_dot():
    raw_navbar = (TEMPLATES / "dashboard/_navbar.html").read_text(encoding="utf-8")

    assert ":href=\"dragonflyStatus.dashboard_url || 'http://127.0.0.1:7830'\"" in raw_navbar
    assert "dragonflyStatus.connected ? 'opacity-100 ring-1 ring-[#ddb968]/70 shadow-[0_0_12px_rgba(76,184,168,0.65)]' : 'opacity-35 grayscale hover:opacity-65'" in raw_navbar
    assert 'x-show="dragonflyStatus.connected"' in raw_navbar
    assert "bg-emerald-400" in raw_navbar
    assert "Dragonfly connected" in raw_navbar
    assert "Dragonfly not connected" in raw_navbar


def test_dragonfly_static_svg_matches_clean_inn_plaque():
    svg = (STATIC / "dragonfly-logo.svg").read_text(encoding="utf-8")
    assert 'viewBox="0 0 48 48"' in svg
    assert 'fill="#142c26" stroke="#ddb968"' in svg
    assert 'fill="#4cb8a8"' in svg
    assert 'fill="#2e847c"' in svg
    assert 'fill="#f0d898"' in svg


def test_dashboard_js_polls_dragonfly_status():
    js = (STATIC / "js/dashboard.js").read_text(encoding="utf-8")

    assert re.search(
        r"dragonflyStatus:\s*\{[^}]*connected:\s*false[^}]*local_healthy:\s*false[^}]*recent_api:\s*false[^}]*dashboard_url:\s*'http://127\.0\.0\.1:7830'",
        js,
        re.DOTALL,
    )

    init_body = js.split("async init() {", 1)[1].split("async handleMainTabChange(", 1)[0]
    assert "this.fetchDragonflyStatus();" in init_body
    assert "this._dragonflyStatusTimer = setInterval(() => this.fetchDragonflyStatus(), 15000);" in init_body

    fetch_body = js.split("async fetchDragonflyStatus() {", 1)[1].split("async ", 1)[0]
    assert "fetch('/admin/api/dragonfly-status')" in fetch_body
    assert "this.dragonflyStatus =" in fetch_body
    assert "catch" in fetch_body


def test_tailwind_css_has_dragonfly_navbar_utilities():
    css = (STATIC / "css/tailwind.css").read_text(encoding="utf-8")
    for cls in ("opacity-35", "grayscale", "hover\\:opacity-65", "bg-emerald-400", "ring-1"):
        assert cls in css, f"missing compiled Tailwind utility: {cls}"
