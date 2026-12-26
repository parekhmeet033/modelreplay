"""Design system, SVG iconography, animated workflow, and theme-aware Plotly charts."""

from __future__ import annotations

import base64
from functools import lru_cache
import html
from pathlib import Path
from urllib.parse import quote
from modelreplay.wording import (
    RECOVERY_GUIDE, cause, display_number, evidence, experiment_change, plain, readable_date,
    repair_result, review_action, saved_recovery_scope, warning_text,
)
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


@lru_cache(maxsize=8)
def get_logo_data_uri(theme: str = "light", icon_only: bool = False) -> str:
    """Return a cached base64 PNG data URI for the supplied ModelReplay logo asset."""
    is_dark = theme == "dark"
    if icon_only:
        filename = "modelreplay-mark-dark.png" if is_dark else "modelreplay-mark.png"
    else:
        filename = "modelreplay-logo-dark.png" if is_dark else "modelreplay-logo.png"
    path = _ASSETS_DIR / filename
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def get_mark_icon_path(theme: str = "light") -> Path | None:
    """Return the path to the square ModelReplay mark icon for page favicon usage."""
    filename = "modelreplay-mark-dark.png" if theme == "dark" else "modelreplay-mark.png"
    path = _ASSETS_DIR / filename
    return path if path.is_file() else None


def render_brand_logo_html(
    theme: str = "light",
    *,
    icon_only: bool = False,
    height_px: int = 32,
    alt: str = "ModelReplay",
    responsive_compact: bool = False,
) -> str:
    """Render the supplied ModelReplay logo cleanly without stretching or distortion."""
    safe_alt = html.escape(alt)
    if icon_only:
        src = get_logo_data_uri(theme, icon_only=True)
        if not src:
            return f'<span class="mr-brand-name">{safe_alt}</span>'
        return (
            f'<img class="mr-logo-img mr-logo-mark" src="{src}" alt="{safe_alt}" '
            f'style="height:{int(height_px)}px;width:auto;max-width:100%;object-fit:contain;display:block;" />'
        )

    full_src = get_logo_data_uri(theme, icon_only=False)
    mark_src = get_logo_data_uri(theme, icon_only=True)
    if not full_src:
        return f'<span class="mr-brand-name">{safe_alt}</span>'
    if responsive_compact and mark_src:
        return (
            '<span class="mr-logo-responsive">'
            f'<img class="mr-logo-img mr-logo-full" src="{full_src}" alt="{safe_alt}" '
            f'style="height:{int(height_px)}px;width:auto;max-width:100%;object-fit:contain;" />'
            f'<img class="mr-logo-img mr-logo-compact" src="{mark_src}" alt="{safe_alt}" '
            f'style="height:{int(height_px)}px;width:auto;max-width:100%;object-fit:contain;" />'
            "</span>"
        )
    return (
        f'<img class="mr-logo-img" src="{full_src}" alt="{safe_alt}" '
        f'style="height:{int(height_px)}px;width:auto;max-width:100%;object-fit:contain;display:block;" />'
    )


THEMES: dict[str, dict[str, str]] = {
    "light": {
        "name": "light",
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "sidebar_bg": "#EEF2F6",
        "table_header": "#E2E8F0",
        "table_stripe": "#F8FAFC",
        "border": "#E2E8F0",
        "border_strong": "#CBD5E1",
        "text": "#1E293B",
        "text_secondary": "#334155",
        "text_muted": "#64748B",
        "accent": "#1E293B",
        "accent_hover": "#0F172A",
        "accent_btn_text": "#FFFFFF",
        "accent_soft": "#E2E8F0",
        "chart_accent": "#2B4C7E",
        "danger": "#B91C1C",
        "danger_soft": "#FEF2F2",
        "warn": "#B45309",
        "warn_soft": "#FFFBEB",
        "ok": "#166534",
        "ok_soft": "#F0FDF4",
        "info": "#1D4ED8",
        "info_soft": "#EFF6FF",
        "neutral_series": "#334155",
        "muted_series": "#94A3B8",
        "grid": "rgba(30, 41, 59, 0.08)",
        "shadow": "0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 12px rgba(15, 23, 42, 0.04)",
        "plotly_template": "plotly_white",
    },
    "dark": {
        "name": "dark",
        "bg": "#0F1419",
        "surface": "#171E26",
        "surface_alt": "#1E2732",
        "sidebar_bg": "#131920",
        "table_header": "#232E3B",
        "table_stripe": "#1B232D",
        "border": "#283340",
        "border_strong": "#3B4B5E",
        "text": "#F1F5F9",
        "text_secondary": "#CBD5E1",
        "text_muted": "#94A3B8",
        "accent": "#E2E8F0",
        "accent_hover": "#FFFFFF",
        "accent_btn_text": "#0F172A",
        "accent_soft": "#25303D",
        "chart_accent": "#6897CC",
        "danger": "#F87171",
        "danger_soft": "#31181A",
        "warn": "#FBBF24",
        "warn_soft": "#2D2210",
        "ok": "#4ADE80",
        "ok_soft": "#14291E",
        "info": "#60A5FA",
        "info_soft": "#172538",
        "neutral_series": "#CBD5E1",
        "muted_series": "#64748B",
        "grid": "rgba(241, 245, 249, 0.08)",
        "shadow": "0 1px 3px rgba(0, 0, 0, 0.35), 0 8px 20px rgba(0, 0, 0, 0.22)",
        "plotly_template": "plotly_dark",
    },
}


def get_theme_tokens(theme: str = "light") -> dict[str, str]:
    return THEMES["dark"] if theme == "dark" else THEMES["light"]


_SVG_ICON_PATHS: dict[str, str] = {
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/>'
        '<path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/>'
    ),
    "cpu": (
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<rect x="9" y="9" width="6" height="6"/>'
        '<path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>'
    ),
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "search": (
        '<circle cx="11" cy="11" r="8"/>'
        '<line x1="21" y1="21" x2="16.65" y2="16.65"/>'
    ),
    "shield": (
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "chart": (
        '<path d="M3 3v18h18"/>'
        '<path d="m19 9-5 5-4-4-3 3"/>'
    ),
    "clock": (
        '<circle cx="12" cy="12" r="10"/>'
        '<polyline points="12 6 12 12 16 14"/>'
    ),
    "alert": (
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/>'
        '<line x1="12" y1="17" x2="12.01" y2="17"/>'
    ),
    "lock": (
        '<rect x="3" y="11" width="18" height="11" rx="2" ry="2"/>'
        '<path d="M7 11V7a5 5 0 0 1 10 0v4"/>'
    ),
    "sliders": (
        '<line x1="4" y1="21" x2="4" y2="14"/>'
        '<line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/>'
        '<line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="1" y1="14" x2="7" y2="14"/>'
        '<line x1="9" y1="8" x2="15" y2="8"/>'
        '<line x1="17" y1="16" x2="23" y2="16"/>'
    ),
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "folder": (
        '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>'
    ),
    "user": (
        '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>'
        '<circle cx="12" cy="7" r="4"/>'
    ),
    "home": (
        '<path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'
        '<polyline points="9 22 9 12 15 12 15 22"/>'
    ),
    "login": (
        '<path d="M15 3h4a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-4"/>'
        '<polyline points="10 17 15 12 10 7"/>'
        '<line x1="15" y1="12" x2="3" y2="12"/>'
    ),
    "logout": (
        '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/>'
        '<polyline points="16 17 21 12 16 7"/>'
        '<line x1="21" y1="12" x2="9" y2="12"/>'
    ),
    "layers": (
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/>'
    ),
    "file": (
        '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<line x1="8" y1="13" x2="16" y2="13"/>'
        '<line x1="8" y1="17" x2="13" y2="17"/>'
    ),
    "arrow-right": (
        '<line x1="5" y1="12" x2="19" y2="12"/>'
        '<polyline points="12 5 19 12 12 19"/>'
    ),
    "sun": (
        '<circle cx="12" cy="12" r="4"/>'
        '<line x1="12" y1="2" x2="12" y2="4"/>'
        '<line x1="12" y1="20" x2="12" y2="22"/>'
        '<line x1="4.93" y1="4.93" x2="6.34" y2="6.34"/>'
        '<line x1="17.66" y1="17.66" x2="19.07" y2="19.07"/>'
        '<line x1="2" y1="12" x2="4" y2="12"/>'
        '<line x1="20" y1="12" x2="22" y2="12"/>'
        '<line x1="6.34" y1="17.66" x2="4.93" y2="19.07"/>'
        '<line x1="19.07" y1="4.93" x2="17.66" y2="6.34"/>'
    ),
    "moon": '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
}


def svg_icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Crisp inline stroke icons (1.6px stroke) with consistent geometry."""
    body = _SVG_ICON_PATHS.get(name, _SVG_ICON_PATHS["layers"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.65" '
        f'stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;vertical-align:middle;">'
        f"{body}</svg>"
    )


def _svg_mask_uri(name: str) -> str:
    """Return an encoded SVG data URI for CSS mask-image icons."""
    body = _SVG_ICON_PATHS.get(name, _SVG_ICON_PATHS["layers"])
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        f"{body}</svg>"
    )
    return f"data:image/svg+xml;utf8,{quote(svg)}"


def apply_custom_styles(theme: str = "light") -> None:
    """Inject consistent custom CSS tokens, typography, transitions, and theme overrides."""
    t = get_theme_tokens(theme)
    nav_masks = {
        idx: _svg_mask_uri(icon_name)
        for idx, icon_name in enumerate(("home", "database", "zap", "shield", "clock", "folder"), start=1)
    }
    sun_mask = _svg_mask_uri("sun")
    moon_mask = _svg_mask_uri("moon")
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {{
    --mr-bg: {t['bg']};
    --mr-surface: {t['surface']};
    --mr-surface-alt: {t['surface_alt']};
    --mr-sidebar: {t['sidebar_bg']};
    --mr-table-header: {t['table_header']};
    --mr-table-stripe: {t['table_stripe']};
    --mr-border: {t['border']};
    --mr-border-strong: {t['border_strong']};
    --mr-text: {t['text']};
    --mr-text-secondary: {t['text_secondary']};
    --mr-text-muted: {t['text_muted']};
    --mr-accent: {t['accent']};
    --mr-accent-hover: {t['accent_hover']};
    --mr-accent-btn-text: {t['accent_btn_text']};
    --mr-accent-soft: {t['accent_soft']};
    --mr-chart-accent: {t['chart_accent']};
    --mr-danger: {t['danger']};
    --mr-danger-soft: {t['danger_soft']};
    --mr-warn: {t['warn']};
    --mr-warn-soft: {t['warn_soft']};
    --mr-ok: {t['ok']};
    --mr-ok-soft: {t['ok_soft']};
    --mr-info: {t['info']};
    --mr-info-soft: {t['info_soft']};
    --mr-shadow: {t['shadow']};
}}

@keyframes mrPageEnter {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}

@keyframes mrHeadingReveal {{
    from {{ opacity: 0; transform: translateY(12px); filter: blur(1.5px); }}
    to {{ opacity: 1; transform: translateY(0); filter: blur(0); }}
}}

@keyframes mrSectionStagger {{
    from {{ opacity: 0; transform: translateY(14px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}

@keyframes mrStaggerEnter {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}

@keyframes mrRowEnter {{
    from {{ opacity: 0; transform: translateX(-8px); }}
    to {{ opacity: 1; transform: translateX(0); }}
}}

@keyframes mrMetricReveal {{
    from {{ opacity: 0; transform: translateY(8px) scale(0.97); filter: blur(2px); }}
    to {{ opacity: 1; transform: translateY(0) scale(1); filter: blur(0); }}
}}

@keyframes mrDetailReveal {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}

@keyframes mrNavSweep {{
    from {{ opacity: 0.45; transform: translateX(-6px); }}
    to {{ opacity: 1; transform: translateX(0); }}
}}

@keyframes mrTabEnter {{
    from {{ opacity: 0; transform: translateY(6px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}

@keyframes mrChartReveal {{
    from {{ opacity: 0; transform: translateY(10px) scale(0.992); }}
    to {{ opacity: 1; transform: translateY(0) scale(1); }}
}}

html, body, .stApp {{
    background-color: var(--mr-bg) !important;
    color: var(--mr-text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
    transition: background-color 300ms ease, color 260ms ease;
}}

/* Remove empty top navigation bar while preserving sidebar toggle */
header[data-testid="stHeader"] {{
    background: transparent !important;
    border-bottom: none !important;
    box-shadow: none !important;
    height: 2.25rem !important;
    min-height: 2.25rem !important;
    pointer-events: none;
}}

header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
header[data-testid="stHeader"] button {{
    pointer-events: auto !important;
    background-color: var(--mr-surface) !important;
    border: 1px solid var(--mr-border-strong) !important;
    border-radius: 0.5rem !important;
    color: var(--mr-text-secondary) !important;
    box-shadow: var(--mr-shadow) !important;
    transition: background-color 180ms ease, border-color 180ms ease, color 180ms ease !important;
}}

header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"]:hover,
header[data-testid="stHeader"] button:hover {{
    background-color: var(--mr-surface-alt) !important;
    border-color: var(--mr-text-muted) !important;
    color: var(--mr-text) !important;
}}

[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stDecoration"],
#MainMenu {{
    display: none !important;
}}

.main .block-container,
[data-testid="stMainBlockContainer"] {{
    padding: 1.65rem 2.15rem 3.75rem 2.15rem !important;
    max-width: 1240px !important;
}}

@media (max-width: 760px) {{
    .main .block-container,
    [data-testid="stMainBlockContainer"] {{
        padding: 1.25rem 1.15rem 3rem 1.15rem !important;
    }}
}}

.mr-page-enter-marker,
.mr-detail-enter-marker {{
    display: block;
    height: 0;
    margin: 0;
    padding: 0;
    overflow: hidden;
}}

[data-testid="stElementContainer"]:has(.mr-page-enter-marker),
[data-testid="stElementContainer"]:has(.mr-detail-enter-marker) {{
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}}

[data-testid="stMainBlockContainer"]:has(.mr-page-enter-marker) {{
    animation: mrPageEnter 300ms cubic-bezier(0.22, 1, 0.36, 1);
}}

[data-testid="stMainBlockContainer"]:has(.mr-page-enter-marker) .mr-page-header,
.mr-anim-heading {{
    animation: mrHeadingReveal 380ms cubic-bezier(0.22, 1, 0.36, 1) both;
}}

[data-testid="stMainBlockContainer"]:has(.mr-page-enter-marker) div[data-testid="stMetric"],
[data-testid="stMainBlockContainer"]:has(.mr-detail-enter-marker) .mr-bm-value,
[data-testid="stMainBlockContainer"]:has(.mr-page-enter-marker) .mr-bm-value,
[data-testid="stMainBlockContainer"]:has(.mr-page-enter-marker) .mr-report-value,
[data-testid="stMainBlockContainer"]:has(.mr-page-enter-marker) .mr-split-rows,
[data-testid="stMainBlockContainer"]:has(.mr-page-enter-marker) .mr-kv-val {{
    animation: mrMetricReveal 420ms cubic-bezier(0.22, 1, 0.36, 1) both;
}}

.mr-anim-stagger {{
    animation: mrSectionStagger 380ms cubic-bezier(0.22, 1, 0.36, 1) both;
    animation-delay: calc(var(--mr-sec-idx, 0) * 65ms);
}}

[data-testid="stPlotlyChart"] {{
    animation: mrChartReveal 400ms cubic-bezier(0.22, 1, 0.36, 1);
}}

h1, h2, h3, h4, h5, h6 {{
    color: var(--mr-text) !important;
    font-weight: 600 !important;
    letter-spacing: -0.015em;
}}

p, li, span, label, div.stMarkdown {{
    color: var(--mr-text);
}}

.stCaption, [data-testid="stCaptionContainer"] p {{
    color: var(--mr-text-muted) !important;
}}

hr {{
    border: none !important;
    border-top: 1px solid var(--mr-border-strong) !important;
    margin: 1.85rem 0 !important;
}}

code {{
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
    background-color: var(--mr-surface-alt) !important;
    color: var(--mr-text) !important;
    padding: 0.1rem 0.38rem;
    border-radius: 0.3rem;
    border: 1px solid var(--mr-border);
    font-size: 0.84em;
    word-break: normal;
    overflow-wrap: break-word;
}}

/* Responsive brand logo */
.mr-logo-img {{
    display: block;
    width: auto;
    max-width: 100%;
    object-fit: contain;
    user-select: none;
}}

.mr-logo-responsive {{
    display: inline-flex;
    align-items: center;
}}

.mr-logo-responsive .mr-logo-compact {{
    display: none;
}}

@media (max-width: 460px) {{
    .mr-logo-responsive .mr-logo-full {{
        display: none;
    }}
    .mr-logo-responsive .mr-logo-compact {{
        display: block;
    }}
}}

/* Sidebar & deliberate separation from main content */
section[data-testid="stSidebar"] {{
    background-color: var(--mr-sidebar) !important;
    border-right: 1px solid var(--mr-border-strong) !important;
    box-shadow: 2px 0 10px rgba(15, 23, 42, 0.03);
    transition: background-color 300ms ease, border-color 280ms ease;
}}

section[data-testid="stSidebar"] > div:first-child {{
    padding: 1rem 1rem 1.5rem 1rem;
}}

section[data-testid="stSidebar"] * {{
    color: var(--mr-text);
}}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {{
    color: var(--mr-text-muted) !important;
    border-radius: 0.45rem !important;
}}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {{
    background-color: var(--mr-surface-alt) !important;
    color: var(--mr-text) !important;
}}

.mr-brand-block {{
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.35rem;
    padding: 0.15rem 0.15rem 0.55rem 0.15rem;
}}

.mr-brand-name {{
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--mr-text);
    line-height: 1.2;
}}

.mr-brand-sub {{
    font-size: 0.78rem;
    color: var(--mr-text-muted);
    line-height: 1.35;
}}

.mr-sidebar-account {{
    display: flex;
    flex-direction: column;
    gap: 0.12rem;
    padding: 0.55rem 0.72rem;
    margin: 0.2rem 0 0.55rem 0;
    border-radius: 0.55rem;
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
}}

.mr-sidebar-account-name {{
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--mr-text);
    line-height: 1.3;
}}

.mr-sidebar-account-handle {{
    font-size: 0.76rem;
    color: var(--mr-text-muted);
    line-height: 1.25;
}}

.mr-sidebar-note {{
    font-size: 0.82rem;
    line-height: 1.48;
    color: var(--mr-text-secondary);
    padding: 0.55rem 0.1rem 0.35rem 0.1rem;
}}

.mr-sidebar-nav-marker,
.mr-auth-mode-marker {{
    display: none;
    height: 0;
    margin: 0;
    padding: 0;
}}

[data-testid="stElementContainer"]:has(.mr-sidebar-nav-marker),
[data-testid="stElementContainer"]:has(.mr-auth-mode-marker) {{
    display: none !important;
    margin: 0 !important;
    padding: 0 !important;
}}

/* Sidebar navigation (Streamlit React Aria stRadioGroup + stRadioOption) */
section[data-testid="stSidebar"] [data-testid="stRadio"] {{
    width: 100% !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] {{
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
    gap: 0.24rem !important;
    width: 100% !important;
    min-height: 0 !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {{
    width: 100% !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"] {{
    position: relative !important;
    display: block !important;
    width: 100% !important;
    padding: 0.52rem 0.78rem 0.52rem 0.92rem !important;
    margin: 0 !important;
    border-radius: 0.55rem !important;
    border: 1px solid transparent !important;
    cursor: pointer !important;
    transition: background-color 170ms ease, border-color 170ms ease, box-shadow 170ms ease !important;
}}

/* Hide the redundant circular radio-button dot while preserving hidden <input> accessibility */
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"] > div > div:first-child {{
    display: none !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"] > div {{
    display: flex !important;
    align-items: center !important;
    gap: 0.68rem !important;
    width: 100% !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"] > div::before {{
    content: "";
    width: 16px;
    height: 16px;
    flex-shrink: 0;
    background-color: var(--mr-text-muted);
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
    transition: background-color 170ms ease, transform 200ms cubic-bezier(0.22, 1, 0.36, 1);
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(1) label[data-testid="stRadioOption"] > div::before {{
    -webkit-mask-image: url("{nav_masks[1]}");
    mask-image: url("{nav_masks[1]}");
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(2) label[data-testid="stRadioOption"] > div::before {{
    -webkit-mask-image: url("{nav_masks[2]}");
    mask-image: url("{nav_masks[2]}");
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(3) label[data-testid="stRadioOption"] > div::before {{
    -webkit-mask-image: url("{nav_masks[3]}");
    mask-image: url("{nav_masks[3]}");
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(4) label[data-testid="stRadioOption"] > div::before {{
    -webkit-mask-image: url("{nav_masks[4]}");
    mask-image: url("{nav_masks[4]}");
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(5) label[data-testid="stRadioOption"] > div::before {{
    -webkit-mask-image: url("{nav_masks[5]}");
    mask-image: url("{nav_masks[5]}");
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(6) label[data-testid="stRadioOption"] > div::before {{
    -webkit-mask-image: url("{nav_masks[6]}");
    mask-image: url("{nav_masks[6]}");
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"] p {{
    font-size: 0.885rem !important;
    font-weight: 500 !important;
    color: var(--mr-text-secondary) !important;
    line-height: 1.3 !important;
    margin: 0 !important;
    transition: color 160ms ease !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"]:hover {{
    background-color: var(--mr-surface-alt) !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"]:hover > div::before {{
    background-color: var(--mr-text) !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"]:hover p {{
    color: var(--mr-text) !important;
}}

/* Subtle animated active-page indicator */
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"]::after {{
    content: "";
    position: absolute;
    left: 0.24rem;
    top: 0.42rem;
    bottom: 0.42rem;
    width: 3px;
    border-radius: 999px;
    background-color: var(--mr-accent);
    opacity: 0;
    transform: scaleY(0.25);
    transform-origin: center;
    transition: transform 220ms cubic-bezier(0.22, 1, 0.36, 1), opacity 180ms ease;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"][data-selected="true"],
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"]:has(input:checked) {{
    background-color: var(--mr-surface) !important;
    border-color: var(--mr-border-strong) !important;
    box-shadow: var(--mr-shadow);
    animation: mrNavSweep 260ms cubic-bezier(0.22, 1, 0.36, 1);
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"][data-selected="true"]::after,
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"]:has(input:checked)::after {{
    opacity: 1;
    transform: scaleY(1);
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"][data-selected="true"] > div::before,
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"]:has(input:checked) > div::before {{
    background-color: var(--mr-accent) !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"][data-selected="true"] p,
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"]:has(input:checked) p {{
    color: var(--mr-text) !important;
    font-weight: 600 !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"][data-focus-visible="true"],
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label[data-testid="stRadioOption"]:has(input:focus-visible) {{
    outline: 2px solid var(--mr-accent) !important;
    outline-offset: 2px !important;
}}

/* Custom animated Sun-Moon theme toggle (single native Streamlit control) */
div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] {{
    margin: 0.25rem 0 0.55rem 0 !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label {{
    display: flex !important;
    flex-direction: row-reverse !important;
    align-items: center !important;
    justify-content: space-between !important;
    width: 100% !important;
    gap: 0.75rem !important;
    padding: 0.48rem 0.42rem !important;
    border-radius: 0.55rem !important;
    cursor: pointer !important;
    transition: background-color 180ms ease !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label:hover {{
    background-color: var(--mr-surface-alt) !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label [data-testid="stWidgetLabel"] {{
    margin: 0 !important;
    padding: 0 !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label [data-testid="stWidgetLabel"] p {{
    font-size: 0.87rem !important;
    font-weight: 500 !important;
    color: var(--mr-text-secondary) !important;
    margin: 0 !important;
}}

/* Track */
div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label > div:first-of-type {{
    position: relative !important;
    width: 54px !important;
    height: 28px !important;
    flex-shrink: 0 !important;
    border-radius: 999px !important;
    padding: 3px !important;
    margin: 0 !important;
    background-color: #E2E8F0 !important;
    border: 1px solid #CBD5E1 !important;
    box-sizing: border-box !important;
    display: flex !important;
    align-items: center !important;
    transition: background-color 340ms cubic-bezier(0.22, 1, 0.36, 1), border-color 320ms ease !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label > div:first-of-type::before {{
    content: "";
    position: absolute;
    left: 7px;
    top: 50%;
    width: 12px;
    height: 12px;
    background-color: #94A3B8;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
    -webkit-mask-image: url("{sun_mask}");
    mask-image: url("{sun_mask}");
    opacity: 0;
    transform: translateY(-50%) scale(0.7);
    transition: opacity 260ms ease, transform 320ms cubic-bezier(0.22, 1, 0.36, 1);
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label > div:first-of-type::after {{
    content: "";
    position: absolute;
    right: 7px;
    top: 50%;
    width: 12px;
    height: 12px;
    background-color: #64748B;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
    -webkit-mask-image: url("{moon_mask}");
    mask-image: url("{moon_mask}");
    opacity: 0.78;
    transform: translateY(-50%) scale(1);
    transition: opacity 260ms ease, transform 320ms cubic-bezier(0.22, 1, 0.36, 1);
}}

/* Sliding circular thumb + active rotating Sun/Moon glyph */
div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label > div:first-of-type > div {{
    position: relative !important;
    z-index: 2 !important;
    width: 20px !important;
    height: 20px !important;
    border-radius: 50% !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.24) !important;
    transform: translateX(0px) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: transform 360ms cubic-bezier(0.22, 1, 0.36, 1), background-color 300ms ease !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label > div:first-of-type > div::before {{
    content: "";
    width: 13px;
    height: 13px;
    background-color: #B45309;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
    -webkit-mask-image: url("{sun_mask}");
    mask-image: url("{sun_mask}");
    transform: rotate(0deg) scale(1);
    transition: transform 420ms cubic-bezier(0.22, 1, 0.36, 1), background-color 280ms ease;
}}

/* Dark Mode active state */
div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type,
div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type {{
    background-color: #1E293B !important;
    border-color: #475569 !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type::before,
div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type::before {{
    opacity: 0.78;
    transform: translateY(-50%) scale(1);
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type::after,
div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type::after {{
    opacity: 0;
    transform: translateY(-50%) scale(0.7);
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type > div,
div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type > div {{
    transform: translateX(26px) !important;
    background-color: #F1F5F9 !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type > div::before,
div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type > div::before {{
    background-color: #1E293B;
    -webkit-mask-image: url("{moon_mask}");
    mask-image: url("{moon_mask}");
    transform: rotate(360deg) scale(1);
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label[data-focus-visible="true"] > div:first-of-type,
div[data-testid="stVerticalBlock"][class*="st-key-mr_theme_switch"] [data-testid="stCheckbox"] label:has(input:focus-visible) > div:first-of-type {{
    outline: 2px solid var(--mr-accent) !important;
    outline-offset: 2px !important;
}}

/* Segmented auth mode control */
[data-testid="stRadioGroup"][aria-label="Authentication mode"] {{
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    gap: 0.3rem !important;
    width: 100% !important;
    padding: 0.28rem !important;
    background-color: var(--mr-surface-alt) !important;
    border: 1px solid var(--mr-border) !important;
    border-radius: 0.62rem !important;
    margin-bottom: 0.65rem !important;
}}

[data-testid="stRadioGroup"][aria-label="Authentication mode"] > div {{
    width: 100% !important;
}}

[data-testid="stRadioGroup"][aria-label="Authentication mode"] label[data-testid="stRadioOption"] {{
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0.48rem 0.75rem !important;
    border-radius: 0.44rem !important;
    border: 1px solid transparent !important;
    cursor: pointer !important;
    transition: background-color 160ms ease, border-color 160ms ease, color 160ms ease !important;
}}

[data-testid="stRadioGroup"][aria-label="Authentication mode"] label[data-testid="stRadioOption"] > div > div:first-child {{
    display: none !important;
}}

[data-testid="stRadioGroup"][aria-label="Authentication mode"] label[data-testid="stRadioOption"] p {{
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: var(--mr-text-secondary) !important;
    margin: 0 !important;
    text-align: center !important;
}}

[data-testid="stRadioGroup"][aria-label="Authentication mode"] label[data-testid="stRadioOption"][data-selected="true"],
[data-testid="stRadioGroup"][aria-label="Authentication mode"] label[data-testid="stRadioOption"]:has(input:checked) {{
    background-color: var(--mr-surface) !important;
    border-color: var(--mr-border) !important;
    box-shadow: var(--mr-shadow) !important;
}}

[data-testid="stRadioGroup"][aria-label="Authentication mode"] label[data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stRadioGroup"][aria-label="Authentication mode"] label[data-testid="stRadioOption"]:has(input:checked) p {{
    color: var(--mr-text) !important;
    font-weight: 600 !important;
}}

/* Metric cards */
div[data-testid="stMetric"] {{
    background-color: var(--mr-surface) !important;
    border: 1px solid var(--mr-border) !important;
    border-radius: 0.65rem;
    padding: 0.9rem 1.05rem;
    box-shadow: var(--mr-shadow);
    transition: border-color 150ms ease;
}}

div[data-testid="stMetric"]:hover {{
    border-color: var(--mr-border-strong) !important;
}}

div[data-testid="stMetricLabel"] p {{
    color: var(--mr-text-muted) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}}

div[data-testid="stMetricValue"] {{
    color: var(--mr-text) !important;
    font-weight: 600 !important;
    font-variant-numeric: tabular-nums;
}}

/* Buttons (minimal color/border hover, no movement or bounce) */
button[kind="primary"] {{
    background-color: var(--mr-accent) !important;
    color: var(--mr-accent-btn-text) !important;
    border: 1px solid var(--mr-accent) !important;
    border-radius: 0.5rem !important;
    font-weight: 500 !important;
    transition: background-color 150ms ease, border-color 150ms ease !important;
}}

button[kind="primary"] p, button[kind="primary"] span {{
    color: var(--mr-accent-btn-text) !important;
    white-space: normal !important;
    line-height: 1.25 !important;
}}

button[kind="secondary"] p, button[kind="secondary"] span {{
    white-space: normal !important;
    line-height: 1.25 !important;
}}

button[kind="primary"]:hover:not(:disabled) {{
    background-color: var(--mr-accent-hover) !important;
    border-color: var(--mr-accent-hover) !important;
}}

button[kind="secondary"] {{
    background-color: var(--mr-surface) !important;
    color: var(--mr-text) !important;
    border: 1px solid var(--mr-border-strong) !important;
    border-radius: 0.5rem !important;
    font-weight: 500 !important;
    transition: background-color 150ms ease, border-color 150ms ease !important;
}}

button[kind="secondary"]:hover:not(:disabled) {{
    background-color: var(--mr-surface-alt) !important;
    border-color: var(--mr-text-muted) !important;
}}

button:focus-visible {{
    outline: 2px solid var(--mr-accent) !important;
    outline-offset: 2px !important;
}}

/* Inputs, selectboxes, popovers, forms, expanders, tabs, tables */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] > div {{
    background-color: var(--mr-surface) !important;
    border-color: var(--mr-border-strong) !important;
    color: var(--mr-text) !important;
    border-radius: 0.48rem !important;
}}

div[data-baseweb="select"] span,
div[data-baseweb="input"] input,
div[data-baseweb="base-input"] input,
textarea {{
    color: var(--mr-text) !important;
}}

div[data-baseweb="popover"],
div[data-baseweb="menu"],
ul[role="listbox"] {{
    background-color: var(--mr-surface) !important;
    border: 1px solid var(--mr-border) !important;
    color: var(--mr-text) !important;
    box-shadow: var(--mr-shadow) !important;
}}

li[role="option"] {{
    color: var(--mr-text) !important;
    background-color: transparent !important;
}}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {{
    background-color: var(--mr-surface-alt) !important;
    color: var(--mr-text) !important;
}}

span[data-baseweb="tag"] {{
    background-color: var(--mr-surface-alt) !important;
    border: 1px solid var(--mr-border-strong) !important;
    color: var(--mr-text) !important;
}}

div[data-testid="stForm"] {{
    background-color: var(--mr-surface) !important;
    border: 1px solid var(--mr-border) !important;
    border-radius: 0.72rem !important;
    padding: 1.25rem !important;
    box-shadow: var(--mr-shadow);
}}

div[data-testid="stExpander"] {{
    background-color: var(--mr-surface) !important;
    border: 1px solid var(--mr-border) !important;
    border-radius: 0.6rem !important;
}}

div[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--mr-surface) !important;
    border: 1px dashed var(--mr-border-strong) !important;
    border-radius: 0.65rem !important;
}}

div[data-testid="stAlert"] {{
    border-radius: 0.6rem !important;
    border: 1px solid var(--mr-border) !important;
    background-color: var(--mr-surface) !important;
    color: var(--mr-text) !important;
}}

div[data-testid="stDataFrame"] {{
    --gdg-bg-cell: var(--mr-surface);
    --gdg-bg-cell-medium: var(--mr-table-stripe);
    --gdg-bg-header: var(--mr-table-header);
    --gdg-bg-header-hovered: var(--mr-surface-alt);
    --gdg-bg-header-has-focus: var(--mr-surface-alt);
    --gdg-text-dark: var(--mr-text);
    --gdg-text-medium: var(--mr-text-secondary);
    --gdg-text-light: var(--mr-text-muted);
    --gdg-text-header: var(--mr-text);
    --gdg-border-color: var(--mr-border);
    --gdg-horizontal-border-color: var(--mr-border);
    --gdg-header-bottom-border-color: var(--mr-border-strong);
    --gdg-accent-color: var(--mr-accent);
    --gdg-accent-light: var(--mr-accent-soft);
    border: 1px solid var(--mr-border-strong) !important;
    border-radius: 0.65rem !important;
    overflow: hidden;
    background-color: var(--mr-surface) !important;
    box-shadow: var(--mr-shadow);
}}

div[data-testid="stTable"],
.mr-table-wrap {{
    border: 1px solid var(--mr-border-strong) !important;
    border-radius: 0.65rem !important;
    overflow-x: auto;
    background-color: var(--mr-surface) !important;
    box-shadow: var(--mr-shadow);
    margin: 0.65rem 0 1.35rem 0;
}}

div[data-testid="stTable"] table,
.mr-data-table {{
    width: 100%;
    border-collapse: collapse;
    background-color: var(--mr-surface) !important;
    color: var(--mr-text) !important;
    font-size: 0.89rem;
}}

div[data-testid="stTable"] thead th,
.mr-data-table thead th {{
    text-align: left;
    padding: 0.78rem 1rem !important;
    background-color: var(--mr-table-header) !important;
    color: var(--mr-text) !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    letter-spacing: 0.01em;
    border-bottom: 1.5px solid var(--mr-border-strong) !important;
}}

div[data-testid="stTable"] thead th:not(:last-child),
.mr-data-table thead th:not(:last-child) {{
    border-right: 1px solid var(--mr-border-strong) !important;
}}

div[data-testid="stTable"] tbody td,
.mr-data-table tbody td {{
    padding: 0.78rem 1rem !important;
    color: var(--mr-text-secondary) !important;
    border-bottom: 1px solid var(--mr-border) !important;
    line-height: 1.55;
    vertical-align: top;
}}

div[data-testid="stTable"] tbody td:not(:last-child),
.mr-data-table tbody td:not(:last-child) {{
    border-right: 1px solid var(--mr-border) !important;
}}

div[data-testid="stTable"] tbody tr:nth-child(odd) td,
.mr-data-table tbody tr:nth-child(odd) td {{
    background-color: var(--mr-surface) !important;
}}

div[data-testid="stTable"] tbody tr:nth-child(even) td,
.mr-data-table tbody tr:nth-child(even) td {{
    background-color: var(--mr-table-stripe) !important;
}}

div[data-testid="stTable"] tbody tr:last-child td,
.mr-data-table tbody tr:last-child td {{
    border-bottom: none !important;
}}

.mr-data-table tbody td:first-child {{
    font-weight: 600;
    color: var(--mr-text) !important;
}}

.mr-data-table.is-entering tbody tr {{
    animation: mrRowEnter 320ms cubic-bezier(0.22, 1, 0.36, 1) both;
}}

.mr-data-table.is-entering tbody tr:nth-child(1) {{ animation-delay: 40ms; }}
.mr-data-table.is-entering tbody tr:nth-child(2) {{ animation-delay: 95ms; }}
.mr-data-table.is-entering tbody tr:nth-child(3) {{ animation-delay: 150ms; }}
.mr-data-table.is-entering tbody tr:nth-child(4) {{ animation-delay: 205ms; }}

/* Tabs: distinct active vs inactive states + bottom divider + panel reveal */
div[data-baseweb="tab-list"] {{
    gap: 0.35rem !important;
    border-bottom: 1.5px solid var(--mr-border-strong) !important;
    margin-bottom: 0.9rem !important;
    padding-bottom: 0 !important;
}}

button[data-baseweb="tab"] {{
    color: var(--mr-text-muted) !important;
    background-color: transparent !important;
    padding: 0.62rem 1rem !important;
    border-radius: 0.48rem 0.48rem 0 0 !important;
    border-bottom: 2.5px solid transparent !important;
    font-weight: 500 !important;
    transition: color 170ms ease, background-color 170ms ease, border-color 200ms ease !important;
}}

button[data-baseweb="tab"]:hover {{
    color: var(--mr-text) !important;
    background-color: var(--mr-surface-alt) !important;
}}

button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--mr-text) !important;
    background-color: var(--mr-surface) !important;
    border-bottom: 2.5px solid var(--mr-accent) !important;
    font-weight: 600 !important;
}}

div[data-baseweb="tab-highlight"] {{
    background-color: var(--mr-accent) !important;
    height: 2.5px !important;
    transition: transform 240ms cubic-bezier(0.22, 1, 0.36, 1), width 240ms cubic-bezier(0.22, 1, 0.36, 1) !important;
}}

div[data-baseweb="tab-border"] {{
    background-color: var(--mr-border-strong) !important;
}}

div[data-baseweb="tab-panel"] {{
    padding-top: 0.65rem !important;
    animation: mrTabEnter 260ms cubic-bezier(0.22, 1, 0.36, 1);
}}

div[data-testid="stProgress"] > div > div > div > div {{
    background-color: var(--mr-accent) !important;
}}

/* Landing page & dedicated authentication view */
.mr-landing-header-rule {{
    border-top: 1px solid var(--mr-border-strong);
    margin: 0.85rem 0 0.25rem 0;
}}

.mr-landing-hero {{
    display: grid;
    grid-template-columns: minmax(0, 1.38fr) minmax(0, 0.92fr);
    gap: 2.35rem;
    align-items: center;
    padding: 1.65rem 0 1.45rem 0;
}}

.mr-hero-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--mr-text-muted);
    margin: 0 0 0.6rem 0;
}}

.mr-hero-title {{
    margin: 0;
    font-size: clamp(1.9rem, 2.9vw, 2.55rem);
    font-weight: 600;
    line-height: 1.16;
    letter-spacing: -0.025em;
    color: var(--mr-text);
}}

.mr-hero-lead {{
    margin: 0.95rem 0 0 0;
    font-size: 1.03rem;
    line-height: 1.65;
    color: var(--mr-text-secondary);
    max-width: 58ch;
}}

.mr-hero-panel {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border-strong);
    border-radius: 0.75rem;
    padding: 1.3rem 1.4rem;
    box-shadow: var(--mr-shadow);
    transition: background-color 280ms ease, border-color 280ms ease;
}}

.mr-hero-panel-head {{
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--mr-text);
    padding-bottom: 0.72rem;
    margin-bottom: 0.8rem;
    border-bottom: 1px solid var(--mr-border);
}}

.mr-hero-panel-list {{
    display: flex;
    flex-direction: column;
    gap: 0.8rem;
}}

.mr-hero-panel-item {{
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
}}

.mr-hero-panel-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: var(--mr-accent);
    margin-top: 0.48rem;
    flex-shrink: 0;
}}

.mr-hero-panel-label {{
    font-size: 0.89rem;
    font-weight: 600;
    color: var(--mr-text);
    line-height: 1.35;
}}

.mr-hero-panel-note {{
    font-size: 0.83rem;
    color: var(--mr-text-muted);
    line-height: 1.48;
    margin-top: 0.14rem;
}}

.mr-pillars-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1.45rem;
    margin: 2rem 0 2.15rem 0;
}}

.mr-pillar-item {{
    padding-top: 0.95rem;
    border-top: 1.5px solid var(--mr-border-strong);
}}

.mr-pillar-head {{
    display: flex;
    align-items: center;
    gap: 0.48rem;
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--mr-text);
    margin-bottom: 0.4rem;
}}

.mr-pillar-desc {{
    font-size: 0.86rem;
    line-height: 1.55;
    color: var(--mr-text-secondary);
    margin: 0;
}}

.mr-safety-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1.75rem;
    padding: 1.35rem 1.5rem;
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border-strong);
    border-radius: 0.75rem;
    margin: 0.75rem 0 2.25rem 0;
    transition: background-color 280ms ease, border-color 280ms ease;
}}

.mr-safety-item:first-child {{
    padding-right: 1rem;
    border-right: 1px solid var(--mr-border-strong);
}}

@media (max-width: 640px) {{
    .mr-safety-item:first-child {{
        padding-right: 0;
        padding-bottom: 1rem;
        border-right: none;
        border-bottom: 1px solid var(--mr-border-strong);
    }}
}}

.mr-safety-item h4 {{
    margin: 0 0 0.4rem 0;
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--mr-text);
}}

.mr-safety-item p {{
    margin: 0;
    font-size: 0.88rem;
    line-height: 1.58;
    color: var(--mr-text-secondary);
}}

/* Six-step workflow with purposeful visual hierarchy */
.mr-wf-rail {{
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.75rem;
    position: relative;
    margin: 0.85rem 0 1.65rem 0;
    padding: 0.95rem 1.1rem;
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border-strong);
    border-radius: 0.72rem;
    box-shadow: var(--mr-shadow);
}}

.mr-wf-rail-node {{
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
    position: relative;
    padding-right: 0.65rem;
    border-right: 1px solid var(--mr-border);
}}

.mr-wf-rail-node:last-child {{
    border-right: none;
    padding-right: 0;
}}

.mr-wf-rail-node.is-entering {{
    animation: mrRowEnter 320ms cubic-bezier(0.22, 1, 0.36, 1) both;
    animation-delay: calc(var(--mr-idx, 0) * 45ms);
}}

.mr-wf-rail-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--mr-accent);
    font-weight: 500;
}}

.mr-wf-rail-name {{
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--mr-text);
    line-height: 1.25;
}}

.mr-wf-acts {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1.45rem;
    margin: 0.35rem 0 1.75rem 0;
}}

.mr-wf-act {{
    display: flex;
    flex-direction: column;
    gap: 0.85rem;
}}

.mr-wf-act-head {{
    padding-bottom: 0.65rem;
    border-bottom: 1px solid var(--mr-border-strong);
}}

.mr-wf-act-tag {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--mr-text-muted);
}}

.mr-wf-act-title {{
    display: flex;
    align-items: center;
    gap: 0.48rem;
    font-size: 1rem;
    font-weight: 600;
    color: var(--mr-text);
    margin-top: 0.18rem;
}}

.mr-wf-act-steps {{
    display: flex;
    flex-direction: column;
    gap: 0.95rem;
    padding-left: 0.9rem;
    border-left: 1.5px solid var(--mr-border);
}}

.mr-wf-step-row {{
    position: relative;
}}

.mr-wf-step-row::before {{
    content: "";
    position: absolute;
    left: -1.16rem;
    top: 0.42rem;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: var(--mr-accent);
    border: 2px solid var(--mr-bg);
}}

.mr-wf-step-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: var(--mr-text-muted);
}}

.mr-wf-step-title {{
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--mr-text);
    margin: 0.12rem 0 0.24rem 0;
}}

.mr-wf-step-desc {{
    margin: 0;
    font-size: 0.85rem;
    line-height: 1.52;
    color: var(--mr-text-secondary);
}}

.mr-problems-strip {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1.35rem;
    margin: 0.75rem 0 1.4rem 0;
}}

.mr-problem-item {{
    padding: 0.15rem 0 0.15rem 0.95rem;
    border-left: 2px solid var(--mr-border-strong);
}}

.mr-problem-title {{
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--mr-text);
    margin-bottom: 0.26rem;
}}

.mr-problem-desc {{
    margin: 0;
    font-size: 0.85rem;
    line-height: 1.5;
    color: var(--mr-text-secondary);
}}

.mr-cta-band {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.75rem;
    padding: 1.45rem 1.65rem;
    margin: 1.1rem 0 0.5rem 0;
    box-shadow: var(--mr-shadow);
}}

.mr-cta-title {{
    margin: 0;
    font-size: 1.18rem;
    font-weight: 600;
    color: var(--mr-text);
}}

.mr-cta-sub {{
    margin: 0.3rem 0 0 0;
    font-size: 0.9rem;
    color: var(--mr-text-secondary);
    line-height: 1.5;
}}

.mr-auth-header {{
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    gap: 0.55rem;
    margin: 0.75rem 0 1.1rem 0;
}}

.mr-auth-title {{
    margin: 0;
    font-size: 1.42rem;
    font-weight: 600;
    color: var(--mr-text);
}}

.mr-auth-sub {{
    margin: 0;
    font-size: 0.88rem;
    color: var(--mr-text-muted);
    max-width: 44ch;
    line-height: 1.48;
}}

.mr-signed-in-chip {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.82rem;
    color: var(--mr-text-secondary);
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 999px;
    padding: 0.28rem 0.72rem;
}}

.mr-signed-in-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: var(--mr-ok);
}}

@media (max-width: 1024px) {{
    .mr-landing-hero {{
        grid-template-columns: 1fr;
        gap: 1.35rem;
    }}
    .mr-pillars-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .mr-wf-rail {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
    .mr-wf-acts,
    .mr-problems-strip {{
        grid-template-columns: 1fr;
    }}
}}

@media (max-width: 640px) {{
    .mr-pillars-grid,
    .mr-safety-grid,
    .mr-wf-rail {{
        grid-template-columns: 1fr;
    }}
}}

/* Core reusable lab components */
.mr-page-header {{
    display: flex;
    align-items: flex-start;
    gap: 0.85rem;
    padding-bottom: 0.9rem;
    margin-bottom: 1.15rem;
    border-bottom: 1px solid var(--mr-border);
}}

.mr-page-icon {{
    width: 38px;
    height: 38px;
    border-radius: 0.55rem;
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    color: var(--mr-accent);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-top: 2px;
    flex-shrink: 0;
}}

.mr-page-title {{
    font-size: 1.48rem;
    font-weight: 600;
    color: var(--mr-text);
    margin: 0;
    line-height: 1.22;
}}

.mr-page-sub {{
    color: var(--mr-text-muted);
    font-size: 0.92rem;
    margin: 0.25rem 0 0 0;
    line-height: 1.48;
}}

.mr-section-title {{
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--mr-text);
    margin: 1.25rem 0 0.65rem 0;
}}

.mr-card {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.65rem;
    padding: 1rem 1.15rem;
    box-shadow: var(--mr-shadow);
    transition: border-color 150ms ease;
}}

.mr-card:hover {{
    border-color: var(--mr-border-strong);
}}

.mr-callout {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 3px solid var(--mr-accent);
    border-radius: 0.55rem;
    padding: 0.95rem 1.15rem;
    margin: 0.75rem 0;
    color: var(--mr-text);
}}

.mr-callout ul {{
    margin: 0.45rem 0 0 1.1rem;
    padding: 0;
}}

.mr-callout li {{
    color: var(--mr-text-secondary);
    margin-bottom: 0.3rem;
    font-size: 0.9rem;
}}

.mr-status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
    font-family: 'Inter', sans-serif;
}}

.mr-pill-ok {{ background-color: var(--mr-ok-soft); color: var(--mr-ok); border: 1px solid var(--mr-border); }}
.mr-pill-warn {{ background-color: var(--mr-warn-soft); color: var(--mr-warn); border: 1px solid var(--mr-border); }}
.mr-pill-err {{ background-color: var(--mr-danger-soft); color: var(--mr-danger); border: 1px solid var(--mr-border); }}
.mr-pill-info {{ background-color: var(--mr-info-soft); color: var(--mr-info); border: 1px solid var(--mr-border); }}

.mr-mono-chip {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: var(--mr-text-muted);
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    padding: 0.14rem 0.48rem;
    border-radius: 0.35rem;
}}

.mr-auth-banner {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.65rem;
    padding: 0.95rem 1.15rem;
    box-shadow: var(--mr-shadow);
    margin-bottom: 0.85rem;
}}

/* Legacy animated pipeline & walkthrough compatibility */
.mr-pipeline-wrap {{
    background-color: var(--mr-surface-alt);
    border-radius: 0.75rem;
    padding: 1.05rem 1rem;
    margin: 0.5rem 0 1.25rem 0;
}}

.mr-pipeline-track {{
    height: 2px;
    width: 100%;
    border-radius: 999px;
    margin-bottom: 0.95rem;
    background-color: var(--mr-border-strong);
}}

.mr-pipeline-grid {{
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.65rem;
}}

.mr-stage-card {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.58rem;
    padding: 0.85rem 0.82rem;
    transition: border-color 150ms ease;
}}

.mr-stage-card:hover {{
    border-color: var(--mr-border-strong);
}}

.mr-stage-card.is-complete {{
    border-color: var(--mr-border-strong);
}}

.mr-stage-card.is-active {{
    border-color: var(--mr-accent);
}}

.mr-stage-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.45rem;
}}

.mr-stage-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--mr-accent);
}}

.mr-stage-badge {{
    font-size: 0.7rem;
    font-weight: 500;
    padding: 0.1rem 0.44rem;
    border-radius: 999px;
    background-color: var(--mr-surface-alt);
    color: var(--mr-text-muted);
    border: 1px solid var(--mr-border);
}}

.is-complete .mr-stage-badge {{
    background-color: var(--mr-ok-soft);
    color: var(--mr-ok);
}}

.is-active .mr-stage-badge {{
    background-color: var(--mr-info-soft);
    color: var(--mr-info);
}}

.mr-stage-title {{
    display: flex;
    align-items: center;
    gap: 0.4rem;
    font-weight: 600;
    font-size: 0.92rem;
    color: var(--mr-text);
    margin-bottom: 0.3rem;
}}

.mr-stage-desc {{
    color: var(--mr-text-secondary);
    font-size: 0.82rem;
    line-height: 1.45;
}}

.mr-walk-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 0.5rem;
}}

.mr-walk-step {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.55rem;
    padding: 0.85rem 0.9rem;
}}

.mr-walk-label {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    color: var(--mr-text-muted);
    margin-bottom: 0.25rem;
}}

.mr-walk-val {{
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--mr-text);
    margin-bottom: 0.25rem;
}}

.mr-walk-note {{
    font-size: 0.82rem;
    color: var(--mr-text-secondary);
    line-height: 1.45;
}}

@media (max-width: 1024px) {{
    .mr-pipeline-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (max-width: 900px) {{
    .mr-walk-grid {{
        grid-template-columns: 1fr;
    }}
}}

@media (max-width: 580px) {{
    .mr-pipeline-grid {{
        grid-template-columns: 1fr;
    }}
}}

/* Baseline Model, Splits & Generalization (open surface groups, quiet cards) */
.mr-bm-section {{
    display: flex;
    flex-direction: column;
    gap: 1.15rem;
    margin: 0.85rem 0 1.4rem 0;
}}

.mr-bm-group {{
    background-color: var(--mr-surface-alt);
    border-radius: 0.72rem;
    padding: 1rem 1.1rem 1.1rem 1.1rem;
}}

.mr-bm-group-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.8rem;
}}

.mr-bm-group-title {{
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--mr-text);
}}

.mr-bm-group-meta {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 500;
    color: var(--mr-text-secondary);
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
}}

.mr-bm-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.85rem;
}}

.mr-bm-card {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.62rem;
    padding: 1rem 1.05rem;
    box-shadow: var(--mr-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.42rem;
}}

.mr-bm-label {{
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--mr-text-muted);
}}

.mr-bm-value-row {{
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.45rem;
}}

.mr-bm-value {{
    font-size: clamp(1.08rem, 1.3vw, 1.32rem);
    font-weight: 600;
    color: var(--mr-text);
    font-variant-numeric: tabular-nums;
    line-height: 1.25;
}}

.mr-bm-unit {{
    font-size: 0.84rem;
    font-weight: 500;
    color: var(--mr-text-muted);
}}

.mr-bm-pill {{
    display: inline-flex;
    align-items: center;
    font-size: 0.77rem;
    font-weight: 500;
    color: var(--mr-accent);
    background-color: var(--mr-accent-soft);
    border: 1px solid var(--mr-border);
    padding: 0.12rem 0.52rem;
    border-radius: 999px;
    white-space: nowrap;
    flex-shrink: 0;
}}

.mr-bm-desc {{
    margin: 0.15rem 0 0 0;
    font-size: 0.85rem;
    line-height: 1.5;
    color: var(--mr-text-secondary);
}}

.mr-frozen-banner {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 3px solid var(--mr-accent);
    border-radius: 0.62rem;
    padding: 0.82rem 1.05rem;
    margin: 0.4rem 0 1.05rem 0;
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
}}

.mr-frozen-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}}

.mr-frozen-title {{
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--mr-text);
}}

.mr-frozen-badge {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    font-weight: 500;
    color: var(--mr-text-secondary);
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    padding: 0.12rem 0.52rem;
    border-radius: 999px;
}}

.mr-frozen-desc {{
    margin: 0;
    font-size: 0.85rem;
    line-height: 1.5;
    color: var(--mr-text-secondary);
}}

.mr-split-wrap {{
    background-color: var(--mr-surface-alt);
    border-radius: 0.72rem;
    padding: 1rem 1.1rem 1.1rem 1.1rem;
    margin: 0.45rem 0 1.25rem 0;
}}

.mr-split-bar {{
    display: flex;
    width: 100%;
    height: 10px;
    border-radius: 999px;
    overflow: hidden;
    background-color: var(--mr-border);
    margin: 0.25rem 0 0.65rem 0;
}}

.mr-split-seg-train {{ background-color: var(--mr-accent); }}
.mr-split-seg-val {{ background-color: var(--mr-info); }}
.mr-split-seg-test {{ background-color: var(--mr-warn); }}

.mr-split-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.95rem;
    font-size: 0.82rem;
    color: var(--mr-text-secondary);
    margin-bottom: 0.85rem;
}}

.mr-split-legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
}}

.mr-split-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}}

.mr-split-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.85rem;
}}

.mr-split-card {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.6rem;
    padding: 0.9rem 1rem;
    box-shadow: var(--mr-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.32rem;
}}

.mr-split-card-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.4rem;
}}

.mr-split-card-title {{
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--mr-text);
}}

.mr-split-pct {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--mr-accent);
    background-color: var(--mr-accent-soft);
    border: 1px solid var(--mr-border);
    padding: 0.1rem 0.48rem;
    border-radius: 999px;
    white-space: nowrap;
    flex-shrink: 0;
}}

.mr-split-card.is-val .mr-split-pct {{
    color: var(--mr-info);
    background-color: var(--mr-info-soft);
}}

.mr-split-card.is-test .mr-split-pct {{
    color: var(--mr-warn);
    background-color: var(--mr-warn-soft);
}}

.mr-split-rows {{
    font-size: 1.2rem;
    font-weight: 600;
    color: var(--mr-text);
    font-variant-numeric: tabular-nums;
}}

.mr-split-meta {{
    font-size: 0.78rem;
    color: var(--mr-text-muted);
}}

.mr-gen-wrap {{
    background-color: var(--mr-surface-alt);
    border-radius: 0.72rem;
    padding: 1rem 1.1rem 1.1rem 1.1rem;
    margin: 0.5rem 0 1.25rem 0;
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
}}

.mr-gen-table-wrap {{
    overflow-x: auto;
    border-radius: 0.65rem;
    border: 1px solid var(--mr-border-strong);
    background-color: var(--mr-surface);
    box-shadow: var(--mr-shadow);
}}

.mr-gen-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.87rem;
}}

.mr-gen-table th {{
    text-align: left;
    padding: 0.72rem 0.92rem;
    background-color: var(--mr-table-header);
    color: var(--mr-text);
    font-weight: 600;
    border-bottom: 1.5px solid var(--mr-border-strong);
}}

.mr-gen-table th:not(:first-child),
.mr-gen-table td:not(:first-child) {{
    text-align: right;
}}

.mr-gen-table th:not(:last-child),
.mr-gen-table td:not(:last-child) {{
    border-right: 1px solid var(--mr-border);
}}

.mr-gen-table td {{
    padding: 0.68rem 0.92rem;
    color: var(--mr-text-secondary);
    border-bottom: 1px solid var(--mr-border);
    font-variant-numeric: tabular-nums;
}}

.mr-gen-table tbody tr:nth-child(odd) td {{
    background-color: var(--mr-surface);
}}

.mr-gen-table tbody tr:nth-child(even) td {{
    background-color: var(--mr-table-stripe);
}}

.mr-gen-table tbody tr:last-child td {{
    border-bottom: none;
}}

.mr-gen-table td:first-child {{
    font-weight: 600;
    color: var(--mr-text);
}}

.mr-gen-gaps {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.85rem;
}}

.mr-gen-gap-card {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.6rem;
    padding: 0.85rem 0.95rem;
    box-shadow: var(--mr-shadow);
}}

.mr-gen-indicator {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 3px solid var(--mr-ok);
    border-radius: 0.58rem;
    padding: 0.88rem 1rem;
}}

.mr-gen-indicator.is-warn {{
    border-left-color: var(--mr-warn);
}}

.mr-gen-indicator.is-info {{
    border-left-color: var(--mr-info);
}}

.mr-gen-pill {{
    display: inline-flex;
    align-items: center;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    margin-bottom: 0.4rem;
    color: var(--mr-ok);
    background-color: var(--mr-ok-soft);
    border: 1px solid var(--mr-border);
}}

.mr-gen-indicator.is-warn .mr-gen-pill {{
    color: var(--mr-warn);
    background-color: var(--mr-warn-soft);
}}

.mr-gen-indicator.is-info .mr-gen-pill {{
    color: var(--mr-info);
    background-color: var(--mr-info-soft);
}}

.mr-gen-note {{
    margin: 0.38rem 0 0 0;
    font-size: 0.8rem;
    color: var(--mr-text-muted);
}}

.mr-chart-note, .mr-residual-note {{
    border-left: 2px solid var(--mr-border-strong);
    padding: 0.35rem 0 0.35rem 0.8rem;
    margin: 0.15rem 0 0.9rem 0;
    font-size: 0.86rem;
    line-height: 1.5;
    color: var(--mr-text-secondary);
}}

.mr-chart-note strong, .mr-residual-note strong {{
    color: var(--mr-text);
}}

.mr-chart-insights {{
    margin: 0.45rem 0 0 1.1rem;
    padding: 0;
}}

.mr-chart-insights li {{
    margin-bottom: 0.3rem;
    color: var(--mr-text-secondary);
}}

.mr-chart-insights li:last-child {{
    margin-bottom: 0;
}}

/* Profile Dataset Library & Saved Reports */
.mr-profile-head-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding: 0.85rem 1.05rem;
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.68rem;
    margin-bottom: 1.25rem;
}}

.mr-profile-ident {{
    display: flex;
    flex-direction: column;
    gap: 0.16rem;
}}

.mr-profile-ident-name {{
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--mr-text);
}}

.mr-profile-ident-meta {{
    font-size: 0.83rem;
    color: var(--mr-text-muted);
}}

.mr-ds-library-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding-bottom: 0.55rem;
    margin-bottom: 0.35rem;
    border-bottom: 1px solid var(--mr-border-strong);
}}

.mr-ds-library-title {{
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 1.08rem;
    font-weight: 600;
    color: var(--mr-text);
}}

.mr-ds-library-sub {{
    font-size: 0.83rem;
    color: var(--mr-text-muted);
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_ds_entry_"] {{
    position: relative !important;
    gap: 0 !important;
    margin: 0 !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_ds_entry_"] > div[data-testid="stElementContainer"]:first-child {{
    margin: 0 !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_ds_entry_"] > div[data-testid="stElementContainer"]:has(button) {{
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 4 !important;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_ds_entry_"] [data-testid="stButton"],
div[data-testid="stVerticalBlock"][class*="st-key-mr_ds_entry_"] [data-testid="stButton"] button {{
    width: 100% !important;
    height: 100% !important;
    min-height: 100% !important;
    opacity: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    border: none !important;
    cursor: pointer !important;
}}

.mr-ds-entry {{
    position: relative;
    display: flex;
    align-items: flex-start;
    gap: 0.95rem;
    padding: 0.95rem 1.05rem;
    border-bottom: 1px solid var(--mr-border);
    border-left: 3px solid transparent;
    border-radius: 0.45rem;
    transition: background-color 160ms ease, border-color 180ms ease;
}}

.mr-ds-entry.is-entering {{
    animation: mrStaggerEnter 260ms cubic-bezier(0.22, 1, 0.36, 1) both;
    animation-delay: calc(var(--mr-idx, 0) * 45ms);
}}

.mr-ds-entry.is-selected {{
    background-color: var(--mr-surface);
    border-color: var(--mr-border);
    border-left-color: var(--mr-accent);
    box-shadow: var(--mr-shadow);
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_ds_entry_"]:has(button:hover) .mr-ds-entry {{
    background-color: var(--mr-surface-alt);
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_ds_entry_"]:has(button:hover) .mr-ds-entry.is-selected {{
    background-color: var(--mr-surface);
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_ds_entry_"]:has(button:focus-visible) .mr-ds-entry {{
    outline: 2px solid var(--mr-accent);
    outline-offset: 2px;
}}

.mr-ds-icon {{
    width: 36px;
    height: 36px;
    border-radius: 0.5rem;
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    color: var(--mr-text-secondary);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 0.1rem;
    transition: color 160ms ease, background-color 160ms ease;
}}

.mr-ds-entry.is-selected .mr-ds-icon {{
    background-color: var(--mr-accent-soft);
    color: var(--mr-accent);
}}

.mr-ds-body {{
    flex: 1 1 auto;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 0.42rem;
}}

.mr-ds-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.45rem 0.85rem;
}}

.mr-ds-name {{
    font-size: 1.04rem;
    font-weight: 600;
    color: var(--mr-text);
    line-height: 1.3;
    overflow-wrap: anywhere;
}}

.mr-ds-action {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--mr-text-muted);
    flex-shrink: 0;
}}

.mr-ds-entry.is-selected .mr-ds-action {{
    color: var(--mr-accent);
    font-weight: 600;
}}

.mr-ds-meta {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.4rem 0.65rem;
    font-size: 0.82rem;
    color: var(--mr-text-secondary);
}}

.mr-ds-date {{
    color: var(--mr-text-muted);
    font-variant-numeric: tabular-nums;
}}

.mr-ds-sep {{
    color: var(--mr-border-strong);
    user-select: none;
}}

.mr-ds-chip {{
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    font-size: 0.77rem;
    font-weight: 500;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    border: 1px solid var(--mr-border);
    background-color: var(--mr-surface);
    color: var(--mr-text-secondary);
    line-height: 1.3;
}}

.mr-ds-chip.is-ok {{
    background-color: var(--mr-ok-soft);
    color: var(--mr-ok);
}}

.mr-ds-chip.is-warn {{
    background-color: var(--mr-warn-soft);
    color: var(--mr-warn);
}}

.mr-ds-chip.is-info {{
    background-color: var(--mr-info-soft);
    color: var(--mr-info);
}}

.mr-ds-chip-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: currentColor;
    flex-shrink: 0;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_detail_panel"] {{
    margin-top: 0.25rem;
}}

div[data-testid="stVerticalBlock"][class*="st-key-mr_detail_panel"]:has(.mr-detail-enter-marker) {{
    animation: mrDetailReveal 260ms cubic-bezier(0.22, 1, 0.36, 1) both;
}}

@media (max-width: 640px) {{
    .mr-ds-entry {{
        padding: 0.85rem 0.78rem;
        gap: 0.7rem;
    }}
    .mr-ds-icon {{
        width: 32px;
        height: 32px;
    }}
}}

.mr-profile-meta-row {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.58rem;
    padding: 0.55rem 0.88rem;
    min-height: 2.55rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}}

.mr-profile-date {{
    font-size: 0.84rem;
    color: var(--mr-text-secondary);
}}

.mr-profile-pills {{
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.42rem;
}}

.mr-detail-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.85rem;
    margin: 0.45rem 0 1rem 0;
}}

.mr-detail-card {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.62rem;
    padding: 0.9rem 1rem;
    box-shadow: var(--mr-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
}}

.mr-detail-card .mr-bm-value {{
    white-space: normal;
    overflow-wrap: anywhere;
    font-size: clamp(1rem, 1.18vw, 1.2rem);
}}

.mr-detail-val {{
    background-color: var(--mr-surface-alt);
    border-left: 3px solid var(--mr-ok);
    border-radius: 0.6rem;
    padding: 0.88rem 1.05rem;
    margin-bottom: 1rem;
}}

.mr-report-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.85rem;
    margin: 0.55rem 0 1.05rem 0;
}}

.mr-report-card {{
    min-width: 0;
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.62rem;
    padding: 0.95rem 1.05rem;
    box-shadow: var(--mr-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
}}

.mr-report-card-ok {{ border-top: 2px solid var(--mr-ok); }}
.mr-report-card-warn {{ border-top: 2px solid var(--mr-warn); }}
.mr-report-card-err {{ border-top: 2px solid var(--mr-danger); }}
.mr-report-card-info {{ border-top: 2px solid var(--mr-info); }}

.mr-report-value {{
    font-size: clamp(1.02rem, 1.2vw, 1.22rem);
    font-weight: 600;
    color: var(--mr-text);
    line-height: 1.3;
    white-space: normal;
    overflow-wrap: break-word;
    font-variant-numeric: tabular-nums;
}}

.mr-report-outcome-wrap {{
    display: flex;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 0.35rem;
}}

.mr-report-outcome-wrap .mr-status-pill {{
    white-space: normal;
    overflow-wrap: break-word;
    line-height: 1.35;
    padding: 0.24rem 0.62rem;
    font-size: 0.86rem;
    border-radius: 0.48rem;
}}

.mr-report-mae-rows {{
    display: flex;
    flex-direction: column;
    gap: 0.34rem;
}}

.mr-report-mae-row {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.25rem 0.55rem;
    padding: 0.3rem 0.55rem;
    background-color: var(--mr-surface-alt);
    border-radius: 0.42rem;
}}

.mr-report-mae-tag {{
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--mr-text-secondary);
}}

.mr-report-mae-val {{
    font-size: 1rem;
    font-weight: 600;
    color: var(--mr-text);
    font-variant-numeric: tabular-nums;
}}

/* Dataset Details 6-step walkthrough */
.mr-wf-overview {{
    background-color: var(--mr-surface-alt);
    border-radius: 0.72rem;
    padding: 0.9rem 1rem;
    margin: 0.55rem 0 1.2rem 0;
}}

.mr-wf-overview-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.65rem;
}}

.mr-wf-overview-title {{
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--mr-text);
}}

.mr-wf-pills {{
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.55rem;
}}

.mr-wf-pill {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.55rem;
    padding: 0.55rem 0.68rem;
    display: flex;
    flex-direction: column;
    gap: 0.18rem;
}}

.mr-wf-pill.is-ok {{ border-left: 3px solid var(--mr-ok); }}
.mr-wf-pill.is-warn {{ border-left: 3px solid var(--mr-warn); }}
.mr-wf-pill.is-info {{ border-left: 3px solid var(--mr-info); }}
.mr-wf-pill.is-err {{ border-left: 3px solid var(--mr-danger); }}

.mr-wf-pill-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.3rem;
    flex-wrap: wrap;
}}

.mr-wf-pill-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    font-weight: 500;
    color: var(--mr-accent);
}}

.mr-wf-pill-state {{
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--mr-text-secondary);
}}

.mr-wf-pill.is-ok .mr-wf-pill-state {{ color: var(--mr-ok); }}
.mr-wf-pill.is-warn .mr-wf-pill-state {{ color: var(--mr-warn); }}
.mr-wf-pill.is-info .mr-wf-pill-state {{ color: var(--mr-info); }}
.mr-wf-pill.is-err .mr-wf-pill-state {{ color: var(--mr-danger); }}

.mr-wf-pill-label {{
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--mr-text);
    line-height: 1.25;
}}

.mr-step-header {{
    padding: 0.25rem 0 0.7rem 0.95rem;
    border-left: 3px solid var(--mr-accent);
    border-bottom: 1px solid var(--mr-border);
    margin: 1.35rem 0 0.85rem 0;
}}

.mr-step-header.is-pending {{ border-left-color: var(--mr-border-strong); }}
.mr-step-header.is-warn {{ border-left-color: var(--mr-warn); }}
.mr-step-header.is-err {{ border-left-color: var(--mr-danger); }}

.mr-step-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}}

.mr-step-title-wrap {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.55rem;
}}

.mr-step-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--mr-accent);
    background-color: var(--mr-accent-soft);
    border: 1px solid var(--mr-border);
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
}}

.mr-step-title {{
    font-size: 1.12rem;
    font-weight: 600;
    color: var(--mr-text);
    margin: 0;
    line-height: 1.25;
}}

.mr-step-sub {{
    margin: 0.35rem 0 0 0;
    font-size: 0.88rem;
    color: var(--mr-text-secondary);
    line-height: 1.48;
}}

.mr-narr-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.25rem 0 0.95rem 0;
}}

.mr-narr-card {{
    min-width: 0;
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.58rem;
    padding: 0.82rem 0.92rem;
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
}}

.mr-narr-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--mr-accent);
}}

.mr-narr-text {{
    margin: 0;
    font-size: 0.86rem;
    line-height: 1.5;
    color: var(--mr-text-secondary);
    overflow-wrap: break-word;
}}

.mr-narr-text strong {{
    color: var(--mr-text);
}}

.mr-kv-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.78rem;
    margin: 0.45rem 0 0.95rem 0;
}}

.mr-kv-card {{
    min-width: 0;
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.58rem;
    padding: 0.85rem 0.95rem;
    box-shadow: var(--mr-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.28rem;
}}

.mr-kv-card.is-warn {{ border-top: 2px solid var(--mr-warn); }}
.mr-kv-card.is-err {{ border-top: 2px solid var(--mr-danger); }}
.mr-kv-card.is-info {{ border-top: 2px solid var(--mr-info); }}

.mr-kv-val {{
    font-size: 1.12rem;
    font-weight: 600;
    color: var(--mr-text);
    line-height: 1.3;
    overflow-wrap: anywhere;
    font-variant-numeric: tabular-nums;
}}

.mr-explain-panel {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 3px solid var(--mr-accent);
    border-radius: 0.6rem;
    padding: 0.92rem 1.08rem;
    margin: 0.55rem 0 0.95rem 0;
}}

.mr-explain-panel.is-warn {{
    border-left-color: var(--mr-warn);
    background-color: var(--mr-surface-alt);
}}

.mr-explain-panel.is-err {{
    border-left-color: var(--mr-danger);
    background-color: var(--mr-surface-alt);
}}

.mr-explain-panel.is-info {{
    border-left-color: var(--mr-info);
}}

.mr-explain-title {{
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--mr-text);
    margin: 0 0 0.35rem 0;
}}

.mr-explain-body {{
    margin: 0;
    font-size: 0.87rem;
    line-height: 1.54;
    color: var(--mr-text-secondary);
}}

.mr-explain-list {{
    margin: 0.42rem 0 0 1.15rem;
    padding: 0;
}}

.mr-explain-list li {{
    margin-bottom: 0.34rem;
    font-size: 0.86rem;
    line-height: 1.5;
    color: var(--mr-text-secondary);
}}

.mr-explain-list li:last-child {{
    margin-bottom: 0;
}}

div[data-testid="stElementContainer"]:has(iframe[title="csv-picker-helper"]),
div[data-testid="stElementContainer"]:has(iframe[title="session-cookie-helper"]) {{
    display: none !important;
}}

.mr-recovery-scale {{
    margin: 0.6rem 0 2.5rem;
    position: relative;
    background: var(--mr-border);
    height: 0.85rem;
    border-radius: 999px;
}}

.mr-recovery-fill {{
    height: 100%;
    border-radius: inherit;
    background: linear-gradient(to right, var(--mr-accent) var(--baseline), var(--mr-info) var(--baseline));
}}

.mr-recovery-mark {{
    position: absolute;
    left: var(--baseline);
    top: -0.25rem;
    height: 1.35rem;
    border-left: 2px solid var(--mr-text);
}}

.mr-recovery-mark span {{
    position: absolute;
    top: 1.55rem;
    right: 0;
    white-space: nowrap !important;
    font-size: 0.82rem;
    color: var(--mr-text-secondary);
}}

[class^="mr-"], .mr-gen-table td, .mr-gen-table th, [class^="mr-"] code,
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div,
[data-testid="stMetricLabel"] p, .stButton button p, [data-baseweb="select"] [title] {{
    white-space: normal !important;
    overflow-wrap: anywhere;
    text-overflow: clip !important;
    min-width: 0;
}}

[data-testid="stMetricValue"] {{
    font-size: 1.32rem !important;
    line-height: 1.35;
}}

@media (max-width: 1120px) {{
    .mr-wf-pills {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
    .mr-narr-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (max-width: 760px) {{
    .mr-bm-grid, .mr-split-grid, .mr-gen-gaps, .mr-report-grid, .mr-detail-grid, .mr-kv-grid, .mr-narr-grid {{
        grid-template-columns: 1fr;
    }}
    .mr-wf-pills {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }}
}}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, icon_name: str) -> None:
    st.markdown(
        f"""
<div class="mr-page-header">
<div class="mr-page-icon">{svg_icon(icon_name, size=20)}</div>
<div>
<div class="mr-page-title">{title}</div>
<p class="mr-page-sub">{subtitle}</p>
</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str, icon_name: str) -> None:
    st.markdown(
        f'<div class="mr-section-title">{svg_icon(icon_name, size=17)}<span>{title}</span></div>',
        unsafe_allow_html=True,
    )


def build_profile_dataset_entry_html(
    *,
    file_name: str,
    uploaded_at: str | None,
    validation_status: str | None,
    has_baseline: bool,
    experiment_count: int | None,
    is_selected: bool = False,
    index: int = 0,
    animate_enter: bool = False,
) -> str:
    """Build a cohesive selectable Profile dataset library entry from real saved metadata."""
    safe_name = html.escape(str(file_name or "Untitled dataset.csv").strip() or "Untitled dataset.csv")
    raw_date = str(uploaded_at or "").strip()
    date_txt = readable_date(raw_date) if raw_date else "Date unavailable"
    if date_txt == "Date unavailable":
        date_display = "Upload date unavailable"
    else:
        date_display = f"Uploaded {html.escape(date_txt)}"

    raw_val = str(validation_status or "").strip()
    if raw_val:
        val_label = html.escape(plain(raw_val) if "_" in raw_val else raw_val.title())
        val_cls = "is-ok" if raw_val.casefold() in ("validated", "valid", "passed", "ok") else "is-warn"
    else:
        val_label = "Validation pending"
        val_cls = "is-warn"

    if has_baseline:
        base_label = "Saved baseline ready"
        base_cls = "is-ok"
    else:
        base_label = "Baseline not trained"
        base_cls = "is-warn"

    if experiment_count is None:
        exp_label = "Experiments unavailable"
        exp_cls = ""
    else:
        cnt = max(int(experiment_count), 0)
        if cnt > 0:
            exp_label = f"{cnt} experiment{'s' if cnt != 1 else ''}"
            exp_cls = "is-info"
        else:
            exp_label = "No experiments yet"
            exp_cls = ""

    entry_classes = ["mr-ds-entry"]
    if is_selected:
        entry_classes.append("is-selected")
    if animate_enter:
        entry_classes.append("is-entering")

    action_html = (
        '<span class="mr-ds-action">Viewing workflow</span>'
        if is_selected
        else f'<span class="mr-ds-action">Open workflow {svg_icon("arrow-right", size=14)}</span>'
    )
    stagger_idx = min(max(int(index), 0), 6)

    return (
        f'<div class="{" ".join(entry_classes)}" style="--mr-idx:{stagger_idx};">'
        f'<div class="mr-ds-icon">{svg_icon("file", size=18)}</div>'
        '<div class="mr-ds-body">'
        '<div class="mr-ds-head">'
        f'<span class="mr-ds-name">{safe_name}</span>'
        f'{action_html}'
        "</div>"
        '<div class="mr-ds-meta">'
        f'<span class="mr-ds-date">{date_display}</span>'
        '<span class="mr-ds-sep" aria-hidden="true">·</span>'
        f'<span class="mr-ds-chip {val_cls}"><span class="mr-ds-chip-dot"></span>{val_label}</span>'
        f'<span class="mr-ds-chip {base_cls}"><span class="mr-ds-chip-dot"></span>{base_label}</span>'
        f'<span class="mr-ds-chip {exp_cls}">{exp_label}</span>'
        "</div>"
        "</div>"
        "</div>"
    )


def build_profile_dataset_meta_html(
    uploaded_at: str,
    validation_status: str = "Validated",
    has_baseline: bool = False,
    experiment_count: int | None = None,
) -> str:
    """Build compact Profile list metadata (upload date + validation/baseline/experiment badges only)."""
    date_txt = readable_date(uploaded_at)
    val_label = html.escape(str(validation_status or "Validated").strip().title())
    if has_baseline:
        base_pill = '<span class="mr-status-pill mr-pill-ok">Saved model</span>'
    else:
        base_pill = '<span class="mr-status-pill mr-pill-warn">Model not trained</span>'
    exp_pill = ""
    if experiment_count is not None:
        cnt = int(experiment_count)
        if cnt > 0:
            exp_pill = f'<span class="mr-status-pill mr-pill-info">{cnt} Experiment{"s" if cnt != 1 else ""}</span>'
        else:
            exp_pill = '<span class="mr-status-pill mr-pill-warn">Experiments Pending</span>'
    return (
        '<div class="mr-profile-meta-row">'
        f'<span class="mr-profile-date">Uploaded: <strong>{date_txt or "Unknown"}</strong></span>'
        '<span class="mr-profile-pills">'
        f'<span class="mr-status-pill mr-pill-ok">{val_label}</span>'
        f'{base_pill}'
        f'{exp_pill}'
        "</span>"
        "</div>"
    )


def build_dataset_detail_summary_html(
    record: dict[str, Any],
    clean_df: pd.DataFrame,
    schema: Any,
    validation_info: dict[str, Any],
    split_metadata: dict[str, Any],
    has_baseline: bool,
) -> str:
    """Build full Dataset Profile summary cards & validation details for the dedicated detail page."""
    safe_file = html.escape(str(record.get("file_name") or "dataset.csv"))
    uploaded_str = readable_date(record.get("uploaded_at"))
    analyzed_str = readable_date(record.get("last_analyzed_at"))

    n_rows = int(clean_df.shape[0])
    n_cols = int(clean_df.shape[1])
    total_cells = max(n_rows * n_cols, 1)
    missing_cells = int(clean_df.isna().sum().sum())
    missing_pct = 100.0 * missing_cells / total_cells
    cols_with_missing = int((clean_df.isna().sum() > 0).sum())

    target_col = html.escape(str(getattr(schema, "target_column", record.get("target_column", ""))))
    target_unit = html.escape(str(getattr(schema, "target_unit", "units") or "units"))
    date_col_raw = getattr(schema, "date_column", record.get("date_column"))
    date_col = html.escape(str(date_col_raw)) if date_col_raw else "None (rows grouped at random)"


    saved_val = dict(record.get("validation_summary") or {})
    val_status = html.escape(str(saved_val.get("status") or "validated").title())
    validated_at = readable_date(saved_val.get("validated_at") or record.get("uploaded_at"))
    warnings_list = list(saved_val.get("warnings") or validation_info.get("warnings") or [])
    if warnings_list:
        warn_html = (
            '<ul class="mr-chart-insights">'
            + "".join(f"<li>{html.escape(warning_text(w))}</li>" for w in warnings_list)
            + "</ul>"
        )
    else:
        warn_html = (
            '<p class="mr-bm-desc">The file passed the checks and is ready to use.</p>'
        )

    baseline_pill = (
        '<span class="mr-status-pill mr-pill-ok">Saved model ready</span>'
        if has_baseline
        else '<span class="mr-status-pill mr-pill-warn">Model not trained yet</span>'
    )

    cards = [
        (
            "Original Dataset Summary",
            safe_file,
            f"Uploaded: {uploaded_str}<br>Last used: {analyzed_str}",
        ),
        (
            "Rows, Columns & Missing Values",
            f"{n_rows:,} rows · {n_cols} columns",
            f"Missing cells: <strong>{missing_cells:,}</strong> ({missing_pct:,.2f}% across {cols_with_missing} columns). Original CSV preserved.",
        ),
        (
            "What to predict",
            f"Predict <code>{target_col}</code>",
            f"Unit: <code>{target_unit}</code> · Date column: <code>{date_col}</code>",
        ),
    ]
    cards_html = "".join(
        f'<div class="mr-detail-card">'
        f'<div class="mr-bm-label">{title}</div>'
        f'<div class="mr-bm-value">{val}</div>'
        f'<p class="mr-bm-desc">{desc}</p>'
        f"</div>"
        for title, val, desc in cards
    )

    return (
        f'<div class="mr-detail-grid">{cards_html}</div>'
        '<div class="mr-detail-val">'
        '<div class="mr-bm-group-head">'
        '<span class="mr-bm-group-title">Validation Results & Readiness</span>'
        '<span class="mr-profile-pills">'
        f'<span class="mr-status-pill mr-pill-ok">{val_status}{f" · {validated_at}" if validated_at else ""}</span>'
        f'{baseline_pill}'
        "</span>"
        "</div>"
        f"{warn_html}"
        "</div>"
    )


def render_dataset_detail_summary(
    record: dict[str, Any],
    clean_df: pd.DataFrame,
    schema: Any,
    validation_info: dict[str, Any],
    split_metadata: dict[str, Any],
    has_baseline: bool,
) -> None:
    """Render the Dataset Profile detail metadata cards and validation results box."""
    st.markdown(
        build_dataset_detail_summary_html(
            record,
            clean_df,
            schema,
            validation_info,
            split_metadata,
            has_baseline,
        ),
        unsafe_allow_html=True,
    )


_SAVED_SCENARIO_LABELS: dict[str, str] = {
    "clean": "Clean (No Incident)",
    "missing_values": "Missing Values",
    "unit_mismatch": "Wrong units",
    "numeric_spikes": "Extreme numbers",
}

_SAVED_OUTCOME_DETAILS: dict[str, tuple[str, str, str, str]] = {
    "recommended_recovery": (
        "Repair suggested",
        "mr-pill-ok",
        "mr-report-card-ok",
        "Compare the average errors to see whether it helped.",
    ),
    "no_repair_needed": (
        "No Repair Needed",
        "mr-pill-info",
        "mr-report-card-info",
        "The checks found no need for a fix.",
    ),
    "manual_review_required": (
        "Manual Review Required",
        "mr-pill-warn",
        "mr-report-card-warn",
        "Human inspection required before applying a fix.",
    ),
    "rejected_harmful_or_no_gain": (
        "No safe repair selected",
        "mr-pill-err",
        "mr-report-card-err",
        "Tested repair candidates did not safely improve error.",
    ),
    "unlabelled_diagnostics_only": (
        "Data checks only",
        "mr-pill-info",
        "mr-report-card-info",
        "No actual answers were available to measure error.",
    ),
}


def build_saved_run_metrics_html(run_record: dict[str, Any]) -> str:
    """Build responsive, non-truncating HTML metric cards for Inspect Saved Run Report."""
    cs = run_record.get("summary") or {}

    raw_scenario = str(cs.get("scenario") or "unknown").strip()
    scenario_label = _SAVED_SCENARIO_LABELS.get(
        raw_scenario,
        raw_scenario.replace("_", " ").strip().title() or "Unknown",
    )
    target_feature = cs.get("target_feature")
    severity_label = str(cs.get("severity_label") or "").strip()
    split_name = str(run_record.get("evaluation_split") or "").strip()


    scenario_meta_parts: list[str] = []
    if target_feature:
        scenario_meta_parts.append(f"Column: <code>{html.escape(str(target_feature))}</code>")
    if severity_label and severity_label != "none":
        scenario_meta_parts.append(f"Severity: <strong>{html.escape(severity_label)}</strong>")
    if split_name:
        scenario_meta_parts.append(f"Rows: <strong>{html.escape(display_batch_label(split_name))}</strong>")

    scenario_desc = " · ".join(scenario_meta_parts) or "Simulated incident configuration."

    raw_outcome = str(cs.get("recommendation_outcome") or "unknown").strip()
    outcome_label, pill_cls, card_accent_cls, outcome_note = _SAVED_OUTCOME_DETAILS.get(
        raw_outcome,
        (
            raw_outcome.replace("_", " ").strip().title() or "Unknown",
            "mr-pill-info",
            "mr-report-card-info",
            "Saved evaluation recommendation status.",
        ),
    )
    scope = saved_recovery_scope(run_record)
    if scope["review"] and scope["repaired"]:
        outcome_label, pill_cls, card_accent_cls = scope["outcome"], "mr-pill-warn", "mr-report-card-warn"
        outcome_note = "The repair covered only part of the findings."
    rec_id = cs.get("recommended_candidate_id")
    if rec_id and str(rec_id) not in ("no_repair_needed", "manual_review_required"):
        outcome_desc = f"{outcome_note} Option: <code>{html.escape(plain(rec_id))}</code>."
    else:
        outcome_desc = outcome_note

    clean_mae = cs.get("clean_mae")
    corrupted_mae = cs.get("corrupted_mae")
    if clean_mae is not None and corrupted_mae is not None:
        clean_val = float(clean_mae)
        corrupted_val = float(corrupted_mae)
        delta_val = corrupted_val - clean_val
        mae_body_html = (
            '<div class="mr-report-mae-rows">'
            '<div class="mr-report-mae-row">'
            '<span class="mr-report-mae-tag">Original MAE</span>'
            f'<span class="mr-report-mae-val">{clean_val:,.2f}</span>'
            "</div>"
            '<div class="mr-report-mae-row">'
            '<span class="mr-report-mae-tag">Test copy MAE</span>'
            f'<span class="mr-report-mae-val">{corrupted_val:,.2f}</span>'
            "</div>"
            "</div>"
        )
        mae_desc = f"Change in average error: <strong>{delta_val:+,.2f}</strong>."
    else:
        mae_body_html = '<div class="mr-report-value">No score</div>'
        mae_desc = "Average error was unavailable for these rows."

    recovery_pct = cs.get("recovery_pct")
    repaired_mae = cs.get("repaired_mae")
    if recovery_pct is not None:
        rec_val_html = f'<div class="mr-report-value">{float(recovery_pct):,.1f}%</div>'
        if repaired_mae is not None:
            rec_desc = f"Repaired MAE: <strong>{float(repaired_mae):,.2f}</strong> on these rows."
        else:
            rec_desc = "Share of incident error recovered toward the clean baseline."
    else:
        rec_val_html = '<div class="mr-report-value">N/A</div>'
        rec_desc = "Recovery could not be measured or there was no extra error to remove."

    cards_html = (
        '<div class="mr-report-card">'
        '<div class="mr-bm-label">Scenario</div>'
        f'<div class="mr-report-value">{html.escape(scenario_label)}</div>'
        f'<p class="mr-bm-desc">{scenario_desc}</p>'
        "</div>"
        f'<div class="mr-report-card {card_accent_cls}">'
        '<div class="mr-bm-label">Outcome</div>'
        f'<div class="mr-report-outcome-wrap"><span class="mr-status-pill {pill_cls}">{html.escape(outcome_label)}</span></div>'
        f'<p class="mr-bm-desc">{outcome_desc}</p>'
        "</div>"
        '<div class="mr-report-card">'
        '<div class="mr-bm-label">Average error (MAE)</div>'
        f"{mae_body_html}"
        f'<p class="mr-bm-desc">{mae_desc}</p>'
        "</div>"
        '<div class="mr-report-card">'
        '<div class="mr-bm-label">Recovery %</div>'
        f"{rec_val_html}"
        f'<p class="mr-bm-desc">{rec_desc}</p>'
        "</div>"
    )
    return f'<div class="mr-report-grid">{cards_html}</div>'


def render_saved_run_metrics(run_record: dict[str, Any]) -> None:
    """Render the four responsive summary cards under Inspect Saved Run Report."""
    st.markdown(build_saved_run_metrics_html(run_record), unsafe_allow_html=True)


def build_baseline_metrics_html(
    baseline_metrics: dict[str, dict[str, float]],
    target_unit: str,
    target_column: str = "target",
) -> str:
    """Build accessible, theme-aware metric cards for Training, Validation, and Held-Out Test splits."""
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    safe_target = html.escape(str(target_column or "target").strip() or "target")

    split_specs = [
        ("train", "Training rows", "training rows used to fit the model"),
        ("validation", "Validation rows", "unseen validation rows used to tune repair checks"),
        ("test", "Test rows", "unseen held-out test rows for the clean baseline"),
    ]

    groups_html: list[str] = []
    for split_key, split_label, split_context in split_specs:
        metrics = baseline_metrics.get(split_key)
        if not metrics:
            continue
        n_rows = int(metrics.get("n_rows", 0))
        mae_val = float(metrics["mae"])
        rmse_val = float(metrics["rmse"])
        r2_val = float(metrics["r2"])
        r2_pct = r2_val * 100.0

        cards = [
            (
                f"{split_label} · Mean Absolute Error (MAE)",
                f'<span class="mr-bm-value">{mae_val:,.2f}</span><span class="mr-bm-unit">{safe_unit}</span>',
                f"Average absolute prediction error for <code>{safe_target}</code> on {split_context}. Lower is better.",
            ),
            (
                f"{split_label} · Root Mean Squared Error (RMSE)",
                f'<span class="mr-bm-value">{rmse_val:,.2f}</span><span class="mr-bm-unit">{safe_unit}</span>',
                f"Large misses count more here. Lower is better.",
            ),
            (
                f"{split_label} · R² (higher is better)",
                f'<span class="mr-bm-value">{r2_val:.3f}</span><span class="mr-bm-pill">Best score is 1</span>',
                f"Higher is better. A negative score means using the average would do better.",
            ),
        ]

        cards_html = "".join(
            f'<div class="mr-bm-card">'
            f'<div class="mr-bm-label">{label}</div>'
            f'<div class="mr-bm-value-row">{value_html}</div>'
            f'<p class="mr-bm-desc">{desc_html}</p>'
            f"</div>"
            for label, value_html, desc_html in cards
        )

        groups_html.append(
            f'<div class="mr-bm-group">'
            f'<div class="mr-bm-group-head">'
            f'<span class="mr-bm-group-title">{split_label}</span>'
            f'<span class="mr-bm-group-meta">{n_rows:,} rows</span>'
            f"</div>"
            f'<div class="mr-bm-grid">{cards_html}</div>'
            f"</div>"
        )

    return f'<div class="mr-bm-section">{"".join(groups_html)}</div>'


def render_baseline_metrics(
    baseline_metrics: dict[str, dict[str, float]],
    target_unit: str,
    target_column: str = "target",
) -> None:
    """Render the Baseline Model & Validation Policy results cards."""
    st.markdown(
        build_baseline_metrics_html(
            baseline_metrics,
            target_unit=target_unit,
            target_column=target_column,
        ),
        unsafe_allow_html=True,
    )


def build_frozen_baseline_banner_html(
    model_hash: str,
    model_version: str,
    target_unit: str,
) -> str:
    """Build a theme-aware banner clarifying that the baseline model is frozen for incident replay."""

    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    return (
        '<div class="mr-frozen-banner">'
        '<div class="mr-frozen-head">'
        f'<div class="mr-frozen-title">{svg_icon("lock", size=16)}'
        '<span>Model saved and frozen</span></div>'

        "</div>"
        '<p class="mr-frozen-desc">'
        f"The model predicts in <strong>{safe_unit}</strong>. It stays frozen, which means it learns nothing new "
        "during a test. Open Incident Simulator to try a change on a separate copy."
        "</p>"
        "</div>"
    )


def render_frozen_baseline_banner(model_hash: str, model_version: str, target_unit: str) -> None:
    """Render the frozen baseline model notice banner."""
    st.markdown(
        build_frozen_baseline_banner_html(model_hash, model_version, target_unit),
        unsafe_allow_html=True,
    )


def summarize_dataset_split(
    split_metadata: dict[str, Any] | None,
    baseline_metrics: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Compute actual row counts and percentages for Train, Validation, and Held-Out Test splits."""
    meta = split_metadata or {}
    raw_counts = dict(meta.get("row_counts") or {})
    bmetrics = baseline_metrics or {}
    date_ranges = dict(meta.get("date_ranges") or {})
    split_method = str(meta.get("split_method") or "chronological")
    seed = meta.get("seed")

    specs = [
        (
            "train",
            "Training rows",
            "The model learns from examples and records which values usually go together.",
            "",
            "mr-split-seg-train",
            "var(--mr-accent)",
        ),
        (
            "validation",
            "Validation rows",
            "Separate rows help set the rules for checking repairs.",
            "is-val",
            "mr-split-seg-val",
            "var(--mr-info)",
        ),
        (
            "test",
            "Test rows",
            "The model never learns from these rows. They show how it handles new examples.",
            "is-test",
            "mr-split-seg-test",
            "var(--mr-warn)",
        ),
    ]

    counts: dict[str, int] = {}
    for key, _, _, _, _, _ in specs:
        val = raw_counts.get(key)
        if val is None and key in bmetrics:
            val = bmetrics[key].get("n_rows", 0)
        counts[key] = max(int(val or 0), 0)

    total_rows = sum(counts.values())
    splits_out: list[dict[str, Any]] = []
    for key, label, purpose, card_cls, seg_cls, dot_color in specs:
        cnt = counts[key]
        pct = (100.0 * cnt / total_rows) if total_rows > 0 else 0.0
        span = date_ranges.get(key)
        span_label = f"{span[0]} to {span[1]}" if isinstance(span, (list, tuple)) and len(span) >= 2 and span[0] else ""
        splits_out.append(
            {
                "key": key,
                "label": label,
                "rows": cnt,
                "pct": pct,
                "purpose": purpose,
                "date_span": span_label,
                "card_cls": card_cls,
                "seg_cls": seg_cls,
                "dot_color": dot_color,
            }
        )

    return {
        "total_rows": total_rows,
        "split_method": split_method,
        "seed": seed,
        "splits": splits_out,
    }


def build_dataset_split_summary_html(
    split_metadata: dict[str, Any] | None,
    baseline_metrics: dict[str, dict[str, float]] | None = None,
) -> str:
    """Build How the rows are used visual breakdown bar + 3 purpose cards using actual split counts."""
    summary = summarize_dataset_split(split_metadata, baseline_metrics=baseline_metrics)
    total_rows = summary["total_rows"]
    if total_rows <= 0:
        return ""

    method_label = (
        "Grouped by date"
        if summary["split_method"] == "chronological"
        else "Rows grouped at random"
    )

    segments_html = "".join(
        f'<div class="{item["seg_cls"]}" style="width:{item["pct"]:.4f}%;" '
        f'title="{html.escape(item["label"])}: {item["rows"]:,} rows ({item["pct"]:.1f}%)"></div>'
        for item in summary["splits"]
    )
    legend_html = "".join(
        f'<span class="mr-split-legend-item">'
        f'<span class="mr-split-dot" style="background-color:{item["dot_color"]};"></span>'
        f'<span><strong>{html.escape(item["label"])}:</strong> {item["rows"]:,} rows ({item["pct"]:.1f}%)</span>'
        f"</span>"
        for item in summary["splits"]
    )

    cards_html = []
    for item in summary["splits"]:
        meta_txt = (
            f"Date span: {html.escape(item['date_span'])}"
            if item["date_span"]
            else f"{item['rows']:,} of {total_rows:,} validated rows"
        )
        cards_html.append(
            f'<div class="mr-split-card {item["card_cls"]}">'
            f'<div class="mr-split-card-head">'
            f'<span class="mr-split-card-title">{html.escape(item["label"])}</span>'
            f'<span class="mr-split-pct">{item["pct"]:.1f}%</span>'
            f"</div>"
            f'<div class="mr-split-rows">{item["rows"]:,} rows</div>'
            f'<div class="mr-split-meta">{meta_txt}</div>'
            f'<p class="mr-bm-desc">{html.escape(item["purpose"])}</p>'
            f"</div>"
        )

    return (
        '<div class="mr-split-wrap">'
        '<div class="mr-bm-group-head">'
        '<span class="mr-bm-group-title">How the rows are used</span>'
        f'<span class="mr-bm-group-meta">{total_rows:,} rows · {html.escape(method_label)}</span>'
        "</div>"
        f'<div class="mr-split-bar">{segments_html}</div>'
        f'<div class="mr-split-legend">{legend_html}</div>'
        f'<div class="mr-split-grid">{"".join(cards_html)}</div>'
        "</div>"
    )


def render_dataset_split_summary(
    split_metadata: dict[str, Any] | None,
    baseline_metrics: dict[str, dict[str, float]] | None = None,
) -> None:
    """Render the How the rows are used visual breakdown and purpose cards."""
    html_out = build_dataset_split_summary_html(split_metadata, baseline_metrics=baseline_metrics)
    if html_out:
        st.markdown(html_out, unsafe_allow_html=True)


def summarize_generalization_analysis(
    baseline_metrics: dict[str, dict[str, float]],
    target_unit: str = "units",
    target_column: str = "target",
) -> dict[str, Any]:
    """Compare train, validation, and test MAE/RMSE/R² and derive non-diagnostic fit indicators."""
    train_m = baseline_metrics.get("train") or {}
    val_m = baseline_metrics.get("validation") or {}
    test_m = baseline_metrics.get("test") or {}

    if not (train_m and val_m and test_m):
        return {"available": False}

    train_mae, val_mae, test_mae = float(train_m["mae"]), float(val_m["mae"]), float(test_m["mae"])
    train_rmse, val_rmse, test_rmse = float(train_m["rmse"]), float(val_m["rmse"]), float(test_m["rmse"])
    train_r2, val_r2, test_r2 = float(train_m["r2"]), float(val_m["r2"]), float(test_m["r2"])

    mae_gap = test_mae - train_mae
    mae_gap_pct = (mae_gap / train_mae * 100.0) if train_mae > 1e-9 else None
    rmse_gap = test_rmse - train_rmse
    rmse_gap_pct = (rmse_gap / train_rmse * 100.0) if train_rmse > 1e-9 else None
    r2_diff = test_r2 - train_r2
    r2_drop = train_r2 - test_r2
    r2_drop_pts = r2_drop * 100.0

    mae_ratio = (test_mae / train_mae) if train_mae > 1e-9 else (1.0 if test_mae <= 1e-9 else float("inf"))
    unit_safe = str(target_unit or "units").strip() or "units"
    mae_pct_txt = f" ({mae_gap_pct:+.1f}%)" if mae_gap_pct is not None else ""

    if train_r2 < 0.55 and test_r2 < 0.55:
        if r2_drop >= 0.15:
            status = "underfit_and_gap"
            tone = "warn"
            label = "Low scores on both groups"
            explanation = "The model may be missing useful patterns. R² fell further on new rows."
        else:
            status = "underfitting"
            tone = "warn"
            label = "Low scores on both groups"
            explanation = "The model may need more useful information to predict the answer."
    elif r2_drop >= 0.15 or (train_r2 >= 0.70 and mae_ratio >= 1.60 and test_mae > 1e-9) or (test_r2 < 0.45 and r2_drop >= 0.10):
        status = "overfitting"
        tone = "warn"
        label = "Possible overfitting"
        explanation = "The model may have learned patterns specific to its training rows. Look at the test results before relying on it."
    elif r2_drop >= 0.06 or (train_r2 >= 0.55 and mae_ratio >= 1.25 and test_mae > 1e-9):
        status = "mild_gap"
        tone = "info"
        label = "Some difference on new rows"
        explanation = "Compare the test error with the size of a mistake you could accept."
    else:
        status = "balanced"
        tone = "ok"
        label = "No large drop detected"
        explanation = "Check whether the test error is small enough for your purpose."

    return {
        "available": True,
        "train": {"mae": train_mae, "rmse": train_rmse, "r2": train_r2},
        "validation": {"mae": val_mae, "rmse": val_rmse, "r2": val_r2},
        "test": {"mae": test_mae, "rmse": test_rmse, "r2": test_r2},
        "mae_gap": mae_gap,
        "mae_gap_pct": mae_gap_pct,
        "rmse_gap": rmse_gap,
        "rmse_gap_pct": rmse_gap_pct,
        "r2_diff": r2_diff,
        "r2_drop": r2_drop,
        "r2_drop_pts": r2_drop_pts,
        "status": status,
        "tone": tone,
        "label": label,
        "explanation": explanation,
    }


def build_generalization_analysis_html(
    baseline_metrics: dict[str, dict[str, float]],
    target_unit: str = "units",
    target_column: str = "target",
) -> str:
    """Build cross-split comparison table, train-to-test gap cards, and fit indicator note."""
    stats = summarize_generalization_analysis(
        baseline_metrics,
        target_unit=target_unit,
        target_column=target_column,
    )
    if not stats.get("available"):
        return ""

    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    tr, va, te = stats["train"], stats["validation"], stats["test"]

    def _fmt_pct(pct: float | None) -> str:
        return f" ({pct:+.1f}%)" if pct is not None else ""

    mae_gap_txt = f"{stats['mae_gap']:+,.2f} {safe_unit}{_fmt_pct(stats['mae_gap_pct'])}"
    rmse_gap_txt = f"{stats['rmse_gap']:+,.2f} {safe_unit}{_fmt_pct(stats['rmse_gap_pct'])}"
    r2_gap_txt = f"{stats['r2_diff']:+.3f} ({-stats['r2_drop_pts']:+.1f} percentage points)"

    gap_cards = [
        (
            "Training → Test MAE Gap",
            f"{stats['mae_gap']:+,.2f} {safe_unit}",
            f"A positive change means larger mistakes on new rows{_fmt_pct(stats['mae_gap_pct'])}.",
        ),
        (
            "Training → Test RMSE Gap",
            f"{stats['rmse_gap']:+,.2f} {safe_unit}",
            f"A positive change means large misses weigh more on new rows{_fmt_pct(stats['rmse_gap_pct'])}.",
        ),
        (
            "Training → Test R² Difference",
            f"{stats['r2_diff']:+.3f}",
            f"R² went from {tr['r2']:.3f} in training to {te['r2']:.3f} on test rows. Higher is better.",
        ),
    ]
    gap_cards_html = "".join(
        f'<div class="mr-gen-gap-card">'
        f'<div class="mr-bm-label">{title}</div>'
        f'<div class="mr-bm-value">{val}</div>'
        f'<p class="mr-bm-desc">{desc}</p>'
        f"</div>"
        for title, val, desc in gap_cards
    )

    tone_cls = f"is-{stats['tone']}" if stats["tone"] in ("warn", "info") else ""

    return (
        '<div class="mr-gen-wrap">'
        '<div class="mr-bm-group-head">'
        '<span class="mr-bm-group-title">How well does the model handle new rows?</span>'
        '<span class="mr-bm-group-meta">Computed from saved split metrics</span>'
        "</div>"
        '<div class="mr-gen-table-wrap">'
        '<table class="mr-gen-table">'
        "<thead><tr>"
        "<th>Metric</th><th>Training</th><th>Validation</th><th>Held-Out Test</th><th>Training → Test Gap</th>"
        "</tr></thead>"
        "<tbody>"
        f"<tr><td>MAE · Avg Error ({safe_unit})</td><td>{tr['mae']:,.2f}</td><td>{va['mae']:,.2f}</td><td>{te['mae']:,.2f}</td><td>{mae_gap_txt}</td></tr>"
        f"<tr><td>RMSE · Large mistakes count more ({safe_unit})</td><td>{tr['rmse']:,.2f}</td><td>{va['rmse']:,.2f}</td><td>{te['rmse']:,.2f}</td><td>{rmse_gap_txt}</td></tr>"
        f"<tr><td>R² (higher is better)</td><td>{tr['r2']:.3f}</td><td>{va['r2']:.3f}</td><td>{te['r2']:.3f}</td>"
        f"<td>{r2_gap_txt}</td></tr>"
        "</tbody></table></div>"
        f'<div class="mr-gen-gaps">{gap_cards_html}</div>'
        f'<div class="mr-gen-indicator {tone_cls}">'
        f'<div class="mr-gen-pill">{html.escape(stats["label"])}</div>'
        f'<p class="mr-bm-desc">{html.escape(stats["explanation"])}</p>'
        '<p class="mr-gen-note">These are clues. The number of rows and changes over time can also affect the scores.</p>'
        "</div>"
        "</div>"
    )


def render_generalization_analysis(
    baseline_metrics: dict[str, dict[str, float]],
    target_unit: str = "units",
    target_column: str = "target",
) -> None:
    """Render the Model Generalization Analysis cards, gap table, and indicator note."""
    html_out = build_generalization_analysis_html(
        baseline_metrics,
        target_unit=target_unit,
        target_column=target_column,
    )
    if html_out:
        st.markdown(html_out, unsafe_allow_html=True)


def summarize_residual_error_insights(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute actual-minus-predicted residual stats and error patterns for held-out test rows."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0 or len(yt) != len(yp):
        return {"n_obs": 0}

    residuals = yt - yp  # Positive = underprediction (actual > predicted); Negative = overprediction
    abs_err = np.abs(residuals)
    n_obs = int(len(yt))

    mae_val = float(np.mean(abs_err))
    rmse_val = float(np.sqrt(np.mean(residuals**2)))
    mean_residual = float(np.mean(residuals))
    median_residual = float(np.median(residuals))

    pos_mask = residuals > 1e-9
    neg_mask = residuals < -1e-9
    exact_mask = ~pos_mask & ~neg_mask

    under_count = int(np.sum(pos_mask))
    over_count = int(np.sum(neg_mask))
    exact_count = int(np.sum(exact_mask))
    under_pct = float(100.0 * under_count / n_obs)
    over_pct = float(100.0 * over_count / n_obs)

    def _row_info(idx: int) -> dict[str, Any]:
        res_v = float(residuals[idx])
        return {
            "obs_num": int(idx) + 1,
            "actual": float(yt[idx]),
            "predicted": float(yp[idx]),
            "residual": res_v,
            "abs_error": float(abs_err[idx]),
            "direction": "underprediction" if res_v > 1e-9 else ("overprediction" if res_v < -1e-9 else "exact match"),
        }

    max_underprediction = _row_info(int(np.argmax(residuals))) if under_count > 0 else None
    max_overprediction = _row_info(int(np.argmin(residuals))) if over_count > 0 else None
    worst_abs = _row_info(int(np.argmax(abs_err)))
    extreme_count = int(np.sum(abs_err > max(2.0 * rmse_val, 1e-9)))

    spread_pattern = "consistent"
    bias_shift_pattern = "balanced"
    low_abs_mean = mae_val
    high_abs_mean = mae_val
    low_mean_res = mean_residual
    high_mean_res = mean_residual

    mae_ref = max(mae_val, 1e-9)
    if n_obs >= 8 and float(np.ptp(yp)) > 1e-9:
        if n_obs >= 12:
            q25, q75 = np.quantile(yp, [0.25, 0.75])
            low_mask = yp <= q25
            high_mask = yp >= q75
        else:
            med_p = float(np.median(yp))
            low_mask = yp <= med_p
            high_mask = yp >= med_p

        if bool(np.any(low_mask)) and bool(np.any(high_mask)):
            low_abs_mean = float(np.mean(abs_err[low_mask]))
            high_abs_mean = float(np.mean(abs_err[high_mask]))
            low_mean_res = float(np.mean(residuals[low_mask]))
            high_mean_res = float(np.mean(residuals[high_mask]))

            if high_abs_mean >= 1.35 * max(low_abs_mean, 1e-9):
                spread_pattern = "widening"
            elif low_abs_mean >= 1.35 * max(high_abs_mean, 1e-9):
                spread_pattern = "narrowing"

            if low_mean_res < -0.15 * mae_ref and high_mean_res > 0.15 * mae_ref:
                bias_shift_pattern = "neg_low_pos_high"
            elif low_mean_res > 0.15 * mae_ref and high_mean_res < -0.15 * mae_ref:
                bias_shift_pattern = "pos_low_neg_high"
            elif mean_residual > 0.05 * mae_ref:
                bias_shift_pattern = "mostly_under"
            elif mean_residual < -0.05 * mae_ref:
                bias_shift_pattern = "mostly_over"
    else:
        if mean_residual > 0.05 * mae_ref:
            bias_shift_pattern = "mostly_under"
        elif mean_residual < -0.05 * mae_ref:
            bias_shift_pattern = "mostly_over"

    return {
        "n_obs": n_obs,
        "mae": mae_val,
        "rmse": rmse_val,
        "mean_residual": mean_residual,
        "median_residual": median_residual,
        "under_count": under_count,
        "over_count": over_count,
        "exact_count": exact_count,
        "under_pct": under_pct,
        "over_pct": over_pct,
        "max_underprediction": max_underprediction,
        "max_overprediction": max_overprediction,
        "worst_abs": worst_abs,
        "extreme_count": extreme_count,
        "spread_pattern": spread_pattern,
        "bias_shift_pattern": bias_shift_pattern,
        "low_abs_mean": low_abs_mean,
        "high_abs_mean": high_abs_mean,
        "low_mean_res": low_mean_res,
        "high_mean_res": high_mean_res,
    }


def render_chart_oneline(text_html: str) -> None:
    """Render a clean, single-line summary directly below any Plotly chart."""
    st.markdown(f'<div class="mr-chart-note">{text_html}</div>', unsafe_allow_html=True)


def build_generalization_chart_note_html(
    baseline_metrics: dict[str, dict[str, float]],
    *,
    target_unit: str = "units",
    target_column: str = "target",
) -> str:
    """One-line summary below the Generalization MAE/RMSE/R² bar chart."""
    stats = summarize_generalization_analysis(
        baseline_metrics,
        target_unit=target_unit,
        target_column=target_column,
    )
    if not stats.get("available"):
        return ""
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    tr, te = stats["train"], stats["test"]
    return (
        '<div class="mr-chart-note">'
        f"Average error was <strong>{display_number(tr['mae'])}</strong> while learning and "
        f"<strong>{display_number(te['mae'])} {safe_unit}</strong> on new rows. Look for lower MAE and RMSE and higher R²."
        "</div>"
    )


def render_generalization_chart_note(
    baseline_metrics: dict[str, dict[str, float]],
    *,
    target_unit: str = "units",
    target_column: str = "target",
) -> None:
    note = build_generalization_chart_note_html(
        baseline_metrics,
        target_unit=target_unit,
        target_column=target_column,
    )
    if note:
        st.markdown(note, unsafe_allow_html=True)


def build_residual_analysis_note_html(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    *,
    target_column: str = "target",
    target_unit: str = "units",
) -> str:
    """Build a concise one-line summary directly below the Residuals vs Predicted chart."""
    safe_target = html.escape(str(target_column or "target").strip() or "target")
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")

    stats = summarize_residual_error_insights(y_true, y_pred)
    if stats.get("n_obs", 0) == 0:
        return (
            '<div class="mr-residual-note">'
            f"<strong>Residual Error Graph (Actual − Predicted):</strong> Plots prediction errors for <code>{safe_target}</code> "
            "around the zero line (positive = underprediction, negative = overprediction)."
            "</div>"
        )

    return (
        '<div class="mr-residual-note">'
        f"Each dot shows the actual {safe_target} minus the prediction. Closer to zero is better. "
        f"<strong>{stats['under_count']}</strong> predictions were too low (above zero) and "
        f"<strong>{stats['over_count']}</strong> were too high (below zero). "
        f"The average difference was {display_number(stats['mean_residual'], signed=True)} {safe_unit}."
        "</div>"
    )


def render_residual_analysis_note(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    *,
    target_column: str = "target",
    target_unit: str = "units",
) -> None:
    """Render explanation & dynamic residual pattern summary directly below Residual Error chart."""
    st.markdown(
        build_residual_analysis_note_html(
            y_true,
            y_pred,
            target_column=target_column,
            target_unit=target_unit,
        ),
        unsafe_allow_html=True,
    )


def summarize_feature_importance_insights(
    importances: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute top features and concentration stats directly from model feature importances."""
    ordered = sorted(
        (
            {"feature": str(r["feature"]), "importance": float(r["importance"])}
            for r in importances
        ),
        key=lambda r: r["importance"],
        reverse=True,
    )
    top_3 = [
        {
            "rank": idx + 1,
            "feature": row["feature"],
            "pct": row["importance"] * 100.0,
        }
        for idx, row in enumerate(ordered[:3])
    ]
    top_3_total_pct = sum(item["pct"] for item in top_3)
    return {
        "total_features": len(ordered),
        "top_3": top_3,
        "top_3_total_pct": top_3_total_pct,
    }


def summarize_predicted_vs_actual_insights(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute alignment, largest-error, and residual bias insights from actual test results."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0 or len(yt) != len(yp):
        return {"n_obs": 0}

    residuals = yp - yt
    abs_err = np.abs(residuals)
    n_obs = int(len(yt))

    mae_val = float(np.mean(abs_err))
    median_abs_err = float(np.median(abs_err))
    p95_abs_err = float(np.quantile(abs_err, 0.95))

    non_zero = np.abs(yt) > 1e-9
    if bool(np.all(non_zero)):
        within_10_pct = float(np.mean((abs_err / np.abs(yt)) <= 0.10) * 100.0)
        within_10_basis = "actual values"
    else:
        spread = max(float(np.ptp(yt)), 1e-9)
        within_10_pct = float(np.mean(abs_err <= 0.10 * spread) * 100.0)
        within_10_basis = "target range"

    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2_val = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    worst_order = np.argsort(abs_err)[::-1]
    worst_idx = int(worst_order[0])
    top_errors = [
        {
            "obs_num": int(idx) + 1,
            "actual": float(yt[idx]),
            "predicted": float(yp[idx]),
            "residual": float(residuals[idx]),
            "abs_error": float(abs_err[idx]),
            "direction": "overpredicted" if residuals[idx] > 0 else ("underpredicted" if residuals[idx] < 0 else "exact"),
        }
        for idx in worst_order[: min(2, n_obs)]
    ]

    mean_bias = float(np.mean(residuals))
    median_bias = float(np.median(residuals))
    over_pct = float(np.mean(residuals > 1e-9) * 100.0)
    under_pct = float(np.mean(residuals < -1e-9) * 100.0)

    q25_y, q75_y = np.quantile(yt, [0.25, 0.75])
    low_mask = yt <= q25_y
    high_mask = yt >= q75_y
    low_bias = float(np.mean(residuals[low_mask])) if bool(np.any(low_mask)) else mean_bias
    high_bias = float(np.mean(residuals[high_mask])) if bool(np.any(high_mask)) else mean_bias

    return {
        "n_obs": n_obs,
        "mae": mae_val,
        "median_abs_err": median_abs_err,
        "p95_abs_err": p95_abs_err,
        "within_10_pct": within_10_pct,
        "within_10_basis": within_10_basis,
        "r2": float(r2_val),
        "worst_obs": top_errors[0],
        "top_errors": top_errors,
        "mean_bias": mean_bias,
        "median_bias": median_bias,
        "over_pct": over_pct,
        "under_pct": under_pct,
        "low_bias": low_bias,
        "high_bias": high_bias,
        "worst_idx": worst_idx,
    }


def build_baseline_chart_note_html(
    chart_kind: str,
    *,
    target_column: str = "target",
    target_unit: str = "units",
    importances: list[dict[str, Any]] | None = None,
    y_true: pd.Series | np.ndarray | None = None,
    y_pred: np.ndarray | None = None,
) -> str:
    """Build a concise one-line explanation and live data value summary below a baseline chart."""
    safe_target = html.escape(str(target_column or "target").strip() or "target")
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")

    if chart_kind == "feature_importance":
        if importances:
            stats = summarize_feature_importance_insights(importances)
            top_3 = stats["top_3"]
            if top_3:
                top_parts = ", ".join(
                    f"<code>{html.escape(item['feature'])}</code> ({item['pct']:.1f}%)"
                    for item in top_3
                )
                return (
                    '<div class="mr-chart-note">'
                    f"<strong>Feature Importance Graph (<code>{safe_target}</code>):</strong> Top drivers are {top_parts} "
                    f"(<strong>{stats['top_3_total_pct']:.1f}%</strong> total reliance across {stats['total_features']} features), "
                    "based on the model’s importance scores. A long bar shows influence, not cause."
                    "</div>"
                )
        return (
            '<div class="mr-chart-note">'
            f"<strong>Feature Importance Graph (<code>{safe_target}</code>):</strong> Shows which columns the model relies on most "
            "(does not establish causation)."
            "</div>"
        )

    if chart_kind == "predicted_vs_actual":
        if y_true is not None and y_pred is not None:
            stats = summarize_predicted_vs_actual_insights(y_true, y_pred)
            if stats.get("n_obs", 0) > 0:
                worst = stats["worst_obs"]
                mae_ref = max(stats["mae"], 1e-9)
                if abs(stats["mean_bias"]) < 0.05 * mae_ref:
                    bias_note = "near-balanced guesses"
                elif stats["mean_bias"] > 0:
                    bias_note = f"average overestimate ({stats['mean_bias']:+,.2f} {safe_unit})"
                else:
                    bias_note = f"average underestimate ({stats['mean_bias']:+,.2f} {safe_unit})"
                return (
                    '<div class="mr-chart-note">'
                    f"<strong>Predicted vs Actual Graph ({stats['n_obs']:,} test rows):</strong> Median error for <code>{safe_target}</code> "
                    f"is <strong>{stats['median_abs_err']:,.2f} {safe_unit}</strong> ({stats['within_10_pct']:.1f}% within 10%, "
                    f"{bias_note}; worst miss #{worst['obs_num']} by {worst['abs_error']:,.2f} {safe_unit}), "
                    "so check the dots farthest from the line first."
                    "</div>"
                )
        return (
            '<div class="mr-chart-note">'
            f"<strong>Predicted vs Actual Graph:</strong> Compares real vs predicted <code>{safe_target}</code> ({safe_unit}) "
            "around the diagonal line."
            "</div>"
        )

    raise ValueError(f"Unsupported chart_kind: {chart_kind}")


def render_baseline_chart_note(
    chart_kind: str,
    *,
    target_column: str = "target",
    target_unit: str = "units",
    importances: list[dict[str, Any]] | None = None,
    y_true: pd.Series | np.ndarray | None = None,
    y_pred: np.ndarray | None = None,
) -> None:
    """Render a short explanation and data-driven insight summary directly below a baseline chart."""
    st.markdown(
        build_baseline_chart_note_html(
            chart_kind,
            target_column=target_column,
            target_unit=target_unit,
            importances=importances,
            y_true=y_true,
            y_pred=y_pred,
        ),
        unsafe_allow_html=True,
    )


def render_animated_pipeline_html(stage_states: dict[str, str]) -> None:
    """Render the 6-stage animated failure-replay pipeline HTML."""
    stages = [
        ("01", "Clean CSV", "database", "Validate schema, types, dates, and chronological splits.", "data"),
        ("02", "Baseline", "cpu", "Train and freeze Random Forest + Isolation Forest on train only.", "baseline"),
        ("03", "Incident", "zap", "Inject deterministic faults into an isolated copy of features.", "incident"),
        ("04", "Diagnose", "search", "Rank suspect columns via KS, range, and row anomalies (truth-blind).", "diagnosis"),
        ("05", "Repair", "shield", "Test candidate fixes on separate copies with validation-frozen rules.", "repair"),
        ("06", "Report", "chart", "Score MAE, RMSE, R2, recovery %, and export audit logs.", "report"),
    ]
    cards_html = []
    for num, title, icon, desc, key in stages:
        state = stage_states.get(key, "pending")
        cls = "is-complete" if state == "complete" else ("is-active" if state == "active" else "")
        badge = "Complete" if state == "complete" else ("Active" if state == "active" else "Pending")
        cards_html.append(
            f'<div class="mr-stage-card {cls}">'
            f'<div class="mr-stage-head"><span class="mr-stage-num">STEP {num}</span><span class="mr-stage-badge">{badge}</span></div>'
            f'<div class="mr-stage-title">{svg_icon(icon, size=15)}{title}</div>'
            f'<div class="mr-stage-desc">{desc}</div>'
            f"</div>"
        )
    html = (
        '<div class="mr-pipeline-wrap">'
        '<div class="mr-pipeline-track"></div>'
        f'<div class="mr-pipeline-grid">{"".join(cards_html)}</div>'
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def _apply_chart_theme(fig: go.Figure, theme: str, height: int = 380) -> go.Figure:
    t = get_theme_tokens(theme)
    fig.update_layout(
        template=t["plotly_template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=t["surface"],
        font=dict(color=t["text"], family="Inter, Segoe UI, sans-serif", size=13),
        title=dict(x=0.0, xanchor="left", y=0.97, yanchor="top", font=dict(size=14)),
        height=height,
        hoverlabel=dict(bgcolor=t["surface_alt"], font_color=t["text"], bordercolor=t["border_strong"]),
    )
    axis_style = dict(gridcolor=t["grid"], zerolinecolor=t["grid"], automargin=True,
                      exponentformat="none", separatethousands=True, hoverformat=",.8~f")
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def plot_split_timeline(split_metadata: dict[str, Any], theme: str = "light") -> go.Figure:
    t = get_theme_tokens(theme)
    counts = split_metadata["row_counts"]
    ranges = split_metadata.get("date_ranges", {})

    fig = go.Figure()
    split_specs = [
        ("Train (60%)", counts["train"], ranges.get("train", ["", ""]), t["chart_accent"]),
        ("Validation (20%)", counts["validation"], ranges.get("validation", ["", ""]), t["info"]),
        ("Held-Out Test (20%)", counts["test"], ranges.get("test", ["", ""]), t["warn"]),
    ]
    for label, count, span, color in split_specs:
        span_txt = f"{span[0]} to {span[1]}" if span and span[0] else "Seeded split"
        fig.add_trace(
            go.Bar(
                name=label,
                y=["Dataset Partition"],
                x=[count],
                orientation="h",
                marker_color=color,
                text=[f"{label}<br>{count} rows ({span_txt})"],
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate=f"<b>{label}</b><br>Rows: {count}<br>Span: {span_txt}<extra></extra>",
            )
        )
    fig.update_layout(
        title="How rows are grouped",
        barmode="stack",
        xaxis_title="Row Count",
        yaxis_title="",
        showlegend=False,
        margin=dict(l=16, r=16, t=46, b=36),
    )
    fig.update_yaxes(showticklabels=False)
    return _apply_chart_theme(fig, theme, height=175)


def plot_feature_distribution_explorer(
    df: pd.DataFrame,
    feature_name: str,
    unit: str = "",
    theme: str = "light",
) -> go.Figure:
    t = get_theme_tokens(theme)
    vals = pd.to_numeric(df[feature_name], errors="coerce").dropna()
    q25, med, q75 = np.quantile(vals, [0.25, 0.50, 0.75]) if len(vals) > 0 else (0.0, 0.0, 0.0)
    unit_suffix = f" ({unit})" if unit else ""

    fig = go.Figure(
        go.Histogram(
            x=vals,
            nbinsx=32,
            marker_color=t["chart_accent"],
            opacity=0.82,
            name=feature_name,
        )
    )
    fig.add_vline(x=float(med), line_color=t["danger"], line_width=2, annotation_text=f"Median: {med:,.2f}")
    fig.add_vline(x=float(q25), line_color=t["text_muted"], line_dash="dot", annotation_text=f"Q25: {q25:,.2f}")
    fig.add_vline(x=float(q75), line_color=t["text_muted"], line_dash="dot", annotation_text=f"Q75: {q75:,.2f}")
    fig.update_layout(
        title=f"Distribution Explorer: {feature_name}{unit_suffix}",
        xaxis_title=f"{feature_name}{unit_suffix}",
        yaxis_title="Row Count",
        margin=dict(l=20, r=20, t=50, b=36),
        showlegend=False,
    )
    return _apply_chart_theme(fig, theme, height=330)


def plot_predicted_vs_actual(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    split_label: str = "Held-Out Test",
    target_unit: str = "INR/quintal",
    theme: str = "light",
) -> go.Figure:
    t = get_theme_tokens(theme)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    lo = float(min(np.min(yt), np.min(yp)))
    hi = float(max(np.max(yt), np.max(yp)))
    residuals = yp - yt
    abs_err = np.abs(residuals)
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    obs_customdata = [
        [
            i + 1,
            f"{residuals[i]:+,.2f}",
            f"{abs_err[i]:,.2f}",
            "overpredicted" if residuals[i] > 1e-9 else ("underpredicted" if residuals[i] < -1e-9 else "exact match"),
        ]
        for i in range(len(yt))
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=yt,
            y=yp,
            mode="markers",
            name="Observations",
            customdata=obs_customdata,
            marker=dict(color=t["chart_accent"], size=7, opacity=0.72, line=dict(width=0.5, color=t["surface"])),
            hovertemplate=(
                "<b>Observation #%{customdata[0]}</b><br>"
                f"Actual: %{{x:,.2f}} {safe_unit}<br>"
                f"Predicted: %{{y:,.2f}} {safe_unit}<br>"
                f"Residual (Pred − Actual): %{{customdata[1]}} {safe_unit} (%{{customdata[3]}})<br>"
                f"Absolute Error: %{{customdata[2]}} {safe_unit}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color=t["text_muted"], dash="dash", width=1.8),
            hovertemplate=f"Ideal Fit (Predicted = Actual): %{{x:,.2f}} {safe_unit}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{split_label}: Predicted vs Actual",
        xaxis_title=f"Actual Target ({target_unit})",
        yaxis_title=f"Prediction ({target_unit})",
        margin=dict(l=58, r=24, t=54, b=78),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    return _apply_chart_theme(fig, theme, height=390)


def plot_generalization_comparison(
    baseline_metrics: dict[str, dict[str, float]],
    target_unit: str = "units",
    theme: str = "light",
) -> go.Figure:
    """Compare Train, Validation, and Held-Out Test MAE, RMSE, and R² side by side."""
    t = get_theme_tokens(theme)
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    split_defs = [
        ("train", "Training", t["chart_accent"]),
        ("validation", "Validation", t["info"]),
        ("test", "Held-Out Test", t["warn"]),
    ]

    labels: list[str] = []
    maes: list[float] = []
    rmses: list[float] = []
    r2_vals: list[float] = []
    r2_pcts: list[float] = []
    r2_colors: list[str] = []
    for key, label, color in split_defs:
        m = baseline_metrics.get(key)
        if not m:
            continue
        labels.append(label)
        maes.append(float(m["mae"]))
        rmses.append(float(m["rmse"]))
        r2_v = float(m["r2"])
        r2_vals.append(r2_v)
        r2_pcts.append(r2_v * 100.0)
        r2_colors.append(color)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Errors (lower is better)", "R² (higher is better)"),
        horizontal_spacing=0.22,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=maes,
            name="MAE",
            marker_color=t["chart_accent"],
            text=[display_number(v) for v in maes],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=f"<b>%{{x}}</b><br>MAE: %{{y:,.2f}} {safe_unit}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=rmses,
            name="RMSE",
            marker_color=t["info"],
            text=[display_number(v) for v in rmses],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=f"<b>%{{x}}</b><br>RMSE: %{{y:,.2f}} {safe_unit}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=r2_pcts,
            name="R² Explained Variation",
            marker_color=r2_colors,
            text=[f"{r2_vals[i]:.3f}<br>({r2_pcts[i]:.1f}%)" for i in range(len(labels))],
            textposition="outside",
            cliponaxis=False,
            customdata=r2_vals,
            hovertemplate="<b>%{x}</b><br>R²: %{customdata:.3f}<br>Explained Variation: %{y:.1f}%<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    err_top = max(maes + rmses, default=1.0) * 1.24
    r2_lo = min(0.0, min(r2_pcts, default=0.0) - 10.0)
    r2_hi = max(118.0, max(r2_pcts, default=100.0) + 18.0)

    fig.update_layout(
        title="Scores by group",
        barmode="group",
        margin=dict(l=58, r=24, t=78, b=76),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    fig.update_yaxes(title_text=f"Error ({safe_unit})", range=[0.0, max(err_top, 1e-6)], row=1, col=1)
    fig.update_yaxes(title_text="R² (%)", range=[r2_lo, r2_hi], row=1, col=2)
    return _apply_chart_theme(fig, theme, height=405)


def plot_residual_errors(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    split_label: str = "Held-Out Test",
    target_unit: str = "INR/quintal",
    theme: str = "light",
) -> go.Figure:
    """Plot Predicted Values vs Residuals (Actual minus Predicted) with a zero-error reference line."""
    t = get_theme_tokens(theme)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    residuals = yt - yp  # Positive = underprediction (Actual > Predicted), Negative = overprediction
    abs_err = np.abs(residuals)
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")

    lo_x = float(np.min(yp)) if len(yp) > 0 else 0.0
    hi_x = float(np.max(yp)) if len(yp) > 0 else 1.0
    if np.isclose(lo_x, hi_x):
        lo_x -= 1.0
        hi_x += 1.0

    def _subset_trace(mask: np.ndarray, name: str, color: str, direction_label: str) -> go.Scatter | None:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return None
        custom = [
            [
                int(idx) + 1,
                f"{yt[idx]:,.2f}",
                f"{abs_err[idx]:,.2f}",
                direction_label,
            ]
            for idx in idxs
        ]
        return go.Scatter(
            x=yp[idxs],
            y=residuals[idxs],
            mode="markers",
            name=name,
            customdata=custom,
            marker=dict(color=color, size=7.5, opacity=0.78, line=dict(width=0.6, color=t["surface"])),
            hovertemplate=(
                "<b>Observation #%{customdata[0]}</b><br>"
                f"Predicted: %{{x:,.2f}} {safe_unit}<br>"
                f"Actual: %{{customdata[1]}} {safe_unit}<br>"
                f"Residual (Actual − Predicted): %{{y:+,.2f}} {safe_unit} (%{{customdata[3]}})<br>"
                f"Absolute Error: %{{customdata[2]}} {safe_unit}"
                "<extra></extra>"
            ),
        )

    fig = go.Figure()
    pos_trace = _subset_trace(
        residuals > 1e-9,
        "Positive Residual (Underprediction)",
        t["info"],
        "Positive · Underprediction",
    )
    neg_trace = _subset_trace(
        residuals < -1e-9,
        "Negative Residual (Overprediction)",
        t["warn"],
        "Negative · Overprediction",
    )
    exact_trace = _subset_trace(
        np.abs(residuals) <= 1e-9,
        "Exact Match (Residual = 0)",
        t["ok"],
        "Exact match",
    )
    for tr in (pos_trace, neg_trace, exact_trace):
        if tr is not None:
            fig.add_trace(tr)

    fig.add_trace(
        go.Scatter(
            x=[lo_x, hi_x],
            y=[0.0, 0.0],
            mode="lines",
            name="Zero Error Line (Residual = 0)",
            line=dict(color=t["text_muted"], dash="dash", width=1.9),
            hovertemplate=f"Zero Error Reference (Actual = Predicted): %{{x:,.2f}} {safe_unit}<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"{split_label}: Residuals vs Predicted ({target_unit})",
        xaxis_title=f"Predicted Values ({target_unit})",
        yaxis_title=f"Residual: Actual − Pred ({target_unit})",
        margin=dict(l=64, r=24, t=56, b=92),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
    )
    styled = _apply_chart_theme(fig, theme, height=420)
    styled.update_yaxes(zeroline=False)
    return styled


def plot_feature_importances(importances: list[dict[str, Any]], theme: str = "light") -> go.Figure:
    t = get_theme_tokens(theme)
    ordered = list(reversed(importances))
    total = len(ordered)
    ranks = [total - idx for idx in range(total)]
    pcts = [float(r["importance"]) * 100.0 for r in ordered]
    max_pct = max(pcts, default=50.0)
    fig = go.Figure(
        go.Bar(
            x=pcts,
            y=[r["feature"] for r in ordered],
            orientation="h",
            customdata=ranks,
            marker_color=t["chart_accent"],
            text=[f"{p:.1f}%" for p in pcts],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Importance: %{x:.1f}%<br>"
                f"Rank: #%{{customdata}} of {total} features"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Feature Importance (%)",
        xaxis_title="Relative Importance (%)",
        xaxis=dict(range=[0.0, max(max_pct * 1.28, 10.0)]),
        yaxis_title="",
        margin=dict(l=20, r=58, t=54, b=40),
    )
    return _apply_chart_theme(fig, theme, height=max(310, 40 * len(ordered) + 80))


def plot_diagnosis_severity(findings: list[dict[str, Any]], theme: str = "light") -> go.Figure:
    t = get_theme_tokens(theme)
    ordered = list(reversed(findings))
    colors = [
        t["danger"]
        if f["is_flagged_error"] and f["severity_level"] == "critical"
        else (t["warn"] if f["is_flagged_error"] else (t["info"] if f["suspected_cause"] == "benign_drift" else t["muted_series"]))
        for f in ordered
    ]
    fig = go.Figure(
        go.Bar(
            x=[float(f["severity_score"]) for f in ordered],
            y=[f["feature"] for f in ordered],
            orientation="h",
            marker_color=colors,
            text=[f"{f['severity_score']:,.2f}" for f in ordered],
            hovertext=[html.escape(cause(f)) for f in ordered],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Which columns look unusual?",
        xaxis_title="Severity (higher means more unusual)",
        xaxis=dict(range=[0, 1.38]),
        yaxis_title="",
        margin=dict(l=20, r=45, t=48, b=36),
    )
    return _apply_chart_theme(fig, theme, height=max(300, 40 * len(ordered) + 80))


def plot_anomaly_gauge(
    anomaly_rate: float,
    baseline_rate: float | None,
    theme: str = "light",
) -> go.Figure:
    t = get_theme_tokens(theme)
    fig = go.Figure(
        go.Bar(
            x=["Training", "Test copy"],
            y=[baseline_rate * 100.0 if baseline_rate is not None else None, anomaly_rate * 100.0],
            marker_color=[t["neutral_series"], t["danger"] if baseline_rate is not None and anomaly_rate > baseline_rate * 2.5 else t["chart_accent"]],
            text=[f"{baseline_rate:.1%}" if baseline_rate is not None else "", f"{anomaly_rate:.1%}"],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Unusual rows (%)",
        yaxis_title="Flagged Rows (%)",
        yaxis=dict(range=[0, max(12.0, anomaly_rate * 125.0, (baseline_rate or 0) * 125.0)]),
        margin=dict(l=20, r=20, t=48, b=30),
    )
    return _apply_chart_theme(fig, theme, height=280)


def plot_distribution_comparison(
    clean_series: pd.Series,
    corrupted_series: pd.Series,
    feature_name: str,
    unit: str = "",
    repaired_series: pd.Series | None = None,
    repaired_label: str = "Repaired",
    theme: str = "light",
) -> go.Figure:
    """Plot box + histogram comparison of Clean, Corrupted, and optional Repaired distributions."""
    t = get_theme_tokens(theme)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.28, 0.72],
        vertical_spacing=0.06,
    )

    clean_vals = pd.to_numeric(clean_series, errors="coerce").dropna()
    corr_vals = pd.to_numeric(corrupted_series, errors="coerce").dropna()

    fig.add_trace(
        go.Box(x=clean_vals, name="Original", marker_color=t["neutral_series"], boxmean=True, showlegend=False),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Box(x=corr_vals, name="Test copy", marker_color=t["danger"], boxmean=True, showlegend=False),
        row=1,
        col=1,
    )
    if repaired_series is not None:
        rep_vals = pd.to_numeric(repaired_series, errors="coerce").dropna()
        fig.add_trace(
            go.Box(x=rep_vals, name=repaired_label, marker_color=t["chart_accent"], boxmean=True, showlegend=False),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Histogram(x=clean_vals, name="Original", marker_color=t["neutral_series"], opacity=0.55, nbinsx=35),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Histogram(x=corr_vals, name="Test copy", marker_color=t["danger"], opacity=0.55, nbinsx=35),
        row=2,
        col=1,
    )
    if repaired_series is not None:
        rep_vals = pd.to_numeric(repaired_series, errors="coerce").dropna()
        fig.add_trace(
            go.Histogram(x=rep_vals, name=repaired_label, marker_color=t["chart_accent"], opacity=0.65, nbinsx=35),
            row=2,
            col=1,
        )

    unit_suffix = f" ({unit})" if unit else ""
    fig.update_layout(
        title="Before and after",
        barmode="overlay",
        margin=dict(l=20, r=20, t=52, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(title_text=f"{feature_name}{unit_suffix}", row=2, col=1)
    fig.update_yaxes(title_text="Row Count", row=2, col=1)
    return _apply_chart_theme(fig, theme, height=420)


def plot_prediction_shift_scatter(
    clean_preds: np.ndarray,
    corrupted_preds: np.ndarray,
    repaired_preds: np.ndarray | None = None,
    repaired_label: str = "Repaired",
    target_unit: str = "INR/quintal",
    theme: str = "light",
) -> go.Figure:
    """Visualize how corrupted inputs shift frozen model predictions relative to clean baseline predictions."""
    t = get_theme_tokens(theme)
    c_arr = np.asarray(clean_preds, dtype=float)
    k_arr = np.asarray(corrupted_preds, dtype=float)
    lo = float(min(np.min(c_arr), np.min(k_arr)))
    hi = float(max(np.max(c_arr), np.max(k_arr)))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=c_arr,
            y=k_arr,
            mode="markers",
            name="Test copy predictions",
            marker=dict(color=t["danger"], size=7, opacity=0.65),
            hovertemplate="Original prediction: %{x:,.2f}<br>Test copy prediction: %{y:,.2f}<extra></extra>",
        )
    )
    if repaired_preds is not None:
        r_arr = np.asarray(repaired_preds, dtype=float)
        lo = float(min(lo, np.min(r_arr)))
        hi = float(max(hi, np.max(r_arr)))
        fig.add_trace(
            go.Scatter(
                x=c_arr,
                y=r_arr,
                mode="markers",
                name=repaired_label,
                marker=dict(color=t["chart_accent"], size=7, opacity=0.72),
                hovertemplate="Original prediction: %{x:,.2f}<br>Repaired Pred: %{y:,.2f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Zero Shift (y = x)",
            line=dict(color=t["text_muted"], dash="dash", width=1.6),
        )
    )
    fig.update_layout(
        title="How predictions changed",
        xaxis_title=f"Original prediction ({target_unit})",
        yaxis_title=f"Incident / Repaired Prediction ({target_unit})",
        margin=dict(l=20, r=20, t=50, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_chart_theme(fig, theme, height=370)


def plot_metric_comparison(
    evaluation_dict: dict[str, Any],
    target_unit: str = "INR/quintal",
    theme: str = "light",
) -> go.Figure:
    """Bar comparison of MAE and RMSE across Clean, Corrupted, and Repair Candidates."""
    t = get_theme_tokens(theme)
    clean_m = evaluation_dict.get("clean_metrics") or {}
    corr_m = evaluation_dict.get("corrupted_metrics") or {}

    labels = ["Original", "Test copy"]
    maes = [clean_m.get("mae"), corr_m.get("mae")]
    rmses = [clean_m.get("rmse"), corr_m.get("rmse")]
    colors_mae = [t["neutral_series"], t["danger"]]

    for cand in evaluation_dict.get("candidate_evaluations", []):
        m = cand.get("metrics") or {}
        if m.get("mae") is None or cand.get("applied") is False:
            continue
        labels.append(plain(cand["candidate_id"]))
        maes.append(m.get("mae"))
        rmses.append(m.get("rmse"))
        if cand.get("recommended"):
            colors_mae.append(t["chart_accent"])
        elif cand.get("status") in ("rejected_harmful", "rejected_constraint"):
            colors_mae.append(t["warn"])
        else:
            colors_mae.append(t["info"])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=f"MAE ({target_unit})",
            x=labels,
            y=maes,
            marker_color=colors_mae,
            text=[display_number(v) if v is not None else "N/A" for v in maes],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"RMSE ({target_unit})",
            x=labels,
            y=rmses,
            marker_color=t["muted_series"],
            opacity=0.65,
            text=[display_number(v) if v is not None else "N/A" for v in rmses],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Errors for each option",
        barmode="group",
        yaxis_title=f"Error ({target_unit}) — lower is better",
        margin=dict(l=20, r=20, t=55, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_chart_theme(fig, theme, height=390)


def plot_recovery_waterfall(
    clean_mae: float,
    corrupted_mae: float,
    repaired_mae: float | None,
    candidate_name: str,
    target_unit: str = "INR/quintal",
    theme: str = "light",
) -> go.Figure:
    """Waterfall breakdown: Original -> Corruption Penalty -> Repair Change -> Final MAE."""
    t = get_theme_tokens(theme)
    corr_delta = corrupted_mae - clean_mae
    if repaired_mae is not None:
        rep_delta = repaired_mae - corrupted_mae
        x_labels = ["Original", "Change from test", "Repair change", "Final Outcome"]
        measures = ["absolute", "relative", "relative", "total"]
        values = [clean_mae, corr_delta, rep_delta, 0.0]
        texts = [f"{clean_mae:,.2f}", f"{corr_delta:+,.2f}", f"{rep_delta:+,.2f}", f"{repaired_mae:,.2f}"]
    else:
        x_labels = ["Original", "Change from test", "Test copy total"]
        measures = ["absolute", "relative", "total"]
        values = [clean_mae, corr_delta, 0.0]
        texts = [f"{clean_mae:,.2f}", f"{corr_delta:+,.2f}", f"{corrupted_mae:,.2f}"]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=x_labels,
            y=values,
            text=texts,
            textposition="outside",
            connector=dict(line=dict(color=t["border_strong"])),
            increasing=dict(marker=dict(color=t["danger"])),
            decreasing=dict(marker=dict(color=t["chart_accent"])),
            totals=dict(marker=dict(color=t["neutral_series"])),
        )
    )
    fig.update_layout(
        title=f"Change in average error ({target_unit})",
        yaxis_title=f"MAE ({target_unit})",
        margin=dict(l=20, r=20, t=50, b=36),
        showlegend=False,
    )
    return _apply_chart_theme(fig, theme, height=390)


def plot_history_trends(runs: list[dict[str, Any]], theme: str = "light") -> go.Figure:
    """Compare Clean, Corrupted, and Repaired MAE across saved experiment runs."""
    t = get_theme_tokens(theme)
    ordered = list(reversed(runs))
    labelled = [r for r in ordered if r["summary"].get("clean_mae") is not None]
    if not labelled:
        fig = go.Figure()
        fig.update_layout(title="No error scores available")
        return _apply_chart_theme(fig, theme, height=280)

    x_labels = [
        f"{len(ordered) - i}. {plain(r['summary']['scenario'])}" for i, r in enumerate(ordered)
        if r["summary"].get("clean_mae") is not None
    ]
    clean_y = [r["summary"]["clean_mae"] for r in labelled]
    corr_y = [r["summary"]["corrupted_mae"] for r in labelled]
    rep_y = [r["summary"]["repaired_mae"] for r in labelled]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=x_labels, y=clean_y, mode="lines+markers", name="Original MAE", line=dict(color=t["neutral_series"], dash="dash"))
    )
    fig.add_trace(
        go.Scatter(x=x_labels, y=corr_y, mode="lines+markers", name="Test copy MAE", line=dict(color=t["danger"], width=2.5))
    )
    fig.add_trace(
        go.Scatter(x=x_labels, y=rep_y, mode="lines+markers", name="Suggested fix MAE", line=dict(color=t["chart_accent"], width=2.5))
    )
    fig.update_layout(
        title="Average error by experiment",
        xaxis_title="Saved Run (chronological order)",
        yaxis_title="MAE (lower is better)",
        margin=dict(l=20, r=20, t=50, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_chart_theme(fig, theme, height=340)


def _tone_to_pill_cls(tone: str) -> str:
    return {
        "ok": "mr-pill-ok",
        "warn": "mr-pill-warn",
        "err": "mr-pill-err",
        "info": "mr-pill-info",
        "pending": "mr-pill-warn",
    }.get(tone, "mr-pill-info")


def _friendly_scenario_label(raw_scenario: str | None) -> str:
    key = str(raw_scenario or "unknown").strip()
    return _SAVED_SCENARIO_LABELS.get(key, key.replace("_", " ").strip().title() or "Unknown")


def _friendly_outcome_tuple(raw_outcome: str | None) -> tuple[str, str, str, str]:
    key = str(raw_outcome or "unknown").strip()
    return _SAVED_OUTCOME_DETAILS.get(
        key,
        (
            key.replace("_", " ").strip().title() or "Unknown",
            "mr-pill-info",
            "mr-report-card-info",
            "Saved evaluation recommendation status.",
        ),
    )


def friendly_batch_label(evaluation_split: str | None, batch_label: str | None = None) -> str:
    if batch_label and str(batch_label).strip():
        return str(batch_label).strip()
    split_map = {
        "test": "Held-Out Test Split (Labelled)",
        "validation": "Validation Split (Labelled)",
        "unlabelled_test_features": "Unlabelled Held-Out Batch (Labels Stripped)",
        "uploaded_labelled": "Uploaded CSV Batch (Labelled)",
        "uploaded_unlabelled": "Uploaded Live CSV Batch (Unlabelled)",
    }
    raw = str(evaluation_split or "").strip()
    return split_map.get(raw, raw or "Unknown Evaluation Batch")


def display_batch_label(evaluation_split: str | None, batch_label: str | None = None) -> str:

    split_map = {
        "test": "Test rows with answers",
        "validation": "Validation rows with answers",
        "unlabelled_test_features": "Test rows without answers",
        "uploaded_labelled": "Separate CSV with answers",
        "uploaded_unlabelled": "Separate CSV without answers",
    }
    raw = str(evaluation_split or "").strip()
    return split_map.get(raw, str(batch_label or (plain(raw) if raw else "Unknown group")))


def build_workflow_readiness_strip_html(
    steps: list[dict[str, str]],
    active_run_id: str | None = None,
) -> str:
    """Build a clean, diagram-free numbered status strip for Steps 01–06."""
    pills_html = []
    for st_item in steps:
        tone = str(st_item.get("tone") or "warn")
        pill_cls = {
            "ok": "is-ok",
            "warn": "is-warn",
            "info": "is-info",
            "err": "is-err",
        }.get(tone, "is-warn")
        pills_html.append(
            f'<div class="mr-wf-pill {pill_cls}">'
            '<div class="mr-wf-pill-top">'
            f'<span class="mr-wf-pill-num">STEP {html.escape(str(st_item["num"]))}</span>'
            f'<span class="mr-wf-pill-state">{html.escape(str(st_item["status"]))}</span>'
            "</div>"
            f'<div class="mr-wf-pill-label">{html.escape(str(st_item["label"]))}</div>'
            "</div>"
        )

    scope_tag = (
        f'<span class="mr-mono-chip">Saved experiment</span>'
        if active_run_id
        else '<span class="mr-mono-chip">No Saved Experiment Yet</span>'
    )
    return (
        '<div class="mr-wf-overview">'
        '<div class="mr-wf-overview-head">'
        '<span class="mr-wf-overview-title">Your six steps</span>'
        f"{scope_tag}"
        "</div>"
        f'<div class="mr-wf-pills">{"".join(pills_html)}</div>'
        "</div>"
    )


def render_workflow_readiness_strip(steps: list[dict[str, str]], active_run_id: str | None = None) -> None:
    st.markdown(build_workflow_readiness_strip_html(steps, active_run_id=active_run_id), unsafe_allow_html=True)


def build_workflow_step_header_html(
    step_num: str,
    title: str,
    status_label: str,
    status_tone: str,
    icon_name: str,
    subtitle: str = "",
) -> str:
    """Build a numbered step section header with status pill (no arrows/nodes/flowchart)."""
    pill_cls = _tone_to_pill_cls(status_tone)
    hdr_cls = {
        "ok": "",
        "info": "",
        "warn": "is-warn",
        "pending": "is-pending",
        "err": "is-err",
    }.get(status_tone, "")
    sub_html = f'<p class="mr-step-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    return (
        f'<div class="mr-step-header {hdr_cls}">'
        '<div class="mr-step-top">'
        '<div class="mr-step-title-wrap">'
        f'<span class="mr-step-num">STEP {html.escape(step_num)}</span>'
        f'{svg_icon(icon_name, size=18)}'
        f'<h3 class="mr-step-title">{html.escape(title)}</h3>'
        "</div>"
        f'<span class="mr-status-pill {pill_cls}">{html.escape(status_label)}</span>'
        "</div>"
        f"{sub_html}"
        "</div>"
    )


def render_workflow_step_header(
    step_num: str,
    title: str,
    status_label: str,
    status_tone: str,
    icon_name: str,
    subtitle: str = "",
) -> None:
    st.markdown(
        build_workflow_step_header_html(
            step_num,
            title,
            status_label,
            status_tone,
            icon_name,
            subtitle=subtitle,
        ),
        unsafe_allow_html=True,
    )


def build_stage_narrative_html(
    *,
    user_did: str,
    system_processed: str,
    actual_result: str,
    significance: str,
) -> str:
    """Render the 4-part explanation for a workflow stage (user action, processing, result, significance)."""
    items = [
        ("Your choice", user_did),
        ("What happened", system_processed),
        ("Result", actual_result),
        ("Next step", significance),
    ]
    cards = "".join(
        f'<div class="mr-narr-card">'
        f'<div class="mr-narr-kicker">{title}</div>'
        f'<p class="mr-narr-text">{body_html}</p>'
        f"</div>"
        for title, body_html in items
    )
    return f'<div class="mr-narr-grid">{cards}</div>'


def render_stage_narrative(
    *,
    user_did: str,
    system_processed: str,
    actual_result: str,
    significance: str,
) -> None:
    st.markdown(
        build_stage_narrative_html(
            user_did=user_did,
            system_processed=system_processed,
            actual_result=actual_result,
            significance=significance,
        ),
        unsafe_allow_html=True,
    )


def build_dataset_types_summary_html(clean_df: pd.DataFrame, schema: Any) -> str:
    """Build a compact summary of column data types and missing values for Step 01."""
    num_cols = list(getattr(schema, "numeric_features", []) or [])
    cat_cols = list(getattr(schema, "categorical_features", []) or [])
    date_col = getattr(schema, "date_column", None)
    target_col = str(getattr(schema, "target_column", ""))
    excluded = sorted(set(getattr(schema, "id_columns", []) or []) | set(getattr(schema, "excluded_leakage_columns", []) or []))

    missing_by_col = clean_df.isna().sum()
    cols_with_na = [(str(c), int(cnt)) for c, cnt in missing_by_col.items() if int(cnt) > 0]
    if cols_with_na:
        na_desc = ", ".join(f"<code>{html.escape(c)}</code> ({cnt:,})" for c, cnt in cols_with_na[:6])
        if len(cols_with_na) > 6:
            na_desc += f", +{len(cols_with_na) - 6} more"
    else:
        na_desc = "0 missing values detected across all columns."

    def _fmt_cols(cols: list[str]) -> str:
        if not cols:
            return "None"
        shown = ", ".join(f"<code>{html.escape(str(c))}</code>" for c in cols[:6])
        if len(cols) > 6:
            shown += f" (+{len(cols) - 6} more)"
        return shown

    cards = [
        (
            "Number columns",
            f"{len(num_cols)} columns",
            _fmt_cols(num_cols),
            "",
        ),
        (
            "Category columns",
            f"{len(cat_cols)} columns",
            _fmt_cols(cat_cols),
            "is-info",
        ),
        (
            "Prediction and date columns",
            f"Target: {html.escape(target_col)}",
            f"Date: <code>{html.escape(str(date_col)) if date_col else 'None'}</code> · Excluded/ID: {_fmt_cols(excluded)}",
            "",
        ),
        (
            "Missing Value Breakdown",
            f"{int(clean_df.isna().sum().sum()):,} missing cells",
            na_desc,
            "is-warn" if cols_with_na else "",
        ),
    ]
    cards_html = "".join(
        f'<div class="mr-kv-card {cls}">'
        f'<div class="mr-bm-label">{title}</div>'
        f'<div class="mr-kv-val">{val}</div>'
        f'<p class="mr-bm-desc">{desc}</p>'
        f"</div>"
        for title, val, desc, cls in cards
    )
    return f'<div class="mr-kv-grid">{cards_html}</div>'


def render_dataset_types_summary(clean_df: pd.DataFrame, schema: Any) -> None:
    st.markdown(build_dataset_types_summary_html(clean_df, schema), unsafe_allow_html=True)


def build_model_details_cards_html(art: Any) -> str:
    """Build readable Model Details cards for Step 02 using saved BaselineArtifact metadata."""
    meta = dict(getattr(art, "metadata", {}) or {})
    n_est = meta.get("n_estimators", "160")
    max_d = meta.get("max_depth", "16")
    min_leaf = meta.get("min_samples_leaf", "2")
    schema = art.schema
    n_num = len(getattr(schema, "numeric_features", []) or [])
    n_cat = len(getattr(schema, "categorical_features", []) or [])
    has_date = bool(getattr(schema, "date_column", None))
    created_txt = html.escape(str(getattr(art, "created_at", "") or "")[:19].replace("T", " "))
    frozen_txt = "Frozen & Verified" if getattr(art, "is_frozen", True) else "Active"

    cards = [
        (
            "Model Architecture",
            "RandomForestRegressor",
            f"Version: <code>{html.escape(str(art.model_version))}</code> · Auxiliary detector: <code>IsolationForest</code>",
            "",
        ),
        (
            "Frozen Model Status",
            frozen_txt,
            f"SHA-256 fingerprint: <code>{html.escape(str(art.model_hash))}</code> · Trained: {created_txt or 'Unknown'} UTC",
            "",
        ),
        (
            "Training Parameters & Seed",
            f"Seed: {int(art.seed)}",
            f"<code>n_estimators={html.escape(str(n_est))}</code> · <code>max_depth={html.escape(str(max_d))}</code> · <code>min_samples_leaf={html.escape(str(min_leaf))}</code>",
            "is-info",
        ),
        (
            "Model Input Features",
            f"{len(schema.model_input_columns)} columns",
            f"{n_num} numeric · {n_cat} categorical{' · 1 calendar date' if has_date else ''} · Predict <code>{html.escape(str(schema.target_column))}</code>",
            "",
        ),
    ]
    cards_html = "".join(
        f'<div class="mr-kv-card {cls}">'
        f'<div class="mr-bm-label">{title}</div>'
        f'<div class="mr-kv-val">{val}</div>'
        f'<p class="mr-bm-desc">{desc}</p>'
        f"</div>"
        for title, val, desc, cls in cards
    )
    return f'<div class="mr-kv-grid">{cards_html}</div>'


def render_model_details_cards(art: Any) -> None:
    st.markdown(build_model_details_cards_html(art), unsafe_allow_html=True)


def build_incident_details_cards_html(
    run_record: dict[str, Any],
    *,
    target_unit: str = "units",
    batch_label: str | None = None,
    n_mutated: int | None = None,
    n_total: int | None = None,
) -> str:
    """Build Step 03 Incident Simulation metric cards from saved experiment record."""
    inc_cfg = run_record.get("incident_config") or {}
    eval_dict = run_record.get("evaluation") or {}
    cs = run_record.get("summary") or {}

    resolved_batch = display_batch_label(run_record.get("evaluation_split"), batch_label)
    scenario_label = _friendly_scenario_label(cs.get("scenario") or inc_cfg.get("scenario"))
    target_feat = cs.get("target_feature") or inc_cfg.get("target_feature") or "None (unchanged copy)"
    severity_txt = str(cs.get("severity_label") or inc_cfg.get("severity_label") or "None").strip() or "None"


    params = inc_cfg.get("parameters") or {}
    mut_cnt = n_mutated if n_mutated is not None else params.get("n_affected")
    tot_cnt = n_total if n_total is not None else int(eval_dict.get("n_rows", 0) or 0)
    if str(cs.get("scenario") or inc_cfg.get("scenario")) == "clean":
        mut_cnt = 0
    mut_txt = "Count unavailable" if mut_cnt is None else f"{mut_cnt:,} rows"
    if tot_cnt and mut_cnt is not None:
        mut_txt = f"{mut_cnt:,} / {tot_cnt:,} ({mut_cnt / tot_cnt:.1%})"

    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    clean_m = eval_dict.get("clean_metrics") or {}
    corr_m = eval_dict.get("corrupted_metrics") or {}
    has_labels = bool(eval_dict.get("has_labels", cs.get("has_labels", False)))

    if has_labels and clean_m.get("mae") is not None and corr_m.get("mae") is not None:
        c_mae = float(clean_m["mae"])
        k_mae = float(corr_m["mae"])
        delta = k_mae - c_mae
        mae_val_txt = f"{c_mae:,.2f} → {k_mae:,.2f} {safe_unit}"
        mae_desc = f"Before: <strong>{c_mae:,.2f}</strong> · After: <strong>{k_mae:,.2f}</strong> (Change: <strong>{delta:+,.2f}</strong>)"
        mae_cls = "is-err" if delta > 1e-6 else ""
    else:
        mae_val_txt = "No score available"
        mae_desc = "The actual answers or error scores are missing."
        mae_cls = "is-info"

    cards = [
        (
            "Rows used",
            html.escape(resolved_batch),
            f"Rows used for this check — <strong>{tot_cnt:,}</strong>",
            "is-info",
        ),
        (
            "Test problem",
            html.escape(scenario_label),
            f"Column: <code>{html.escape(str(target_feat))}</code>",
            "is-warn" if str(cs.get("scenario")) != "clean" else "",
        ),
        (
            "Affected rows",
            html.escape(mut_txt),
            f"Test setting — {html.escape(severity_txt)}",
            "is-warn" if mut_cnt and mut_cnt > 0 else "",
        ),
        (
            "Average error before and after",
            mae_val_txt,
            mae_desc,
            mae_cls,
        ),
    ]
    cards_html = "".join(
        f'<div class="mr-kv-card {cls}">'
        f'<div class="mr-bm-label">{title}</div>'
        f'<div class="mr-kv-val">{val}</div>'
        f'<p class="mr-bm-desc">{desc}</p>'
        f"</div>"
        for title, val, desc, cls in cards
    )
    return f'<div class="mr-kv-grid">{cards_html}</div>'


def build_incident_impact_html(
    run_record: dict[str, Any],
    *,
    target_unit: str = "units",
    mean_pred_drift: float | None = None,
) -> str:
    """Explain the actual observed impact of the simulated incident."""
    ev = run_record.get("evaluation") or {}
    before = (ev.get("clean_metrics") or {}).get("mae")
    after = (ev.get("corrupted_metrics") or {}).get("mae")
    unit = html.escape(target_unit)
    if before is None or after is None:
        message = "Without actual answers, we can compare predictions but cannot tell which were closer."
    elif before == after:
        message = f"Average error stayed at <strong>{display_number(before)} {unit}</strong>. "
    else:
        direction = "increased" if after > before else "decreased"
        message = f"Average error <strong>{direction} by {display_number(abs(after - before))} {unit}</strong> on this copy. Lower is better."
    if mean_pred_drift is not None:
        message += f" The average prediction in the saved chart changed by {display_number(mean_pred_drift, signed=True)} {unit}."
    return f'<div class="mr-explain-panel"><p class="mr-explain-body">{message}</p></div>'


def build_diagnosis_highlights_html(diag_dict: dict[str, Any], eval_dict: dict[str, Any]) -> str:
    """Build Step 04 summary metric cards for detected features, causes, severity, and row anomalies."""
    findings = list(diag_dict.get("feature_findings") or [])
    flagged = [f for f in findings if f.get("is_flagged_error")]
    flagged_names = ", ".join(str(f.get("feature")) for f in flagged) if flagged else "None"
    causes_txt = ", ".join(sorted({cause(f) for f in flagged})) or "No column flagged"
    max_sev = max((float(f.get("severity_score", 0.0)) for f in findings), default=0.0)
    top_feat = max(findings, key=lambda f: float(f.get("severity_score", 0.0)))["feature"] if findings else "-"

    row_anom = diag_dict.get("row_anomaly_summary") or {}
    anom_rate = row_anom.get("anomaly_rate")
    base_rate = row_anom.get("train_baseline_anomaly_rate")
    if anom_rate is not None:
        anom_val = f"{float(anom_rate):.1%}"
        anom_desc = "These rows look unusual. This alone does not prove a mistake."
        if base_rate is not None:
            anom_desc += f" During training, {base_rate:.1%} looked unusual."
    else:
        anom_val = "Unavailable"
        anom_desc = "No row score was recorded."

    cards = [
        (
            "Columns to check",
            html.escape(flagged_names),
            f"{len(flagged)} of {len(findings)} columns flagged.",
            "is-warn" if flagged else "",
        ),
        (
            "Possible reasons",
            html.escape(causes_txt),
            "Compare each column with the training rows below.",
            "is-warn" if flagged else "",
        ),
        (
            "Highest severity",
            f"{max_sev:,.2f} / 1.00" if findings else "Unavailable",
            f"Highest score for <code>{html.escape(str(top_feat))}</code>." if max_sev else "No positive severity score.",
            "is-err" if max_sev >= 0.70 else ("is-warn" if max_sev >= 0.35 else ""),
        ),
        (
            "Unusual rows",
            anom_val,
            anom_desc,
            "is-info",
        ),
    ]
    cards_html = "".join(
        f'<div class="mr-kv-card {cls}">'
        f'<div class="mr-bm-label">{title}</div>'
        f'<div class="mr-kv-val">{val}</div>'
        f'<p class="mr-bm-desc">{desc}</p>'
        f"</div>"
        for title, val, desc, cls in cards
    )
    return f'<div class="mr-kv-grid">{cards_html}</div>'


def build_manual_review_warnings_html(diag_dict: dict[str, Any]) -> str:
    """Surface explicit manual-review warnings and schema issues from saved DiagnosisReport."""
    issues = list(diag_dict.get("schema_issues") or [])
    review_items = [
        f for f in (diag_dict.get("feature_findings") or []) if f.get("requires_manual_review")
    ]
    overall = str(diag_dict.get("overall_status") or "")
    if not issues and not review_items and overall not in ("manual_review_required", "schema_invalid"):
        return ""

    bullets: list[str] = []
    for iss in issues:
        bullets.append(f"<li><strong>Check the required columns.</strong> {html.escape(warning_text(iss))}</li>")
    for f in review_items:
        feat = html.escape(str(f.get("feature")))
        bullets.append(
            f"<li><strong>Check {feat}</strong> — {html.escape(cause(f))}. "
            f"{html.escape(evidence(f))} {html.escape(review_action(f))}</li>"
        )
    if not bullets:
        bullets.append("<li>The cause is unclear. Compare these rows with the source before trying a fix.</li>")

    return (
        '<div class="mr-explain-panel is-warn">'
        '<div class="mr-explain-title">Please check before making changes</div>'
        f'<ul class="mr-explain-list">{"".join(bullets)}</ul>'
        "</div>"
    )


def build_recovery_scale_html(recovery_pct: float | None, original_mae: float | None,
                              repaired_mae: float | None, unit: str) -> str:
    """Scale the bar to include both the saved result and the original-error marker."""
    if recovery_pct is None or not np.isfinite(recovery_pct) or recovery_pct < 0:
        return ""
    scale = max(100.0, recovery_pct)
    marker = 100.0 / scale * 100
    width = recovery_pct / scale * 100
    result = f"{recovery_pct:,.1f}%"
    note = ""
    if recovery_pct > 100:
        if original_mae is not None and repaired_mae is not None and repaired_mae < original_mae:
            note = (
                f"Average error fell from <strong>{display_number(original_mae)}</strong> before the incident "
                f"to <strong>{display_number(repaired_mae)} {html.escape(unit)}</strong> after the fix. "
            )
        extra = recovery_pct - 100
        if extra >= 0.05:
            note += (
                f"The fix removed all the error added by the incident, then cut the error by another "
                f"<strong>{extra:,.1f}% of that added amount</strong>."
            )
        else:
            note += "The fix removed all the extra error and brought it slightly below its original level."
    elif recovery_pct == 100:
        note = "The fix removed all the extra error and returned predictions to their original average error."
    elif recovery_pct == 0:
        note = "The fix removed none of the extra error."
    else:
        note = "The fix removed some of the extra error. Average error is still above its original level."
    # Keep the reference label inside the chart even for unusually large recoveries.
    align = "left: 0;" if marker < 50 else ""
    return (
        f'<div><strong>Error recovery · {result}</strong></div>'
        f'<div class="mr-recovery-scale" style="--baseline:{marker:.8f}%" role="img" '
        f'aria-label="Recovery {result}. The marker at 100% means the original average error.">'
        f'<div class="mr-recovery-fill" style="width:{width:.8f}%"></div>'
        f'<div class="mr-recovery-mark"><span style="{align}">100%</span></div></div>'
        f'<p class="mr-explain-body">{note}</p>'
    )


def build_recovery_comparison_html(eval_dict: dict[str, Any], target_unit: str = "units") -> str:
    """Build Step 05 Clean vs Corrupted vs Repaired MAE/RMSE/R² comparison + Recovery % (never called accuracy)."""
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    has_labels = bool(eval_dict.get("has_labels", False))
    clean_m = eval_dict.get("clean_metrics") or {}
    corr_m = eval_dict.get("corrupted_metrics") or {}
    rec_id = eval_dict.get("recommended_candidate_id")
    cands = list(eval_dict.get("candidate_evaluations") or [])
    rec_cand = next((c for c in cands if c.get("candidate_id") == rec_id), None)

    outcome_label, pill_cls, _, _ = _friendly_outcome_tuple(eval_dict.get("recommendation_outcome"))

    if not has_labels or not clean_m or not corr_m:
        return (
            '<div class="mr-explain-panel is-info"><p class="mr-explain-body">'
            "Only the data checks were possible. Include actual answers to measure error and recovery."
            "</p></div>"
        )

    rep_m = (rec_cand or {}).get("metrics") or {}
    rec_pct = rep_m.get("recovery_pct")
    rec_pct_txt = f"{float(rec_pct):.1f}%" if rec_pct is not None else "N/A"
    rec_name = html.escape(plain(rec_id))

    def _fmt_num(val: Any, decimals: int = 2) -> str:
        if val is None:
            return "N/A"
        return f"{float(val):,.{decimals}f}"

    def _fmt_r2(val: Any) -> str:
        if val is None:
            return "N/A"
        fv = float(val)
        return f"{fv:.3f}"

    top_cards = [
        (
            "Recommended Repair",
            rec_name,
            f'<span class="mr-status-pill {pill_cls}">{html.escape(outcome_label)}</span>',
            "",
        ),
        (
            "Error Recovery %",
            rec_pct_txt,
            RECOVERY_GUIDE,
            "is-info",
        ),
        (
            "Average error (MAE)",
            f"{_fmt_num(clean_m.get('mae'))} → {_fmt_num(corr_m.get('mae'))} → {_fmt_num(rep_m.get('mae'))} {safe_unit}",
            "Before → After the test → Suggested fix. Lower is better.",
            "",
        ),
    ]
    top_html = "".join(
        f'<div class="mr-kv-card {cls}">'
        f'<div class="mr-bm-label">{title}</div>'
        f'<div class="mr-kv-val">{val}</div>'
        f'<p class="mr-bm-desc">{desc}</p>'
        f"</div>"
        for title, val, desc, cls in top_cards
    )

    rep_row_label = f"Repaired ({rec_name})" if rec_cand else "Repaired (None Applied)"
    rep_mae_cell = f"{_fmt_num(rep_m.get('mae'))} {safe_unit}" if rep_m.get("mae") is not None else "N/A"
    rep_rmse_cell = f"{_fmt_num(rep_m.get('rmse'))} {safe_unit}" if rep_m.get("rmse") is not None else "N/A"
    rep_r2_cell = _fmt_r2(rep_m.get("r2"))

    table_html = (
        '<div class="mr-gen-table-wrap">'
        '<table class="mr-gen-table">'
        "<thead><tr>"
        f"<th>Stage</th><th>MAE ({safe_unit})</th><th>RMSE ({safe_unit})</th><th>R² (higher is better)</th><th>Error Recovery %</th>"
        "</tr></thead>"
        "<tbody>"
        f"<tr><td>Before the test</td><td>{_fmt_num(clean_m.get('mae'))} {safe_unit}</td><td>{_fmt_num(clean_m.get('rmse'))} {safe_unit}</td><td>{_fmt_r2(clean_m.get('r2'))}</td><td>Starting point</td></tr>"
        f"<tr><td>Test copy</td><td>{_fmt_num(corr_m.get('mae'))} {safe_unit}</td><td>{_fmt_num(corr_m.get('rmse'))} {safe_unit}</td><td>{_fmt_r2(corr_m.get('r2'))}</td><td>Before repair</td></tr>"
        f"<tr><td>{rep_row_label}</td><td>{rep_mae_cell}</td><td>{rep_rmse_cell}</td><td>{rep_r2_cell}</td><td>{html.escape(rec_pct_txt)}</td></tr>"
        "</tbody></table></div>"
    )
    return f'<div class="mr-kv-grid">{top_html}</div>{table_html}'


def build_recovery_explanation_html(run_record: dict[str, Any], target_unit: str = "units") -> str:
    result = html.escape(repair_result(run_record, target_unit))
    return f'<div class="mr-explain-panel"><p class="mr-explain-body">{result}</p></div>'


def build_final_report_summary_html(
    record: dict[str, Any],
    art: Any | None,
    run_record: dict[str, Any],
    target_unit: str = "units",
) -> str:
    """Build Step 06 Final Experiment Report cards, remaining warnings, and complete workflow summary."""
    cs = run_record.get("summary") or {}
    diag_dict = run_record.get("diagnosis") or {}
    inc_cfg = run_record.get("incident_config") or {}
    file_name = html.escape(str(record.get("file_name") or "this file"))
    target = html.escape(str(record.get("target_column") or "the selected number"))
    params = inc_cfg.get("parameters") or {}
    scenario = cs.get("scenario") or inc_cfg.get("scenario")
    change = experiment_change(scenario, cs.get("target_feature") or inc_cfg.get("target_feature"), params)
    count = 0 if scenario == "clean" else params.get("n_affected")
    rows = f" Rows affected — {count:,}." if count is not None else ""
    flagged = ", ".join(diag_dict.get("flagged_features") or [])
    test = (getattr(art, "baseline_metrics", {}) or {}).get("test", {}).get("mae")
    baseline = ""
    if test is not None and run_record.get("model_hash") and getattr(art, "model_hash", None) == run_record.get("model_hash"):
        baseline = f" Average test error was {display_number(test)} {html.escape(target_unit)}."
    notes = "".join(
        f'<p class="mr-explain-body">{html.escape(warning_text(w))}</p>'
        for w in (record.get("validation_summary") or {}).get("warnings", [])
    )
    return (
        '<div class="mr-explain-panel">'
        f'<div class="mr-explain-title">{file_name} · {readable_date(run_record.get("created_at"))}</div>'
        f'<p class="mr-explain-body">The model learned to predict <strong>{target}</strong>.{baseline} '
        f'{html.escape(change)}{rows} Columns flagged by the checks — <strong>{html.escape(flagged or "None")}</strong>.</p>'
        f'<p class="mr-explain-body">{html.escape(repair_result(run_record, target_unit))}</p>{notes}</div>'
        + build_saved_run_metrics_html(run_record)
        + f'<p class="mr-bm-desc">Lower MAE means smaller mistakes. {RECOVERY_GUIDE}</p>'
        + build_manual_review_warnings_html(diag_dict)
    )


def plot_saved_feature_shift_summary(
    findings: list[dict[str, Any]],
    target_feature: str | None = None,
    theme: str = "light",
) -> go.Figure:
    """Fallback chart for legacy runs without stored row vectors: Train vs Incoming summary metrics."""
    t = get_theme_tokens(theme)
    chosen_f = None
    if target_feature:
        chosen_f = next((f for f in findings if f.get("feature") == target_feature), None)
    if chosen_f is None and findings:
        chosen_f = max(findings, key=lambda f: float(f.get("severity_score", 0.0)))

    if chosen_f is None:
        fig = go.Figure()
        fig.update_layout(title="Saved Feature Shift Summary (No feature metrics recorded)")
        return _apply_chart_theme(fig, theme, height=310)

    feat_name = str(chosen_f.get("feature") or "feature")
    metrics_x = ["Missing Rate (%)", "Extreme values (%)", "Outside limits or new (%)"]
    train_y = [float(chosen_f["train_missing_rate"]) * 100 if chosen_f.get("train_missing_rate") is not None else None, None, None]
    inc_y = [
        float(chosen_f.get("incoming_missing_rate", 0.0)) * 100.0,
        float(chosen_f.get("extreme_outlier_rate", 0.0)) * 100.0,
        float(chosen_f.get("schema_violation_rate", 0.0)) * 100.0,
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Clean Training Reference",
            x=metrics_x,
            y=train_y,
            marker_color=t["neutral_series"],
            text=[f"{v:.1f}%" if v is not None else "" for v in train_y],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Simulated Batch",
            x=metrics_x,
            y=inc_y,
            marker_color=t["danger"],
            text=[f"{v:.1f}%" for v in inc_y],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Checks for {feat_name}",
        barmode="group",
        yaxis_title="Rate (%)",
        yaxis=dict(range=[0.0, max(max((v for v in inc_y + train_y if v is not None), default=0.0) * 1.25, 10.0)]),
        margin=dict(l=20, r=20, t=52, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_chart_theme(fig, theme, height=340)


def plot_saved_error_impact(
    eval_dict: dict[str, Any],
    target_unit: str = "units",
    theme: str = "light",
) -> go.Figure:
    """Fallback chart for legacy runs without stored scatter vectors: Clean vs Corrupted error impact."""
    t = get_theme_tokens(theme)
    clean_m = eval_dict.get("clean_metrics") or {}
    corr_m = eval_dict.get("corrupted_metrics") or {}
    if not eval_dict.get("has_labels") or not clean_m or not corr_m:
        fig = go.Figure()
        fig.update_layout(title="Error scores unavailable")
        return _apply_chart_theme(fig, theme, height=310)

    x_labels = ["MAE", "RMSE"]
    clean_vals = [float(clean_m.get("mae", 0.0)), float(clean_m.get("rmse", 0.0))]
    corr_vals = [float(corr_m.get("mae", 0.0)), float(corr_m.get("rmse", 0.0))]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Clean Reference",
            x=x_labels,
            y=clean_vals,
            marker_color=t["neutral_series"],
            text=[f"{v:,.2f}" for v in clean_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Test copy",
            x=x_labels,
            y=corr_vals,
            marker_color=t["danger"],
            text=[f"{v:,.2f}" for v in corr_vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Before and after ({target_unit})",
        barmode="group",
        yaxis_title=f"Error ({target_unit})",
        yaxis=dict(range=[0.0, max(clean_vals + corr_vals, default=1.0) * 1.22]),
        margin=dict(l=20, r=20, t=52, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_chart_theme(fig, theme, height=340)
