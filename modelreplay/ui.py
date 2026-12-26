"""Design system, SVG iconography, animated workflow, and theme-aware Plotly charts."""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


THEMES: dict[str, dict[str, str]] = {
    "light": {
        "name": "light",
        "bg": "#F6F8F9",
        "surface": "#FFFFFF",
        "surface_alt": "#EEF3F5",
        "sidebar_bg": "#F1F5F6",
        "border": "#D7E0E4",
        "border_strong": "#B7C6CD",
        "text": "#0F1E26",
        "text_secondary": "#374C57",
        "text_muted": "#5C717D",
        "accent": "#0F766E",
        "accent_hover": "#0B5E58",
        "accent_btn_text": "#FFFFFF",
        "accent_soft": "#E3F3F1",
        "danger": "#BE123C",
        "danger_soft": "#FFEBEF",
        "warn": "#B45309",
        "warn_soft": "#FEF3C7",
        "ok": "#0F766E",
        "ok_soft": "#CCFBF1",
        "info": "#0369A1",
        "info_soft": "#E0F2FE",
        "neutral_series": "#334155",
        "muted_series": "#94A3B8",
        "grid": "rgba(15, 30, 38, 0.08)",
        "shadow": "0 1px 3px rgba(15, 30, 38, 0.06), 0 4px 12px rgba(15, 30, 38, 0.03)",
        "plotly_template": "plotly_white",
    },
    "dark": {
        "name": "dark",
        "bg": "#0B1215",
        "surface": "#121D22",
        "surface_alt": "#18262C",
        "sidebar_bg": "#0F191E",
        "border": "#24363F",
        "border_strong": "#364E59",
        "text": "#ECF3F5",
        "text_secondary": "#BFD0D8",
        "text_muted": "#8AA0AB",
        "accent": "#2DD4BF",
        "accent_hover": "#5EEAD4",
        "accent_btn_text": "#052E2B",
        "accent_soft": "#103532",
        "danger": "#FB7185",
        "danger_soft": "#3D131D",
        "warn": "#FBBF24",
        "warn_soft": "#38270A",
        "ok": "#2DD4BF",
        "ok_soft": "#113834",
        "info": "#38BDF8",
        "info_soft": "#0E2B3E",
        "neutral_series": "#CBD5E1",
        "muted_series": "#64748B",
        "grid": "rgba(236, 243, 245, 0.09)",
        "shadow": "0 2px 6px rgba(0, 0, 0, 0.35), 0 8px 20px rgba(0, 0, 0, 0.22)",
        "plotly_template": "plotly_dark",
    },
}


def get_theme_tokens(theme: str = "light") -> dict[str, str]:
    return THEMES["dark"] if theme == "dark" else THEMES["light"]


def svg_icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Crisp inline stroke icons (1.6px stroke) with consistent geometry."""
    paths = {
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
    }
    body = paths.get(name, paths["layers"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.75" '
        f'stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;vertical-align:middle;">'
        f"{body}</svg>"
    )


def apply_custom_styles(theme: str = "light") -> None:
    """Inject consistent custom CSS tokens, typography, transitions, and theme overrides."""
    t = get_theme_tokens(theme)
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {{
    --mr-bg: {t['bg']};
    --mr-surface: {t['surface']};
    --mr-surface-alt: {t['surface_alt']};
    --mr-sidebar: {t['sidebar_bg']};
    --mr-border: {t['border']};
    --mr-border-strong: {t['border_strong']};
    --mr-text: {t['text']};
    --mr-text-secondary: {t['text_secondary']};
    --mr-text-muted: {t['text_muted']};
    --mr-accent: {t['accent']};
    --mr-accent-hover: {t['accent_hover']};
    --mr-accent-btn-text: {t['accent_btn_text']};
    --mr-accent-soft: {t['accent_soft']};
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

@keyframes mrFadeSlideUp {{
    from {{ opacity: 0; transform: translateY(8px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}

@keyframes mrFlowTrack {{
    0% {{ background-position: 0% 50%; }}
    100% {{ background-position: 200% 50%; }}
}}

@keyframes mrDotLive {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    50% {{ transform: scale(1.35); opacity: 0.65; }}
}}

html, body, .stApp {{
    background-color: var(--mr-bg) !important;
    color: var(--mr-text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-variant-numeric: tabular-nums;
}}

header[data-testid="stHeader"] {{
    background-color: transparent !important;
    border-bottom: 1px solid var(--mr-border);
}}

[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
#MainMenu {{
    display: none !important;
}}

.main .block-container,
[data-testid="stMainBlockContainer"] {{
    padding-top: 1.75rem;
    padding-bottom: 3rem;
    max-width: 1440px !important;
    animation: mrFadeSlideUp 280ms cubic-bezier(0.2, 0.8, 0.2, 1);
}}

h1, h2, h3, h4, h5, h6 {{
    color: var(--mr-text) !important;
    letter-spacing: -0.015em;
}}

p, li, span, label, div.stMarkdown {{
    color: var(--mr-text);
}}

.stCaption, [data-testid="stCaptionContainer"] p {{
    color: var(--mr-text-muted) !important;
}}

code {{
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
    background-color: var(--mr-surface-alt) !important;
    color: var(--mr-accent) !important;
    padding: 0.12rem 0.36rem;
    border-radius: 0.3rem;
    border: 1px solid var(--mr-border);
    font-size: 0.84em;
    word-break: normal;
    overflow-wrap: break-word;
}}

/* Sidebar styling */
section[data-testid="stSidebar"] {{
    background-color: var(--mr-sidebar) !important;
    border-right: 1px solid var(--mr-border) !important;
}}

section[data-testid="stSidebar"] * {{
    color: var(--mr-text);
}}

section[data-testid="stSidebar"] .stRadio > div {{
    gap: 0.25rem;
}}

section[data-testid="stSidebar"] .stRadio label {{
    padding: 0.45rem 0.65rem;
    border-radius: 0.45rem;
    border: 1px solid transparent;
    transition: background-color 150ms ease, border-color 150ms ease;
}}

section[data-testid="stSidebar"] .stRadio label:hover {{
    background-color: var(--mr-surface-alt);
    border-color: var(--mr-border);
}}

/* Metric cards */
div[data-testid="stMetric"] {{
    background-color: var(--mr-surface) !important;
    border: 1px solid var(--mr-border) !important;
    border-radius: 0.65rem;
    padding: 0.85rem 1rem;
    box-shadow: var(--mr-shadow);
    transition: border-color 180ms ease, transform 180ms ease;
}}

div[data-testid="stMetric"]:hover {{
    border-color: var(--mr-accent) !important;
    transform: translateY(-1px);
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

/* Buttons */
button[kind="primary"] {{
    background-color: var(--mr-accent) !important;
    color: var(--mr-accent-btn-text) !important;
    border: 1px solid var(--mr-accent) !important;
    border-radius: 0.5rem !important;
    font-weight: 600 !important;
    transition: background-color 160ms ease, transform 140ms ease, box-shadow 160ms ease !important;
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
    transform: translateY(-1px);
}}

button[kind="secondary"] {{
    background-color: var(--mr-surface) !important;
    color: var(--mr-text) !important;
    border: 1px solid var(--mr-border-strong) !important;
    border-radius: 0.5rem !important;
    font-weight: 500 !important;
    transition: background-color 160ms ease, border-color 160ms ease, transform 140ms ease !important;
}}

button[kind="secondary"]:hover:not(:disabled) {{
    background-color: var(--mr-surface-alt) !important;
    border-color: var(--mr-accent) !important;
    transform: translateY(-1px);
}}

/* Inputs, selectboxes, expanders, tabs */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] > div {{
    background-color: var(--mr-surface) !important;
    border-color: var(--mr-border-strong) !important;
    color: var(--mr-text) !important;
    border-radius: 0.45rem !important;
}}

div[data-baseweb="select"] span,
div[data-baseweb="input"] input {{
    color: var(--mr-text) !important;
}}

div[data-testid="stExpander"] {{
    background-color: var(--mr-surface) !important;
    border: 1px solid var(--mr-border) !important;
    border-radius: 0.6rem !important;
}}

div[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--mr-surface) !important;
    border: 1px dashed var(--mr-border-strong) !important;
    border-radius: 0.6rem !important;
}}

button[data-baseweb="tab"] {{
    color: var(--mr-text-secondary) !important;
    border-radius: 0.4rem 0.4rem 0 0 !important;
    transition: color 150ms ease, background-color 150ms ease;
}}

button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--mr-accent) !important;
    font-weight: 600 !important;
}}

div[data-testid="stProgress"] > div > div > div > div {{
    background-color: var(--mr-accent) !important;
}}

/* Custom Lab Components */
.mr-brand-block {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.25rem 0 0.5rem 0;
}}

.mr-brand-mark {{
    width: 34px;
    height: 34px;
    border-radius: 8px;
    background-color: var(--mr-accent-soft);
    border: 1px solid var(--mr-accent);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--mr-accent);
}}

.mr-brand-name {{
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--mr-text);
    line-height: 1.15;
}}

.mr-brand-sub {{
    font-size: 0.76rem;
    color: var(--mr-text-muted);
}}

.mr-hero {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 5px solid var(--mr-accent);
    border-radius: 0.75rem;
    padding: 1.35rem 1.6rem;
    box-shadow: var(--mr-shadow);
    margin-bottom: 1.25rem;
    transition: border-color 180ms ease;
}}

.mr-hero-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.5rem;
}}

.mr-eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--mr-accent);
    background-color: var(--mr-accent-soft);
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
}}

.mr-live-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: var(--mr-accent);
    animation: mrDotLive 2.2s ease-in-out infinite;
}}

.mr-hero h1 {{
    margin: 0;
    font-size: 1.75rem;
    font-weight: 700;
    color: var(--mr-text) !important;
    line-height: 1.25;
}}

.mr-hero p {{
    margin: 0.45rem 0 0 0;
    color: var(--mr-text-secondary) !important;
    font-size: 0.96rem;
    line-height: 1.5;
    max-width: 76ch;
}}

.mr-page-header {{
    display: flex;
    align-items: flex-start;
    gap: 0.85rem;
    padding-bottom: 0.85rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid var(--mr-border);
}}

.mr-page-icon {{
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background-color: var(--mr-accent-soft);
    border: 1px solid var(--mr-border);
    color: var(--mr-accent);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-top: 2px;
    flex-shrink: 0;
}}

.mr-page-title {{
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--mr-text);
    margin: 0;
    line-height: 1.2;
}}

.mr-page-sub {{
    color: var(--mr-text-muted);
    font-size: 0.92rem;
    margin: 0.25rem 0 0 0;
}}

.mr-section-title {{
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 1.08rem;
    font-weight: 600;
    color: var(--mr-text);
    margin: 1.15rem 0 0.6rem 0;
}}

.mr-card {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.65rem;
    padding: 1rem 1.15rem;
    box-shadow: var(--mr-shadow);
    transition: border-color 180ms ease, transform 180ms ease;
}}

.mr-card:hover {{
    border-color: var(--mr-border-strong);
    transform: translateY(-1px);
}}

.mr-callout {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 4px solid var(--mr-accent);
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
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    font-family: 'Inter', sans-serif;
}}

.mr-pill-ok {{ background-color: var(--mr-ok-soft); color: var(--mr-ok); border: 1px solid var(--mr-ok); }}
.mr-pill-warn {{ background-color: var(--mr-warn-soft); color: var(--mr-warn); border: 1px solid var(--mr-warn); }}
.mr-pill-err {{ background-color: var(--mr-danger-soft); color: var(--mr-danger); border: 1px solid var(--mr-danger); }}
.mr-pill-info {{ background-color: var(--mr-info-soft); color: var(--mr-info); border: 1px solid var(--mr-info); }}

.mr-sidebar-status {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.55rem;
    padding: 0.7rem 0.85rem;
    margin-bottom: 0.55rem;
    font-size: 0.84rem;
}}

.mr-sidebar-status-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    margin-bottom: 0.2rem;
}}

.mr-mono-chip {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: var(--mr-text-muted);
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    padding: 0.1rem 0.4rem;
    border-radius: 0.3rem;
}}

/* Animated 6-step replay pipeline */
.mr-pipeline-wrap {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.75rem;
    padding: 1.15rem 1.1rem;
    box-shadow: var(--mr-shadow);
    margin: 0.5rem 0 1.25rem 0;
}}

.mr-pipeline-track {{
    height: 3px;
    width: 100%;
    border-radius: 999px;
    margin-bottom: 1rem;
    background: linear-gradient(
        90deg,
        var(--mr-border) 0%,
        var(--mr-accent) 35%,
        var(--mr-info) 65%,
        var(--mr-border) 100%
    );
    background-size: 200% 100%;
    animation: mrFlowTrack 4.5s linear infinite;
}}

.mr-pipeline-grid {{
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.65rem;
}}

@media (max-width: 1024px) {{
    .mr-pipeline-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (max-width: 580px) {{
    .mr-pipeline-grid {{
        grid-template-columns: 1fr;
    }}
}}

.mr-stage-card {{
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    border-top: 3px solid var(--mr-border-strong);
    border-radius: 0.55rem;
    padding: 0.85rem 0.8rem;
    transition: transform 180ms ease, border-color 180ms ease, background-color 180ms ease;
    animation: mrFadeSlideUp 360ms ease both;
}}

.mr-stage-card:nth-child(1) {{ animation-delay: 20ms; }}
.mr-stage-card:nth-child(2) {{ animation-delay: 60ms; }}
.mr-stage-card:nth-child(3) {{ animation-delay: 100ms; }}
.mr-stage-card:nth-child(4) {{ animation-delay: 140ms; }}
.mr-stage-card:nth-child(5) {{ animation-delay: 180ms; }}
.mr-stage-card:nth-child(6) {{ animation-delay: 220ms; }}

.mr-stage-card:hover {{
    transform: translateY(-2px);
    border-color: var(--mr-accent);
}}

.mr-stage-card.is-complete {{
    background-color: var(--mr-surface);
    border-top-color: var(--mr-ok);
    border-color: var(--mr-border-strong);
}}

.mr-stage-card.is-active {{
    background-color: var(--mr-surface);
    border-top-color: var(--mr-info);
    border-color: var(--mr-info);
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
    font-weight: 600;
    color: var(--mr-accent);
}}

.mr-stage-badge {{
    font-size: 0.68rem;
    font-weight: 600;
    padding: 0.1rem 0.42rem;
    border-radius: 999px;
    background-color: var(--mr-surface);
    color: var(--mr-text-muted);
    border: 1px solid var(--mr-border);
}}

.is-complete .mr-stage-badge {{
    background-color: var(--mr-ok-soft);
    color: var(--mr-ok);
    border-color: var(--mr-ok);
}}

.is-active .mr-stage-badge {{
    background-color: var(--mr-info-soft);
    color: var(--mr-info);
    border-color: var(--mr-info);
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
    font-size: 0.8rem;
    line-height: 1.4;
}}

/* Walkthrough comparison strip */
.mr-walk-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 0.5rem;
}}

@media (max-width: 900px) {{
    .mr-walk-grid {{
        grid-template-columns: 1fr;
    }}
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
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--mr-text);
    margin-bottom: 0.25rem;
}}

.mr-walk-note {{
    font-size: 0.8rem;
    color: var(--mr-text-secondary);
    line-height: 1.4;
}}

/* Overview hierarchical step-wise solution layout */
.mr-hier-wrap {{
    display: flex;
    flex-direction: column;
    align-items: stretch;
    margin-bottom: 1.25rem;
}}

.mr-hier-stem {{
    width: 2px;
    height: 18px;
    background-color: var(--mr-accent);
    margin: 0 auto;
}}

.mr-hier-why-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.85rem;
    padding-top: 0.85rem;
    border-top: 2px solid var(--mr-border-strong);
}}

.mr-hier-why-card {{
    position: relative;
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.65rem;
    padding: 0.9rem 1.05rem;
    box-shadow: var(--mr-shadow);
}}

.mr-hier-why-card::before {{
    content: "";
    position: absolute;
    top: -0.85rem;
    left: 50%;
    width: 2px;
    height: 0.85rem;
    background-color: var(--mr-border-strong);
}}

.mr-hier-branches {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem;
    padding-top: 0.95rem;
    border-top: 2px solid var(--mr-accent);
}}

.mr-hier-phase {{
    position: relative;
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-top: 3px solid var(--mr-accent);
    border-radius: 0.65rem;
    padding: 1rem 1.05rem;
    box-shadow: var(--mr-shadow);
}}

.mr-hier-phase::before {{
    content: "";
    position: absolute;
    top: -0.95rem;
    left: 50%;
    width: 2px;
    height: 0.95rem;
    background-color: var(--mr-accent);
}}

.mr-hier-phase-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.4rem;
}}

.mr-hier-phase-tag {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--mr-accent);
}}

.mr-hier-slide {{
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--mr-text-muted);
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    padding: 0.1rem 0.45rem;
    border-radius: 999px;
}}

.mr-hier-phase-title {{
    display: flex;
    align-items: center;
    gap: 0.42rem;
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--mr-text);
    margin-bottom: 0.75rem;
}}

.mr-hier-children {{
    margin-left: 0.45rem;
    padding-left: 0.95rem;
    border-left: 2px solid var(--mr-border-strong);
    display: flex;
    flex-direction: column;
    gap: 0.7rem;
}}

.mr-hier-step {{
    position: relative;
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    border-radius: 0.55rem;
    padding: 0.72rem 0.85rem;
}}

.mr-hier-step::before {{
    content: "";
    position: absolute;
    left: -0.95rem;
    top: 0.95rem;
    width: 0.85rem;
    height: 2px;
    background-color: var(--mr-border-strong);
}}

.mr-hier-step-title {{
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--mr-text);
    margin-bottom: 0.25rem;
}}

.mr-hier-step-desc {{
    font-size: 0.82rem;
    color: var(--mr-text-secondary);
    line-height: 1.45;
    margin: 0;
}}

@media (max-width: 1024px) {{
    .mr-hier-branches {{
        grid-template-columns: 1fr;
        border-top: none;
        padding-top: 0;
    }}
    .mr-hier-phase::before {{
        display: none;
    }}
}}

@media (max-width: 640px) {{
    .mr-hier-why-grid {{
        grid-template-columns: 1fr;
        border-top: none;
        padding-top: 0;
    }}
}}

/* Home landing page grids & auth panel */
.mr-feature-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.9rem 0 1.15rem 0;
}}

.mr-failure-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.65rem 0 1.25rem 0;
}}

.mr-feature-card {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.65rem;
    padding: 0.95rem 1.05rem;
    box-shadow: var(--mr-shadow);
}}

.mr-feature-head {{
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--mr-text);
    margin-bottom: 0.35rem;
}}

.mr-feature-desc {{
    font-size: 0.83rem;
    color: var(--mr-text-secondary);
    line-height: 1.48;
    margin: 0;
}}

.mr-auth-banner {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 4px solid var(--mr-accent);
    border-radius: 0.65rem;
    padding: 1rem 1.2rem;
    box-shadow: var(--mr-shadow);
    margin-bottom: 0.85rem;
}}

@media (max-width: 1024px) {{
    .mr-feature-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .mr-failure-grid {{
        grid-template-columns: 1fr;
    }}
}}

@media (max-width: 640px) {{
    .mr-feature-grid {{
        grid-template-columns: 1fr;
    }}
    .mr-hier-why-card::before {{
        display: none;
    }}
}}

/* Baseline Model & Validation Policy results metric cards */
.mr-bm-section {{
    display: flex;
    flex-direction: column;
    gap: 1.15rem;
    margin: 0.85rem 0 1.4rem 0;
}}

.mr-bm-group {{
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    border-radius: 0.7rem;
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
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--mr-text);
    letter-spacing: -0.01em;
}}

.mr-bm-group-meta {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--mr-text-secondary);
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    padding: 0.16rem 0.55rem;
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
    border-top: 3px solid var(--mr-accent);
    border-radius: 0.6rem;
    padding: 1rem 1.05rem;
    box-shadow: var(--mr-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.42rem;
}}

.mr-bm-label {{
    font-size: 0.79rem;
    font-weight: 600;
    color: var(--mr-text-secondary);
    letter-spacing: 0.02em;
}}

.mr-bm-value-row {{
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.45rem;
}}

.mr-bm-value {{
    font-size: clamp(1.08rem, 1.35vw, 1.36rem);
    font-weight: 700;
    color: var(--mr-text);
    font-variant-numeric: tabular-nums;
    line-height: 1.22;
    white-space: nowrap;
}}

.mr-bm-unit {{
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--mr-accent);
}}

.mr-bm-pill {{
    display: inline-flex;
    align-items: center;
    font-size: 0.77rem;
    font-weight: 600;
    color: var(--mr-accent);
    background-color: var(--mr-accent-soft);
    border: 1px solid var(--mr-accent);
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    white-space: nowrap;
    flex-shrink: 0;
}}

.mr-bm-desc {{
    margin: 0.18rem 0 0 0;
    font-size: 0.82rem;
    line-height: 1.48;
    color: var(--mr-text-secondary);
}}

@media (max-width: 760px) {{
    .mr-bm-grid, .mr-split-grid, .mr-gen-gaps {{
        grid-template-columns: 1fr;
    }}
}}

/* Frozen baseline status banner */
.mr-frozen-banner {{
    background-color: var(--mr-accent-soft);
    border: 1px solid var(--mr-accent);
    border-left: 4px solid var(--mr-accent);
    border-radius: 0.6rem;
    padding: 0.78rem 1rem;
    margin: 0.35rem 0 1rem 0;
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
    font-weight: 700;
    color: var(--mr-text);
}}

.mr-frozen-badge {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--mr-accent);
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-accent);
    padding: 0.14rem 0.52rem;
    border-radius: 999px;
}}

.mr-frozen-desc {{
    margin: 0;
    font-size: 0.83rem;
    line-height: 1.48;
    color: var(--mr-text-secondary);
}}

/* Dataset Split Summary */
.mr-split-wrap {{
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    border-radius: 0.7rem;
    padding: 1rem 1.1rem 1.1rem 1.1rem;
    margin: 0.45rem 0 1.25rem 0;
}}

.mr-split-bar {{
    display: flex;
    width: 100%;
    height: 14px;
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
    width: 10px;
    height: 10px;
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
    border-top: 3px solid var(--mr-accent);
    border-radius: 0.6rem;
    padding: 0.9rem 1rem;
    box-shadow: var(--mr-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
}}

.mr-split-card.is-val {{ border-top-color: var(--mr-info); }}
.mr-split-card.is-test {{ border-top-color: var(--mr-warn); }}

.mr-split-card-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.4rem;
}}

.mr-split-card-title {{
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--mr-text);
}}

.mr-split-pct {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--mr-accent);
    background-color: var(--mr-accent-soft);
    border: 1px solid var(--mr-accent);
    padding: 0.1rem 0.48rem;
    border-radius: 999px;
    white-space: nowrap;
    flex-shrink: 0;
}}

.mr-split-card.is-val .mr-split-pct {{
    color: var(--mr-info);
    background-color: var(--mr-info-soft);
    border-color: var(--mr-info);
}}

.mr-split-card.is-test .mr-split-pct {{
    color: var(--mr-warn);
    background-color: var(--mr-warn-soft);
    border-color: var(--mr-warn);
}}

.mr-split-rows {{
    font-size: 1.24rem;
    font-weight: 700;
    color: var(--mr-text);
    font-variant-numeric: tabular-nums;
}}

.mr-split-meta {{
    font-size: 0.77rem;
    color: var(--mr-text-muted);
}}

/* Model Generalization Analysis */
.mr-gen-wrap {{
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    border-radius: 0.7rem;
    padding: 1rem 1.1rem 1.1rem 1.1rem;
    margin: 0.5rem 0 1.25rem 0;
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
}}

.mr-gen-table-wrap {{
    overflow-x: auto;
    border-radius: 0.55rem;
    border: 1px solid var(--mr-border);
    background-color: var(--mr-surface);
}}

.mr-gen-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
}}

.mr-gen-table th {{
    text-align: left;
    padding: 0.62rem 0.78rem;
    background-color: var(--mr-surface-alt);
    color: var(--mr-text);
    font-weight: 600;
    border-bottom: 1px solid var(--mr-border);
}}

.mr-gen-table td {{
    padding: 0.58rem 0.78rem;
    color: var(--mr-text-secondary);
    border-bottom: 1px solid var(--mr-border);
    font-variant-numeric: tabular-nums;
}}

.mr-gen-table tr:last-child td {{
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
    border-radius: 0.58rem;
    padding: 0.85rem 0.95rem;
    box-shadow: var(--mr-shadow);
}}

.mr-gen-indicator {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 4px solid var(--mr-accent);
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
    font-weight: 700;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    margin-bottom: 0.4rem;
    color: var(--mr-ok);
    background-color: var(--mr-ok-soft);
    border: 1px solid var(--mr-ok);
}}

.mr-gen-indicator.is-warn .mr-gen-pill {{
    color: var(--mr-warn);
    background-color: var(--mr-warn-soft);
    border-color: var(--mr-warn);
}}

.mr-gen-indicator.is-info .mr-gen-pill {{
    color: var(--mr-info);
    background-color: var(--mr-info-soft);
    border-color: var(--mr-info);
}}

.mr-gen-note {{
    margin: 0.38rem 0 0 0;
    font-size: 0.78rem;
    color: var(--mr-text-muted);
}}

.mr-chart-note, .mr-residual-note {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 3px solid var(--mr-accent);
    border-radius: 0.45rem;
    padding: 0.48rem 0.78rem;
    margin: 0.1rem 0 0.78rem 0;
    font-size: 0.82rem;
    line-height: 1.42;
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

/* Clean Profile dataset list row metadata & Dedicated Dataset Detail cards */
.mr-profile-meta-row {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.55rem;
    padding: 0.55rem 0.85rem;
    min-height: 2.55rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}}

.mr-profile-date {{
    font-size: 0.83rem;
    color: var(--mr-text-secondary);
}}

.mr-profile-pills {{
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.45rem;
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
    border-top: 3px solid var(--mr-accent);
    border-radius: 0.6rem;
    padding: 0.88rem 1rem;
    box-shadow: var(--mr-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
}}

.mr-detail-card .mr-bm-value {{
    white-space: normal;
    overflow-wrap: anywhere;
    font-size: clamp(1.0rem, 1.2vw, 1.24rem);
}}

.mr-detail-val {{
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    border-left: 4px solid var(--mr-ok);
    border-radius: 0.6rem;
    padding: 0.85rem 1rem;
    margin-bottom: 1rem;
}}

/* Inspect Saved Run Report responsive metric cards */
.mr-report-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
    gap: 0.85rem;
    margin: 0.55rem 0 1.05rem 0;
}}

.mr-report-card {{
    min-width: 0;
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-top: 3px solid var(--mr-accent);
    border-radius: 0.6rem;
    padding: 0.95rem 1.05rem;
    box-shadow: var(--mr-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
}}

.mr-report-card-ok {{ border-top-color: var(--mr-ok); }}
.mr-report-card-warn {{ border-top-color: var(--mr-warn); }}
.mr-report-card-err {{ border-top-color: var(--mr-danger); }}
.mr-report-card-info {{ border-top-color: var(--mr-info); }}

.mr-report-value {{
    font-size: clamp(1.02rem, 1.25vw, 1.28rem);
    font-weight: 700;
    color: var(--mr-text);
    line-height: 1.3;
    white-space: normal;
    overflow-wrap: break-word;
    word-break: normal;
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
    padding: 0.28rem 0.65rem;
    font-size: clamp(0.84rem, 1.0vw, 0.96rem);
    border-radius: 0.5rem;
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
    padding: 0.28rem 0.52rem;
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    border-radius: 0.42rem;
}}

.mr-report-mae-tag {{
    font-size: 0.77rem;
    font-weight: 600;
    color: var(--mr-text-secondary);
    white-space: nowrap;
}}

.mr-report-mae-val {{
    font-size: clamp(0.95rem, 1.15vw, 1.14rem);
    font-weight: 700;
    color: var(--mr-text);
    font-variant-numeric: tabular-nums;
    white-space: normal;
    overflow-wrap: anywhere;
}}

@media (max-width: 760px) {{
    .mr-report-grid {{
        grid-template-columns: 1fr;
    }}
}}

/* Dataset Details sequential workflow walkthrough */
.mr-wf-overview {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-radius: 0.7rem;
    padding: 0.85rem 1rem;
    margin: 0.55rem 0 1.15rem 0;
    box-shadow: var(--mr-shadow);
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
    font-weight: 700;
    color: var(--mr-text);
}}

.mr-wf-pills {{
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.55rem;
}}

@media (max-width: 1120px) {{
    .mr-wf-pills {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
}}

@media (max-width: 640px) {{
    .mr-wf-pills {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

.mr-wf-pill {{
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    border-left: 3px solid var(--mr-border-strong);
    border-radius: 0.5rem;
    padding: 0.52rem 0.65rem;
    display: flex;
    flex-direction: column;
    gap: 0.18rem;
}}

.mr-wf-pill.is-ok {{ border-left-color: var(--mr-ok); }}
.mr-wf-pill.is-warn {{ border-left-color: var(--mr-warn); }}
.mr-wf-pill.is-info {{ border-left-color: var(--mr-info); }}
.mr-wf-pill.is-err {{ border-left-color: var(--mr-danger); }}

.mr-wf-pill-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.3rem;
}}

.mr-wf-pill-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--mr-accent);
}}

.mr-wf-pill-state {{
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--mr-text-secondary);
}}

.mr-wf-pill.is-ok .mr-wf-pill-state {{ color: var(--mr-ok); }}
.mr-wf-pill.is-warn .mr-wf-pill-state {{ color: var(--mr-warn); }}
.mr-wf-pill.is-info .mr-wf-pill-state {{ color: var(--mr-info); }}
.mr-wf-pill.is-err .mr-wf-pill-state {{ color: var(--mr-danger); }}

.mr-wf-pill-label {{
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--mr-text);
    line-height: 1.25;
}}

.mr-step-header {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 5px solid var(--mr-accent);
    border-radius: 0.68rem;
    padding: 0.92rem 1.1rem;
    margin: 1.25rem 0 0.75rem 0;
    box-shadow: var(--mr-shadow);
}}

.mr-step-header.is-pending {{
    border-left-color: var(--mr-border-strong);
}}

.mr-step-header.is-warn {{
    border-left-color: var(--mr-warn);
}}

.mr-step-header.is-err {{
    border-left-color: var(--mr-danger);
}}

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
    font-weight: 700;
    color: var(--mr-accent);
    background-color: var(--mr-accent-soft);
    border: 1px solid var(--mr-accent);
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
}}

.mr-step-title {{
    font-size: 1.16rem;
    font-weight: 700;
    color: var(--mr-text);
    margin: 0;
    line-height: 1.25;
}}

.mr-step-sub {{
    margin: 0.35rem 0 0 0;
    font-size: 0.86rem;
    color: var(--mr-text-secondary);
    line-height: 1.45;
}}

.mr-narr-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.25rem 0 0.95rem 0;
}}

@media (max-width: 1120px) {{
    .mr-narr-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (max-width: 640px) {{
    .mr-narr-grid {{
        grid-template-columns: 1fr;
    }}
}}

.mr-narr-card {{
    min-width: 0;
    background-color: var(--mr-surface-alt);
    border: 1px solid var(--mr-border);
    border-radius: 0.58rem;
    padding: 0.78rem 0.9rem;
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
}}

.mr-narr-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: var(--mr-accent);
}}

.mr-narr-text {{
    margin: 0;
    font-size: 0.83rem;
    line-height: 1.48;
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
    border-top: 3px solid var(--mr-accent);
    border-radius: 0.58rem;
    padding: 0.8rem 0.95rem;
    box-shadow: var(--mr-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.28rem;
}}

.mr-kv-card.is-warn {{ border-top-color: var(--mr-warn); }}
.mr-kv-card.is-err {{ border-top-color: var(--mr-danger); }}
.mr-kv-card.is-info {{ border-top-color: var(--mr-info); }}

.mr-kv-val {{
    font-size: clamp(0.98rem, 1.18vw, 1.2rem);
    font-weight: 700;
    color: var(--mr-text);
    line-height: 1.28;
    overflow-wrap: anywhere;
    font-variant-numeric: tabular-nums;
}}

.mr-explain-panel {{
    background-color: var(--mr-surface);
    border: 1px solid var(--mr-border);
    border-left: 4px solid var(--mr-accent);
    border-radius: 0.6rem;
    padding: 0.92rem 1.08rem;
    margin: 0.55rem 0 0.95rem 0;
    box-shadow: var(--mr-shadow);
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
    font-weight: 700;
    color: var(--mr-text);
    margin: 0 0 0.35rem 0;
}}

.mr-explain-body {{
    margin: 0;
    font-size: 0.86rem;
    line-height: 1.54;
    color: var(--mr-text-secondary);
}}

.mr-explain-list {{
    margin: 0.42rem 0 0 1.15rem;
    padding: 0;
}}

.mr-explain-list li {{
    margin-bottom: 0.34rem;
    font-size: 0.85rem;
    line-height: 1.48;
    color: var(--mr-text-secondary);
}}

.mr-explain-list li:last-child {{
    margin-bottom: 0;
}}

div[data-testid="stElementContainer"]:has(iframe[title="csv-picker-helper"]),
div[data-testid="stElementContainer"]:has(iframe[title="session-cookie-helper"]) {{
    display: none !important;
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


def build_profile_dataset_meta_html(
    uploaded_at: str,
    validation_status: str = "Validated",
    has_baseline: bool = False,
    experiment_count: int | None = None,
) -> str:
    """Build compact Profile list metadata (upload date + validation/baseline/experiment badges only)."""
    date_txt = html.escape(str(uploaded_at or "")[:16].replace("T", " "))
    if date_txt:
        date_txt = f"{date_txt} UTC"
    val_label = html.escape(str(validation_status or "Validated").strip().title())
    if has_baseline:
        base_pill = '<span class="mr-status-pill mr-pill-ok">Frozen Baseline</span>'
    else:
        base_pill = '<span class="mr-status-pill mr-pill-warn">Baseline Not Trained</span>'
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
    safe_hash = html.escape(str(record.get("dataset_hash") or ""))
    uploaded_str = html.escape(str(record.get("uploaded_at") or "")[:19].replace("T", " ")) + " UTC"
    analyzed_str = html.escape(str(record.get("last_analyzed_at") or "")[:19].replace("T", " ")) + " UTC"

    n_rows = int(clean_df.shape[0])
    n_cols = int(clean_df.shape[1])
    total_cells = max(n_rows * n_cols, 1)
    missing_cells = int(clean_df.isna().sum().sum())
    missing_pct = 100.0 * missing_cells / total_cells
    cols_with_missing = int((clean_df.isna().sum() > 0).sum())

    target_col = html.escape(str(getattr(schema, "target_column", record.get("target_column", ""))))
    target_unit = html.escape(str(getattr(schema, "target_unit", "units") or "units"))
    date_col_raw = getattr(schema, "date_column", record.get("date_column"))
    date_col = html.escape(str(date_col_raw)) if date_col_raw else "None (Seeded Random Split)"
    seed_val = int(record.get("seed", split_metadata.get("seed", 42)))
    split_method = html.escape(str(split_metadata.get("split_method") or "chronological"))

    saved_val = dict(record.get("validation_summary") or {})
    val_status = html.escape(str(saved_val.get("status") or "validated").title())
    validated_at = html.escape(str(saved_val.get("validated_at") or record.get("uploaded_at") or "")[:19].replace("T", " "))
    warnings_list = list(saved_val.get("warnings") or validation_info.get("warnings") or [])
    if warnings_list:
        warn_html = (
            '<ul class="mr-chart-insights">'
            + "".join(f"<li>{html.escape(str(w))}</li>" for w in warnings_list)
            + "</ul>"
        )
    else:
        warn_html = (
            '<p class="mr-bm-desc">All validation checks passed cleanly (minimum rows, valid columns, numeric target, and finite values) with zero warnings.</p>'
        )

    baseline_pill = (
        '<span class="mr-status-pill mr-pill-ok">Frozen Baseline Ready</span>'
        if has_baseline
        else '<span class="mr-status-pill mr-pill-warn">Baseline Not Trained Yet</span>'
    )

    cards = [
        (
            "Original Dataset Summary",
            safe_file,
            f"SHA-256: <code>{safe_hash}</code><br>Uploaded: {uploaded_str}<br>Last used: {analyzed_str}",
        ),
        (
            "Rows, Columns & Missing Values",
            f"{n_rows:,} rows · {n_cols} columns",
            f"Missing cells: <strong>{missing_cells:,}</strong> ({missing_pct:.2f}% across {cols_with_missing} columns). Original CSV preserved.",
        ),
        (
            "Selected Target, Date & Seed",
            f"Target: <code>{target_col}</code>",
            f"Unit: <code>{target_unit}</code> · Date column: <code>{date_col}</code><br>Seed: <strong>{seed_val}</strong> · Split: <strong>{split_method}</strong>",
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
        f'<span class="mr-status-pill mr-pill-ok">{val_status}{f" · {validated_at} UTC" if validated_at else ""}</span>'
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
    "unit_mismatch": "Unit Mismatch",
    "numeric_spikes": "Numeric Spikes",
}

_SAVED_OUTCOME_DETAILS: dict[str, tuple[str, str, str, str]] = {
    "recommended_recovery": (
        "Recommended Recovery",
        "mr-pill-ok",
        "mr-report-card-ok",
        "Verified repair safely improved model error.",
    ),
    "no_repair_needed": (
        "No Repair Needed",
        "mr-pill-info",
        "mr-report-card-info",
        "Clean or minor drift within tolerance; no repair required.",
    ),
    "manual_review_required": (
        "Manual Review Required",
        "mr-pill-warn",
        "mr-report-card-warn",
        "Human inspection required before applying a fix.",
    ),
    "rejected_harmful_or_no_gain": (
        "Rejected (Harmful or No Gain)",
        "mr-pill-err",
        "mr-report-card-err",
        "Tested repair candidates did not safely improve error.",
    ),
    "unlabelled_diagnostics_only": (
        "Unlabelled Diagnostics Only",
        "mr-pill-info",
        "mr-report-card-info",
        "Ground-truth target missing; ran diagnostics only.",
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
    seed_val = run_record.get("seed")

    scenario_meta_parts: list[str] = []
    if target_feature:
        scenario_meta_parts.append(f"Feature: <code>{html.escape(str(target_feature))}</code>")
    if severity_label:
        scenario_meta_parts.append(f"Severity: <strong>{html.escape(severity_label)}</strong>")
    if not scenario_meta_parts and split_name:
        scenario_meta_parts.append(f"Split: <strong>{html.escape(split_name)}</strong>")
    if seed_val is not None:
        scenario_meta_parts.append(f"Seed: <strong>{html.escape(str(seed_val))}</strong>")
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
    rec_id = cs.get("recommended_candidate_id")
    if rec_id and str(rec_id) not in ("no_repair_needed", "manual_review_required"):
        outcome_desc = f"{outcome_note} Candidate: <code>{html.escape(str(rec_id))}</code>."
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
            '<span class="mr-report-mae-tag">Clean MAE</span>'
            f'<span class="mr-report-mae-val">{clean_val:,.2f}</span>'
            "</div>"
            '<div class="mr-report-mae-row">'
            '<span class="mr-report-mae-tag">Corrupted MAE</span>'
            f'<span class="mr-report-mae-val">{corrupted_val:,.2f}</span>'
            "</div>"
            "</div>"
        )
        mae_desc = f"Incident impact: <strong>{delta_val:+,.2f}</strong> MAE change."
    else:
        mae_body_html = '<div class="mr-report-value">Unlabelled</div>'
        mae_desc = "Ground-truth target labels were not included in this saved batch."

    recovery_pct = cs.get("recovery_pct")
    repaired_mae = cs.get("repaired_mae")
    if recovery_pct is not None:
        rec_val_html = f'<div class="mr-report-value">{float(recovery_pct):,.1f}%</div>'
        if repaired_mae is not None:
            rec_desc = f"Repaired MAE: <strong>{float(repaired_mae):,.2f}</strong> on the held-out batch."
        else:
            rec_desc = "Share of incident error recovered toward the clean baseline."
    else:
        rec_val_html = '<div class="mr-report-value">N/A</div>'
        rec_desc = "No recovery percentage applies for unlabelled or unrepaired runs."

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
        '<div class="mr-bm-label">Clean → Corrupted MAE</div>'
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
        ("train", "Training Dataset", "training rows used to fit the model"),
        ("validation", "Validation Dataset", "unseen validation rows used to tune repair checks"),
        ("test", "Held-Out Test Dataset", "unseen held-out test rows for the clean baseline"),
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
                f"Square-root of average squared error on {split_context}; larger prediction misses raise RMSE more than MAE.",
            ),
            (
                f"{split_label} · R² (Explained Variation)",
                f'<span class="mr-bm-value">{r2_val:.3f}</span><span class="mr-bm-pill">{r2_pct:.1f}% explained variation</span>',
                f"Proportion of variation in <code>{safe_target}</code> explained by the model on {split_context}.",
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
    safe_hash = html.escape(str(model_hash or ""))
    safe_ver = html.escape(str(model_version or "rf-baseline-v1"))
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    return (
        '<div class="mr-frozen-banner">'
        '<div class="mr-frozen-head">'
        f'<div class="mr-frozen-title">{svg_icon("lock", size=16)}'
        '<span>Baseline Model Frozen · Protected Against Retraining</span></div>'
        f'<span class="mr-frozen-badge">FROZEN · {safe_hash}</span>'
        "</div>"
        '<p class="mr-frozen-desc">'
        f"This trained baseline model (<code>{safe_ver}</code>, predicting in <code>{safe_unit}</code>) "
        "is locked and <strong>will not be retrained or updated during incident replay</strong>. "
        "All incident simulations, fault diagnoses, and repair checks run on isolated copies against this same reference."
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
            "Training Dataset",
            "Fits the Random Forest prediction model and Isolation Forest anomaly detector so it learns normal relationships.",
            "",
            "mr-split-seg-train",
            "var(--mr-accent)",
        ),
        (
            "validation",
            "Validation Dataset",
            "Tunes repair acceptance checks and guardrail thresholds on unseen rows before running incident replay.",
            "is-val",
            "mr-split-seg-val",
            "var(--mr-info)",
        ),
        (
            "test",
            "Held-Out Test Dataset",
            "Remains strictly untouched during training and tuning to evaluate baseline error and run fair incident replay.",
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
    """Build Dataset Split Summary visual breakdown bar + 3 purpose cards using actual split counts."""
    summary = summarize_dataset_split(split_metadata, baseline_metrics=baseline_metrics)
    total_rows = summary["total_rows"]
    if total_rows <= 0:
        return ""

    method_label = (
        "Chronological date split"
        if summary["split_method"] == "chronological"
        else (f"Seeded random split (seed {summary['seed']})" if summary["seed"] is not None else "Seeded random split")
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
        '<span class="mr-bm-group-title">Dataset Split Summary</span>'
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
    """Render the Dataset Split Summary visual breakdown and purpose cards."""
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
            label = "Indicator: Potential Underfitting & Generalization Drop"
            explanation = (
                f"Both training R² ({train_r2:.3f}, {train_r2 * 100.0:.1f}%) and held-out test R² "
                f"({test_r2:.3f}, {test_r2 * 100.0:.1f}%) remain below 55% explained variation, while test MAE "
                f"rises by {mae_gap:+,.2f} {unit_safe}{mae_pct_txt}. This pattern can point toward missing predictive "
                "signal together with extra variance on unseen rows."
            )
        else:
            status = "underfitting"
            tone = "warn"
            label = "Indicator: Potential Underfitting"
            explanation = (
                f"Even on the training rows, the model explains {train_r2 * 100.0:.1f}% of variation in "
                f"'{target_column}' (train R² {train_r2:.3f}, MAE {train_mae:,.2f} {unit_safe}), and held-out test R² "
                f"is {test_r2:.3f} ({test_r2 * 100.0:.1f}%). Low scores on both seen and unseen splits can indicate "
                "that key drivers are missing or noisy in this dataset."
            )
    elif r2_drop >= 0.15 or (train_r2 >= 0.70 and mae_ratio >= 1.60 and test_mae > 1e-9) or (test_r2 < 0.45 and r2_drop >= 0.10):
        status = "overfitting"
        tone = "warn"
        label = "Indicator: Potential Overfitting"
        explanation = (
            f"Training performance (MAE {train_mae:,.2f} {unit_safe}, R² {train_r2:.3f}) is noticeably stronger than "
            f"held-out test performance (MAE {test_mae:,.2f} {unit_safe}, R² {test_r2:.3f}) — a train-to-test MAE gap "
            f"of {mae_gap:+,.2f} {unit_safe}{mae_pct_txt} and an R² drop of {r2_drop_pts:.1f} percentage points. "
            f"Validation R² ({val_r2:.3f}) shows how consistently this gap appears outside training, which can indicate "
            "the baseline fit training-specific patterns tightly."
        )
    elif r2_drop >= 0.06 or (train_r2 >= 0.55 and mae_ratio >= 1.25 and test_mae > 1e-9):
        status = "mild_gap"
        tone = "info"
        label = "Indicator: Mild Train-to-Test Gap"
        explanation = (
            f"Held-out test MAE is {mae_gap:+,.2f} {unit_safe}{mae_pct_txt} higher than training MAE, with R² shifting "
            f"from {train_r2:.3f} (train) to {val_r2:.3f} (validation) and {test_r2:.3f} (test) — a "
            f"{r2_drop_pts:.1f} percentage point R² difference. A moderate gap can indicate mild overfitting or normal "
            "variation across unseen splits."
        )
    else:
        status = "balanced"
        tone = "ok"
        label = "Indicator: Balanced Generalization Signal"
        explanation = (
            f"Training, validation, and held-out test scores track closely together (train MAE {train_mae:,.2f} vs "
            f"test MAE {test_mae:,.2f} {unit_safe}, gap {mae_gap:+,.2f} {unit_safe}{mae_pct_txt}; R² {train_r2:.3f} vs "
            f"{test_r2:.3f}). This small gap suggests consistent generalization on the current split."
        )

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
    r2_gap_txt = f"{stats['r2_diff']:+.3f} ({-stats['r2_drop_pts']:+.1f} pp)"

    gap_cards = [
        (
            "Train → Test MAE Gap",
            f"{stats['mae_gap']:+,.2f} {safe_unit}",
            f"Test vs. train change{_fmt_pct(stats['mae_gap_pct']) or ''}; positive means higher error on unseen test rows.",
        ),
        (
            "Train → Test RMSE Gap",
            f"{stats['rmse_gap']:+,.2f} {safe_unit}",
            f"Root squared error change{_fmt_pct(stats['rmse_gap_pct']) or ''}; highlights whether large misses grew on test rows.",
        ),
        (
            "Train → Test R² Difference",
            f"{stats['r2_diff']:+.3f}",
            f"{stats['r2_drop_pts']:+.1f} percentage points drop from training ({tr['r2'] * 100:.1f}%) to test ({te['r2'] * 100:.1f}%).",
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
        '<span class="mr-bm-group-title">Model Generalization Analysis (Train vs. Validation vs. Held-Out Test)</span>'
        '<span class="mr-bm-group-meta">Computed from saved split metrics</span>'
        "</div>"
        '<div class="mr-gen-table-wrap">'
        '<table class="mr-gen-table">'
        "<thead><tr>"
        "<th>Metric</th><th>Training</th><th>Validation</th><th>Held-Out Test</th><th>Train → Test Gap</th>"
        "</tr></thead>"
        "<tbody>"
        f"<tr><td>MAE · Avg Error ({safe_unit})</td><td>{tr['mae']:,.2f}</td><td>{va['mae']:,.2f}</td><td>{te['mae']:,.2f}</td><td>{mae_gap_txt}</td></tr>"
        f"<tr><td>RMSE · Big-Miss Penalty ({safe_unit})</td><td>{tr['rmse']:,.2f}</td><td>{va['rmse']:,.2f}</td><td>{te['rmse']:,.2f}</td><td>{rmse_gap_txt}</td></tr>"
        f"<tr><td>R² (Explained Variation)</td><td>{tr['r2']:.3f} ({tr['r2'] * 100:.1f}% explained variation)</td>"
        f"<td>{va['r2']:.3f} ({va['r2'] * 100:.1f}% explained variation)</td>"
        f"<td>{te['r2']:.3f} ({te['r2'] * 100:.1f}% explained variation)</td>"
        f"<td>{r2_gap_txt}</td></tr>"
        "</tbody></table></div>"
        f'<div class="mr-gen-gaps">{gap_cards_html}</div>'
        f'<div class="mr-gen-indicator {tone_cls}">'
        f'<div class="mr-gen-pill">{html.escape(stats["label"])}</div>'
        f'<p class="mr-bm-desc">{html.escape(stats["explanation"])}</p>'
        '<p class="mr-gen-note">These gaps are automated indicators to help spot potential overfitting or underfitting—not a definitive diagnosis. Dataset size, random split differences, or time-based shifts can also affect metric gaps.</p>'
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
    reason_map = {
        "overfitting": "training scores are much tighter than held-out test scores (possible overfitting)",
        "underfitting": "scores stay limited across seen and unseen rows (possible underfitting)",
        "underfit_and_gap": "scores stay low on training rows and drop further on test rows",
        "mild_gap": "test error edges up modestly on unseen rows",
        "balanced": "errors stay closely aligned across training, validation, and test rows",
    }
    reason = reason_map.get(stats["status"], "errors compare seen vs unseen data splits")
    return (
        '<div class="mr-chart-note">'
        f"<strong>MAE, RMSE &amp; R² Chart:</strong> Held-Out Test MAE is <strong>{te['mae']:,.2f} {safe_unit}</strong> "
        f"and RMSE is <strong>{te['rmse']:,.2f} {safe_unit}</strong> ({te['r2'] * 100:.1f}% R²) vs Training MAE "
        f"{tr['mae']:,.2f} and RMSE {tr['rmse']:,.2f} {safe_unit}, because {reason}."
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

    u = stats["max_underprediction"]
    o = stats["max_overprediction"]
    u_txt = f"max #{u['obs_num']} {u['residual']:+,.2f} {safe_unit}" if u else "none positive"
    o_txt = f"max #{o['obs_num']} {o['residual']:+,.2f} {safe_unit}" if o else "none negative"

    if stats["spread_pattern"] == "widening":
        because_txt = "error spread widens at higher predictions"
    elif stats["spread_pattern"] == "narrowing":
        because_txt = "error spread is wider at lower predictions"
    else:
        because_txt = "errors stay fairly evenly scattered around zero"

    return (
        '<div class="mr-residual-note">'
        f"<strong>Residual Error Graph (Actual − Predicted for <code>{safe_target}</code>):</strong> "
        f"Shows <strong>{stats['under_count']}</strong> positive dots above zero (underprediction, {u_txt}) vs "
        f"<strong>{stats['over_count']}</strong> negative below zero (overprediction, {o_txt}), "
        f"mean <strong>{stats['mean_residual']:+,.2f} {safe_unit}</strong>, because {because_txt}."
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
                    "because the model splits on them most often (does not establish causation)."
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
                    bias_note = f"slight overprediction ({stats['mean_bias']:+,.2f} {safe_unit})"
                else:
                    bias_note = f"slight underprediction ({stats['mean_bias']:+,.2f} {safe_unit})"
                return (
                    '<div class="mr-chart-note">'
                    f"<strong>Predicted vs Actual Graph ({stats['n_obs']:,} test rows):</strong> Median error for <code>{safe_target}</code> "
                    f"is <strong>{stats['median_abs_err']:,.2f} {safe_unit}</strong> ({stats['within_10_pct']:.1f}% within 10%, "
                    f"{bias_note}; worst miss #{worst['obs_num']} by {worst['abs_error']:,.2f} {safe_unit}), "
                    "because dots closer to the diagonal line are more accurate."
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
        font=dict(color=t["text"], family="Inter, Segoe UI, sans-serif", size=12),
        title=dict(x=0.0, xanchor="left", y=0.97, yanchor="top", font=dict(size=14)),
        height=height,
        hoverlabel=dict(bgcolor=t["surface_alt"], font_color=t["text"], bordercolor=t["border_strong"]),
    )
    fig.update_xaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], automargin=True)
    fig.update_yaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], automargin=True)
    return fig


def plot_split_timeline(split_metadata: dict[str, Any], theme: str = "light") -> go.Figure:
    t = get_theme_tokens(theme)
    counts = split_metadata["row_counts"]
    ranges = split_metadata.get("date_ranges", {})

    fig = go.Figure()
    split_specs = [
        ("Train (60%)", counts["train"], ranges.get("train", ["", ""]), t["accent"]),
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
        title="Dataset Split Partition & Temporal Isolation",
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
            marker_color=t["accent"],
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
            marker=dict(color=t["accent"], size=7, opacity=0.72, line=dict(width=0.5, color=t["surface"])),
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
        yaxis_title=f"Frozen RF Prediction ({target_unit})",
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
        ("train", "Training", t["accent"]),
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

    def _compact_err(val: float) -> str:
        abs_v = abs(val)
        if abs_v >= 1_000_000:
            return f"{val / 1_000_000.0:.2f}M"
        if abs_v >= 10_000:
            return f"{val / 1_000.0:.1f}k"
        return f"{val:,.2f}"

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("MAE & RMSE Error", "R² Explained Variation"),
        horizontal_spacing=0.22,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=maes,
            name="MAE",
            marker_color=t["accent"],
            text=[_compact_err(v) for v in maes],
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
            text=[_compact_err(v) for v in rmses],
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
        title="Model Generalization Across Splits",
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
            marker_color=t["accent"],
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
            text=[f"{f['suspected_cause']} ({f['severity_score']:.2f})" for f in ordered],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Feature Anomaly & Shift Severity Score (Truth-Blind Diagnosis)",
        xaxis_title="Severity Score (0 = clean, 1 = critical)",
        xaxis=dict(range=[0, 1.38]),
        yaxis_title="",
        margin=dict(l=20, r=45, t=48, b=36),
    )
    return _apply_chart_theme(fig, theme, height=max(300, 40 * len(ordered) + 80))


def plot_anomaly_gauge(
    anomaly_rate: float,
    baseline_rate: float,
    theme: str = "light",
) -> go.Figure:
    t = get_theme_tokens(theme)
    fig = go.Figure(
        go.Bar(
            x=["Clean Training Baseline", "Incoming Batch"],
            y=[baseline_rate * 100.0, anomaly_rate * 100.0],
            marker_color=[t["neutral_series"], t["danger"] if anomaly_rate > baseline_rate * 2.5 else t["accent"]],
            text=[f"{baseline_rate:.1%}", f"{anomaly_rate:.1%}"],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Isolation Forest Row Anomaly Rate (%)",
        yaxis_title="Flagged Rows (%)",
        yaxis=dict(range=[0, max(12.0, anomaly_rate * 125.0)]),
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
        go.Box(x=clean_vals, name="Clean", marker_color=t["neutral_series"], boxmean=True, showlegend=False),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Box(x=corr_vals, name="Corrupted", marker_color=t["danger"], boxmean=True, showlegend=False),
        row=1,
        col=1,
    )
    if repaired_series is not None:
        rep_vals = pd.to_numeric(repaired_series, errors="coerce").dropna()
        fig.add_trace(
            go.Box(x=rep_vals, name=repaired_label, marker_color=t["accent"], boxmean=True, showlegend=False),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Histogram(x=clean_vals, name="Clean", marker_color=t["neutral_series"], opacity=0.55, nbinsx=35),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Histogram(x=corr_vals, name="Corrupted", marker_color=t["danger"], opacity=0.55, nbinsx=35),
        row=2,
        col=1,
    )
    if repaired_series is not None:
        rep_vals = pd.to_numeric(repaired_series, errors="coerce").dropna()
        fig.add_trace(
            go.Histogram(x=rep_vals, name=repaired_label, marker_color=t["accent"], opacity=0.65, nbinsx=35),
            row=2,
            col=1,
        )

    unit_suffix = f" ({unit})" if unit else ""
    fig.update_layout(
        title=f"Feature Distribution Shift: {feature_name}{unit_suffix}",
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
            name="Corrupted Predictions",
            marker=dict(color=t["danger"], size=7, opacity=0.65),
            hovertemplate="Clean Pred: %{x:,.1f}<br>Corrupted Pred: %{y:,.1f}<extra></extra>",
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
                marker=dict(color=t["accent"], size=7, opacity=0.72),
                hovertemplate="Clean Pred: %{x:,.1f}<br>Repaired Pred: %{y:,.1f}<extra></extra>",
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
        title="Model Prediction Drift vs Clean Reference",
        xaxis_title=f"Clean Prediction ({target_unit})",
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

    labels = ["Clean Baseline", "Corrupted Batch"]
    maes = [clean_m.get("mae"), corr_m.get("mae")]
    rmses = [clean_m.get("rmse"), corr_m.get("rmse")]
    colors_mae = [t["neutral_series"], t["danger"]]

    for cand in evaluation_dict.get("candidate_evaluations", []):
        m = cand.get("metrics") or {}
        if m.get("mae") is None or cand["candidate_id"] == "no_repair_needed":
            continue
        labels.append(cand["candidate_id"])
        maes.append(m.get("mae"))
        rmses.append(m.get("rmse"))
        if cand.get("recommended"):
            colors_mae.append(t["accent"])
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
            text=[f"{v:.2f}" if v is not None else "N/A" for v in maes],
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
            text=[f"{v:.2f}" if v is not None else "N/A" for v in rmses],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Prediction Error Across Isolated Candidates (Frozen Model)",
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
    """Waterfall breakdown: Clean Baseline -> Corruption Penalty -> Repair Change -> Final MAE."""
    t = get_theme_tokens(theme)
    corr_delta = corrupted_mae - clean_mae
    if repaired_mae is not None:
        rep_delta = repaired_mae - corrupted_mae
        x_labels = ["Clean Baseline", "Corruption Impact", f"Repair ({candidate_name})", "Final Outcome"]
        measures = ["absolute", "relative", "relative", "total"]
        values = [clean_mae, corr_delta, rep_delta, 0.0]
        texts = [f"{clean_mae:.2f}", f"{corr_delta:+.2f}", f"{rep_delta:+.2f}", f"{repaired_mae:.2f}"]
    else:
        x_labels = ["Clean Baseline", "Corruption Impact", "Corrupted Total"]
        measures = ["absolute", "relative", "total"]
        values = [clean_mae, corr_delta, 0.0]
        texts = [f"{clean_mae:.2f}", f"{corr_delta:+.2f}", f"{corrupted_mae:.2f}"]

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
            decreasing=dict(marker=dict(color=t["accent"])),
            totals=dict(marker=dict(color=t["neutral_series"])),
        )
    )
    fig.update_layout(
        title=f"MAE Waterfall Breakdown ({target_unit})",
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
        fig.update_layout(title="Saved Experiment MAE Comparison (No labelled runs yet)")
        return _apply_chart_theme(fig, theme, height=280)

    x_labels = [
        f"{r['run_id'][-6:]} ({r['summary']['scenario']})" for r in labelled
    ]
    clean_y = [r["summary"]["clean_mae"] for r in labelled]
    corr_y = [r["summary"]["corrupted_mae"] for r in labelled]
    rep_y = [r["summary"]["repaired_mae"] for r in labelled]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=x_labels, y=clean_y, mode="lines+markers", name="Clean MAE", line=dict(color=t["neutral_series"], dash="dash"))
    )
    fig.add_trace(
        go.Scatter(x=x_labels, y=corr_y, mode="lines+markers", name="Corrupted MAE", line=dict(color=t["danger"], width=2.5))
    )
    fig.add_trace(
        go.Scatter(x=x_labels, y=rep_y, mode="lines+markers", name="Recommended Repaired MAE", line=dict(color=t["accent"], width=2.5))
    )
    fig.update_layout(
        title="MAE Impact & Recovery Across Saved Experiments",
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
        f'<span class="mr-mono-chip">Active Experiment: {html.escape(active_run_id)}</span>'
        if active_run_id
        else '<span class="mr-mono-chip">No Saved Experiment Yet</span>'
    )
    return (
        '<div class="mr-wf-overview">'
        '<div class="mr-wf-overview-head">'
        '<span class="mr-wf-overview-title">Sequential Workflow Progress (Steps 01–06)</span>'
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
        ("What You Did", user_did),
        ("What ModelReplay Processed", system_processed),
        ("Actual Result", actual_result),
        ("Why It Matters", significance),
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
            "Numeric Features",
            f"{len(num_cols)} columns",
            _fmt_cols(num_cols),
            "",
        ),
        (
            "Categorical Features",
            f"{len(cat_cols)} columns",
            _fmt_cols(cat_cols),
            "is-info",
        ),
        (
            "Target & Date Role",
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
            f"{n_num} numeric · {n_cat} categorical{' · 1 calendar date' if has_date else ''} · Target: <code>{html.escape(str(schema.target_column))}</code>",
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

    resolved_batch = friendly_batch_label(run_record.get("evaluation_split"), batch_label)
    scenario_label = _friendly_scenario_label(cs.get("scenario") or inc_cfg.get("scenario"))
    target_feat = cs.get("target_feature") or inc_cfg.get("target_feature") or "None (Clean Control)"
    severity_txt = str(cs.get("severity_label") or inc_cfg.get("severity_label") or "None").strip() or "None"
    inc_seed = int(run_record.get("seed", 42))

    params = inc_cfg.get("parameters") or {}
    mut_cnt = n_mutated if n_mutated is not None else int(params.get("n_affected", 0) or 0)
    tot_cnt = n_total if n_total is not None else int(eval_dict.get("n_rows", 0) or 0)
    if str(cs.get("scenario") or inc_cfg.get("scenario")) == "clean":
        mut_cnt = 0
    mut_pct = (100.0 * mut_cnt / tot_cnt) if tot_cnt > 0 else 0.0
    mut_txt = f"{mut_cnt:,} / {tot_cnt:,} ({mut_pct:.1f}%)" if tot_cnt > 0 else f"{mut_cnt:,} rows"

    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    clean_m = eval_dict.get("clean_metrics") or {}
    corr_m = eval_dict.get("corrupted_metrics") or {}
    has_labels = bool(eval_dict.get("has_labels", cs.get("has_labels", False)))

    if has_labels and clean_m.get("mae") is not None and corr_m.get("mae") is not None:
        c_mae = float(clean_m["mae"])
        k_mae = float(corr_m["mae"])
        delta = k_mae - c_mae
        mae_val_txt = f"{c_mae:,.2f} → {k_mae:,.2f} {safe_unit}"
        mae_desc = f"Clean MAE: <strong>{c_mae:,.2f}</strong> · Corrupted MAE: <strong>{k_mae:,.2f}</strong> (Delta: <strong>{delta:+,.2f}</strong>)"
        mae_cls = "is-err" if delta > 1e-6 else ""
    else:
        mae_val_txt = "Unlabelled Batch"
        mae_desc = "Ground-truth target labels were not supplied for this evaluation batch, so Clean/Corrupted MAE are N/A."
        mae_cls = "is-info"

    cards = [
        (
            "Selected Evaluation Batch",
            html.escape(resolved_batch),
            f"Split key: <code>{html.escape(str(run_record.get('evaluation_split') or 'test'))}</code> · Rows: <strong>{tot_cnt:,}</strong>",
            "is-info",
        ),
        (
            "Failure Scenario & Target Feature",
            html.escape(scenario_label),
            f"Affected feature: <code>{html.escape(str(target_feat))}</code>",
            "is-warn" if str(cs.get("scenario")) != "clean" else "",
        ),
        (
            "Severity, Seed & Mutated Rows",
            html.escape(mut_txt),
            f"Severity: <strong>{html.escape(severity_txt)}</strong> · Incident seed: <strong>{inc_seed}</strong>",
            "is-warn" if mut_cnt > 0 else "",
        ),
        (
            "Clean vs Corrupted MAE",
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
    inc_cfg = run_record.get("incident_config") or {}
    eval_dict = run_record.get("evaluation") or {}
    cs = run_record.get("summary") or {}
    scenario = str(cs.get("scenario") or inc_cfg.get("scenario") or "unknown")
    target_feat = str(cs.get("target_feature") or inc_cfg.get("target_feature") or "")
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    desc = str(inc_cfg.get("description") or "").strip()

    clean_m = eval_dict.get("clean_metrics") or {}
    corr_m = eval_dict.get("corrupted_metrics") or {}
    has_labels = bool(eval_dict.get("has_labels", cs.get("has_labels", False)))

    parts: list[str] = []
    tone = "is-info"
    if desc:
        parts.append(html.escape(desc))

    if scenario == "clean":
        tone = ""
        parts.append(
            "Because this was a Clean Control check with zero injected faults, the frozen baseline model produced identical predictions with zero error degradation."
        )
    elif has_labels and clean_m.get("mae") is not None and corr_m.get("mae") is not None:
        c_mae = float(clean_m["mae"])
        k_mae = float(corr_m["mae"])
        delta = k_mae - c_mae
        pct_change = (delta / c_mae * 100.0) if c_mae > 1e-9 else 0.0
        c_rmse = clean_m.get("rmse")
        k_rmse = corr_m.get("rmse")
        rmse_seg = (
            f" RMSE shifted from <strong>{float(c_rmse):,.2f}</strong> to <strong>{float(k_rmse):,.2f} {safe_unit}</strong>."
            if c_rmse is not None and k_rmse is not None
            else ""
        )
        if delta > 1e-6:
            tone = "is-err"
            parts.append(
                f"Corrupting <code>{html.escape(target_feat)}</code> increased frozen-model MAE from "
                f"<strong>{c_mae:,.2f}</strong> to <strong>{k_mae:,.2f} {safe_unit}</strong> "
                f"(<strong>{delta:+,.2f} {safe_unit}</strong>, or <strong>{pct_change:+.1f}%</strong>).{rmse_seg}"
            )
        elif abs(delta) <= 1e-6:
            tone = "is-warn"
            parts.append(
                f"MAE stayed at <strong>{k_mae:,.2f} {safe_unit}</strong> ({delta:+,.2f}) because the frozen preprocessing pipeline "
                f"already handles this fault pattern internally (for example, default global median imputation on missing values).{rmse_seg}"
            )
        else:
            tone = "is-info"
            parts.append(
                f"Corrupted MAE measured <strong>{k_mae:,.2f} {safe_unit}</strong> vs clean <strong>{c_mae:,.2f} {safe_unit}</strong> "
                f"({delta:+,.2f} {safe_unit}), indicating small-sample variance rather than error inflation.{rmse_seg}"
            )
    else:
        tone = "is-info"
        parts.append(
            "Target labels were unavailable for this batch, so ground-truth MAE degradation could not be computed; "
            "impact is tracked via feature distribution shift and model prediction drift relative to clean inputs."
        )

    if mean_pred_drift is not None and scenario != "clean":
        parts.append(
            f"Average frozen-model prediction shifted by <strong>{mean_pred_drift:+,.2f} {safe_unit}</strong> relative to the clean reference."
        )

    return (
        f'<div class="mr-explain-panel {tone}">'
        '<div class="mr-explain-title">Actual Incident Impact Analysis</div>'
        f'<p class="mr-explain-body">{" ".join(parts)}</p>'
        "</div>"
    )


def build_diagnosis_highlights_html(diag_dict: dict[str, Any], eval_dict: dict[str, Any]) -> str:
    """Build Step 04 summary metric cards for detected features, causes, severity, and row anomalies."""
    findings = list(diag_dict.get("feature_findings") or [])
    flagged = [f for f in findings if f.get("is_flagged_error")]
    flagged_names = ", ".join(str(f.get("feature")) for f in flagged) if flagged else "None"
    causes = sorted({str(f.get("suspected_cause")) for f in flagged if f.get("suspected_cause")})
    causes_txt = ", ".join(causes) if causes else "Clean / Minor Drift"
    max_sev = max((float(f.get("severity_score", 0.0)) for f in findings), default=0.0)
    top_feat = max(findings, key=lambda f: float(f.get("severity_score", 0.0)))["feature"] if findings else "-"

    row_anom = diag_dict.get("row_anomaly_summary") or {}
    anom_rate = row_anom.get("anomaly_rate")
    base_rate = row_anom.get("train_baseline_anomaly_rate")
    if anom_rate is not None:
        anom_val = f"{float(anom_rate):.1%}"
        anom_desc = (
            f"{int(row_anom.get('anomaly_count', 0))}/{int(row_anom.get('total_rows', 0))} rows flagged by Isolation Forest "
            f"(clean train baseline: {float(base_rate or 0.0):.1%})."
        )
    else:
        anom_val = "N/A"
        anom_desc = str(row_anom.get("note") or "Row anomaly scoring unavailable.")

    det_col = (eval_dict.get("detector_scores") or {}).get("column_level") or {}
    if det_col:
        det_val = f"P: {det_col.get('precision_display', 'N/A')} · R: {det_col.get('recall_display', 'N/A')}"
        det_desc = f"Column-level FPR: <strong>{html.escape(str(det_col.get('fpr_display', 'N/A')))}</strong> (truth-blind detector)."
    else:
        det_val = f"{len(flagged)} flagged"
        det_desc = "Truth-blind statistical &amp; schema inspection against training reference."

    cards = [
        (
            "Detected Features",
            html.escape(flagged_names),
            f"{len(flagged)} of {len(findings)} monitored features flagged.",
            "is-warn" if flagged else "",
        ),
        (
            "Probable Causes",
            html.escape(causes_txt),
            f"Overall status: <code>{html.escape(str(diag_dict.get('overall_status') or 'unknown'))}</code>",
            "is-warn" if flagged else "",
        ),
        (
            "Peak Severity Score",
            f"{max_sev:.2f} / 1.00",
            f"Highest anomaly score on <code>{html.escape(str(top_feat))}</code>.",
            "is-err" if max_sev >= 0.70 else ("is-warn" if max_sev >= 0.35 else ""),
        ),
        (
            "Row Anomaly Rate & Detector Score",
            anom_val,
            f"{anom_desc} {det_val} · {det_desc}",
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
        bullets.append(f"<li><strong>Schema Check:</strong> {html.escape(str(iss))}</li>")
    for f in review_items:
        feat = html.escape(str(f.get("feature")))
        cause = html.escape(str(f.get("suspected_cause") or "uncertain"))
        ev_list = "; ".join(html.escape(str(e)) for e in (f.get("evidence") or []))
        bullets.append(
            f"<li><strong><code>{feat}</code> ({cause}):</strong> {ev_list or html.escape(str(f.get('diagnostic_note') or 'Requires human inspection.'))}</li>"
        )
    if not bullets:
        bullets.append(
            f"<li>{html.escape(str(diag_dict.get('summary_message') or 'Manual review required before automated intervention.'))}</li>"
        )

    return (
        '<div class="mr-explain-panel is-warn">'
        '<div class="mr-explain-title">Manual-Review Warnings</div>'
        f'<ul class="mr-explain-list">{"".join(bullets)}</ul>'
        "</div>"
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
        rec_display = html.escape(str(rec_id or "None"))
        return (
            '<div class="mr-explain-panel is-info">'
            '<div class="mr-explain-title">Unlabelled Evaluation — Constraint Validation Only</div>'
            '<p class="mr-explain-body">'
            f'Outcome: <span class="mr-status-pill {pill_cls}">{html.escape(outcome_label)}</span> · '
            f'Candidate: <code>{rec_display}</code>. Because ground-truth target values were absent in this batch, '
            'MAE, RMSE, R², and Error Recovery % are marked <strong>N/A</strong> (recovery percentage measures error restoration and cannot be scored without labels).'
            "</p></div>"
        )

    rep_m = (rec_cand or {}).get("metrics") or {}
    rec_pct = rep_m.get("recovery_pct")
    rec_pct_txt = f"{float(rec_pct):.1f}%" if rec_pct is not None else "N/A"
    rec_name = html.escape(str(rec_id or "None (No Auto-Repair Recommended)"))

    def _fmt_num(val: Any, decimals: int = 2) -> str:
        if val is None:
            return "N/A"
        return f"{float(val):,.{decimals}f}"

    def _fmt_r2(val: Any) -> str:
        if val is None:
            return "N/A"
        fv = float(val)
        return f"{fv:.3f} ({fv * 100.0:.1f}% explained variation)"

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
            "Share of corruption MAE penalty reversed toward clean baseline: (Corrupted − Repaired) / (Corrupted − Clean). Measures error restoration, not model predictive fit.",
            "is-info",
        ),
        (
            "MAE Progression",
            f"{_fmt_num(clean_m.get('mae'))} → {_fmt_num(corr_m.get('mae'))} → {_fmt_num(rep_m.get('mae'))} {safe_unit}",
            "Clean baseline → Corrupted batch → Recommended repair (lower is better).",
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
        f"<th>Stage</th><th>MAE ({safe_unit})</th><th>RMSE ({safe_unit})</th><th>R² (Explained Variation)</th><th>Error Recovery %</th>"
        "</tr></thead>"
        "<tbody>"
        f"<tr><td>Clean Baseline Batch</td><td>{_fmt_num(clean_m.get('mae'))} {safe_unit}</td><td>{_fmt_num(clean_m.get('rmse'))} {safe_unit}</td><td>{_fmt_r2(clean_m.get('r2'))}</td><td>Reference (0% penalty)</td></tr>"
        f"<tr><td>Corrupted Batch</td><td>{_fmt_num(corr_m.get('mae'))} {safe_unit}</td><td>{_fmt_num(corr_m.get('rmse'))} {safe_unit}</td><td>{_fmt_r2(corr_m.get('r2'))}</td><td>0.0% recovered</td></tr>"
        f"<tr><td>{rep_row_label}</td><td>{rep_mae_cell}</td><td>{rep_rmse_cell}</td><td>{rep_r2_cell}</td><td>{html.escape(rec_pct_txt)} (penalty reversed)</td></tr>"
        "</tbody></table></div>"
    )
    return f'<div class="mr-kv-grid">{top_html}</div>{table_html}'


def build_recovery_explanation_html(run_record: dict[str, Any], target_unit: str = "units") -> str:
    """Explain dynamically what improved, what did not, and why in Step 05."""
    eval_dict = run_record.get("evaluation") or {}
    diag_dict = run_record.get("diagnosis") or {}
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")
    has_labels = bool(eval_dict.get("has_labels", False))
    clean_m = eval_dict.get("clean_metrics") or {}
    corr_m = eval_dict.get("corrupted_metrics") or {}
    cands = list(eval_dict.get("candidate_evaluations") or [])
    rec_id = eval_dict.get("recommended_candidate_id")
    outcome = str(eval_dict.get("recommendation_outcome") or "")
    rec_cand = next((c for c in cands if c.get("candidate_id") == rec_id), None)

    improved_points: list[str] = []
    not_improved_points: list[str] = []

    if outcome == "no_repair_needed":
        improved_points.append(
            "No repair was needed because the batch matched healthy training bounds, so preserving the input avoided unnecessary edits."
        )
    elif not has_labels:
        passed_cands = [c["candidate_id"] for c in cands if c.get("constraints_passed")]
        if passed_cands:
            improved_points.append(
                f"Schema and diversity checks passed for {', '.join(f'<code>{html.escape(str(x))}</code>' for x in passed_cands)}, confirming repaired distributions remain valid for frozen-model inference."
            )
        not_improved_points.append(
            "MAE, RMSE, R², and error recovery percentage could not be scored because ground-truth target labels were missing from this batch."
        )
    elif rec_cand and rec_cand.get("metrics", {}).get("mae") is not None and corr_m.get("mae") is not None:
        rep_m = rec_cand["metrics"]
        c_mae = float(clean_m["mae"])
        k_mae = float(corr_m["mae"])
        r_mae = float(rep_m["mae"])
        mae_gain = k_mae - r_mae
        rec_pct = rep_m.get("recovery_pct")
        rec_txt = f"{float(rec_pct):.1f}%" if rec_pct is not None else "N/A"
        k_rmse = corr_m.get("rmse")
        r_rmse = rep_m.get("rmse")
        rmse_txt = (
            f" RMSE shifted from <strong>{float(k_rmse):,.2f}</strong> to <strong>{float(r_rmse):,.2f} {safe_unit}</strong>"
            if k_rmse is not None and r_rmse is not None
            else ""
        )
        k_r2 = corr_m.get("r2")
        r_r2 = rep_m.get("r2")
        r2_txt = (
            f" and R² changed from <strong>{float(k_r2):.3f}</strong> to <strong>{float(r_r2):.3f}</strong>"
            if k_r2 is not None and r_r2 is not None
            else ""
        )

        if mae_gain > 1e-6:
            improved_points.append(
                f"<code>{html.escape(str(rec_id))}</code> lowered MAE from <strong>{k_mae:,.2f}</strong> to "
                f"<strong>{r_mae:,.2f} {safe_unit}</strong> (<strong>{mae_gain:,.2f} {safe_unit}</strong> error reduction, "
                f"reversing <strong>{rec_txt}</strong> of the incident MAE penalty).{rmse_txt}{r2_txt}."
            )
            if rec_pct is not None and float(rec_pct) > 100.0:
                improved_points.append(
                    f"Recovery exceeded 100% ({float(rec_pct):.1f}%) because the repaired feature values on the {int(rec_cand.get('rows_modified', 0))} modified rows yielded slightly lower test error than the raw uncorrupted values."
                )
        else:
            not_improved_points.append(
                f"<code>{html.escape(str(rec_id))}</code> restored schema completeness across {int(rec_cand.get('rows_modified', 0))} rows "
                f"with <strong>0.00 {safe_unit}</strong> MAE change ({k_mae:,.2f} → {r_mae:,.2f}) because the frozen pipeline already imputes global medians internally."
            )

        if c_mae < r_mae - 1e-6 and rec_pct is not None and float(rec_pct) < 100.0:
            not_improved_points.append(
                f"A residual gap of <strong>{r_mae - c_mae:,.2f} {safe_unit}</strong> remains compared to Clean MAE ({c_mae:,.2f}) because imputation/clipping estimates approximate rather than exact original values."
            )
    else:
        not_improved_points.append(
            "No automatic repair was applied because either uncertainty was too high (manual review required) or every tested candidate failed constraints / worsened MAE."
        )

    # Examine non-recommended candidates to explain why alternatives did not improve or were rejected
    for c in cands:
        cid = str(c.get("candidate_id") or "")
        if cid == rec_id or cid == "no_repair_needed":
            continue
        status = str(c.get("status") or "")
        cm = c.get("metrics") or {}
        if status in ("rejected_constraint", "rejected_harmful", "blocked_uncertain"):
            notes = "; ".join(html.escape(str(n)) for n in (c.get("constraint_notes") or []))
            not_improved_points.append(
                f"<code>{html.escape(cid)}</code> was rejected (<code>{html.escape(status)}</code>): {notes or 'failed safety or improvement checks.'}"
            )
        elif has_labels and cm.get("mae") is not None and corr_m.get("mae") is not None:
            delta = float(cm["mae"]) - float(corr_m["mae"])
            if abs(delta) <= 1e-6:
                not_improved_points.append(
                    f"<code>{html.escape(cid)}</code> produced 0.0% recovery (MAE unchanged at <strong>{float(cm['mae']):,.2f} {safe_unit}</strong>) because it matched the frozen model's built-in fallback preprocessing."
                )
            elif delta > 0:
                not_improved_points.append(
                    f"<code>{html.escape(cid)}</code> worsened MAE by <strong>{delta:+,.2f} {safe_unit}</strong> and was not selected."
                )
            else:
                improved_points.append(
                    f"Alternative <code>{html.escape(cid)}</code> also reduced MAE to <strong>{float(cm['mae']):,.2f} {safe_unit}</strong> "
                    f"(recovery {html.escape(str(cm.get('recovery_display', 'N/A')))}), though less effectively than the recommended candidate."
                )

    # Mention unaddressed manual-review features (e.g. unseen categories alongside a numeric fix)
    repaired_feats = set((rec_cand or {}).get("target_features") or [])
    for f in diag_dict.get("feature_findings") or []:
        if f.get("is_flagged_error") and f.get("requires_manual_review") and str(f.get("feature")) not in repaired_feats:
            not_improved_points.append(
                f"Flagged feature <code>{html.escape(str(f.get('feature')))}</code> (<code>{html.escape(str(f.get('suspected_cause')))}</code>) was not automatically modified and still requires manual review."
            )

    if not improved_points:
        improved_points.append("Validation guardrails successfully protected the frozen model from unverified or harmful modifications.")
    if not not_improved_points:
        not_improved_points.append("No remaining candidate regressions or blocked repairs were observed for this experiment.")

    imp_li = "".join(f"<li>{p}</li>" for p in improved_points)
    not_li = "".join(f"<li>{p}</li>" for p in not_improved_points)
    return (
        '<div class="mr-explain-panel">'
        '<div class="mr-explain-title">What Improved, What Did Not, and Why</div>'
        '<p class="mr-explain-body"><strong>What Improved:</strong></p>'
        f'<ul class="mr-explain-list">{imp_li}</ul>'
        '<p class="mr-explain-body" style="margin-top:0.65rem;"><strong>What Did Not Improve &amp; Why:</strong></p>'
        f'<ul class="mr-explain-list">{not_li}</ul>'
        "</div>"
    )


def build_final_report_summary_html(
    record: dict[str, Any],
    art: Any | None,
    run_record: dict[str, Any],
    target_unit: str = "units",
) -> str:
    """Build Step 06 Final Experiment Report cards, remaining warnings, and complete workflow summary."""
    cs = run_record.get("summary") or {}
    eval_dict = run_record.get("evaluation") or {}
    diag_dict = run_record.get("diagnosis") or {}
    inc_cfg = run_record.get("incident_config") or {}
    safe_unit = html.escape(str(target_unit or "units").strip() or "units")

    run_id = str(run_record.get("run_id") or "")
    created_txt = str(run_record.get("created_at") or "")[:19].replace("T", " ") + " UTC"
    scenario_label = _friendly_scenario_label(cs.get("scenario"))
    outcome_label, pill_cls, _, _ = _friendly_outcome_tuple(cs.get("recommendation_outcome"))
    rec_id = cs.get("recommended_candidate_id")

    # Remaining warnings
    remaining_warnings: list[str] = []
    for w in (record.get("validation_summary") or {}).get("warnings") or []:
        remaining_warnings.append(f"Dataset Validation: {w}")
    for iss in diag_dict.get("schema_issues") or []:
        remaining_warnings.append(f"Schema: {iss}")
    for f in diag_dict.get("feature_findings") or []:
        if f.get("requires_manual_review"):
            ev_txt = "; ".join(str(e) for e in (f.get("evidence") or []))
            remaining_warnings.append(
                f"Manual review on '{f.get('feature')}' ({f.get('suspected_cause')}): {ev_txt}"
            )
    for note in eval_dict.get("notes") or []:
        remaining_warnings.append(str(note))

    cards = [
        ("Saved Experiment ID", f"<code>{html.escape(run_id)}</code>", "Persisted in SQLite and JSON report storage.", ""),
        ("Saved Timestamp", html.escape(created_txt), f"Split: <code>{html.escape(str(run_record.get('evaluation_split') or 'test'))}</code> · Seed: <strong>{int(run_record.get('seed', 42))}</strong>", "is-info"),
        ("Scenario Tested", html.escape(scenario_label), f"Feature: <code>{html.escape(str(cs.get('target_feature') or 'None'))}</code> · Severity: <strong>{html.escape(str(cs.get('severity_label') or 'none'))}</strong>", ""),
        ("Final Result", f'<span class="mr-status-pill {pill_cls}">{html.escape(outcome_label)}</span>', f"Recommended: <code>{html.escape(str(rec_id or 'None'))}</code>", ""),
    ]
    cards_html = "".join(
        f'<div class="mr-kv-card {cls}">'
        f'<div class="mr-bm-label">{title}</div>'
        f'<div class="mr-kv-val">{val}</div>'
        f'<p class="mr-bm-desc">{desc}</p>'
        f"</div>"
        for title, val, desc, cls in cards
    )

    if remaining_warnings:
        warn_body = (
            '<ul class="mr-explain-list">'
            + "".join(f"<li>{html.escape(w)}</li>" for w in remaining_warnings)
            + "</ul>"
        )
        warn_cls = "is-warn"
    else:
        warn_body = '<p class="mr-explain-body">No remaining warnings — all validation, diagnosis, and repair checks completed cleanly.</p>'
        warn_cls = ""

    # Overall workflow summary combining Steps 01–06 dynamically
    file_name = html.escape(str(record.get("file_name") or "dataset.csv"))
    n_rows = int(record.get("row_count", 0))
    n_cols = int(record.get("column_count", 0))
    target_col = html.escape(str(record.get("target_column") or ""))
    model_hash_txt = html.escape(str(getattr(art, "model_hash", "") or run_record.get("model_hash") or ""))
    base_test_mae = (getattr(art, "baseline_metrics", {}) or {}).get("test", {}).get("mae") if art else None
    base_seg = (
        f"frozen baseline <code>{model_hash_txt}</code> (held-out Test MAE {float(base_test_mae):,.2f} {safe_unit})"
        if base_test_mae is not None
        else f"frozen baseline <code>{model_hash_txt}</code>"
    )
    flagged_list = diag_dict.get("flagged_features") or []
    diag_seg = (
        f"flagged {', '.join(f'<code>{html.escape(str(x))}</code>' for x in flagged_list)}"
        if flagged_list
        else "flagged zero faulty features"
    )
    if cs.get("has_labels") and cs.get("clean_mae") is not None and cs.get("corrupted_mae") is not None:
        c_mae = float(cs["clean_mae"])
        k_mae = float(cs["corrupted_mae"])
        rep_mae = cs.get("repaired_mae")
        rec_pct = cs.get("recovery_pct")
        if rep_mae is not None and rec_pct is not None:
            eval_seg = (
                f"MAE shifted from {c_mae:,.2f} (clean) to {k_mae:,.2f} (corrupted) and recovered to "
                f"{float(rep_mae):,.2f} {safe_unit} via <code>{html.escape(str(rec_id))}</code> "
                f"({float(rec_pct):.1f}% of the incident penalty reversed)"
            )
        else:
            eval_seg = (
                f"MAE moved from {c_mae:,.2f} (clean) to {k_mae:,.2f} {safe_unit} (corrupted) with outcome "
                f"<strong>{html.escape(outcome_label)}</strong>"
            )
    else:
        eval_seg = f"completed unlabelled constraint validation with outcome <strong>{html.escape(outcome_label)}</strong>"

    summary_sentence = (
        f"Validated <strong>{file_name}</strong> ({n_rows:,} rows, {n_cols} columns, target <code>{target_col}</code>, seed {int(record.get('seed', 42))}), "
        f"evaluated the {base_seg}, simulated <strong>{html.escape(scenario_label)}</strong> ({html.escape(str(inc_cfg.get('description') or ''))}), "
        f"ran truth-blind diagnosis which {diag_seg}, and {eval_seg}. "
        f"The complete workflow is persisted under report ID <code>{html.escape(run_id)}</code>."
    )

    return (
        f'<div class="mr-kv-grid">{cards_html}</div>'
        f'<div class="mr-explain-panel {warn_cls}">'
        '<div class="mr-explain-title">Remaining Warnings</div>'
        f"{warn_body}"
        "</div>"
        '<div class="mr-explain-panel is-info">'
        '<div class="mr-explain-title">Overall Workflow Summary</div>'
        f'<p class="mr-explain-body">{summary_sentence}</p>'
        "</div>"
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
    metrics_x = ["Missing Rate (%)", "Extreme Outlier (%)", "Schema Violation (%)"]
    train_y = [float(chosen_f.get("train_missing_rate", 0.0)) * 100.0, 0.0, 0.0]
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
            text=[f"{v:.1f}%" for v in train_y],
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
        title=f"Saved Distribution & Quality Shift Summary: {feat_name}",
        barmode="group",
        yaxis_title="Rate (%)",
        yaxis=dict(range=[0.0, max(max(inc_y + train_y, default=10.0) * 1.25, 10.0)]),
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
        fig.update_layout(title="Prediction Error Impact (Unlabelled Batch — MAE/RMSE N/A)")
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
            name="Corrupted Batch",
            x=x_labels,
            y=corr_vals,
            marker_color=t["danger"],
            text=[f"{v:,.2f}" for v in corr_vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Prediction Impact: Clean vs Corrupted Error ({target_unit})",
        barmode="group",
        yaxis_title=f"Error ({target_unit})",
        yaxis=dict(range=[0.0, max(clean_vals + corr_vals, default=1.0) * 1.22]),
        margin=dict(l=20, r=20, t=52, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_chart_theme(fig, theme, height=340)
