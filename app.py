"""
Web UI for Monte Carlo Option Pricing

Interactive dashboard using Streamlit to visualize and price options
with real-time market data.
"""

from string import Template

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from models.option import AsianCall, AsianPut, BarrierCall, BarrierPut, EuropeanCall, EuropeanPut
from monte_carlo import NUMBA_AVAILABLE, MonteCarloPricer
from utils.black_scholes import black_scholes_call, black_scholes_put
from utils.market_data import get_stock_parameters


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_parameters(ticker: str, period: str = "1y") -> dict:
    """Fetch and cache market parameters for one hour."""
    return get_stock_parameters(ticker, period=period, verbose=False)


# Page configuration
st.set_page_config(
    page_title="Option Pricing Desk",
    page_icon="◧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme definitions
FONT_SANS = '"IBM Plex Sans", "Segoe UI", system-ui, -apple-system, sans-serif'
FONT_MONO = '"IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace'

THEMES = {
    "Butterscotch": {
        "dark": False,
        "bg": "#FDF6E3",
        "sidebar": "#F6E7B8",
        "surface": "#FFFDF6",
        "surface_alt": "#F4E7BF",
        "text": "#3B2F14",
        "muted": "#7D6B45",
        "border": "#E1CE96",
        "accent": "#B8791A",
        "accent_text": "#FFF9EC",
        "accent_soft": "rgba(184, 121, 26, 0.14)",
        "success": "#4F7A3A",
        "warning": "#A66A00",
        "error": "#A63D2F",
        "success_bg": "rgba(79, 122, 58, 0.10)",
        "warning_bg": "rgba(166, 106, 0, 0.10)",
        "error_bg": "rgba(166, 61, 47, 0.10)",
        "info_bg": "rgba(184, 121, 26, 0.08)",
        "grid": "#EADCB4",
        "chart": ["#B8791A", "#6B7A52", "#A65B3B", "#8A7B4F"],
    },
    "Light": {
        "dark": False,
        "bg": "#F6F6F2",
        "sidebar": "#EFEFE9",
        "surface": "#FFFFFF",
        "surface_alt": "#F0F0EA",
        "text": "#1D1F1E",
        "muted": "#6B7069",
        "border": "#D9D9D1",
        "accent": "#1F6F5C",
        "accent_text": "#FFFFFF",
        "accent_soft": "rgba(31, 111, 92, 0.10)",
        "success": "#2F7A4F",
        "warning": "#A66A00",
        "error": "#B03A2E",
        "success_bg": "rgba(47, 122, 79, 0.10)",
        "warning_bg": "rgba(166, 106, 0, 0.10)",
        "error_bg": "rgba(176, 58, 46, 0.10)",
        "info_bg": "rgba(31, 111, 92, 0.08)",
        "grid": "#E4E4DC",
        "chart": ["#1F6F5C", "#B4552D", "#3E5C76", "#8A8F7A"],
    },
    "Dark (Professional)": {
        "dark": True,
        "bg": "#14181D",
        "sidebar": "#101419",
        "surface": "#1A2027",
        "surface_alt": "#202832",
        "text": "#E7EAED",
        "muted": "#98A3AD",
        "border": "#2B3540",
        "accent": "#D9A441",
        "accent_text": "#1A1408",
        "accent_soft": "rgba(217, 164, 65, 0.12)",
        "success": "#6FBF8E",
        "warning": "#D9A441",
        "error": "#E57373",
        "success_bg": "rgba(111, 191, 142, 0.10)",
        "warning_bg": "rgba(217, 164, 65, 0.10)",
        "error_bg": "rgba(229, 115, 115, 0.10)",
        "info_bg": "rgba(217, 164, 65, 0.08)",
        "grid": "#232C35",
        "chart": ["#D9A441", "#6C8EA4", "#C97B63", "#8FA88B"],
    },
    "Dark (Pitch Black)": {
        "dark": True,
        "bg": "#000000",
        "sidebar": "#08090A",
        "surface": "#0F1011",
        "surface_alt": "#161718",
        "text": "#F1F1EF",
        "muted": "#9A9A96",
        "border": "#26272A",
        "accent": "#FF7A66",
        "accent_text": "#190B08",
        "accent_soft": "rgba(255, 122, 102, 0.12)",
        "success": "#7FBF7F",
        "warning": "#FFB86B",
        "error": "#FF7A66",
        "success_bg": "rgba(127, 191, 127, 0.10)",
        "warning_bg": "rgba(255, 184, 107, 0.10)",
        "error_bg": "rgba(255, 122, 102, 0.10)",
        "info_bg": "rgba(255, 122, 102, 0.08)",
        "grid": "#1D1E20",
        "chart": ["#FF7A66", "#7FA6B8", "#E0C07A", "#8FA88B"],
    },
}

THEME_CSS = Template("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    :root {
        color-scheme: ${scheme};
        --mcp-bg: ${bg};
        --mcp-sidebar: ${sidebar};
        --mcp-surface: ${surface};
        --mcp-surface-alt: ${surface_alt};
        --mcp-text: ${text};
        --mcp-muted: ${muted};
        --mcp-border: ${border};
        --mcp-accent: ${accent};
        --mcp-accent-text: ${accent_text};
        --mcp-accent-soft: ${accent_soft};
        --mcp-success: ${success};
        --mcp-warning: ${warning};
        --mcp-error: ${error};
        --mcp-success-bg: ${success_bg};
        --mcp-warning-bg: ${warning_bg};
        --mcp-error-bg: ${error_bg};
        --mcp-info-bg: ${info_bg};
        --mcp-grid: ${grid};
        --mcp-font-sans: ${font_sans};
        --mcp-font-mono: ${font_mono};
    }

    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: var(--mcp-bg) !important;
    }

    .stApp {
        color: var(--mcp-text) !important;
    }

    .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2,
    .stApp h3, .stApp h4, .stApp h5, .stApp h6, .stApp input,
    .stApp textarea, .stApp button {
        font-family: var(--mcp-font-sans) !important;
    }

    [data-testid="stHeader"] {
        background-color: var(--mcp-bg) !important;
        border-bottom: none !important;
    }
    [data-testid="stAppDeployButton"] {
        display: none !important;
    }
    [data-testid="stBaseButton-header"], [data-testid="stBaseButton-headerNoPadding"] {
        background-color: transparent !important;
        color: var(--mcp-text) !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: var(--mcp-sidebar) !important;
        border-right: 1px solid var(--mcp-border) !important;
    }
    [data-testid="stSidebarContent"], [data-testid="stSidebarHeader"] {
        background-color: transparent !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--mcp-text) !important;
    }

    /* Text */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4,
    [data-testid="stHeading"] h1,
    [data-testid="stHeading"] h2,
    [data-testid="stHeading"] h3,
    [data-testid="stHeading"] h4,
    [data-testid="stWidgetLabel"] p {
        color: var(--mcp-text) !important;
    }
    [data-testid="stSelectbox"] > label p,
    [data-testid="stNumberInput"] > label p,
    [data-testid="stSlider"] > label p,
    [data-testid="stRadio"] > label p {
        color: var(--mcp-muted) !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: var(--mcp-text) !important;
        letter-spacing: -0.015em !important;
    }
    [data-testid="stCaptionContainer"] p {
        color: var(--mcp-muted) !important;
        font-size: 0.78rem !important;
    }
    a { color: var(--mcp-accent) !important; }
    code {
        background-color: var(--mcp-surface-alt) !important;
        color: var(--mcp-accent) !important;
        border-radius: 3px !important;
        padding: 0.05rem 0.3rem !important;
    }
    ::selection {
        background-color: var(--mcp-accent) !important;
        color: var(--mcp-accent-text) !important;
    }

    /* Brand / section headings / masthead */
    .mcp-brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.15rem 0 1rem;
    }
    .mcp-mark {
        display: grid;
        place-items: center;
        width: 36px;
        height: 36px;
        border: 1px solid var(--mcp-accent);
        border-radius: 4px;
        color: var(--mcp-accent);
        font-family: var(--mcp-font-mono) !important;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .mcp-brand-name {
        color: var(--mcp-text);
        font-size: 0.95rem;
        font-weight: 600;
        line-height: 1.2;
    }
    .mcp-brand-sub {
        color: var(--mcp-muted);
        font-family: var(--mcp-font-mono) !important;
        font-size: 0.62rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }
    .mcp-section {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 1.35rem 0 0.5rem !important;
        color: var(--mcp-muted) !important;
        font-family: var(--mcp-font-mono) !important;
        font-size: 0.66rem !important;
        font-weight: 500;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }
    .mcp-section::after {
        content: "";
        flex: 1;
        height: 1px;
        background-color: var(--mcp-border);
    }
    .mcp-masthead {
        padding: 1.6rem 0 1.4rem;
        border-bottom: 1px solid var(--mcp-border);
        margin-bottom: 0.25rem;
    }
    .mcp-kicker {
        color: var(--mcp-accent);
        font-family: var(--mcp-font-mono) !important;
        font-size: 0.68rem;
        font-weight: 500;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }
    .mcp-title {
        margin: 0.45rem 0 0.55rem !important;
        color: var(--mcp-text) !important;
        font-size: 2.55rem !important;
        font-weight: 600 !important;
        line-height: 1.04 !important;
        letter-spacing: -0.035em !important;
    }
    .mcp-sub {
        max-width: 44rem;
        margin: 0 !important;
        color: var(--mcp-muted) !important;
        font-size: 0.95rem !important;
        line-height: 1.55 !important;
    }
    .mcp-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 1rem;
    }
    .mcp-meta span {
        padding: 0.2rem 0.55rem;
        border: 1px solid var(--mcp-border);
        border-radius: 3px;
        color: var(--mcp-muted);
        background-color: transparent;
        font-family: var(--mcp-font-mono) !important;
        font-size: 0.67rem;
        letter-spacing: 0.03em;
    }

    /* Inputs */
    [data-testid="stSelectbox"] [role="group"] {
        background-color: var(--mcp-surface) !important;
        border: 1px solid var(--mcp-border) !important;
        border-radius: 5px !important;
        box-shadow: none !important;
    }
    [data-testid="stSelectbox"] [role="group"]:focus-within {
        border-color: var(--mcp-accent) !important;
    }
    [data-testid="stSelectbox"] input {
        background-color: transparent !important;
        color: var(--mcp-text) !important;
        -webkit-text-fill-color: var(--mcp-text) !important;
        caret-color: var(--mcp-accent);
    }
    [data-testid="stSelectbox"] button {
        background-color: transparent !important;
        color: var(--mcp-muted) !important;
    }
    [data-testid="stNumberInputContainer"] {
        background-color: var(--mcp-surface) !important;
        border: 1px solid var(--mcp-border) !important;
        border-radius: 5px !important;
        box-shadow: none !important;
    }
    [data-testid="stNumberInputContainer"]:focus-within {
        border-color: var(--mcp-accent) !important;
    }
    [data-testid="stNumberInputField"] {
        background-color: transparent !important;
        color: var(--mcp-text) !important;
        -webkit-text-fill-color: var(--mcp-text) !important;
        font-family: var(--mcp-font-mono) !important;
    }
    [data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {
        background-color: transparent !important;
        color: var(--mcp-muted) !important;
        border-color: var(--mcp-border) !important;
    }
    [data-testid="stNumberInputStepUp"]:hover, [data-testid="stNumberInputStepDown"]:hover {
        color: var(--mcp-accent) !important;
    }
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
        background-color: var(--mcp-surface) !important;
        color: var(--mcp-text) !important;
        -webkit-text-fill-color: var(--mcp-text) !important;
        border: 1px solid var(--mcp-border) !important;
        border-radius: 5px !important;
    }
    ::placeholder { color: var(--mcp-muted) !important; opacity: 0.7; }

    /* Select menu (rendered in a portal outside .stApp) */
    [role="listbox"] {
        background-color: var(--mcp-surface) !important;
        border: 1px solid var(--mcp-border) !important;
        border-radius: 5px !important;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.18) !important;
    }
    [role="option"] {
        background-color: transparent !important;
        color: var(--mcp-text) !important;
    }
    [role="option"]:hover, [role="option"][data-focused="true"] {
        background-color: var(--mcp-surface-alt) !important;
    }
    [role="option"][data-selected="true"] {
        background-color: var(--mcp-accent-soft) !important;
        color: var(--mcp-text) !important;
    }
    [role="option"] [data-item-hl] {
        background-color: transparent !important;
    }

    /* Radio and checkbox */
    [data-testid="stRadioOption"] > div > div:first-child {
        background-color: transparent !important;
        border: 1px solid var(--mcp-muted) !important;
    }
    [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {
        background-color: var(--mcp-accent) !important;
        border-color: var(--mcp-accent) !important;
    }
    [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div {
        background-color: var(--mcp-accent-text) !important;
    }
    [data-testid="stCheckbox"] label > div:first-of-type {
        background-color: var(--mcp-surface) !important;
        border: 1px solid var(--mcp-border) !important;
        border-radius: 3px !important;
    }
    [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type {
        background-color: var(--mcp-accent) !important;
        border-color: var(--mcp-accent) !important;
    }
    [data-testid="stCheckbox"] label > div:first-of-type svg {
        stroke: var(--mcp-accent-text) !important;
        stroke-width: 2px !important;
    }
    [data-testid="stCheckbox"] label:has(input:disabled) {
        opacity: 0.45;
    }

    /* Sliders: solid colours, no gradients */
    [data-testid="stSlider"] [role="group"] > div > div:first-child {
        background-image: none !important;
        background-color: var(--mcp-border) !important;
        height: 3px !important;
        border-radius: 2px !important;
    }
    [data-testid="stSlider"] [role="group"] > div > div:nth-child(2) {
        background-color: var(--mcp-accent) !important;
        box-shadow: 0 0 0 3px var(--mcp-accent-soft) !important;
    }
    [data-testid="stSliderTickBar"] p {
        color: var(--mcp-muted) !important;
        font-family: var(--mcp-font-mono) !important;
        font-size: 0.68rem !important;
    }
    [data-testid="stSliderThumbValue"] {
        background-color: var(--mcp-accent) !important;
        color: var(--mcp-accent-text) !important;
        border-radius: 3px !important;
    }
    [data-testid="stSliderThumbValue"] p {
        color: var(--mcp-accent-text) !important;
        font-family: var(--mcp-font-mono) !important;
        font-size: 0.68rem !important;
    }

    /* Metrics */
    [data-testid="stMetric"] {
        background-color: var(--mcp-surface) !important;
        border: 1px solid var(--mcp-border) !important;
        border-radius: 5px !important;
        padding: 0.85rem 1rem !important;
    }
    [data-testid="stMetricLabel"] p {
        color: var(--mcp-muted) !important;
        font-family: var(--mcp-font-mono) !important;
        font-size: 0.65rem !important;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    [data-testid="stMetricValue"] {
        color: var(--mcp-text) !important;
        font-family: var(--mcp-font-mono) !important;
        font-size: 1.5rem !important;
        font-weight: 500 !important;
        letter-spacing: -0.02em;
    }

    /* Tabs */
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 1.75rem !important;
        padding: 0 !important;
        background-color: transparent !important;
        border-bottom: 1px solid var(--mcp-border) !important;
        border-radius: 0 !important;
    }
    [data-testid="stTab"] {
        padding: 0.55rem 0 !important;
        background-color: transparent !important;
    }
    [data-testid="stTab"] p {
        color: var(--mcp-muted) !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
    }
    [data-testid="stTab"][data-selected="true"] p {
        color: var(--mcp-text) !important;
    }
    [data-testid="stTab"] .react-aria-SelectionIndicator {
        background-color: var(--mcp-accent) !important;
        border-radius: 0 !important;
        height: 2px !important;
    }

    /* Expander */
    [data-testid="stExpander"] details {
        background-color: var(--mcp-surface) !important;
        border: 1px solid var(--mcp-border) !important;
        border-radius: 5px !important;
    }
    [data-testid="stExpander"] summary {
        background-color: transparent !important;
    }
    [data-testid="stExpander"] summary p {
        color: var(--mcp-text) !important;
    }
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        border-top: 1px solid var(--mcp-border) !important;
    }

    /* Buttons */
    .stButton button, [data-testid="stDownloadButton"] button {
        background-color: transparent !important;
        color: var(--mcp-accent) !important;
        border: 1px solid var(--mcp-accent) !important;
        border-radius: 4px !important;
        box-shadow: none !important;
        font-weight: 500 !important;
        transition: background-color 150ms ease;
    }
    .stButton button:hover, [data-testid="stDownloadButton"] button:hover {
        background-color: var(--mcp-accent-soft) !important;
    }
    .stButton button p, [data-testid="stDownloadButton"] button p {
        color: var(--mcp-accent) !important;
    }

    /* Alerts */
    [data-testid="stAlertContainer"] {
        background-color: var(--mcp-surface) !important;
        border: 1px solid var(--mcp-border) !important;
        border-left: 3px solid var(--mcp-muted) !important;
        border-radius: 4px !important;
    }
    [data-testid="stAlertContainer"] p {
        color: var(--mcp-text) !important;
        font-size: 0.85rem !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
        background-color: var(--mcp-success-bg) !important;
        border-left-color: var(--mcp-success) !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
        background-color: var(--mcp-info-bg) !important;
        border-left-color: var(--mcp-accent) !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
        background-color: var(--mcp-warning-bg) !important;
        border-left-color: var(--mcp-warning) !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
        background-color: var(--mcp-error-bg) !important;
        border-left-color: var(--mcp-error) !important;
    }

    /* Tooltips, dividers and charts */
    [data-testid="stTooltipContent"] {
        background-color: var(--mcp-surface) !important;
        color: var(--mcp-text) !important;
        border: 1px solid var(--mcp-border) !important;
        border-radius: 4px !important;
    }
    [data-testid="stTooltipContent"] p {
        color: var(--mcp-text) !important;
    }
    [data-testid="stDivider"], hr {
        border-color: var(--mcp-border) !important;
    }
    [data-testid="stPlotlyChart"] {
        background-color: transparent !important;
    }
    .modebar {
        background-color: transparent !important;
    }
    .modebar-btn path {
        fill: var(--mcp-muted) !important;
    }
    .modebar-btn:hover path, .modebar-btn.active path {
        fill: var(--mcp-accent) !important;
    }
    .mcp-footer {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 0.5rem 1.5rem;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid var(--mcp-border);
        color: var(--mcp-muted);
        font-family: var(--mcp-font-mono) !important;
        font-size: 0.68rem;
        letter-spacing: 0.04em;
    }
    </style>
""")


def apply_theme(theme_name: str) -> dict:
    """Apply the selected theme and return its palette."""
    theme = THEMES[theme_name]
    st.markdown(
        THEME_CSS.substitute(
            scheme="dark" if theme["dark"] else "light",
            font_sans=FONT_SANS,
            font_mono=FONT_MONO,
            **theme,
        ),
        unsafe_allow_html=True,
    )
    return theme


def section_label(text: str) -> None:
    """Small heading used to group controls and content."""
    st.markdown(f'<p class="mcp-section">{text}</p>', unsafe_allow_html=True)


def hex_to_rgba(color: str, alpha: float) -> str:
    """Convert a hex colour to an rgba() string."""
    color = color.lstrip("#")
    red, green, blue = (int(color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {alpha})"


def style_figure(
    fig,
    theme: dict,
    title=None,
    height: int = 500,
    x_title=None,
    y_title=None,
    log_x: bool = False,
    log_y: bool = False,
):
    """Apply the active theme to a Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_SANS, color=theme["muted"], size=12),
        height=height,
        margin=dict(l=58, r=24, t=52 if title else 24, b=48),
        hoverlabel=dict(
            bgcolor=theme["surface"],
            bordercolor=theme["border"],
            font=dict(color=theme["text"], family=FONT_SANS),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=theme["muted"], family=FONT_SANS),
        ),
    )
    if title:
        fig.update_layout(
            title=dict(
                text=title,
                x=0,
                xanchor="left",
                font=dict(color=theme["text"], size=15, family=FONT_SANS),
            )
        )
    axis_style = dict(
        gridcolor=theme["grid"],
        linecolor=theme["border"],
        zeroline=False,
        tickfont=dict(color=theme["muted"], size=11, family=FONT_SANS),
        title_font=dict(color=theme["muted"], size=11, family=FONT_SANS),
    )
    fig.update_xaxes(title_text=x_title, type="log" if log_x else None, **axis_style)
    fig.update_yaxes(title_text=y_title, type="log" if log_y else None, **axis_style)
    return fig


def main():
    # Theme selector at the very top of the sidebar.
    theme_names = list(THEMES)
    requested_theme = st.query_params.get("theme", "")
    if isinstance(requested_theme, list):
        requested_theme = requested_theme[0] if requested_theme else ""
    default_theme = requested_theme if requested_theme in THEMES else "Butterscotch"

    with st.sidebar:
        st.markdown(
            """
            <div class="mcp-brand">
                <div class="mcp-mark">MC</div>
                <div>
                    <div class="mcp-brand-name">Pricing Desk</div>
                    <div class="mcp-brand-sub">Monte Carlo</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        theme_name = st.selectbox(
            "Appearance",
            theme_names,
            index=theme_names.index(default_theme),
            key="theme_selector",
        )

    # Apply the selected theme before the rest of the page is laid out.
    theme = apply_theme(theme_name)

    # Sidebar configuration
    with st.sidebar:
        section_label("Market data")
        data_source = st.radio(
            "Source",
            ["Live Market Data", "Manual Input"],
        )

        if data_source == "Live Market Data":
            ticker_display = st.selectbox(
                "Ticker",
                ["APPLE", "MICROSOFT", "GOOGLE", "AMAZON", "TESLA", "META", "NVIDIA"],
            )
            # Map display names to ticker symbols
            ticker_map = {
                "APPLE": "AAPL",
                "MICROSOFT": "MSFT",
                "GOOGLE": "GOOGL",
                "AMAZON": "AMZN",
                "TESLA": "TSLA",
                "META": "META",
                "NVIDIA": "NVDA",
            }
            ticker = ticker_map[ticker_display]

            with st.spinner(f"Fetching data for {ticker}..."):
                try:
                    market_params = load_market_parameters(ticker, period="1y")
                    spot_price = market_params['spot_price']
                    volatility = market_params['volatility']
                    st.success("Data fetched successfully")
                    st.caption(
                        f"1y range: \\${market_params['price_range'][0]:.2f}"
                        f" – \\${market_params['price_range'][1]:.2f}"
                    )
                except Exception as e:
                    st.error(f"Error fetching {ticker}: {e}")
                    st.stop()
        else:
            spot_price = st.number_input("Spot Price (S):", value=100.0, min_value=1.0)
            volatility = st.number_input("Volatility (%):", value=20.0, min_value=0.1) / 100

        # Option parameters
        section_label("Contract")
        option_type = st.selectbox(
            "Option Type",
            ["European Call", "European Put", "Asian Call", "Asian Put", "Barrier Call", "Barrier Put"],
        )

        strike_price = st.number_input("Strike Price (K):", value=float(spot_price), min_value=1.0)

        days_to_expiry = st.slider("Days to Expiry", 1, 365, 30)
        maturity = days_to_expiry / 365.0

        risk_free_rate = st.number_input("Risk-free Rate (%):", value=5.0, min_value=0.0) / 100
        dividend_yield = st.number_input(
            "Dividend Yield (%):",
            value=0.0,
            min_value=0.0,
            step=0.1,
            help="Continuous dividend yield used in the risk-neutral drift.",
        ) / 100

        # Barrier level (if applicable). Up-and-out calls need a barrier
        # above spot; down-and-out puts need one below spot.
        if "Barrier" in option_type:
            default_barrier = spot_price * (0.7 if option_type.endswith("Put") else 1.3)
            barrier_level = st.number_input(
                "Barrier Level (B):",
                value=float(default_barrier),
                min_value=1.0,
                key=f"barrier_level_{option_type}",
                help="Up-and-out calls knock out above spot; down-and-out puts knock out below spot.",
            )
            if option_type == "Barrier Call" and barrier_level <= spot_price:
                st.warning("Barrier is at/below spot: this up-and-out call is already knocked out.")
            if option_type == "Barrier Put" and barrier_level >= spot_price:
                st.warning("Barrier is at/above spot: this down-and-out put is already knocked out.")

        # Simulation parameters
        section_label("Simulation")
        n_paths = st.select_slider(
            "Number of Paths",
            options=[1000, 5000, 10000, 50000, 100000, 500000],
            value=100000,
        )

        n_steps = st.select_slider(
            "Time Steps",
            options=[50, 100, 126, 252, 504],
            value=252,
        )

        seed = st.number_input(
            "Random Seed",
            value=42,
            min_value=0,
            step=1,
            help="Same seed + same parameters = same price.",
        )

        antithetic = st.checkbox(
            "Use antithetic variates",
            value=False,
            help="Variance reduction: half the paths are mirrored. Usually lowers the standard error.",
        )

        use_numba = st.checkbox(
            "Use Numba acceleration",
            value=False,
            disabled=not NUMBA_AVAILABLE,
            help="Install numba to enable JIT-compiled path generation."
            if not NUMBA_AVAILABLE else "JIT-compiled path generation (first run compiles).",
        )
        if use_numba and not NUMBA_AVAILABLE:
            use_numba = False

    # Main content
    st.markdown(
        f"""
        <div class="mcp-masthead">
            <div class="mcp-kicker">Monte Carlo / risk-neutral pricing</div>
            <h1 class="mcp-title">Option Pricing Desk</h1>
            <p class="mcp-sub">
                Simulate European, Asian and barrier contracts from thousands of
                price paths, with live market inputs and a Black-Scholes reference.
            </p>
            <div class="mcp-meta">
                <span>{option_type}</span>
                <span>{days_to_expiry} days to expiry</span>
                <span>{n_paths:,} paths / {n_steps} steps</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_label("Market snapshot")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Current Price", f"\\${spot_price:.2f}")
    with col2:
        st.metric("Volatility", f"{volatility*100:.2f}%")
    with col3:
        st.metric("Risk-free Rate", f"{risk_free_rate*100:.2f}%")
    
    st.divider()

    # Pricing calculation
    section_label("Pricing results")
    
    try:
        # Create option
        if option_type == "European Call":
            option = EuropeanCall(strike=strike_price, maturity=maturity)
            bs_price = black_scholes_call(
                spot_price, strike_price, maturity, risk_free_rate, volatility,
                dividend_yield=dividend_yield,
            )
        elif option_type == "European Put":
            option = EuropeanPut(strike=strike_price, maturity=maturity)
            bs_price = black_scholes_put(
                spot_price, strike_price, maturity, risk_free_rate, volatility,
                dividend_yield=dividend_yield,
            )
        elif option_type == "Asian Call":
            option = AsianCall(strike=strike_price, maturity=maturity)
            bs_price = None  # No closed-form solution
        elif option_type == "Asian Put":
            option = AsianPut(strike=strike_price, maturity=maturity)
            bs_price = None
        elif option_type == "Barrier Call":
            option = BarrierCall(strike=strike_price, maturity=maturity, barrier=barrier_level)
            bs_price = None
        elif option_type == "Barrier Put":
            option = BarrierPut(strike=strike_price, maturity=maturity, barrier=barrier_level)
            bs_price = None
        
        # Create pricer
        pricer = MonteCarloPricer(
            spot_price=spot_price,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            seed=int(seed),
            dividend_yield=dividend_yield,
        )
        
        # Price option (chunked internally; no full path array).
        with st.spinner("Running Monte Carlo simulation..."):
            result = pricer.price_detailed(
                option=option,
                n_paths=n_paths,
                n_steps=n_steps,
                use_numba=use_numba,
                antithetic=antithetic,
            )
            mc_price = result.price
            mc_std = result.std_error

            # A small sample is enough for the plots and avoids allocating
            # a multi-gigabyte array for large path counts.
            sample_paths = pricer.generate_paths(
                n_paths=min(int(n_paths), 5000),
                n_steps=n_steps,
                maturity=maturity,
                use_numba=use_numba,
                antithetic=antithetic,
            )
        
        # Display results
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Simulated price", f"\\${mc_price:.4f}")
        with col2:
            st.metric("95% interval", f"\\${result.ci_low:.2f} – \\${result.ci_high:.2f}")
        with col3:
            st.metric("Standard error", f"\\${mc_std:.4f}")
        with col4:
            if bs_price is not None:
                st.metric("Black-Scholes", f"\\${bs_price:.4f}")
            else:
                st.metric("Paths", f"{n_paths:,}")

        st.caption(
            f"Relative standard error {result.relative_error * 100:.2f}% "
            f"| {n_paths:,} paths × {n_steps} steps"
            + (
                f" | MC vs BS: \\${abs(mc_price - bs_price):.4f}"
                if bs_price not in (None, 0)
                else ""
            )
        )

        # Downloadable single-row result
        csv_rows = [
            "metric,value",
            f"price,{mc_price:.10f}",
            f"std_error,{mc_std:.10f}",
            f"ci_low,{result.ci_low:.10f}",
            f"ci_high,{result.ci_high:.10f}",
            f"n_paths,{n_paths}",
            f"n_steps,{n_steps}",
            f"seed,{int(seed)}",
            f"dividend_yield,{dividend_yield:.6f}",
        ]
        if bs_price is not None:
            csv_rows.append(f"black_scholes,{bs_price:.10f}")
        st.download_button(
            "Download result (CSV)",
            data="\n".join(csv_rows).encode("utf-8"),
            file_name=f"{option_type.lower().replace(' ', '_')}_result.csv",
            mime="text/csv",
        )

        # Optional Greeks. Finite differences with common random numbers;
        # kept behind a toggle because it reprices the option several times.
        with st.expander("Greeks (bump-and-reprice, slower)"):
            if st.checkbox("Compute Greeks", value=False, key="compute_greeks"):
                with st.spinner("Computing Greeks..."):
                    greeks = pricer.greeks(
                        option,
                        n_paths=min(int(n_paths), 50000),
                        n_steps=n_steps,
                        use_numba=use_numba,
                        antithetic=antithetic,
                    )
                g1, g2, g3, g4, g5 = st.columns(5)
                greek_specs = [
                    (g1, "Delta", "delta"),
                    (g2, "Gamma", "gamma"),
                    (g3, "Vega (1% vol)", "vega"),
                    (g4, "Theta (per day)", "theta"),
                    (g5, "Rho (1% rate)", "rho"),
                ]
                for column, label, key in greek_specs:
                    value = greeks[key]
                    column.metric(label, "—" if value is None else f"{value:.5f}")
                st.caption(
                    "Estimated with finite differences and common random numbers. "
                    "Greeks can be noisy for path-dependent options."
                )

        st.divider()

        # Visualizations
        section_label("Simulation explorer")

        tab1, tab2, tab3 = st.tabs(["Price paths", "Final distribution", "Comparison"])

        with tab1:
            st.caption("A sample of the simulated paths behind the price estimate.")
            time_grid = np.linspace(0, maturity, sample_paths.shape[1])

            n_to_plot = min(100, sample_paths.shape[0])
            rng = np.random.default_rng(int(seed))
            indices = rng.choice(sample_paths.shape[0], size=n_to_plot, replace=False)

            # One WebGL trace with gaps is much faster than 100 traces.
            x_values = []
            y_values = []
            for idx in indices:
                x_values.extend(time_grid.tolist())
                x_values.append(None)
                y_values.extend(sample_paths[idx, :].tolist())
                y_values.append(None)

            fig = go.Figure(go.Scattergl(
                x=x_values,
                y=y_values,
                mode="lines",
                line=dict(width=1, color=hex_to_rgba(theme["accent"], 0.38)),
                hoverinfo="skip",
                showlegend=False,
            ))
            if "Barrier" in option_type:
                fig.add_hline(
                    y=barrier_level,
                    line=dict(color=theme["warning"], width=1, dash="dash"),
                    annotation_text=f"Barrier  ${barrier_level:.2f}",
                    annotation_position="top left",
                    annotation_font=dict(color=theme["warning"], size=11, family=FONT_SANS),
                )
            style_figure(
                fig,
                theme,
                title=f"{option_type} — simulated paths",
                x_title="Time (years)",
                y_title="Asset price",
            )
            st.plotly_chart(fig, theme=None, config={"displayModeBar": False})

        with tab2:
            st.caption("Terminal prices from the same simulation sample.")
            final_prices = sample_paths[:, -1]

            fig = go.Figure(go.Histogram(
                x=final_prices,
                nbinsx=80,
                marker=dict(color=theme["accent"], line=dict(width=0)),
                opacity=0.85,
            ))

            fig.add_vline(
                x=strike_price,
                line=dict(color=theme["warning"], width=1, dash="dash"),
                annotation_text=f"Strike  ${strike_price:.2f}",
                annotation_position="top left",
                annotation_font=dict(color=theme["warning"], size=11, family=FONT_SANS),
            )
            fig.add_vline(
                x=float(np.mean(final_prices)),
                line=dict(color=theme["text"], width=1, dash="dot"),
                annotation_text=f"Mean  ${float(np.mean(final_prices)):.2f}",
                annotation_position="top right",
                annotation_font=dict(color=theme["text"], size=11, family=FONT_SANS),
            )

            style_figure(
                fig,
                theme,
                title="Distribution of terminal prices",
                x_title="Terminal price",
                y_title="Paths",
            )
            st.plotly_chart(fig, theme=None, config={"displayModeBar": False})

        with tab3:
            if bs_price is not None:
                st.caption("Monte Carlo estimate against the closed-form price.")

                fig = go.Figure(go.Bar(
                    x=["Monte Carlo", "Black-Scholes"],
                    y=[mc_price, bs_price],
                    text=[f"${mc_price:.4f}", f"${bs_price:.4f}"],
                    textposition="outside",
                    cliponaxis=False,
                    marker_color=[theme["accent"], theme["chart"][1]],
                    error_y=dict(
                        type="data",
                        array=[mc_std, 0],
                        visible=True,
                        color=theme["muted"],
                        thickness=1,
                    ),
                ))
                fig.update_traces(
                    textfont=dict(color=theme["text"], family=FONT_MONO, size=12)
                )

                style_figure(
                    fig,
                    theme,
                    title=f"{option_type} — simulation vs closed form",
                    y_title="Option price",
                )
                st.plotly_chart(fig, theme=None, config={"displayModeBar": False})
            else:
                st.info("Black-Scholes price not available for this option type (no closed-form solution)")

        st.divider()

        # Convergence analysis
        if st.checkbox("Show convergence analysis", value=False):
            section_label("Convergence")
            with st.spinner("Running convergence analysis..."):
                n_sims, prices = pricer.price_convergence(
                    option,
                    n_steps=n_steps,
                    max_paths=max(10, min(100000, n_paths)),
                    n_points=15,
                    use_numba=use_numba,
                    antithetic=antithetic,
                )

                fig_conv = go.Figure()
                fig_conv.add_trace(go.Scatter(
                    x=n_sims,
                    y=prices,
                    mode="lines+markers",
                    name="Monte Carlo",
                    line=dict(color=theme["accent"], width=1.5),
                    marker=dict(color=theme["accent"], size=4),
                ))
                if bs_price is not None:
                    fig_conv.add_hline(
                        y=bs_price,
                        line=dict(color=theme["warning"], width=1, dash="dash"),
                        annotation_text=f"Black-Scholes  ${bs_price:.4f}",
                        annotation_font=dict(color=theme["warning"], size=11, family=FONT_SANS),
                    )

                style_figure(
                    fig_conv,
                    theme,
                    title="Price convergence",
                    x_title="Number of simulations",
                    y_title="Option price",
                    log_x=True,
                    height=400,
                )
                st.plotly_chart(fig_conv, theme=None, config={"displayModeBar": False})

                # Error convergence
                if bs_price is not None:
                    errors = np.abs(prices - bs_price)

                    fig_err = go.Figure()
                    fig_err.add_trace(go.Scatter(
                        x=n_sims,
                        y=errors,
                        mode="lines+markers",
                        name="Absolute error",
                        line=dict(color=theme["chart"][2], width=1.5),
                        marker=dict(color=theme["chart"][2], size=4),
                    ))

                    ref_line = errors[0] * np.sqrt(n_sims[0] / n_sims)
                    fig_err.add_trace(go.Scatter(
                        x=n_sims,
                        y=ref_line,
                        mode="lines",
                        name="1/√N reference",
                        line=dict(color=theme["muted"], dash="dash", width=1),
                    ))

                    style_figure(
                        fig_err,
                        theme,
                        title="Error convergence",
                        x_title="Number of simulations",
                        y_title="Absolute error",
                        log_x=True,
                        log_y=True,
                        height=400,
                    )
                    st.plotly_chart(fig_err, theme=None, config={"displayModeBar": False})
    
    except Exception as e:
        st.error(f"Error during pricing: {str(e)}")
        st.info("Please check your parameters and try again.")
    
    # Footer
    st.markdown(
        """
        <div class="mcp-footer">
            <span>Monte Carlo pricing desk</span>
            <span>Market data via Yahoo Finance</span>
            <span>Built by Anindya Debnath Ani</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
