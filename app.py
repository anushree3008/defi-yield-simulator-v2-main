"""DeFi Yield & Risk Simulator — Interactive Streamlit & Plotly Dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import html
import io
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data_fetcher import fetch_all_protocol_data, fetch_historical_prices
from src.fetchers.coingecko_365d import fetch_365d_prices
from src.fetchers.news_fetcher import fetch_crypto_news
from src.models import (
    assign_protocol_risk_score,
    calculate_annualized_volatility,
    calculate_concentrated_il_approx,
    calculate_impermanent_loss,
    calculate_lp_portfolio_volatility,
    calculate_sharpe_ratio,
    run_historical_backtest,
    simulate_liquidity_pool,
    simulate_portfolio_allocation,
    simulate_staking_or_lending,
    simulate_yield_farming,
)
from src.monte_carlo import compute_news_stress_params, run_monte_carlo_simulation
from src.report_generator import build_client_tearsheet_html
from src.sentiment import analyze_news_sentiment

st.set_page_config(
    page_title="DeFi Yield & Risk Simulator (v2 Pro)",
    page_icon="📊",
    layout="wide",
)

DAYS_PER_YEAR = 365
PLOTLY_CONFIG: dict[str, Any] = {"displayModeBar": "hover", "displaylogo": False}

# Colour system for the Black & Electric Mint theme. Benchmarks keep fixed colours (HODL silver-sage,
# BTC gold, losses coral); each chart's lead series uses one jewel tone (mint, cyan, violet, gold)
# so the tabs feel varied while staying on-theme.
PALETTE: dict[str, str] = {
    "strategy": "#1FE5A5",  # DeFi strategy / positive (electric mint, signature colour)
    "hodl": "#A9BDB4",  # passive HODL benchmark (silver sage)
    "btc": "#F5C451",  # Bitcoin benchmark / highlights (bright gold)
    "risk": "#FF7A70",  # drawdown, volatility, losses (coral)
    "accent": "#3DD6F5",  # concentrated V3 / secondary series (electric cyan)
    "neutral": "#6B7F76",  # reference lines, neutral sentiment
    "cyan": "#3DD6F5",  # jewel tone: lead colour for some charts
    "violet": "#A78BFA",  # jewel tone: lead colour for some charts
    "gold": "#F5C451",  # jewel tone: lead colour for some charts
}
# Multi-hue jewel palette for categorical charts (donut, risk/return bubbles).
CATEGORICAL_COLORS: list[str] = [
    "#1FE5A5", "#3DD6F5", "#A78BFA", "#F5C451", "#FF7A70",
    "#F472B6", "#7DD3FC", "#BEF264", "#FDBA74", "#5EEAD4",
]


def _rgba(hex_color: str, alpha: float) -> str:
    """Convert '#RRGGBB' to an 'rgba(r, g, b, a)' string."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def _vertical_fade(
    hex_color: str,
    strength: float = 0.32,
    *,
    start: float | None = None,
    stop: float | None = None,
    reverse: bool = False,
) -> dict[str, Any]:
    """Return a Plotly fillgradient that fades an area fill into the background (glow-style).

    start/stop are y-axis values where the gradient begins/ends; pass the visible axis floor as
    start so the fade spans the whole visible area even when values sit far above zero.
    """
    stops = [[0.0, _rgba(hex_color, 0.0)], [1.0, _rgba(hex_color, strength)]]
    if reverse:  # strongest at the bottom, e.g. drawdown areas below zero
        stops = [[0.0, _rgba(hex_color, strength)], [1.0, _rgba(hex_color, 0.0)]]
    gradient: dict[str, Any] = {"type": "vertical", "colorscale": stops}
    if start is not None:
        gradient["start"] = start
    if stop is not None:
        gradient["stop"] = stop
    return gradient


def _add_line_glow(fig: go.Figure, x: Any, y: Any, color: str, **placement: Any) -> None:
    """Add a soft, wide, non-interactive halo underneath a key line to make it glow."""
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line={"color": _rgba(color, 0.22), "width": 10},
            hoverinfo="skip",
            showlegend=False,
        ),
        **placement,
    )


def _padded_range(*series: Any, pad_ratio: float = 0.12) -> list[float]:
    """Return a [min, max] axis range with headroom, so area fills don't force the axis to zero."""
    lo = float(min(np.nanmin(np.asarray(s, dtype=float)) for s in series))
    hi = float(max(np.nanmax(np.asarray(s, dtype=float)) for s in series))
    pad = max((hi - lo) * pad_ratio, abs(hi) * 0.002, 1e-6)
    return [lo - pad, hi + pad]


def _subtitle_title(title: str, subtitle: str | None = None) -> str:
    """Return a Plotly title string with an optional muted subtitle line."""
    if not subtitle:
        return title
    return f"{title}<br><span style='font-size:12px;color:#8FA39A;font-weight:400'>{subtitle}</span>"


def _apply_fintech_plotly_theme(
    fig: go.Figure,
    *,
    show_legend: bool = True,
    height: int | None = None,
    source: str | None = None,
) -> go.Figure:
    """Apply dark FinTech chart styling, subtle gridlines, bottom legend, and optional source note."""
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            "color": "#C3D1C9",
            "size": 12,
        },
        "title": {
            "x": 0.0,
            "xanchor": "left",
            "font": {"size": 15, "color": "#EAF2EE"},
        },
        "hoverlabel": {
            "bgcolor": "rgba(10, 16, 13, 0.96)",
            "bordercolor": "#12D39A",
            "font": {"color": "#EAF2EE", "size": 12},
        },
        "margin": {"l": 24, "r": 24, "t": 72, "b": 72 if show_legend else 40},
    }
    if show_legend:
        layout_kwargs["showlegend"] = True
        layout_kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": "#A9BDB4", "size": 11},
        }
    else:
        layout_kwargs["showlegend"] = False
    if height is not None:
        layout_kwargs["height"] = height

    fig.update_layout(**layout_kwargs)
    axis_style: dict[str, Any] = {
        "gridcolor": "rgba(255, 255, 255, 0.05)",
        "griddash": "dot",
        "zerolinecolor": "rgba(255, 255, 255, 0.12)",
        "showline": False,
        "tickfont": {"color": "#7F948A", "size": 11},
        "title_font": {"color": "#8FA39A", "size": 12},
    }
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    if source:
        fig.add_annotation(
            text=f"Source: {source}",
            xref="paper",
            yref="paper",
            x=1.0,
            y=1.0,
            xanchor="right",
            yanchor="bottom",
            yshift=6,
            showarrow=False,
            font={"size": 10, "color": "#6B7F76"},
        )
    return fig


def format_usd(val: float) -> str:
    """Format a USD amount with sign before the dollar symbol (e.g., '$1,000.00' or '-$14.98')."""
    rounded = round(float(val), 2)
    if rounded < 0:
        return f"-${abs(rounded):,.2f}"
    return f"${abs(rounded):,.2f}"


def format_signed_usd(val: float) -> str:
    """Format a signed USD delta with sign before '$' (e.g., '+$64.80' or '-$33.71')."""
    rounded = round(float(val), 2)
    if rounded < 0:
        return f"-${abs(rounded):,.2f}"
    return f"+${abs(rounded):,.2f}"


def _inject_executive_css() -> None:
    """Inject cohesive dark FinTech CSS for KPI cards, tighter header spacing, and clean tabs."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        .stApp, .stMarkdown, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2,
        .stApp h3, .stApp h4, .stApp h5, .stApp input, .stApp textarea, .stApp button {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        /* Keep Streamlit's Material icon font intact (sidebar arrows, expander chevrons) */
        [data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {
            font-family: 'Material Symbols Rounded' !important;
        }
        code, pre, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }

        /* Hide Streamlit chrome for a product-like look */
        #MainMenu, footer, [data-testid="stDeployButton"], .stDeployButton { visibility: hidden; height: 0; }
        header[data-testid="stHeader"] { background: transparent; }
        .stApp {
            background:
                radial-gradient(900px 520px at 8% -6%, rgba(18,211,154,0.26) 0%, transparent 62%),
                radial-gradient(760px 520px at 100% 0%, rgba(201,164,92,0.05) 0%, transparent 60%),
                radial-gradient(900px 640px at 96% 104%, rgba(18,211,154,0.16) 0%, transparent 62%),
                linear-gradient(160deg, #0D1411 0%, #090C0B 55%, #0A0F0D 100%);
            background-attachment: fixed;
        }

        /* Shared glass-card surface: translucent, hairline border, faint emerald glow in one corner */
        .app-hero, .status-bar, .takeaway-card,
        [data-testid="stMetric"], [data-testid="stPlotlyChart"],
        [data-testid="stExpander"] {
            background:
                radial-gradient(420px 180px at 100% 0%, rgba(18,211,154,0.15) 0%, transparent 70%),
                linear-gradient(160deg, rgba(255,255,255,0.035) 0%, rgba(255,255,255,0.012) 100%),
                rgba(14,20,17,0.72) !important;
            border: 1px solid rgba(255,255,255,0.065) !important;
            box-shadow: 0 1px 0 rgba(255,255,255,0.03) inset, 0 12px 32px rgba(0,0,0,0.35);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
        }

        section.main .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1480px;
        }

        /* ---------- Hero header ---------- */
        .app-hero {
            position: relative;
            overflow: hidden;
            border-radius: 16px;
            padding: 26px 30px 22px 30px;
            margin-bottom: 12px;
        }
        .app-hero::before {
            content: ""; position: absolute; left: 0; top: 0; right: 0; height: 2px;
            background: linear-gradient(90deg, transparent 0%, #12D39A 30%, #1FE5A5 50%, #12D39A 70%, transparent 100%);
            opacity: 0.85;
        }
        .app-hero h1 {
            font-size: 2.6rem; font-weight: 700; letter-spacing: -0.025em;
            margin: 0; padding: 0; color: #EAF2EE; line-height: 1.15;
        }
        .app-hero .tagline { color: #8FA39A; font-size: 1rem; margin: 8px 0 16px 0; }
        .pill-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
        .pill-label {
            font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
            color: #C9A45C; margin-right: 4px;
        }
        .pill {
            display: inline-flex; align-items: center;
            padding: 3px 10px; border-radius: 6px; font-size: 0.76rem; font-weight: 500;
            background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); color: #C3D1C9;
        }

        /* ---------- Status bar ---------- */
        .status-bar {
            display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
            border-radius: 12px;
            padding: 9px 14px; font-size: 0.86rem; color: #C3D1C9; min-height: 42px;
        }
        .status-badge {
            display: inline-flex; align-items: center; gap: 7px; font-weight: 700;
            font-size: 0.74rem; letter-spacing: 0.08em; padding: 3px 10px; border-radius: 999px;
        }
        .status-badge.live { background: rgba(18,211,154,0.14); color: #5CF2C0; border: 1px solid rgba(18,211,154,0.4); }
        .status-badge.cached { background: rgba(212,175,97,0.12); color: #D4AF61; border: 1px solid rgba(212,175,97,0.4); }
        .status-badge .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
        .status-badge.live .dot { animation: pulse 1.8s ease-in-out infinite; }
        @keyframes pulse {
            0% { box-shadow: 0 0 0 0 rgba(92,242,192,0.6); }
            70% { box-shadow: 0 0 0 8px rgba(92,242,192,0); }
            100% { box-shadow: 0 0 0 0 rgba(92,242,192,0); }
        }
        .status-bar .muted { color: #6B7F76; }

        /* ---------- KPI cards ---------- */
        [data-testid="stMetric"] {
            border-radius: 14px;
            padding: 16px 18px;
            min-height: 122px;
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: rgba(31,229,165,0.35) !important;
            box-shadow: 0 0 0 1px rgba(31,229,165,0.10), 0 14px 36px rgba(0,0,0,0.45),
                        0 0 28px rgba(18,211,154,0.12);
        }
        [data-testid="stMetricLabel"] > div,
        [data-testid="stMetricLabel"] p {
            color: #C9A45C;
            font-weight: 600;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        [data-testid="stMetricValue"] {
            color: #EAF2EE;
            font-weight: 700;
            letter-spacing: -0.01em;
            font-variant-numeric: tabular-nums;
        }
        [data-testid="stMetricDelta"] { font-variant-numeric: tabular-nums; }

        /* ---------- Tabs ---------- */
        /* Segmented pill tabs. Streamlit 1.5x+ renders tabs with react-aria:
           [data-testid="stTab"] per tab, [data-selected] / [data-hovered] state flags,
           a .react-aria-SelectionIndicator underline, and a grey rule drawn by the tab list's ::after. */
        [data-testid="stTabs"] [role="tablist"] {
            gap: 0.35rem;
            padding: 6px;
            border-radius: 14px;
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.07);
            width: fit-content;
            max-width: 100%;
            box-shadow: 0 10px 28px rgba(0,0,0,0.30);
        }
        [data-testid="stTabs"] [role="tablist"]::after { display: none !important; }
        [data-testid="stTab"] .react-aria-SelectionIndicator { display: none !important; }
        [data-testid="stTab"] {
            height: auto !important;
            padding: 0.7rem 1.5rem !important;
            border-radius: 10px;
            color: #B5C7BE !important;
            border: 1px solid transparent;
            transition: color 0.15s ease, background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
        }
        [data-testid="stTab"] p, [data-testid="stTab"] div {
            font-size: 1.15rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.01em;
            color: inherit !important;
        }
        [data-testid="stTab"][data-hovered] {
            color: #EAF2EE !important;
            background: rgba(255,255,255,0.05);
        }
        [data-testid="stTab"][data-selected] {
            color: #1FE5A5 !important;
            background: linear-gradient(180deg, rgba(31,229,165,0.18), rgba(18,211,154,0.07));
            border-color: rgba(31,229,165,0.40);
            box-shadow: 0 0 22px rgba(18,211,154,0.18), inset 0 1px 0 rgba(255,255,255,0.06);
        }
        [data-testid="stTab"][data-focus-visible] { box-shadow: 0 0 0 2px rgba(31,229,165,0.45) !important; }

        /* ---------- Sidebar ---------- */
        [data-testid="stSidebar"] {
            background:
                radial-gradient(420px 300px at 0% 0%, rgba(18,211,154,0.12) 0%, transparent 70%),
                linear-gradient(180deg, rgba(14,20,17,0.96) 0%, rgba(9,12,11,0.98) 100%);
            border-right: 1px solid rgba(255,255,255,0.06);
        }
        [data-testid="stSidebar"] h3 {
            font-size: 0.78rem !important; text-transform: uppercase; letter-spacing: 0.1em;
            color: #C9A45C !important; font-weight: 700 !important; margin-top: 0.2rem;
        }
        .side-brand {
            display: flex; align-items: center; gap: 10px; padding: 4px 0 12px 0;
            border-bottom: 1px solid rgba(255,255,255,0.06); margin-bottom: 8px;
        }
        .side-brand .logo {
            width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
            background: linear-gradient(145deg, #1FE5A5, #0E9F74); color: #07140E;
            box-shadow: 0 0 18px rgba(31,229,165,0.30);
            font-weight: 800; font-size: 0.85rem;
        }
        .side-brand .name { font-weight: 700; color: #EAF2EE; font-size: 0.95rem; line-height: 1.15; }
        .side-brand .sub { color: #6B7F76; font-size: 0.72rem; }

        /* ---------- Cards, expanders, tables ---------- */
        .takeaway-card {
            border-radius: 14px;
            padding: 16px 20px; color: #DCE6E0; line-height: 1.65; font-size: 0.93rem;
        }
        .takeaway-card.pos { border-left: 3px solid #1FE5A5 !important; }
        .takeaway-card.neg { border-left: 3px solid #F0706A !important; }
        .takeaway-card.flat { border-left: 3px solid #6B7F76 !important; }
        .takeaway-card p { margin: 0 0 0.55rem 0; }
        .takeaway-card p:last-child { margin-bottom: 0; }
        .takeaway-card strong { color: #EAF2EE; }
        .takeaway-card code { background: rgba(255,255,255,0.06); padding: 1px 5px; border-radius: 4px; font-size: 0.8rem; }
        [data-testid="stExpander"] { border-radius: 14px !important; overflow: hidden; }
        [data-testid="stDataFrame"] {
            border: 1px solid rgba(255,255,255,0.065); border-radius: 14px; overflow: hidden;
            box-shadow: 0 12px 32px rgba(0,0,0,0.30);
        }
        [data-testid="stPlotlyChart"] {
            border-radius: 16px; padding: 8px 8px 0 8px;
        }
        .stButton > button {
            border-radius: 10px; font-weight: 600; transition: all 0.15s ease;
            background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.10); color: #DCE6E0;
        }
        .stButton > button:hover {
            border-color: rgba(31,229,165,0.55); color: #1FE5A5; background: rgba(31,229,165,0.06);
            box-shadow: 0 0 16px rgba(18,211,154,0.15);
        }
        .stDownloadButton > button {
            border-radius: 10px; font-weight: 700; transition: all 0.15s ease;
            background: linear-gradient(180deg, #1FE5A5 0%, #12D39A 100%); color: #06120C; border: none;
            box-shadow: 0 6px 20px rgba(18,211,154,0.25);
        }
        .stDownloadButton > button:hover {
            color: #06120C; filter: brightness(1.08); box-shadow: 0 8px 26px rgba(18,211,154,0.38);
        }
        .stDownloadButton > button p { color: #06120C; }

        /* Inputs: soft glass fields with emerald focus */
        [data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"],
        [data-testid="stSelectbox"] [role="combobox"] {
            background: rgba(255,255,255,0.035) !important;
            border-color: rgba(255,255,255,0.08) !important;
            border-radius: 10px !important;
        }
        [data-testid="stNumberInputContainer"]:focus-within, [data-testid="stTextInputRootElement"]:focus-within,
        [data-testid="stSelectbox"] [role="combobox"]:focus-within {
            border-color: rgba(31,229,165,0.55) !important;
            box-shadow: 0 0 0 3px rgba(31,229,165,0.10) !important;
        }

        /* Alerts (st.info / st.success / st.warning) in the same glass style */
        [data-testid="stAlert"] > div {
            border-radius: 12px !important;
            border: 1px solid rgba(255,255,255,0.07);
            backdrop-filter: blur(8px);
        }

        /* ---------- Footer ---------- */
        .app-footer {
            margin-top: 1.5rem; padding: 14px 0 4px 0; border-top: 1px solid rgba(255,255,255,0.06);
            text-align: center; color: #6B7F76; font-size: 0.8rem; line-height: 1.6;
        }
        .app-footer strong { color: #8FA39A; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@dataclass(frozen=True)
class StrategyOption:
    """Metadata mapping a sidebar dropdown label to a live protocol snapshot record."""

    label: str
    protocol: str
    chain: str
    asset: str
    kind: str  # "staking_lending", "farming", or "lp"
    category: str
    is_stablecoin_only: bool
    volatile_asset: str = "ETH"


STRATEGY_OPTIONS: tuple[StrategyOption, ...] = (
    StrategyOption(
        label="Lido — Ethereum — ETH Liquid Staking (stETH)",
        protocol="Lido",
        chain="Ethereum",
        asset="ETH (stETH)",
        kind="staking_lending",
        category="Liquid Staking",
        is_stablecoin_only=False,
        volatile_asset="ETH",
    ),
    StrategyOption(
        label="Aave V3 — Ethereum — USDC Lending",
        protocol="Aave V3",
        chain="Ethereum",
        asset="USDC",
        kind="staking_lending",
        category="Lending",
        is_stablecoin_only=True,
        volatile_asset="USDC",
    ),
    StrategyOption(
        label="Aave V3 — Ethereum — WETH Lending",
        protocol="Aave V3",
        chain="Ethereum",
        asset="WETH",
        kind="staking_lending",
        category="Lending",
        is_stablecoin_only=False,
        volatile_asset="ETH",
    ),
    StrategyOption(
        label="Aave V3 — Ethereum — WBTC (Wrapped BTC) Lending",
        protocol="Aave V3",
        chain="Ethereum",
        asset="WBTC (Wrapped BTC)",
        kind="staking_lending",
        category="Lending",
        is_stablecoin_only=False,
        volatile_asset="BTC",
    ),
    StrategyOption(
        label="Aave V3 — Polygon — Native USDC Lending",
        protocol="Aave V3",
        chain="Polygon",
        asset="USDC (Native)",
        kind="staking_lending",
        category="Lending",
        is_stablecoin_only=True,
        volatile_asset="USDC",
    ),
    StrategyOption(
        label="Aave V3 — Polygon — WETH Lending",
        protocol="Aave V3",
        chain="Polygon",
        asset="WETH",
        kind="staking_lending",
        category="Lending",
        is_stablecoin_only=False,
        volatile_asset="ETH",
    ),
    StrategyOption(
        label="Compound V3 — Ethereum — USDC Lending + COMP Farming",
        protocol="Compound V3",
        chain="Ethereum",
        asset="USDC",
        kind="farming",
        category="Yield Farming",
        is_stablecoin_only=True,
        volatile_asset="USDC",
    ),
    StrategyOption(
        label="Uniswap V3 — Ethereum — WETH / USDC (0.05% LP)",
        protocol="Uniswap V3",
        chain="Ethereum",
        asset="WETH / USDC (0.05%)",
        kind="lp",
        category="Liquidity Pool",
        is_stablecoin_only=False,
        volatile_asset="ETH",
    ),
    StrategyOption(
        label="Uniswap V3 — Ethereum — WBTC / USDC (0.30% LP)",
        protocol="Uniswap V3",
        chain="Ethereum",
        asset="WBTC / USDC (0.30%)",
        kind="lp",
        category="Liquidity Pool",
        is_stablecoin_only=False,
        volatile_asset="BTC",
    ),
    StrategyOption(
        label="Uniswap V3 — Polygon — WETH / USDC.e (0.05% LP)",
        protocol="Uniswap V3",
        chain="Polygon",
        asset="WETH / USDC.e (0.05%)",
        kind="lp",
        category="Liquidity Pool",
        is_stablecoin_only=False,
        volatile_asset="ETH",
    ),
)

OPTION_BY_LABEL: dict[str, StrategyOption] = {opt.label: opt for opt in STRATEGY_OPTIONS}

COMPARISON_DISPLAY_COLUMNS: list[str] = [
    "Protocol",
    "Chain",
    "Strategy",
    "Asset",
    "Live Base APY/APR (%)",
    "Live Reward APR (%)",
    "Projected Final Value (USD)",
    "Net ROI (%)",
    "Annualized Volatility (%)",
    "Sharpe Ratio",
    "Protocol TVL ($B)",
    "Risk Score (1-10)",
]


@st.cache_data(ttl=600, show_spinner="Fetching live DeFi protocol yields...")
def load_protocol_data(force_refresh: bool = False) -> dict[str, Any]:
    """Load protocol yield & TVL snapshot with 10-minute Streamlit cache."""
    return fetch_all_protocol_data(force_refresh=force_refresh)


@st.cache_data(ttl=600, show_spinner="Loading 180-day token price history...")
def load_historical_prices(force_refresh: bool = False) -> pd.DataFrame:
    """Load 180-day historical token prices with 10-minute Streamlit cache."""
    return fetch_historical_prices(days=180, force_refresh=force_refresh)


@st.cache_data(ttl=900, show_spinner=False)
def load_crypto_news_sentiment() -> dict[str, Any]:
    """Fetch live/fallback RSS crypto news and score headlines with VADER NLP."""
    news_payload = fetch_crypto_news()
    return analyze_news_sentiment(news_payload)


@st.cache_data(ttl=1800, show_spinner=False)
def load_365d_prices(_fallback_180d_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Load 365-day BTC/ETH/USDC prices with snapshot and 180-day fallback."""
    return fetch_365d_prices(fallback_180d_df=_fallback_180d_df)


def _find_strategy_record(
    snapshot: dict[str, Any],
    option: StrategyOption,
) -> dict[str, Any]:
    """Locate the matching protocol record inside the fetched snapshot."""
    for rec in snapshot.get("strategies", []):
        if (
            rec.get("protocol") == option.protocol
            and rec.get("chain") == option.chain
            and rec.get("asset") == option.asset
        ):
            return rec
    raise KeyError(
        f"Strategy not found in snapshot: {option.protocol} / {option.chain} / {option.asset}"
    )


def _format_utc_timestamp(iso_str: str | None) -> str:
    """Format an ISO-8601 UTC timestamp cleanly for banner and table display."""
    if not iso_str:
        return "Unknown"
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return iso_str


def _render_status_banner(snapshot: dict[str, Any]) -> None:
    """Render top data freshness banner and live refresh button."""
    data_source = snapshot.get("data_source", "Cached")
    fetched_label = _format_utc_timestamp(snapshot.get("fetched_at"))

    n_markets = len(snapshot.get("strategies", []))
    if data_source == "Live":
        badge = '<span class="status-badge live"><span class="dot"></span>LIVE</span>'
        desc = "Live on-chain &amp; API data"
    else:
        badge = '<span class="status-badge cached"><span class="dot"></span>CACHED</span>'
        desc = f"Cached fallback snapshot <span class='muted'>({html.escape(str(data_source))})</span>"

    col_banner, col_btn = st.columns([4.8, 1.2], vertical_alignment="center")
    with col_banner:
        st.markdown(
            f'<div class="status-bar">{badge}<span>{desc}</span>'
            f'<span class="muted">•</span><span>Last updated <strong>{html.escape(fetched_label)}</strong></span>'
            f'<span class="muted">•</span><span>{n_markets} markets tracked across Ethereum &amp; Polygon</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with col_btn:
        if st.button("Refresh Data", width="stretch"):
            st.cache_data.clear()
            st.session_state["force_live_refresh"] = True
            st.rerun()


def _apply_stress_preset(
    preset_name: str,
    price_pct: int,
    comp_pct: int,
    eth_gas: float,
    poly_gas: float,
) -> None:
    """Apply a one-click stress-test preset safely inside a Streamlit on_click callback."""
    selected_label = st.session_state.get("selected_strategy_label", STRATEGY_OPTIONS[0].label)
    chain = OPTION_BY_LABEL.get(selected_label, STRATEGY_OPTIONS[0]).chain
    st.session_state["volatile_price_change_pct"] = price_pct
    st.session_state["comp_price_change_pct_value"] = comp_pct
    st.session_state["comp_price_change_pct"] = comp_pct
    st.session_state["gas_fee_usd"] = eth_gas if chain == "Ethereum" else poly_gas
    st.session_state["last_selected_chain"] = chain
    st.session_state["active_stress_preset"] = preset_name
    st.session_state["sentiment_overlay_toggle"] = False


def _on_manual_price_slider_change() -> None:
    """Disable sentiment overlay toggle when the user manually moves the price slider."""
    st.session_state["sentiment_overlay_toggle"] = False


def _render_sidebar(suggested_sentiment_pct: int = 0) -> dict[str, Any]:
    """Render sidebar simulation controls and return user-selected parameters."""
    st.sidebar.markdown(
        """
        <div class="side-brand">
          <div class="logo">DY</div>
          <div>
            <div class="name">DeFi Yield Lab</div>
            <div class="sub">Simulation Controls</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("### 1. Protocol & Strategy")

    if "selected_strategy_label" not in st.session_state:
        st.session_state["selected_strategy_label"] = STRATEGY_OPTIONS[0].label

    selected_label = st.sidebar.selectbox(
        "Strategy / Protocol",
        options=[opt.label for opt in STRATEGY_OPTIONS],
        key="selected_strategy_label",
        help="Choose a DeFi protocol, blockchain network, and yield strategy.",
    )
    option = OPTION_BY_LABEL[selected_label]

    st.sidebar.divider()
    st.sidebar.markdown("### 2. Stress-Test Presets")
    st.sidebar.button(
        "Crash (-50%)",
        on_click=_apply_stress_preset,
        args=("Crash (-50%)", -50, -50, 40.0, 0.50),
        width="stretch",
    )
    st.sidebar.button(
        "Sideways (0%)",
        on_click=_apply_stress_preset,
        args=("Sideways (0%)", 0, 0, 15.0, 0.10),
        width="stretch",
    )
    st.sidebar.button(
        "Bull (+100%)",
        on_click=_apply_stress_preset,
        args=("Bull (+100%)", 100, 50, 25.0, 0.25),
        width="stretch",
    )
    if st.session_state.get("sentiment_overlay_toggle", False):
        st.sidebar.caption(
            f"Active overlay: Live News Sentiment ({suggested_sentiment_pct:+d}%)"
        )

    st.sidebar.divider()
    st.sidebar.markdown("### 3. Simulation Inputs")

    principal = st.sidebar.number_input(
        "Investment Amount (USD)",
        min_value=100.0,
        max_value=1_000_000.0,
        value=1000.0,
        step=100.0,
        help="Initial USD capital deposited into the strategy.",
    )

    days = st.sidebar.slider(
        "Investment Horizon (Days)",
        min_value=30,
        max_value=365,
        value=180,
        step=5,
        help="Holding period in days used to project compounding, rewards, and fees.",
    )

    if "volatile_price_change_pct" not in st.session_state:
        st.session_state["volatile_price_change_pct"] = 0

    price_change_pct = st.sidebar.slider(
        "Expected Volatile Token Price Change (%)",
        min_value=-50,
        max_value=200,
        step=1,
        key="volatile_price_change_pct",
        on_change=_on_manual_price_slider_change,
        help=(
            "Assumed percentage change in the volatile asset price (e.g., ETH/WETH or BTC/WBTC) "
            "from entry to exit."
        ),
    )

    if option.is_stablecoin_only:
        st.sidebar.caption(
            "Note: For stablecoin-only deposits (USDC), the underlying token price ratio stays ~1.0x."
        )

    comp_price_change_pct = int(st.session_state.get("comp_price_change_pct_value", 0))
    if option.kind == "farming":
        if "comp_price_change_pct" not in st.session_state:
            st.session_state["comp_price_change_pct"] = comp_price_change_pct
        comp_price_change_pct = st.sidebar.slider(
            "Expected COMP Reward Token Price Change (%)",
            min_value=-50,
            max_value=100,
            step=5,
            key="comp_price_change_pct",
            help=(
                "Sensitivity check on the COMP governance reward token price over "
                "your investment horizon."
            ),
        )
        st.session_state["comp_price_change_pct_value"] = comp_price_change_pct

    risk_free_rate_pct = st.sidebar.slider(
        "Risk-Free Rate (US T-Bill Benchmark %)",
        min_value=0.0,
        max_value=10.0,
        value=4.0,
        step=0.25,
        help="Annualized benchmark yield (such as US Treasury Bills) used for Sharpe ratio.",
    )

    if st.session_state.get("last_selected_chain") != option.chain:
        st.session_state["gas_fee_usd"] = 15.0 if option.chain == "Ethereum" else 0.10
        st.session_state["last_selected_chain"] = option.chain

    gas_fee_usd = st.sidebar.number_input(
        "Estimated Gas Fee (USD)",
        min_value=0.0,
        max_value=500.0,
        step=0.5,
        key="gas_fee_usd",
        help="Estimated round-trip network transaction cost (auto-defaults by chain).",
    )

    concentrated = False
    range_pct = 0.50
    if option.kind == "lp":
        st.sidebar.divider()
        concentrated = st.sidebar.checkbox(
            "Model Concentrated Liquidity Range (Educational Approximation)",
            value=False,
            help=(
                "Approximates Uniswap V3 capital efficiency and amplified impermanent loss "
                "within a symmetric price band."
            ),
        )
        if concentrated:
            range_width_pct = st.sidebar.slider(
                "Price Range Width (+/- %)",
                min_value=10,
                max_value=80,
                value=50,
                step=5,
                format="±%d%%",
                help="Symmetric price corridor around entry price before position exits range.",
            )
            range_pct = range_width_pct / 100.0

    return {
        "option": option,
        "principal": float(principal),
        "days": int(days),
        "price_ratio": 1.0 if option.is_stablecoin_only else 1.0 + (price_change_pct / 100.0),
        "volatile_price_change_pct": price_change_pct,
        "comp_price_ratio": 1.0 + (comp_price_change_pct / 100.0),
        "risk_free_rate": risk_free_rate_pct / 100.0,
        "gas_fee": float(gas_fee_usd),
        "concentrated": concentrated,
        "range_pct": range_pct,
    }


def _run_strategy_simulation(
    option: StrategyOption,
    record: dict[str, Any],
    principal: float,
    days: int,
    price_ratio: float,
    comp_price_ratio: float,
    gas_fee: float,
    concentrated: bool = False,
    range_pct: float = 0.50,
) -> dict[str, Any]:
    """Run the matching quantitative simulation model for any strategy option."""
    if option.kind == "staking_lending":
        sim = simulate_staking_or_lending(
            principal=principal,
            apy=float(record["apy"]),
            days=days,
            price_ratio=price_ratio,
            gas_fee=gas_fee,
        )
        sim["effective_rate_label"] = "Effective APY"
        sim["effective_rate"] = float(record["apy"])
        sim["il_display"] = "0.00%"
        sim["il_delta"] = "No IL"
        sim["il_delta_color"] = "off"
        return sim

    if option.kind == "farming":
        base_apy = float(record.get("base_apy", record["apy"]))
        reward_apr = float(record.get("comp_reward_apr", record.get("reward_apr", 0.0)))
        sim = simulate_yield_farming(
            principal=principal,
            base_apy=base_apy,
            reward_apr=reward_apr,
            days=days,
            base_price_ratio=1.0,
            reward_price_ratio=comp_price_ratio,
            gas_fee=gas_fee,
        )
        sim["effective_rate_label"] = "Total APY"
        sim["effective_rate"] = float(record.get("total_apy", record["apy"]))
        sim["il_display"] = "0.00%"
        sim["il_delta"] = "No IL"
        sim["il_delta_color"] = "off"
        return sim

    fee_apr = float(record.get("fee_apr", record["apy"]))
    sim = simulate_liquidity_pool(
        principal=principal,
        fee_apr=fee_apr,
        days=days,
        price_ratio=price_ratio,
        gas_fee=gas_fee,
        concentrated=concentrated,
        range_pct=range_pct,
    )
    sim["effective_rate_label"] = "Pool Fee APR"
    sim["effective_rate"] = fee_apr
    sim["il_display"] = f"{sim['il_pct'] * 100:.2f}%"
    if round(float(sim["il_usd"]), 2) == 0.0:
        sim["il_delta"] = "0.00% IL"
        sim["il_delta_color"] = "off"
    else:
        sim["il_delta"] = f"{format_signed_usd(sim['il_usd'])} vs HODL"
        sim["il_delta_color"] = "normal"
    return sim


def _compute_strategy_volatility(
    option: StrategyOption,
    prices_df: pd.DataFrame,
) -> tuple[float, str, str]:
    """Compute 180-day annualized volatility and return (vol, primary_token, label)."""
    primary = option.volatile_asset
    if option.kind == "lp":
        if primary in prices_df.columns and "USDC" in prices_df.columns:
            vol = calculate_lp_portfolio_volatility(prices_df[primary], prices_df["USDC"])
        else:
            vol = 0.0
        return vol, primary, f"50/50 {primary} + USDC LP (180d)"

    if option.is_stablecoin_only:
        vol = calculate_annualized_volatility(prices_df["USDC"]) if "USDC" in prices_df else 0.0
        return vol, "USDC", "USDC (180d)"

    vol = calculate_annualized_volatility(prices_df[primary]) if primary in prices_df else 0.0
    return vol, primary, f"{primary} (180d)"


def _build_roi_chart(daily_df: pd.DataFrame, strategy_name: str) -> go.Figure:
    """Build interactive Plotly comparison chart for Strategy vs. HODL."""
    y_range = _padded_range(daily_df["strategy_value"], daily_df["hodl_value"])
    fig = go.Figure()
    _add_line_glow(fig, daily_df["day"], daily_df["strategy_value"], PALETTE["strategy"])
    fig.add_trace(
        go.Scatter(
            x=daily_df["day"],
            y=daily_df["strategy_value"],
            mode="lines",
            name="DeFi Strategy Value (USD)",
            line={"color": PALETTE["strategy"], "width": 2.5},
            fill="tozeroy",
            fillgradient=_vertical_fade(
                PALETTE["strategy"], 0.42, start=y_range[0], stop=float(daily_df["strategy_value"].max())
            ),
            hovertemplate="Day %{x}<br>Strategy: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["day"],
            y=daily_df["hodl_value"],
            mode="lines",
            name="Simply Holding (HODL) (USD)",
            line={"color": PALETTE["hodl"], "width": 1.8, "dash": "dash"},
            hovertemplate="Day %{x}<br>HODL: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=_subtitle_title("Projected Portfolio Trajectory", strategy_name),
        yaxis_range=y_range,
        xaxis_title="Day",
        yaxis_title="Portfolio Value (USD)",
        hovermode="x unified",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.2f",
    )
    return _apply_fintech_plotly_theme(fig, show_legend=True, source="Live protocol rates (on-chain / APIs)")


def _render_executive_takeaway(
    option: StrategyOption,
    record: dict[str, Any],
    sim: dict[str, Any],
    params: dict[str, Any],
) -> None:
    """Render a plain-English takeaway comparing strategy performance against HODL."""
    final_val = sim["final_value"]
    hodl_val = sim["hodl_final_value"]
    diff_vs_hodl = final_val - hodl_val
    gas_fee = params["gas_fee"]
    days = params["days"]

    verdict = (
        f"**beat passive HODL by ${diff_vs_hodl:,.2f}**"
        if diff_vs_hodl > 0
        else f"**trailed passive HODL by ${abs(diff_vs_hodl):,.2f}**"
        if diff_vs_hodl < 0
        else "**matched passive HODL**"
    )

    lines = [
        f"Over **{days} days** on **{option.chain} ({option.protocol})**, this strategy {verdict} "
        f"after deducting **${gas_fee:,.2f}** in estimated gas fees "
        f"(projected final value **${final_val:,.2f}** vs. HODL **${hodl_val:,.2f}**)."
    ]

    if option.kind == "farming":
        base_yield = sim["base_yield_usd"]
        reward_yield = sim["reward_yield_usd"]
        comp_apr = float(record.get("comp_reward_apr", 0.0))
        reward_note = (
            " (note: live on-chain COMP supply emissions are currently 0.00%)"
            if comp_apr == 0
            else ""
        )
        lines.append(
            f"**Yield Breakdown:** Base USDC lending interest contributed **${base_yield:,.2f}**, "
            f"while uncompounded COMP token rewards contributed **${reward_yield:,.2f}**{reward_note}."
        )
        if "WBTC" in option.asset:
            lines.append(
                "**Token Note:** WBTC (`0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599`) provides 1:1 "
                "Bitcoin-backed ERC-20 liquidity on Ethereum, mapped here to BTC's 180-day price & volatility series."
            )
    elif option.kind == "lp":
        lines.append(
            f"**LP Mechanics:** Estimated swap fees earned were **${sim['fees_earned']:,.2f}**, "
            f"while impermanent loss impact was **${sim['il_usd']:,.2f}** ({sim['il_pct'] * 100:.2f}%)."
        )
        if option.chain == "Polygon":
            lines.append(
                "**Token Note:** This Polygon Uniswap V3 pool uses **bridged PoS USDC.e** "
                "(`0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174`), unlike Aave V3 Polygon which uses native USDC."
            )
        elif "WBTC" in option.asset:
            lines.append(
                "**Token Note:** WBTC (`0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599`) provides 1:1 "
                "Bitcoin-backed ERC-20 liquidity on Ethereum, paired with native USDC at the 0.30% fee tier."
            )
        if params["concentrated"] and not sim["in_range"]:
            lines.append(f"**Range Alert:** {sim['note']}")

    tone = "pos" if diff_vs_hodl > 0 else "neg" if diff_vs_hodl < 0 else "flat"
    paragraphs = "".join(f"<p>{_md_inline_to_html(line)}</p>" for line in lines)
    st.markdown(f'<div class="takeaway-card {tone}">{paragraphs}</div>', unsafe_allow_html=True)


def _md_inline_to_html(text: str) -> str:
    """Convert the small inline-markdown subset used in takeaways (**bold**, `code`) to safe HTML."""
    out = html.escape(text, quote=False).replace("$", "&#36;")
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"`(.+?)`", r"<code>\1</code>", out)
    return out


def _build_historical_backtest_chart(backtest: dict[str, Any], option: StrategyOption) -> go.Figure:
    """Build 2-row dark-mode Plotly chart for 180-day empirical backtest & underwater drawdown."""
    daily_df = backtest["daily_df"]
    asset_symbol = backtest["asset_symbol"]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            "Portfolio Value vs. Benchmarks",
            "Strategy Underwater Drawdown (%)",
        ),
    )

    value_range = _padded_range(
        daily_df["strategy_value"], daily_df["hodl_value"], daily_df["btc_benchmark_value"]
    )
    hero = PALETTE["cyan"]
    _add_line_glow(fig, daily_df.index, daily_df["strategy_value"], hero, row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=daily_df.index,
            y=daily_df["strategy_value"],
            mode="lines",
            name="DeFi Strategy Value (USD)",
            line={"color": hero, "width": 2.5},
            fill="tozeroy",
            fillgradient=_vertical_fade(
                hero, 0.40, start=value_range[0], stop=float(daily_df["strategy_value"].max())
            ),
            hovertemplate="%{x|%Y-%m-%d}<br>Strategy: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df.index,
            y=daily_df["hodl_value"],
            mode="lines",
            name=f"Same-Asset HODL ({asset_symbol}, USD)",
            line={"color": PALETTE["hodl"], "width": 1.8, "dash": "dash"},
            hovertemplate="%{x|%Y-%m-%d}<br>Same-Asset HODL: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df.index,
            y=daily_df["btc_benchmark_value"],
            mode="lines",
            name="Bitcoin (BTC) HODL Benchmark (USD)",
            line={"color": PALETTE["btc"], "width": 1.8, "dash": "dot"},
            hovertemplate="%{x|%Y-%m-%d}<br>BTC HODL: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    drawdown_pct = daily_df["drawdown_pct"] * 100.0
    fig.add_trace(
        go.Scatter(
            x=daily_df.index,
            y=drawdown_pct,
            mode="lines",
            name="Underwater Drawdown (%)",
            line={"color": PALETTE["risk"], "width": 1.8},
            fill="tozeroy",
            fillgradient=_vertical_fade(
                PALETTE["risk"], 0.38, start=float(min(drawdown_pct.min(), -1e-6)), stop=0.0, reverse=True
            ),
            hovertemplate="%{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(
        title_text="Portfolio Value (USD)", tickprefix="$", tickformat=",.2f", range=value_range, row=1, col=1
    )
    fig.update_yaxes(title_text="Drawdown (%)", ticksuffix="%", row=2, col=1)
    fig.update_xaxes(title_text="Date (UTC)", row=2, col=1)
    fig.update_layout(
        hovermode="x unified",
        title=_subtitle_title("180-Day Empirical Backtest (Real Market Replay)", option.label),
    )
    _style_subplot_titles(fig)
    fig = _apply_fintech_plotly_theme(fig, show_legend=True, height=640, source="CoinGecko daily prices")
    fig.update_layout(margin={"t": 100})
    return fig


def _style_subplot_titles(fig: go.Figure) -> None:
    """Render make_subplots panel titles as small muted labels (call before adding other annotations)."""
    fig.update_annotations(font_size=12, font_color="#8FA39A")


def _render_tab_1(
    option: StrategyOption,
    record: dict[str, Any],
    sim: dict[str, Any],
    backtest: dict[str, Any],
    params: dict[str, Any],
) -> None:
    """Render Tab 1: Yield Simulator (Forward Projection or 180-Day Historical Backtest)."""
    st.caption(
        "Simulate forward DeFi yield vs. passive HODL or replay 180 days of real historical market prices."
    )
    mode = st.radio(
        "Simulation Mode",
        options=[
            "Forward Scenario Projection",
            "180-Day Historical Backtest (Real Market Replay)",
        ],
        horizontal=True,
        key="tab1_simulation_mode",
    )

    if mode == "Forward Scenario Projection":
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Final Value",
            format_usd(sim["final_value"]),
            delta=f"{format_signed_usd(sim['final_value'] - sim['hodl_final_value'])} vs HODL",
            delta_color="normal",
        )
        c2.metric(
            "Net Profit",
            format_usd(sim["net_profit"]),
            delta=f"Gas: -{format_usd(params['gas_fee'])}",
            delta_color="off",
        )
        c3.metric(
            "Total ROI",
            f"{sim['roi_pct'] * 100:.2f}%",
            delta=f"{sim['annualized_return'] * 100:+.2f}% Ann.",
            delta_color="normal",
        )
        c4.metric(
            sim["effective_rate_label"],
            f"{sim['effective_rate'] * 100:.2f}%",
        )
        c5.metric(
            "Impermanent Loss",
            sim["il_display"],
            delta=sim["il_delta"],
            delta_color=sim.get("il_delta_color", "off"),
        )

        fig = _build_roi_chart(sim["daily_df"], option.label)
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)

        st.subheader("Executive Takeaway")
        _render_executive_takeaway(option, record, sim, params)
        return

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric(
        "Backtest Value",
        format_usd(backtest["final_value"]),
        delta=f"{format_signed_usd(backtest['vs_hodl_usd'])} vs HODL",
        delta_color="normal",
    )
    b2.metric(
        "Realized Return",
        f"{backtest['total_return_pct'] * 100:.2f}%",
        delta=f"{backtest['annualized_return_pct'] * 100:+.2f}% Ann.",
        delta_color="normal",
    )
    b3.metric(
        "Max Drawdown",
        f"{backtest['max_drawdown_pct'] * 100:.2f}%",
        delta="Peak-to-trough",
        delta_color="off",
    )
    b4.metric(
        "Realized Sharpe",
        f"{backtest['realized_sharpe']:.2f}",
        delta=f"Vol: {backtest['realized_volatility'] * 100:.2f}%",
        delta_color="off",
    )
    b5.metric(
        "vs. BTC HODL",
        format_signed_usd(backtest["vs_btc_usd"]),
        delta=f"BTC HODL: {format_usd(backtest['btc_final_value'])}",
        delta_color="off",
    )

    bt_fig = _build_historical_backtest_chart(backtest, option)
    st.plotly_chart(bt_fig, width="stretch", config=PLOTLY_CONFIG)

    st.info(
        f"**Backtest Methodology ({backtest['start_date']} → {backtest['end_date']}):** "
        f"Asset valuations replay real 180-day daily CoinGecko price history for "
        f"**{backtest['asset_symbol']}** and **BTC**, while protocol yields hold today's live "
        f"on-chain APY / Fee APR constant across the window (DefiLlama discontinued free "
        f"historical yield chart endpoints in Nov 2026)."
    )


def _build_il_curve_chart(
    selected_pct_change: float,
    concentrated: bool,
    range_pct: float,
) -> go.Figure:
    """Build interactive Plotly Impermanent Loss curve from -80% to +300% price change."""
    ratios = np.linspace(0.2, 4.0, 191)
    pct_changes = (ratios - 1.0) * 100.0
    v2_il_pct = np.array([calculate_impermanent_loss(float(r)) * 100.0 for r in ratios])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pct_changes,
            y=v2_il_pct,
            mode="lines",
            name="Standard 50/50 AMM IL",
            line={"color": PALETTE["violet"], "width": 2.5},
            fill="tozeroy",
            fillgradient=_vertical_fade(
                PALETTE["violet"], 0.34, start=float(v2_il_pct.min()), stop=0.0, reverse=True
            ),
            hovertemplate="Price Change: %{x:+.0f}%<br>IL: %{y:.2f}%<extra></extra>",
        )
    )

    benchmark_il = calculate_impermanent_loss(2.0) * 100.0
    fig.add_trace(
        go.Scatter(
            x=[100.0],
            y=[benchmark_il],
            mode="markers",
            name="Benchmark (+100% -> -5.72%)",
            marker={"color": PALETTE["btc"], "size": 10, "symbol": "diamond"},
            hovertemplate="Textbook 2.0x Move (+100%)<br>IL: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_annotation(
        x=100.0,
        y=benchmark_il,
        text="Benchmark: +100% price = -5.72% IL",
        showarrow=True,
        arrowhead=2,
        arrowcolor=PALETTE["btc"],
        ax=25,
        ay=-35,
        bgcolor="rgba(10, 16, 13, 0.92)",
        bordercolor=PALETTE["btc"],
        borderpad=4,
        font={"color": "#EAF2EE", "size": 12},
    )

    user_ratio = max(0.2, 1.0 + selected_pct_change / 100.0)
    user_v2_il = calculate_impermanent_loss(user_ratio) * 100.0
    fig.add_trace(
        go.Scatter(
            x=[selected_pct_change],
            y=[user_v2_il],
            mode="markers",
            name=f"Selected Price Change ({selected_pct_change:+.0f}%)",
            marker={"color": PALETTE["risk"], "size": 13, "line": {"color": "#EAF2EE", "width": 2}},
            hovertemplate="Your Scenario: %{x:+.0f}%<br>Standard 50/50 IL: %{y:.2f}%<extra></extra>",
        )
    )

    if concentrated:
        v3_il_pct = np.array(
            [calculate_concentrated_il_approx(float(r), range_pct)["il_v3"] * 100.0 for r in ratios]
        )
        fig.add_trace(
            go.Scatter(
                x=pct_changes,
                y=v3_il_pct,
                mode="lines",
                name=f"Concentrated V3 Approx (±{range_pct * 100:.0f}%)",
                line={"color": PALETTE["accent"], "width": 2.5, "dash": "dash"},
                hovertemplate="Price Change: %{x:+.0f}%<br>V3 Approx IL: %{y:.2f}%<extra></extra>",
            )
        )
        user_v3_il = calculate_concentrated_il_approx(user_ratio, range_pct)["il_v3"] * 100.0
        fig.add_trace(
            go.Scatter(
                x=[selected_pct_change],
                y=[user_v3_il],
                mode="markers",
                name="Selected Scenario (V3 Approx)",
                marker={"color": PALETTE["accent"], "size": 11, "symbol": "circle-open", "line": {"width": 3}},
                hovertemplate="Your Scenario: %{x:+.0f}%<br>V3 Approx IL: %{y:.2f}%<extra></extra>",
            )
        )

    fig.update_layout(
        title=_subtitle_title(
            "Impermanent Loss Curve",
            "Across Relative Price Changes (-80% to +300%)",
        ),
        xaxis_title="Relative Token Price Change (%)",
        yaxis_title="Impermanent Loss (%)",
        hovermode="closest",
        xaxis_ticksuffix="%",
        yaxis_ticksuffix="%",
    )
    return _apply_fintech_plotly_theme(fig, show_legend=True)


def _build_historical_price_vol_chart(
    prices_df: pd.DataFrame,
    primary_symbol: str,
    include_comp: bool = False,
) -> go.Figure:
    """Build 180-day daily price & 30-day rolling annualized volatility Plotly chart."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.58, 0.42],
        specs=[[{"secondary_y": include_comp}], [{"secondary_y": False}]],
        subplot_titles=(
            f"Daily Price ({primary_symbol}"
            + (" & COMP Reward Token)" if include_comp else ")"),
            f"30-Day Rolling Annualized Volatility ({primary_symbol}, 365-day calendar)",
        ),
    )

    series = prices_df[primary_symbol].dropna()
    price_range = _padded_range(series.values)
    hero = PALETTE["gold"]
    _add_line_glow(fig, series.index, series.values, hero, row=1, col=1, secondary_y=False)
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series.values,
            mode="lines",
            name=f"{primary_symbol} Price (USD)",
            line={"color": hero, "width": 2.2},
            fill="tozeroy",
            fillgradient=_vertical_fade(
                hero, 0.36, start=price_range[0], stop=float(series.max())
            ),
            hovertemplate="%{x|%Y-%m-%d}<br>" + primary_symbol + ": $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    if include_comp and "COMP" in prices_df.columns:
        comp_series = prices_df["COMP"].dropna()
        fig.add_trace(
            go.Scatter(
                x=comp_series.index,
                y=comp_series.values,
                mode="lines",
                name="COMP Price (USD, Right Axis)",
                line={"color": PALETTE["cyan"], "width": 2, "dash": "dot"},
                hovertemplate="%{x|%Y-%m-%d}<br>COMP: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
        fig.update_yaxes(title_text="COMP (USD)", tickprefix="$", row=1, col=1, secondary_y=True)

    log_ret = np.log(series / series.shift(1))
    rolling_vol = (log_ret.rolling(window=30).std(ddof=1) * np.sqrt(DAYS_PER_YEAR)) * 100.0
    rolling_vol = rolling_vol.dropna()

    fig.add_trace(
        go.Scatter(
            x=rolling_vol.index,
            y=rolling_vol.values,
            mode="lines",
            name=f"{primary_symbol} 30d Rolling Vol (%)",
            line={"color": PALETTE["risk"], "width": 1.8},
            fill="tozeroy",
            fillgradient=_vertical_fade(PALETTE["risk"], 0.28),
            hovertemplate="%{x|%Y-%m-%d}<br>30d Rolling Vol: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(
        title_text=f"{primary_symbol} (USD)", tickprefix="$", range=price_range, row=1, col=1, secondary_y=False
    )
    fig.update_yaxes(title_text="Volatility (%)", ticksuffix="%", row=2, col=1)
    fig.update_xaxes(title_text="Date (UTC)", row=2, col=1)
    fig.update_layout(
        hovermode="x unified",
        title=_subtitle_title("180-Day Price & Volatility History", f"{primary_symbol} market data"),
    )
    _style_subplot_titles(fig)
    fig = _apply_fintech_plotly_theme(fig, show_legend=True, height=600, source="CoinGecko daily prices")
    fig.update_layout(margin={"t": 100})
    return fig


def _on_sentiment_overlay_toggle(suggested_pct: int) -> None:
    """Sync sidebar price-change slider when Live Sentiment Overlay toggle flips ON/OFF."""
    is_on = bool(st.session_state.get("sentiment_overlay_toggle", False))
    if is_on:
        current_val = int(st.session_state.get("volatile_price_change_pct", 0))
        st.session_state["sentiment_prev_price_change_pct"] = current_val
        st.session_state["volatile_price_change_pct"] = int(suggested_pct)
        st.session_state["active_stress_preset"] = f"NLP Sentiment ({suggested_pct:+d}%)"
        st.session_state["sentiment_toast_msg"] = (
            f"Live sentiment ON ({suggested_pct:+d}%) — Simulator, Risk & News, Compare & Portfolio updated."
        )
    else:
        restored = int(st.session_state.get("sentiment_prev_price_change_pct", 0))
        st.session_state["volatile_price_change_pct"] = restored
        st.session_state["active_stress_preset"] = "Manual"
        st.session_state["sentiment_toast_msg"] = (
            f"Live sentiment OFF — restored Price Change slider to {restored:+d}%."
        )


def _format_sentiment_delta(score: float, regime: str, count: int) -> tuple[str, str]:
    """Return (delta_text, delta_color) with clean score-prefixed polarity and no floating dash."""
    text = f"{score:+.2f} · {regime} ({count} news)"
    if regime in ("Bullish", "Bearish"):
        return text, "normal"
    return text, "off"


def _build_sentiment_bar_chart(sentiment_data: dict[str, Any]) -> go.Figure:
    """Build dark-theme horizontal bar chart of VADER scores across Overall, BTC, ETH, DeFi."""
    cats = sentiment_data["category_scores"]
    labels = ["DeFi", "ETH", "BTC", "Overall"]
    scores = [
        float(cats["DeFi"]["score"]),
        float(cats["ETH"]["score"]),
        float(cats["BTC"]["score"]),
        float(sentiment_data["overall_score"]),
    ]
    colors = [
        PALETTE["strategy"] if s >= 0.05 else PALETTE["risk"] if s <= -0.05 else PALETTE["neutral"]
        for s in scores
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=scores,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{s:+.2f}" for s in scores],
                textposition="outside",
                textfont={"color": "#DCE6E0", "size": 11},
                hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_color=PALETTE["neutral"], line_width=1.5)
    fig.update_layout(
        title="NLP Sentiment Score by Segment (-1 to +1)",
        xaxis_title="VADER Compound Score",
        xaxis_range=[-1.0, 1.0],
    )
    return _apply_fintech_plotly_theme(fig, show_legend=False, height=280, source="RSS headlines + VADER")


def _render_news_sentiment_section(
    option: StrategyOption,
    record: dict[str, Any],
    params: dict[str, Any],
    sentiment_data: dict[str, Any],
) -> None:
    """Render Live Crypto News & NLP Sentiment Pulse overlay inside Tab 2."""
    st.divider()
    st.subheader("Live Crypto News & NLP Sentiment Pulse")

    source_mode = "Cached Snapshot" if sentiment_data.get("is_fallback") else "Live RSS Feeds"
    ts_label = _format_utc_timestamp(sentiment_data.get("fetched_at_utc"))
    st.caption(
        f"**{source_mode}** (`CoinDesk / Cointelegraph / Decrypt`) • "
        f"**{sentiment_data['article_count']} headlines** scored "
        f"({sentiment_data['bullish_count']} Bullish / {sentiment_data['neutral_count']} Neutral / "
        f"{sentiment_data['bearish_count']} Bearish) • Updated: `{ts_label}`"
    )

    risk_alerts = sentiment_data.get("risk_alerts", [])
    if risk_alerts:
        alert_lines = [
            f"- **[{a['source']}]** ({', '.join(a['matched_keywords'])}) — {a['title']}"
            for a in risk_alerts[:3]
        ]
        st.warning(
            "**Protocol / Market Tail-Risk Alerts Detected:**\n" + "\n".join(alert_lines)
        )

    cats = sentiment_data["category_scores"]
    overall_score = float(sentiment_data["overall_score"])
    overall_delta, overall_color = _format_sentiment_delta(
        overall_score, sentiment_data["overall_regime"], int(sentiment_data["article_count"])
    )
    btc_delta, btc_color = _format_sentiment_delta(
        float(cats["BTC"]["score"]), cats["BTC"]["regime"], int(cats["BTC"]["count"])
    )
    eth_delta, eth_color = _format_sentiment_delta(
        float(cats["ETH"]["score"]), cats["ETH"]["regime"], int(cats["ETH"]["count"])
    )
    defi_delta, defi_color = _format_sentiment_delta(
        float(cats["DeFi"]["score"]), cats["DeFi"]["regime"], int(cats["DeFi"]["count"])
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric(
        "Overall Sentiment",
        f"{overall_score:+.2f}" if abs(overall_score) >= 0.005 else "0.00",
        delta=overall_delta,
        delta_color=overall_color,
    )
    s2.metric(
        "BTC Sentiment",
        f"{cats['BTC']['score']:+.2f}" if abs(cats["BTC"]["score"]) >= 0.005 else "0.00",
        delta=btc_delta,
        delta_color=btc_color,
    )
    s3.metric(
        "ETH Sentiment",
        f"{cats['ETH']['score']:+.2f}" if abs(cats["ETH"]["score"]) >= 0.005 else "0.00",
        delta=eth_delta,
        delta_color=eth_color,
    )
    s4.metric(
        "DeFi Sentiment",
        f"{cats['DeFi']['score']:+.2f}" if abs(cats["DeFi"]["score"]) >= 0.005 else "0.00",
        delta=defi_delta,
        delta_color=defi_color,
    )

    col_bar, col_overlay = st.columns([1.45, 1.0])
    with col_bar:
        st.plotly_chart(
            _build_sentiment_bar_chart(sentiment_data),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with col_overlay:
        suggested_pct = int(sentiment_data["suggested_price_change_pct"])
        current_price_change = int(params["volatile_price_change_pct"])
        preview_price_ratio = (
            1.0 if option.is_stablecoin_only else 1.0 + (suggested_pct / 100.0)
        )
        preview_sim = _run_strategy_simulation(
            option=option,
            record=record,
            principal=params["principal"],
            days=params["days"],
            price_ratio=preview_price_ratio,
            comp_price_ratio=params["comp_price_ratio"],
            gas_fee=params["gas_fee"],
            concentrated=params["concentrated"],
            range_pct=params["range_pct"],
        )
        short_strategy_name = f"{option.protocol} {option.chain} {option.asset.split()[0]}"

        st.markdown("##### Behavioral Scenario Overlay")
        st.markdown(
            f"`Current Slider: {current_price_change:+d}%` &nbsp;→&nbsp; "
            f"`Sentiment Move: {suggested_pct:+d}%`"
        )
        st.markdown(
            f"**At {suggested_pct:+d}% move on {short_strategy_name}:** "
            f"{format_usd(preview_sim['final_value'])} ({preview_sim['roi_pct'] * 100:+.2f}% ROI)"
        )

        if "sentiment_overlay_toggle" not in st.session_state:
            st.session_state["sentiment_overlay_toggle"] = False

        is_overlay_on = st.toggle(
            f"Apply Live Sentiment Overlay ({suggested_pct:+d}%)",
            key="sentiment_overlay_toggle",
            on_change=_on_sentiment_overlay_toggle,
            args=(suggested_pct,),
        )
        if is_overlay_on:
            prev_pct = int(st.session_state.get("sentiment_prev_price_change_pct", 0))
            st.success(
                f"Active: Expected Price Change is set to {suggested_pct:+d}% across the Simulator, "
                f"Risk & News, Compare & Portfolio tabs. "
                f"Flip OFF to restore {prev_pct:+d}%."
            )
        else:
            st.caption(
                f"Off — simulator is using your manual sidebar price setting ({current_price_change:+d}%)."
            )

    selected_cat = st.selectbox(
        "Filter Headlines by Category",
        options=["All", "BTC", "ETH", "DeFi", "Macro / Crypto"],
        key="news_sentiment_category_filter",
    )
    scored_articles = sentiment_data.get("scored_articles", [])
    if selected_cat != "All":
        filtered_articles = [
            a
            for a in scored_articles
            if a.get("category") == selected_cat or selected_cat in (a.get("matched_categories") or [])
        ]
    else:
        filtered_articles = scored_articles

    if filtered_articles:
        news_df = pd.DataFrame(
            [
                {
                    "Source": a.get("source", ""),
                    "Category": a.get("category", ""),
                    "Sentiment": a.get("sentiment", ""),
                    "Score": float(a.get("score", 0.0)),
                    "Headline": a.get("title", ""),
                    "Published": a.get("published_display", ""),
                    "Link": a.get("link", ""),
                }
                for a in filtered_articles[:20]
            ]
        )
        st.dataframe(
            news_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Score": st.column_config.NumberColumn(format="%.3f"),
                "Link": st.column_config.LinkColumn("Link", display_text="Read"),
            },
        )
    else:
        st.info("No headlines matched the selected category filter.")

    with st.expander("NLP Methodology & Academic Disclosure", expanded=False):
        st.markdown(
            """
- **VADER Sentiment Engine:** Uses *VADER (Valence Aware Dictionary and sEntiment Reasoner)* — Hutto & Gilbert (2014) — via `vaderSentiment`, outputting normalized compound polarity in `[-1.0, +1.0]` (`Bullish >= +0.05`, `Bearish <= -0.05`, otherwise `Neutral`).
- **Transparent DeFi Lexicon (`CRYPTO_LEXICON`):** Augments VADER with crypto/DeFi-specific risk and flow terms (`hack`, `exploit`, `depeg`, `drained`, `insolvency`, `bankrupt`, `slashing`, `liquidation`, `rugpull`, `lawsuit`, `outflow`, `plunge`, `crash`, `inflow`, `approval`, `adoption`, `institutional`, `upgrade`, `rally`, `surge`, `audited`).
- **Behavioral Risk Overlay Only:** This NLP module is strictly a behavioral risk and scenario overlay. All core on-chain APY, Impermanent Loss, 180-day Historical Backtest, Sharpe Ratio, and Markowitz MPT calculations remain **100% independent and unmutated**.
            """
        )


def _render_tab_2(
    option: StrategyOption,
    record: dict[str, Any],
    sim: dict[str, Any],
    prices_df: pd.DataFrame,
    params: dict[str, Any],
    sentiment_data: dict[str, Any],
) -> None:
    """Render Tab 2: Risk & IL Lab."""
    st.caption(
        "Analyze 180-day volatility, Sharpe ratio, impermanent loss curves, and protocol risk breakdown."
    )
    raw_vol, primary_symbol, vol_label = _compute_strategy_volatility(option, prices_df)
    sharpe_info = calculate_sharpe_ratio(
        annual_return=sim["annualized_return"],
        annual_volatility=raw_vol,
        risk_free_rate=params["risk_free_rate"],
    )
    tvl_usd = float(record.get("protocol_tvl_usd") or 0.0)
    risk_info = assign_protocol_risk_score(
        protocol=option.protocol,
        strategy=str(record.get("strategy", option.category)),
        chain=option.chain,
        tvl_usd=tvl_usd,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "180d Volatility",
        f"{raw_vol * 100:.2f}%",
        delta=vol_label,
        delta_color="off",
    )
    floor_note = (
        "1.50% floor applied"
        if sharpe_info["floor_applied"]
        else "Raw vol (>= 1.50%)"
    )
    k2.metric(
        "Effective Vol",
        f"{sharpe_info['effective_volatility'] * 100:.2f}%",
        delta=floor_note,
        delta_color="off",
    )
    k3.metric(
        "Sharpe Ratio",
        f"{sharpe_info['sharpe_ratio']:.2f}",
        delta=f"Rf: {params['risk_free_rate'] * 100:.2f}%",
        delta_color="off",
    )
    k4.metric(
        "Protocol Risk",
        f"{risk_info['score']:.1f} / 10",
        delta=risk_info["label"],
        delta_color="off",
    )

    st.plotly_chart(
        _build_il_curve_chart(
            selected_pct_change=float(params["volatile_price_change_pct"]),
            concentrated=params["concentrated"],
            range_pct=params["range_pct"],
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
    )
    if option.kind != "lp":
        st.caption(
            "Educational reference: Single-asset staking and lending strategies experience 0.00% "
            "Impermanent Loss; the curve above shows the IL profile if you instead entered a 50/50 LP."
        )

    st.plotly_chart(
        _build_historical_price_vol_chart(
            prices_df=prices_df,
            primary_symbol=primary_symbol,
            include_comp=(option.kind == "farming"),
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
    )

    with st.expander("Standard Formulas vs. Modeling Assumptions", expanded=False):
        col_std, col_assump = st.columns(2)
        with col_std:
            st.markdown(
                """
**Standard Financial & DeFi Formulas (`[STANDARD FORMULA]`)**
- **APY Compounding:** `(1 + APR / n)^n - 1` (`n = 365` for Lido, `31,536,000` seconds/yr for Aave V3 & Compound V3).
- **Aave V3 RAY Conversion:** `APR = currentLiquidityRate / 10^27`.
- **Compound V3 Base + COMP Speed:** `base_apr = (getSupplyRate * 31,536,000) / 10^18`; `comp_apr = (speed / scale * 31,536,000 * COMP_USD) / total_supply_usd`.
- **Uniswap V3 Fee APR:** `(24h_volume * fee_tier * 365) / pool_tvl_usd` (`0.0005` for 0.05% WETH pools, `0.003` for 0.30% WBTC/USDC).
- **50/50 AMM Impermanent Loss:** `(2 * sqrt(r)) / (1 + r) - 1`.
- **365-Day Log Volatility & Sharpe:** `std(ln(P_t / P_{t-1})) * sqrt(365)` and `(R_p - R_f) / sigma`.
                """
            )
        with col_assump:
            st.markdown(
                """
**Project Modeling Assumptions (`[PROJECT MODELING ASSUMPTION]`)**
- **1.5% Stablecoin Volatility Floor:** Prevents division by near-zero volatility on USDC strategies so Sharpe ratios remain interpretable.
- **4.0% Default US T-Bill Benchmark:** Default risk-free rate (adjustable via the sidebar).
- **Uncompounded Reward Claims:** Assumes Compound V3 COMP rewards accrue linearly without auto-compounding.
- **Symmetric Uniswap V3 Range Approximation:** Educational capital-efficiency multiplier `1 / (1 - sqrt(P_min / P_max))`; fee accrual drops when price exits `[P_min, P_max]`.
- **1–10 Heuristic Risk Rubric:** Combines TVL depth, strategy complexity, and chain settlement/bridge risk.
                """
            )
            st.markdown(f"**Selected Protocol Breakdown ({option.protocol} — {option.chain}):**")
            for factor in risk_info["breakdown"]:
                st.markdown(f"- {factor}")

    _render_news_sentiment_section(option, record, params, sentiment_data)


def _build_comparison_dataframe(
    snapshot: dict[str, Any],
    prices_df: pd.DataFrame,
    params: dict[str, Any],
) -> pd.DataFrame:
    """Simulate all live strategies under current sidebar assumptions."""
    selected_chain = params["option"].chain
    rows: list[dict[str, Any]] = []

    for opt in STRATEGY_OPTIONS:
        rec = _find_strategy_record(snapshot, opt)
        gas_fee = (
            params["gas_fee"]
            if opt.chain == selected_chain
            else (15.0 if opt.chain == "Ethereum" else 0.10)
        )
        price_ratio = 1.0 if opt.is_stablecoin_only else 1.0 + (params["volatile_price_change_pct"] / 100.0)

        sim = _run_strategy_simulation(
            option=opt,
            record=rec,
            principal=params["principal"],
            days=params["days"],
            price_ratio=price_ratio,
            comp_price_ratio=params["comp_price_ratio"],
            gas_fee=gas_fee,
            concentrated=params["concentrated"] if opt.kind == "lp" else False,
            range_pct=params["range_pct"],
        )

        raw_vol, _, _ = _compute_strategy_volatility(opt, prices_df)
        sharpe_info = calculate_sharpe_ratio(
            annual_return=sim["annualized_return"],
            annual_volatility=raw_vol,
            risk_free_rate=params["risk_free_rate"],
        )
        tvl_usd = float(rec.get("protocol_tvl_usd") or 0.0)
        risk_info = assign_protocol_risk_score(
            protocol=opt.protocol,
            strategy=str(rec.get("strategy", opt.category)),
            chain=opt.chain,
            tvl_usd=tvl_usd,
        )

        base_rate_pct = float(rec.get("base_apy", rec.get("apy", 0.0))) * 100.0
        reward_apr_pct = float(rec.get("comp_reward_apr", rec.get("reward_apr", 0.0))) * 100.0

        chain_short = "ETH" if opt.chain == "Ethereum" else "POL"
        proto_short = "Uni" if opt.protocol == "Uniswap V3" else opt.protocol.replace(" V3", "")
        asset_short = f"{opt.asset.split()[0]} LP" if opt.kind == "lp" else opt.asset.split()[0]
        chart_label = f"{proto_short} {chain_short} ({asset_short})"

        rows.append(
            {
                "Label": f"{opt.protocol} ({opt.chain} - {opt.asset})",
                "Chart Label": chart_label,
                "Protocol": opt.protocol,
                "Chain": opt.chain,
                "Strategy": opt.category,
                "Asset": opt.asset,
                "Live Base APY/APR (%)": round(base_rate_pct, 2),
                "Live Reward APR (%)": round(reward_apr_pct, 2),
                "Projected Final Value (USD)": round(sim["final_value"], 2),
                "Net ROI (%)": round(sim["roi_pct"] * 100.0, 2),
                "Projected Annualized Return (%)": round(sim["annualized_return"] * 100.0, 2),
                "Annualized Volatility (%)": round(raw_vol * 100.0, 2),
                "Effective Volatility (%)": round(sharpe_info["effective_volatility"] * 100.0, 2),
                "Sharpe Ratio": round(sharpe_info["sharpe_ratio"], 2),
                "Protocol TVL (USD)": tvl_usd,
                "Protocol TVL ($B)": round(tvl_usd / 1e9, 2),
                "Risk Score (1-10)": round(risk_info["score"], 1),
            }
        )

    return pd.DataFrame(rows)


def _assign_staggered_text_positions(comp_df: pd.DataFrame) -> pd.Series:
    """Assign non-overlapping Plotly text positions across points with similar volatility."""
    positions = pd.Series("top center", index=comp_df.index, dtype="object")
    grouped = comp_df.assign(_vol_bucket=comp_df["Effective Volatility (%)"].round(1)).groupby(
        "_vol_bucket"
    )
    for vol_bucket, group in grouped:
        ordered = group.sort_values("Projected Annualized Return (%)", ascending=False).index.tolist()
        horiz = "left" if float(vol_bucket) > 40.0 else "right"
        if len(ordered) == 1:
            positions.loc[ordered[0]] = "top center"
        elif len(ordered) == 2:
            positions.loc[ordered[0]] = f"top {horiz}"
            positions.loc[ordered[1]] = f"bottom {horiz}"
        else:
            positions.loc[ordered[0]] = f"top {horiz}"
            for mid_idx in ordered[1:-1]:
                positions.loc[mid_idx] = f"middle {horiz}"
            positions.loc[ordered[-1]] = f"bottom {horiz}"
    return positions


def _build_risk_return_scatter(comp_df: pd.DataFrame) -> go.Figure:
    """Build Risk vs. Return bubble scatter plot colored by strategy category."""
    plot_df = comp_df.copy()
    plot_df["Text Position"] = _assign_staggered_text_positions(plot_df)

    fig = px.scatter(
        plot_df,
        x="Effective Volatility (%)",
        y="Projected Annualized Return (%)",
        size="Protocol TVL (USD)",
        color="Strategy",
        text="Chart Label",
        custom_data=["Text Position"],
        size_max=46,
        hover_name="Label",
        hover_data={
            "Chart Label": False,
            "Text Position": False,
            "Protocol": True,
            "Chain": True,
            "Strategy": True,
            "Asset": True,
            "Live Base APY/APR (%)": ":.2f",
            "Projected Final Value (USD)": ":$,.2f",
            "Net ROI (%)": ":.2f",
            "Effective Volatility (%)": ":.2f",
            "Projected Annualized Return (%)": ":.2f",
            "Sharpe Ratio": ":.2f",
            "Protocol TVL ($B)": ":$,.2f",
            "Risk Score (1-10)": ":.1f",
            "Protocol TVL (USD)": False,
        },
        title=_subtitle_title(
            f"Risk vs. Return: All {len(plot_df)} DeFi Strategies",
            "Bubble Size = Protocol TVL",
        ),
        template="plotly_dark",
        color_discrete_sequence=CATEGORICAL_COLORS,
    )
    fig.update_traces(marker={"line": {"color": "#0C0F0E", "width": 1.5}, "opacity": 0.9})
    for trace in fig.data:
        if getattr(trace, "customdata", None) is not None:
            trace.textposition = [row[0] for row in trace.customdata]
            trace.textfont = {"color": "#DCE6E0", "size": 11}

    min_x = float(plot_df["Effective Volatility (%)"].min())
    max_x = float(plot_df["Effective Volatility (%)"].max())
    x_span = max(max_x - min_x, 5.0)
    min_y = float(plot_df["Projected Annualized Return (%)"].min())
    max_y = float(plot_df["Projected Annualized Return (%)"].max())
    y_span = max(max_y - min_y, 2.0)

    fig.update_layout(
        xaxis_title="Effective Annualized Volatility (%)",
        yaxis_title="Projected Annualized Return / APY (%)",
        xaxis_range=[min_x - 0.15 * x_span, max_x + 0.15 * x_span],
        yaxis_range=[min_y - 0.15 * y_span, max_y + 0.15 * y_span],
        xaxis_ticksuffix="%",
        yaxis_ticksuffix="%",
        legend_title="Strategy",
    )
    return _apply_fintech_plotly_theme(
        fig, show_legend=True, height=560, source="On-chain rates, DefiLlama TVL, CoinGecko"
    )


def _render_tab_3(comp_df: pd.DataFrame, params: dict[str, Any]) -> None:
    """Render Tab 3: Protocol Matrix."""
    st.caption(
        f"Benchmark all {len(comp_df)} live DeFi markets side by side for {format_usd(params['principal'])} "
        f"over {params['days']} days (Rf: {params['risk_free_rate'] * 100:.2f}%, Gas: "
        f"{format_usd(params['gas_fee'])} on {params['option'].chain})."
    )

    st.dataframe(
        comp_df[COMPARISON_DISPLAY_COLUMNS],
        width="stretch",
        hide_index=True,
        column_config={
            "Live Base APY/APR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Live Reward APR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Projected Final Value (USD)": st.column_config.NumberColumn(format="$%,.2f"),
            "Net ROI (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Annualized Volatility (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Sharpe Ratio": st.column_config.NumberColumn(format="%.2f"),
            "Protocol TVL ($B)": st.column_config.NumberColumn(format="$%.2fB"),
            "Risk Score (1-10)": st.column_config.ProgressColumn(
                "Risk Score (1-10)",
                min_value=0.0,
                max_value=10.0,
                format="%.1f",
                help="Heuristic 1–10 protocol risk score (higher = riskier).",
            ),
        },
    )

    st.plotly_chart(_build_risk_return_scatter(comp_df), width="stretch", config=PLOTLY_CONFIG)

    best_sharpe = comp_df.loc[comp_df["Sharpe Ratio"].idxmax()]
    best_yield = comp_df.loc[comp_df["Projected Annualized Return (%)"].idxmax()]

    col_s, col_y = st.columns(2)
    with col_s:
        st.success(
            f"**Best Risk-Adjusted Pick (Highest Sharpe):** "
            f"**{best_sharpe['Protocol']} — {best_sharpe['Chain']} — {best_sharpe['Asset']}**\n\n"
            f"Sharpe Ratio **{best_sharpe['Sharpe Ratio']:.2f}** | "
            f"Effective Vol **{best_sharpe['Effective Volatility (%)']:.2f}%** | "
            f"Projected Final Value **${best_sharpe['Projected Final Value (USD)']:,.2f}** "
            f"(Risk Score **{best_sharpe['Risk Score (1-10)']:.1f}/10**)"
        )
    with col_y:
        st.info(
            f"**Highest Raw Yield Pick:** "
            f"**{best_yield['Protocol']} — {best_yield['Chain']} — {best_yield['Asset']}**\n\n"
            f"Projected Annualized Return **{best_yield['Projected Annualized Return (%)']:.2f}%** | "
            f"Projected Final Value **${best_yield['Projected Final Value (USD)']:,.2f}** | "
            f"Sharpe Ratio **{best_yield['Sharpe Ratio']:.2f}** "
            f"(Risk Score **{best_yield['Risk Score (1-10)']:.1f}/10**)"
        )


def _build_simulation_export_csv(
    option: StrategyOption,
    sim: dict[str, Any],
    params: dict[str, Any],
) -> bytes:
    """Serialize current strategy summary header and daily Strategy vs. HODL path to CSV."""
    buffer = io.StringIO()
    summary_rows = pd.DataFrame(
        [
            {"Metric": "Strategy", "Value": option.label},
            {"Metric": "Protocol", "Value": option.protocol},
            {"Metric": "Chain", "Value": option.chain},
            {"Metric": "Asset", "Value": option.asset},
            {"Metric": "Investment Amount (USD)", "Value": f"{params['principal']:.2f}"},
            {"Metric": "Horizon (Days)", "Value": str(params["days"])},
            {"Metric": "Gas Fee (USD)", "Value": f"{params['gas_fee']:.2f}"},
            {"Metric": "Projected Final Value (USD)", "Value": f"{sim['final_value']:.2f}"},
            {"Metric": "HODL Final Value (USD)", "Value": f"{sim['hodl_final_value']:.2f}"},
            {"Metric": "Net Profit (USD)", "Value": f"{sim['net_profit']:.2f}"},
            {"Metric": "Total ROI (%)", "Value": f"{sim['roi_pct'] * 100:.2f}%"},
            {"Metric": sim["effective_rate_label"], "Value": f"{sim['effective_rate'] * 100:.2f}%"},
            {"Metric": "Impermanent Loss", "Value": sim["il_display"]},
        ]
    )
    summary_rows.to_csv(buffer, index=False)
    buffer.write("\n")
    sim["daily_df"].to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


EXPLORER_BASE_URLS: dict[str, str] = {
    "Ethereum": "https://etherscan.io/address/",
    "Polygon": "https://polygonscan.com/address/",
}


def _explorer_url(endpoint: str, chain: str) -> str | None:
    """Return a block-explorer link for 0x contract addresses, the API URL itself, or None."""
    if re.fullmatch(r"0x[0-9a-fA-F]{40}", endpoint) and chain in EXPLORER_BASE_URLS:
        return EXPLORER_BASE_URLS[chain] + endpoint
    if endpoint.startswith("http"):
        return endpoint
    return None


def _build_snapshot_table(snapshot: dict[str, Any]) -> pd.DataFrame:
    """Build formatted DataFrame of all live/cached protocol feeds for Tab 4."""
    rows: list[dict[str, Any]] = []
    for rec in snapshot.get("strategies", []):
        endpoint = (
            rec.get("contract_address")
            or rec.get("pool_address")
            or rec.get("source_url")
            or "N/A"
        )
        base_rate_pct = float(rec.get("base_apy", rec.get("apy", 0.0))) * 100.0
        reward_apr_pct = float(rec.get("comp_reward_apr", rec.get("reward_apr", 0.0))) * 100.0
        tvl_usd = float(rec.get("protocol_tvl_usd") or 0.0)

        rows.append(
            {
                "Protocol": rec.get("protocol", ""),
                "Chain": rec.get("chain", ""),
                "Asset": rec.get("asset", ""),
                "Data Source": rec.get("data_source", snapshot.get("data_source", "Cached")),
                "Contract / API Endpoint": endpoint,
                "Verify": _explorer_url(str(endpoint), str(rec.get("chain", ""))),
                "Live Base APY/APR (%)": round(base_rate_pct, 2),
                "Live Reward APR (%)": round(reward_apr_pct, 2),
                "Protocol TVL (USD)": round(tvl_usd, 2),
                "UTC Timestamp": _format_utc_timestamp(rec.get("fetched_at")),
            }
        )
    return pd.DataFrame(rows)


def _render_tab_4(
    snapshot: dict[str, Any],
    option: StrategyOption,
    sim: dict[str, Any],
    backtest: dict[str, Any],
    mpt_result: dict[str, Any] | None,
    comp_df: pd.DataFrame,
    params: dict[str, Any],
) -> None:
    """Render Tab 4: Live Data & Export."""
    st.caption(
        "Inspect verified on-chain endpoints, token provenance, and export CSVs or a print-ready client tear-sheet."
    )
    st.subheader("Live On-Chain & API Snapshot")
    snapshot_df = _build_snapshot_table(snapshot)

    st.dataframe(
        snapshot_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Live Base APY/APR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Live Reward APR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Protocol TVL (USD)": st.column_config.NumberColumn(format="$%,.2f"),
            "Verify": st.column_config.LinkColumn(
                "Verify",
                display_text=r"https://(?:www\.)?([^/]+)/.*",
                help="Open the contract on Etherscan / Polygonscan, or the source API endpoint.",
            ),
        },
    )
    st.caption(
        "Every contract address above links to its public block-explorer page, so each data source can be independently verified."
    )

    st.info(
        "**Polygon USDC vs. Bridged USDC.e Note:** "
        "On Polygon PoS, **Uniswap V3** (`0x45dDa9cb7c25131DF268515131f647d726f50608`) concentrates "
        "historical 0.05% WETH pool liquidity in **bridged PoS USDC.e** "
        "(`0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174`), which carries bridge-contract provenance. "
        "In contrast, **Aave V3 Polygon** (`0x794a61358D6845594F94dc1DB02A252b5b4814aD`) uses "
        "**Circle native USDC** (`0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359`), which is issued "
        "natively by Circle on Polygon without third-party bridge wrapping.\n\n"
        "**Bitcoin (WBTC) Note:** "
        "Both **Aave V3 Ethereum WBTC Lending** and **Uniswap V3 Ethereum WBTC / USDC (0.30%)** "
        "(`0x99ac8cA7087fA4A2A1FB6357269965A2014ABc35`) use **WBTC** "
        "(`0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599`, 8 decimals), representing 1:1 Bitcoin-backed "
        "ERC-20 liquidity on Ethereum."
    )

    st.subheader("Export Results (CSV & Client Tear-Sheet)")
    col_dl1, col_dl2, col_dl3 = st.columns(3)
    with col_dl1:
        sim_csv_bytes = _build_simulation_export_csv(option, sim, params)
        st.download_button(
            label="Download Strategy CSV",
            data=sim_csv_bytes,
            file_name="simulation_results.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_dl2:
        comp_csv_bytes = comp_df[COMPARISON_DISPLAY_COLUMNS].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download 10-Protocol CSV",
            data=comp_csv_bytes,
            file_name="protocol_comparison.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_dl3:
        tearsheet_html = build_client_tearsheet_html(
            snapshot=snapshot,
            strategy_label=option.label,
            params=params,
            sim=sim,
            backtest=backtest,
            mpt_result=mpt_result,
        )
        st.download_button(
            label="Download Client Tear-Sheet (HTML / PDF)",
            data=tearsheet_html.encode("utf-8"),
            file_name="defi_client_tearsheet.html",
            mime="text/html",
            width="stretch",
        )
        st.caption(
            "Tip: Open the downloaded HTML file in Chrome and press Ctrl+P → Save as PDF for an executive client memo."
        )


INVESTOR_ARCHETYPES: dict[str, dict[str, float]] = {
    "Conservative Yield": {
        "Aave V3 — Polygon — Native USDC Lending": 60.0,
        "Aave V3 — Ethereum — USDC Lending": 25.0,
        "Lido — Ethereum — ETH Liquid Staking (stETH)": 15.0,
    },
    "Balanced Growth": {
        "Aave V3 — Polygon — Native USDC Lending": 35.0,
        "Lido — Ethereum — ETH Liquid Staking (stETH)": 25.0,
        "Uniswap V3 — Ethereum — WETH / USDC (0.05% LP)": 20.0,
        "Uniswap V3 — Ethereum — WBTC / USDC (0.30% LP)": 20.0,
    },
    "Crypto-Native Alpha": {
        "Uniswap V3 — Ethereum — WBTC / USDC (0.30% LP)": 35.0,
        "Uniswap V3 — Ethereum — WETH / USDC (0.05% LP)": 35.0,
        "Lido — Ethereum — ETH Liquid Staking (stETH)": 30.0,
    },
}


def _apply_investor_archetype(archetype_name: str) -> None:
    """Apply an investor archetype weight mix safely inside a Streamlit on_click callback."""
    preset = INVESTOR_ARCHETYPES[archetype_name]
    for idx, opt in enumerate(STRATEGY_OPTIONS):
        st.session_state[f"mpt_weight_{idx}"] = float(preset.get(opt.label, 0.0))
    st.session_state["active_mpt_archetype"] = archetype_name


def _short_strategy_label(row: pd.Series) -> str:
    """Return concise chart legend label for a portfolio holding row."""
    proto = str(row["Protocol"]).replace(" V3", "")
    chain = "ETH" if row["Chain"] == "Ethereum" else "POL"
    asset_head = str(row["Asset"]).split()[0]
    suffix = " LP" if "/" in str(row["Asset"]) else ""
    return f"{proto} {chain} ({asset_head}{suffix})"


def _build_mpt_allocation_donut(holdings_df: pd.DataFrame) -> go.Figure:
    """Build dark-mode donut chart with inside percentages and concise legend below."""
    short_labels = holdings_df.apply(_short_strategy_label, axis=1).tolist()
    fig = go.Figure(
        data=[
            go.Pie(
                labels=short_labels,
                values=holdings_df["Weight (%)"],
                hole=0.62,
                textinfo="percent",
                textposition="inside",
                insidetextfont={"color": "#06120C", "size": 12},
                marker={
                    "colors": CATEGORICAL_COLORS,
                    "line": {"color": "#0E1411", "width": 3},
                },
                customdata=holdings_df["Strategy"],
                hovertemplate="%{customdata}<br>Weight: %{value:.2f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Normalized Portfolio Allocation (%)",
        annotations=[
            {
                "text": f"<b>{len(holdings_df)}</b><br><span style='font-size:11px;color:#8FA39A'>holdings</span>",
                "x": 0.5,
                "y": 0.5,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"size": 22, "color": "#EAF2EE"},
            }
        ],
    )
    return _apply_fintech_plotly_theme(fig, show_legend=True, height=440)


def _build_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Build annotated dark-mode 180-day asset log-return correlation heatmap."""
    z_vals = np.round(corr_df.values, 2)
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z_vals,
                x=list(corr_df.columns),
                y=list(corr_df.index),
                text=z_vals,
                texttemplate="%{text:.2f}",
                textfont={"color": "#EAF2EE", "size": 12},
                colorscale=[
                    [0.0, "#7C5CE0"],
                    [0.5, "#16201B"],
                    [1.0, "#1C9FBF"],
                ],
                xgap=3,
                ygap=3,
                zmin=-1.0,
                zmax=1.0,
                colorbar={
                    "title": "Corr",
                    "outlinewidth": 0,
                    "thickness": 12,
                    "tickfont": {"color": "#7F948A", "size": 10},
                },
                hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="180-Day Daily Log-Return Correlation Matrix",
        yaxis={"autorange": "reversed"},
    )
    return _apply_fintech_plotly_theme(fig, show_legend=False, height=440, source="CoinGecko daily prices")


def _build_portfolio_backtest_chart(mpt: dict[str, Any]) -> go.Figure:
    """Build dark-mode 180-day empirical portfolio backtest vs. 100% BTC & 100% ETH HODL."""
    daily_df = mpt["portfolio_daily_df"]
    y_range = _padded_range(daily_df["portfolio_value"], daily_df["btc_hodl_value"], daily_df["eth_hodl_value"])
    fig = go.Figure()
    hero = PALETTE["violet"]
    _add_line_glow(fig, daily_df.index, daily_df["portfolio_value"], hero)
    fig.add_trace(
        go.Scatter(
            x=daily_df.index,
            y=daily_df["portfolio_value"],
            mode="lines",
            name="MPT Portfolio (USD)",
            line={"color": hero, "width": 2.5},
            fill="tozeroy",
            fillgradient=_vertical_fade(
                hero, 0.40, start=y_range[0], stop=float(daily_df["portfolio_value"].max())
            ),
            hovertemplate="%{x|%Y-%m-%d}<br>Portfolio: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df.index,
            y=daily_df["btc_hodl_value"],
            mode="lines",
            name="100% BTC HODL (USD)",
            line={"color": PALETTE["btc"], "width": 1.8, "dash": "dot"},
            hovertemplate="%{x|%Y-%m-%d}<br>100% BTC HODL: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df.index,
            y=daily_df["eth_hodl_value"],
            mode="lines",
            name="100% ETH HODL (USD)",
            line={"color": PALETTE["cyan"], "width": 1.8, "dash": "dash"},
            hovertemplate="%{x|%Y-%m-%d}<br>100% ETH HODL: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=_subtitle_title(
            "180-Day Portfolio Backtest vs. Single-Asset HODL",
            f"Max drawdown: Portfolio {mpt['portfolio_max_drawdown'] * 100:.2f}% • "
            f"BTC {mpt['btc_max_drawdown'] * 100:.2f}% • "
            f"ETH {mpt['eth_max_drawdown'] * 100:.2f}%",
        ),
        xaxis_title="Date (UTC)",
        yaxis_title="Portfolio Value (USD)",
        yaxis_range=y_range,
        yaxis_tickprefix="$",
        yaxis_tickformat=",.2f",
        hovermode="x unified",
    )
    return _apply_fintech_plotly_theme(fig, show_legend=True, height=480, source="CoinGecko daily prices")


def _ensure_mpt_weights_initialized() -> dict[str, float]:
    """Initialize Tab 5 MPT weight keys once and return current strategy -> pct mapping."""
    weights_pct: dict[str, float] = {}
    for idx, opt in enumerate(STRATEGY_OPTIONS):
        key = f"mpt_weight_{idx}"
        if key not in st.session_state:
            st.session_state[key] = float(
                INVESTOR_ARCHETYPES["Balanced Growth"].get(opt.label, 0.0)
            )
        weights_pct[opt.label] = float(st.session_state[key])
    return weights_pct


def _compute_mpt_from_weights(
    raw_weights_pct: dict[str, float],
    snapshot: dict[str, Any],
    prices_df: pd.DataFrame,
    params: dict[str, Any],
) -> dict[str, Any] | None:
    """Compute Markowitz portfolio metrics when total weight > 0, else return None."""
    decimal_weights = {lbl: pct / 100.0 for lbl, pct in raw_weights_pct.items() if pct > 0.0}
    if not decimal_weights:
        return None
    eth_gas = params["gas_fee"] if params["option"].chain == "Ethereum" else 15.0
    poly_gas = params["gas_fee"] if params["option"].chain == "Polygon" else 0.10
    comp_change_pct = (params["comp_price_ratio"] - 1.0) * 100.0
    return simulate_portfolio_allocation(
        weights=decimal_weights,
        principal=params["principal"],
        days=params["days"],
        strategy_records=snapshot.get("strategies", []),
        historical_prices_df=prices_df,
        price_change_pct=float(params["volatile_price_change_pct"]),
        comp_change_pct=comp_change_pct,
        risk_free_rate=params["risk_free_rate"],
        eth_gas=eth_gas,
        poly_gas=poly_gas,
    )


def _render_tab_5(
    mpt: dict[str, Any] | None,
    params: dict[str, Any],
) -> None:
    """Render Tab 5: Portfolio (MPT)."""
    st.caption(
        "Build a correlation-aware DeFi portfolio using Markowitz Modern Portfolio Theory and 180-day backtesting."
    )
    st.subheader("Investor Archetype Presets")
    a_col1, a_col2, a_col3 = st.columns(3)
    with a_col1:
        st.button(
            "Conservative Yield",
            on_click=_apply_investor_archetype,
            args=("Conservative Yield",),
            width="stretch",
        )
    with a_col2:
        st.button(
            "Balanced Growth",
            on_click=_apply_investor_archetype,
            args=("Balanced Growth",),
            width="stretch",
        )
    with a_col3:
        st.button(
            "Crypto-Native Alpha",
            on_click=_apply_investor_archetype,
            args=("Crypto-Native Alpha",),
            width="stretch",
        )

    raw_weights_pct: dict[str, float] = {
        opt.label: float(st.session_state.get(f"mpt_weight_{idx}", 0.0))
        for idx, opt in enumerate(STRATEGY_OPTIONS)
    }
    total_pct = sum(raw_weights_pct.values())
    active_parts = [
        f"{opt.protocol} {opt.chain} {opt.asset.split()[0]} ({raw_weights_pct[opt.label]:.0f}%)"
        for opt in STRATEGY_OPTIONS
        if raw_weights_pct[opt.label] > 0.0
    ]
    mix_summary = " • ".join(active_parts) if active_parts else "No active allocations"
    preset_label = st.session_state.get("active_mpt_archetype", "Balanced Growth")
    st.caption(f"**Active Mix ({preset_label}):** {mix_summary}")

    with st.expander("Customize Individual Strategy Weights (10 Markets)", expanded=False):
        left_col, right_col = st.columns(2)
        for idx, opt in enumerate(STRATEGY_OPTIONS):
            key = f"mpt_weight_{idx}"
            target_col = left_col if idx % 2 == 0 else right_col
            with target_col:
                val = st.number_input(
                    f"{opt.label} (%)",
                    min_value=0.0,
                    max_value=100.0,
                    step=5.0,
                    format="%.1f",
                    key=key,
                )
                raw_weights_pct[opt.label] = float(val)
        total_pct = sum(raw_weights_pct.values())

    if abs(total_pct - 100.0) <= 0.01:
        st.success(f"**Total Allocation: {total_pct:.1f}%**")
    elif total_pct > 0.0:
        st.warning(
            f"**Total Allocation: {total_pct:.1f}%** — Does not equal 100%; "
            "weights are auto-normalized proportionally for all MPT and simulation calculations."
        )
    else:
        st.error("**Total Allocation: 0.0%** — Allocate greater than 0% to at least one strategy.")
        return

    if mpt is None:
        return

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Portfolio Value",
        format_usd(mpt["portfolio_final_value"]),
        delta=f"{format_signed_usd(mpt['portfolio_net_profit'])} Net",
        delta_color="normal",
    )
    k2.metric(
        "Portfolio ROI",
        f"{mpt['portfolio_roi_pct'] * 100:.2f}%",
        delta=f"Blended APY: {mpt['blended_apy'] * 100:.2f}%",
        delta_color="off",
    )
    k3.metric(
        "Portfolio Vol (MPT)",
        f"{mpt['portfolio_volatility'] * 100:.2f}%",
        delta=f"Standalone Avg: {mpt['weighted_avg_standalone_vol'] * 100:.2f}%",
        delta_color="off",
    )
    k4.metric(
        "Portfolio Sharpe",
        f"{mpt['portfolio_sharpe']:.2f}",
        delta=f"Rf: {params['risk_free_rate'] * 100:.2f}%",
        delta_color="off",
    )
    k5.metric(
        "Vol Saved (MPT)",
        f"{mpt['diversification_benefit'] * 100:.2f}%",
        delta=f"Risk Score: {mpt['weighted_risk_score']:.1f} / 10",
        delta_color="off",
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            _build_mpt_allocation_donut(mpt["holdings_df"]),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with chart_col2:
        st.plotly_chart(
            _build_correlation_heatmap(mpt["corr_df"]),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    st.plotly_chart(_build_portfolio_backtest_chart(mpt), width="stretch", config=PLOTLY_CONFIG)

    st.dataframe(
        mpt["holdings_df"][
            [
                "Strategy",
                "Weight (%)",
                "Allocation (USD)",
                "Live Rate (%)",
                "Projected Final (USD)",
                "Standalone Vol (%)",
                "Risk Score (1-10)",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "Weight (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Allocation (USD)": st.column_config.NumberColumn(format="$%,.2f"),
            "Live Rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Projected Final (USD)": st.column_config.NumberColumn(format="$%,.2f"),
            "Standalone Vol (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Risk Score (1-10)": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    with st.expander("Markowitz MPT Formulas vs. Modeling Assumptions", expanded=False):
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown(
                """
**Standard Markowitz Portfolio Formulas (`[STANDARD MARKOWITZ FORMULA]`)**
- **Annualized Covariance Matrix:** $\\Sigma = 365 \\cdot \\text{Cov}(r_{\\text{daily}})$ across 180-day daily log returns.
- **Portfolio Volatility:** $\\sigma_p = \\sqrt{w^T \\Sigma w}$, capturing cross-asset correlations across BTC, ETH, USDC, and 50/50 LPs.
- **Diversification Benefit:** $\\sum_i w_i \\sigma_i - \\sigma_p \\ge 0$ (variance reduction from imperfect correlation).
- **Portfolio Sharpe Ratio:** $(R_p - R_f) / \\max(\\sigma_p, 0.015)$.
                """
            )
        with col_m2:
            st.markdown(
                """
**Project Modeling Assumptions (`[PROJECT MODELING ASSUMPTION]`)**
- **1.5% Stablecoin Variance Floor:** Diagonal variance for USDC-only holdings is floored at $0.015^2$ so low-vol stablecoin Sharpe ratios remain realistic.
- **Constant Current Yields in Historical Replay:** The 180-day portfolio backtest uses real CoinGecko price paths while holding today's live APY/Fee APR constant.
- **Heuristic Weighted Risk Score:** Weighted sum of each protocol's 1–10 TVL, strategy-type, and chain settlement risk rubric.
                """
            )


def _reroll_mc_seed() -> None:
    """Increment the Monte Carlo RNG seed cleanly inside an on_click callback."""
    st.session_state["mc_seed"] = int(st.session_state.get("mc_seed", 42)) + 1


def _build_monte_carlo_fan_chart(mc: dict[str, Any], option: StrategyOption) -> go.Figure:
    """Build dark-theme Monte Carlo percentile fan chart with 15 sample paths and HODL P50."""
    t_days = mc["t_days"]
    fig = go.Figure()

    # Outer P5–P95 band
    fig.add_trace(
        go.Scatter(
            x=t_days,
            y=mc["p95"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_days,
            y=mc["p5"],
            mode="lines",
            fill="tonexty",
            fillcolor=_rgba(PALETTE["cyan"], 0.08),
            line={"width": 0},
            name="P5–P95 Band",
            hovertemplate="Day %{x}<br>P5: $%{y:,.2f}<extra></extra>",
        )
    )

    # Inner P25–P75 band
    fig.add_trace(
        go.Scatter(
            x=t_days,
            y=mc["p75"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_days,
            y=mc["p25"],
            mode="lines",
            fill="tonexty",
            fillcolor=_rgba(PALETTE["cyan"], 0.18),
            line={"width": 0},
            name="P25–P75 Band",
            hovertemplate="Day %{x}<br>P25: $%{y:,.2f}<extra></extra>",
        )
    )

    for idx, path in enumerate(mc["sample_paths"]):
        fig.add_trace(
            go.Scatter(
                x=t_days,
                y=path,
                mode="lines",
                line={"color": _rgba(PALETTE["hodl"], 0.16), "width": 1},
                name="Sample Paths (15)",
                showlegend=(idx == 0),
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=t_days,
            y=mc["p50"],
            mode="lines",
            name="Median Strategy (P50)",
            line={"color": PALETTE["cyan"], "width": 2.6},
            hovertemplate="Day %{x}<br>Strategy P50: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_days,
            y=mc["hodl_p50"],
            mode="lines",
            name="Median HODL (P50)",
            line={"color": PALETTE["gold"], "width": 2, "dash": "dash"},
            hovertemplate="Day %{x}<br>HODL P50: $%{y:,.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=_subtitle_title(
            f"Monte Carlo Fan Chart: {mc['n_sims']:,} Simulated Paths", option.label
        ),
        xaxis_title="Simulation Day",
        yaxis_title="Portfolio Value (USD)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.2f",
        hovermode="x unified",
    )
    return _apply_fintech_plotly_theme(
        fig, show_legend=True, height=480, source="365-day CoinGecko calibration"
    )


def _build_monte_carlo_histogram(mc: dict[str, Any], principal: float) -> go.Figure:
    """Build dark-theme terminal value histogram with Initial, P50 Median, and 95% VaR lines."""
    fig = go.Figure(
        data=[
            go.Histogram(
                x=mc["terminal_values"],
                nbinsx=45,
                marker={
                    "color": _rgba(PALETTE["violet"], 0.55),
                    "line": {"color": _rgba(PALETTE["violet"], 0.9), "width": 1},
                },
                name="Terminal Value",
                hovertemplate="$%{x:,.0f}: %{y} paths<extra></extra>",
            )
        ]
    )

    ref_lines = [
        (principal, "#8FA39A", f"Initial: {format_usd(principal)}", 0.97, "left"),
        (mc["median_value"], PALETTE["cyan"], f"Median P50: {format_usd(mc['median_value'])}", 0.87, "right"),
        (
            mc["var_95_cutoff_value"],
            PALETTE["risk"],
            f"95% VaR (P5): {format_usd(mc['var_95_cutoff_value'])}",
            0.77,
            "left",
        ),
    ]
    for x_val, color, label, y_pos, align in ref_lines:
        fig.add_vline(x=x_val, line_color=color, line_dash="dash", line_width=2)
        fig.add_annotation(
            x=x_val,
            y=y_pos,
            yref="paper",
            text=label,
            showarrow=False,
            xanchor=align,
            bgcolor="rgba(10, 16, 13, 0.92)",
            bordercolor=color,
            borderpad=3,
            font={"color": "#EAF2EE", "size": 11},
        )

    fig.update_layout(
        title="Terminal Portfolio Value Distribution (Day N)",
        xaxis_title="Final Portfolio Value (USD)",
        yaxis_title="Path Count",
        xaxis_tickprefix="$",
        xaxis_tickformat=",.0f",
    )
    return _apply_fintech_plotly_theme(fig, show_legend=False, height=400)


def _render_tab_6(
    option: StrategyOption,
    record: dict[str, Any],
    prices_365_info: dict[str, Any],
    params: dict[str, Any],
    sentiment_data: dict[str, Any],
) -> None:
    """Render Tab 6: Monte Carlo VaR/CVaR Risk Engine."""
    st.subheader("365-Day Monte Carlo & VaR/CVaR Risk Simulator")

    c_sim, c_vol, c_shock, c_drift = st.columns(4)
    with c_sim:
        n_sims = int(
            st.selectbox(
                "Simulations",
                options=[500, 1000, 2000],
                index=1,
                key="mc_n_sims",
            )
        )
    with c_vol:
        vol_model = st.selectbox(
            "Volatility Model",
            options=["EWMA (λ=0.94)", "365d Equal-Weight"],
            index=0,
            key="mc_vol_model",
        )
    with c_shock:
        shock_dist = st.selectbox(
            "Shock Distribution",
            options=["Historical Bootstrap (Fat Tails)", "Standard Normal (GBM)"],
            index=0,
            key="mc_shock_dist",
        )
    with c_drift:
        drift_mode = st.selectbox(
            "Drift Assumption",
            options=["Neutral (0% Drift)", "365d Empirical Drift"],
            index=0,
            key="mc_drift_mode",
        )

    if "mc_seed" not in st.session_state:
        st.session_state["mc_seed"] = 42
    seed = int(st.session_state["mc_seed"])

    stress_preview = compute_news_stress_params(sentiment_data)
    col_stress, col_seed = st.columns([4.2, 1.0])
    with col_stress:
        news_stress_on = st.toggle(
            "Apply Live News Volatility Stress Overlay",
            key="mc_news_stress_toggle",
        )
        st.caption(
            f"**Active Rule:** {stress_preview['summary_text']} "
            f"(Clamped Vol Multiplier: `[0.85x, 1.35x]`, Seed: `{seed}`)"
        )
    with col_seed:
        st.button("Re-roll Seed", on_click=_reroll_mc_seed, width="stretch")

    prices_cal_df = prices_365_info["df"]
    mc = run_monte_carlo_simulation(
        principal=params["principal"],
        days=params["days"],
        strategy_record=record,
        prices_df=prices_cal_df,
        gas_fee=params["gas_fee"],
        n_sims=n_sims,
        vol_model=vol_model,
        shock_dist=shock_dist,
        drift_mode=drift_mode,
        news_stress_enabled=news_stress_on,
        sentiment_summary=sentiment_data,
        concentrated=params["concentrated"] if option.kind == "lp" else False,
        range_pct=params["range_pct"],
        seed=seed,
    )

    st.caption(
        f"**Strategy:** {option.label} • "
        f"**Calibration:** {prices_365_info['window_label']} ({prices_365_info['window_days']} rows) • "
        f"**Effective Annualized Vol:** {mc['annual_vol_used_pct']:.2f}%"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Median Final Value (P50)",
        format_usd(mc["median_value"]),
        delta=f"{mc['median_roi_pct'] * 100:+.2f}% ROI",
        delta_color="normal",
    )
    k2.metric(
        "95% Value at Risk (VaR)",
        format_signed_usd(mc["var_95_usd"]),
        delta=f"{mc['var_95_pct'] * 100:+.2f}% (P5 Cutoff)",
        delta_color="normal",
    )
    k3.metric(
        "95% Expected Shortfall (CVaR)",
        format_signed_usd(mc["cvar_95_usd"]),
        delta=f"{mc['cvar_95_pct'] * 100:+.2f}% (Worst 5%)",
        delta_color="normal",
    )
    k4.metric(
        "Probability of Profit",
        f"{mc['prob_profit_pct']:.1f}%",
        delta="Net > Initial Capital",
        delta_color="off",
    )
    k5.metric(
        "Prob. of Beating HODL",
        f"{mc['prob_beat_hodl_pct']:.1f}%",
        delta=f"Mean IL: {mc['mean_il_pct'] * 100:.2f}%" if mc["is_lp"] else "Single-asset (0% IL)",
        delta_color="off",
    )

    st.plotly_chart(
        _build_monte_carlo_fan_chart(mc, option),
        width="stretch",
        config=PLOTLY_CONFIG,
    )
    st.plotly_chart(
        _build_monte_carlo_histogram(mc, params["principal"]),
        width="stretch",
        config=PLOTLY_CONFIG,
    )

    if news_stress_on:
        baseline_mc = run_monte_carlo_simulation(
            principal=params["principal"],
            days=params["days"],
            strategy_record=record,
            prices_df=prices_cal_df,
            gas_fee=params["gas_fee"],
            n_sims=n_sims,
            vol_model=vol_model,
            shock_dist=shock_dist,
            drift_mode=drift_mode,
            news_stress_enabled=False,
            sentiment_summary=sentiment_data,
            concentrated=params["concentrated"] if option.kind == "lp" else False,
            range_pct=params["range_pct"],
            seed=seed,
        )
        st.subheader("Baseline vs. News-Stressed Risk Comparison")
        comp_rows = pd.DataFrame(
            [
                {
                    "Metric": "Annualized Volatility",
                    "Baseline": f"{baseline_mc['annual_vol_used_pct']:.2f}%",
                    "News-Stressed": f"{mc['annual_vol_used_pct']:.2f}%",
                    "Delta": f"{mc['annual_vol_used_pct'] - baseline_mc['annual_vol_used_pct']:+.2f}%",
                },
                {
                    "Metric": "Median Value (P50)",
                    "Baseline": format_usd(baseline_mc["median_value"]),
                    "News-Stressed": format_usd(mc["median_value"]),
                    "Delta": format_signed_usd(mc["median_value"] - baseline_mc["median_value"]),
                },
                {
                    "Metric": "95% VaR (P5 P&L)",
                    "Baseline": format_signed_usd(baseline_mc["var_95_usd"]),
                    "News-Stressed": format_signed_usd(mc["var_95_usd"]),
                    "Delta": format_signed_usd(mc["var_95_usd"] - baseline_mc["var_95_usd"]),
                },
                {
                    "Metric": "95% CVaR (Worst 5% Mean)",
                    "Baseline": format_signed_usd(baseline_mc["cvar_95_usd"]),
                    "News-Stressed": format_signed_usd(mc["cvar_95_usd"]),
                    "Delta": format_signed_usd(mc["cvar_95_usd"] - baseline_mc["cvar_95_usd"]),
                },
                {
                    "Metric": "Prob. of Profit",
                    "Baseline": f"{baseline_mc['prob_profit_pct']:.1f}%",
                    "News-Stressed": f"{mc['prob_profit_pct']:.1f}%",
                    "Delta": f"{mc['prob_profit_pct'] - baseline_mc['prob_profit_pct']:+.1f}%",
                },
            ]
        )
        st.dataframe(comp_rows, width="stretch", hide_index=True)

    with st.expander("Monte Carlo & Quantitative Risk Methodology", expanded=False):
        st.markdown(
            """
- **EWMA Volatility (`λ = 0.94`):** RiskMetrics exponentially weighted moving average variance ($\\sigma_t^2 = \\lambda \\sigma_{t-1}^2 + (1 - \\lambda) r_{t-1}^2$), reacting quickly to recent crypto turbulence compared to equal-weighted 365-day standard deviation.
- **Historical Bootstrap vs. Normal GBM:** Historical Bootstrap resamples standardized daily log-return shocks from the 365-day empirical window, preserving fat tails and crash skewness that Gaussian GBM understates.
- **95% VaR & CVaR (Expected Shortfall):** `95% VaR` is the 5th-percentile terminal P&L cutoff; `95% CVaR` is the average P&L across the worst 5% of simulated trajectories ($\\text{CVaR}_{95} \\le \\text{VaR}_{95}$).
- **Live News Volatility Stress Multiplier:** Deterministic opt-in behavioral overlay adjusting volatility (`[0.85x, 1.35x]`) and drift tilt (`[-15%, +10%]`) based on live VADER sentiment polarity and active protocol exploit/depeg alerts.
            """
        )


def _render_hero_header() -> None:
    """Render the branded hero header with network, protocol, and data-source badges."""
    # Original header caption names ("powered by ...") plus two verified sources (see below).
    powered_by = [
        "Ethereum", "Polygon", "Lido", "Aave V3", "Compound V3", "Uniswap V3", "DefiLlama", "CoinGecko",
        # Verified against the code and the original README: Aave V3 / Compound V3 rates are read via
        # Alchemy RPC (ALCHEMY_ETH_URL / ALCHEMY_POLYGON_URL), and news sentiment comes from CoinDesk /
        # Cointelegraph / Decrypt RSS feeds scored with VADER (src/fetchers/news_fetcher.py, src/sentiment.py).
        "Alchemy RPC", "Crypto RSS + VADER",
    ]
    pills = "".join(f'<span class="pill">{name}</span>' for name in powered_by)
    st.markdown(
        f"""<div class="app-hero">
<h1>DeFi Yield &amp; Risk Simulator</h1>
<div class="tagline">Interactive on-chain yield, impermanent loss, volatility, and protocol risk analyzer</div>
<div class="pill-row"><span class="pill-label">Powered by</span>{pills}</div>
</div>""",
        unsafe_allow_html=True,
    )


def main() -> None:
    """Entry point for the Streamlit DeFi Yield & Risk Simulator dashboard."""
    _inject_executive_css()
    _render_hero_header()

    force_refresh = bool(st.session_state.pop("force_live_refresh", False))
    snapshot = load_protocol_data(force_refresh=force_refresh)
    prices_df = load_historical_prices(force_refresh=force_refresh)
    prices_365_info = load_365d_prices(_fallback_180d_df=prices_df)
    sentiment_data = load_crypto_news_sentiment()

    toast_msg = st.session_state.pop("sentiment_toast_msg", None)
    if toast_msg:
        st.toast(toast_msg)

    _render_status_banner(snapshot)
    params = _render_sidebar(int(sentiment_data["suggested_price_change_pct"]))
    option: StrategyOption = params["option"]
    record = _find_strategy_record(snapshot, option)

    sim = _run_strategy_simulation(
        option=option,
        record=record,
        principal=params["principal"],
        days=params["days"],
        price_ratio=params["price_ratio"],
        comp_price_ratio=params["comp_price_ratio"],
        gas_fee=params["gas_fee"],
        concentrated=params["concentrated"],
        range_pct=params["range_pct"],
    )
    backtest = run_historical_backtest(
        principal=params["principal"],
        strategy_record=record,
        historical_prices_df=prices_df,
        gas_fee=params["gas_fee"],
        risk_free_rate=params["risk_free_rate"],
        concentrated_v3=params["concentrated"] if option.kind == "lp" else False,
        range_pct=params["range_pct"],
    )
    mpt_weights_pct = _ensure_mpt_weights_initialized()
    mpt_result = _compute_mpt_from_weights(mpt_weights_pct, snapshot, prices_df, params)
    comp_df = _build_comparison_dataframe(snapshot, prices_df, params)

    tab_sim, tab_risk, tab_compare, tab_portfolio, tab_mc, tab_export = st.tabs(
        [
            "Simulator",
            "Risk & News",
            "Compare",
            "Portfolio",
            "Monte Carlo",
            "Export",
        ]
    )

    with tab_sim:
        _render_tab_1(option, record, sim, backtest, params)

    with tab_risk:
        _render_tab_2(option, record, sim, prices_df, params, sentiment_data)

    with tab_compare:
        _render_tab_3(comp_df, params)

    with tab_portfolio:
        _render_tab_5(mpt_result, params)

    with tab_mc:
        _render_tab_6(option, record, prices_365_info, params, sentiment_data)

    with tab_export:
        _render_tab_4(snapshot, option, sim, backtest, mpt_result, comp_df, params)

    st.markdown(
        """
        <div class="app-footer">
          <strong>DeFi Yield &amp; Risk Simulator</strong> · Data: Lido API · Aave V3 &amp; Compound V3 on-chain (Alchemy RPC)
          · GeckoTerminal · DefiLlama · CoinGecko · CoinDesk / Cointelegraph / Decrypt RSS<br/>
          Educational financial simulation tool for academic analysis (VESIM FIN Project 2).
          Not financial or investment advice.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
