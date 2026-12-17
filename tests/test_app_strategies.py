"""Integration and AppTest checks covering all 10 live DeFi strategies."""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import dotenv_values
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as dashboard_app
from src.data_fetcher import _load_historical_prices_csv, _load_snapshot
from src.models import run_historical_backtest, simulate_portfolio_allocation
from src.report_generator import build_client_tearsheet_html


def test_strategy_options_include_all_ten_markets() -> None:
    """Verify app.STRATEGY_OPTIONS exposes all 10 strategies including WBTC & BTC mappings."""
    assert len(dashboard_app.STRATEGY_OPTIONS) == 10
    labels = [opt.label for opt in dashboard_app.STRATEGY_OPTIONS]
    assert "Aave V3 — Ethereum — WBTC (Wrapped BTC) Lending" in labels
    assert "Uniswap V3 — Ethereum — WBTC / USDC (0.30% LP)" in labels


def test_wbtc_volatility_mapping_uses_btc_series() -> None:
    """Verify WBTC strategies map to BTC single-asset and 50/50 BTC+USDC LP volatility."""
    dates = pd.date_range("2026-06-01", periods=10, freq="D", tz="UTC")
    prices_df = pd.DataFrame(
        {
            "BTC": [60000, 61200, 59800, 62000, 63100, 61500, 64000, 63500, 65000, 64200],
            "ETH": [2000, 2010, 2005, 2015, 2020, 2018, 2025, 2022, 2030, 2028],
            "USDC": [1.0] * 10,
        },
        index=dates,
    )

    aave_wbtc = dashboard_app.OPTION_BY_LABEL["Aave V3 — Ethereum — WBTC (Wrapped BTC) Lending"]
    vol_aave, sym_aave, label_aave = dashboard_app._compute_strategy_volatility(aave_wbtc, prices_df)
    assert sym_aave == "BTC"
    assert label_aave == "BTC (180d)"
    assert vol_aave > 0.0

    uni_wbtc = dashboard_app.OPTION_BY_LABEL["Uniswap V3 — Ethereum — WBTC / USDC (0.30% LP)"]
    vol_uni, sym_uni, label_uni = dashboard_app._compute_strategy_volatility(uni_wbtc, prices_df)
    assert sym_uni == "BTC"
    assert label_uni == "50/50 BTC + USDC LP (180d)"
    assert vol_uni == pytest.approx(vol_aave * 0.5, rel=1e-6)


def test_streamlit_apptest_renders_all_ten_strategies() -> None:
    """Run Streamlit AppTest across all 10 strategies and verify zero exceptions."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    selectbox = at.sidebar.selectbox[0]
    assert len(selectbox.options) == 10

    for label in selectbox.options:
        at.sidebar.selectbox[0].set_value(label).run()
        assert not at.exception, f"AppTest failed for strategy: {label}"
        assert len(at.tabs) == 6
        assert len(at.dataframe) >= 4
        assert len(at.dataframe[0].value) == 20
        assert len(at.dataframe[1].value) == 10
        # Export tab (last) holds the 10-row live snapshot table.
        assert len(at.dataframe[-1].value) == 10


def test_streamlit_apptest_presets_and_backtest_mode() -> None:
    """Verify stress-test presets and 180-Day Historical Backtest mode render cleanly."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # Click all 3 sidebar stress-test presets and verify slider/gas state updates cleanly.
    crash_btn = next(b for b in at.sidebar.button if b.label == "Crash (-50%)")
    crash_btn.click().run()
    assert not at.exception
    assert at.session_state["volatile_price_change_pct"] == -50
    assert at.session_state["gas_fee_usd"] == 40.0

    bull_btn = next(b for b in at.sidebar.button if b.label == "Bull (+100%)")
    bull_btn.click().run()
    assert not at.exception
    assert at.session_state["volatile_price_change_pct"] == 100
    assert at.session_state["gas_fee_usd"] == 25.0

    sideways_btn = next(b for b in at.sidebar.button if b.label == "Sideways (0%)")
    sideways_btn.click().run()
    assert not at.exception
    assert at.session_state["volatile_price_change_pct"] == 0
    assert at.session_state["gas_fee_usd"] == 15.0

    # Switch Tab 1 simulation mode to 180-Day Historical Backtest across ETH, BTC, and USDC strategies.
    at.radio(key="tab1_simulation_mode").set_value(
        "180-Day Historical Backtest (Real Market Replay)"
    ).run()
    assert not at.exception

    for label in (
        "Lido — Ethereum — ETH Liquid Staking (stETH)",
        "Aave V3 — Ethereum — WBTC (Wrapped BTC) Lending",
        "Uniswap V3 — Ethereum — WBTC / USDC (0.30% LP)",
        "Compound V3 — Ethereum — USDC Lending + COMP Farming",
    ):
        at.sidebar.selectbox[0].set_value(label).run()
        assert not at.exception, f"Backtest AppTest failed for strategy: {label}"
        metric_labels = [m.label for m in at.metric]
        assert "Backtest Value" in metric_labels
        assert "Max Drawdown" in metric_labels
        assert "vs. BTC HODL" in metric_labels


def test_streamlit_apptest_tab5_mpt_presets() -> None:
    """Verify all 6 tabs and all 3 Tab 5 investor presets render with zero errors."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 6

    for preset_name in ("Conservative Yield", "Balanced Growth", "Crypto-Native Alpha"):
        btn = next(b for b in at.button if b.label == preset_name)
        btn.click().run()
        assert not at.exception, f"Tab 5 AppTest failed for preset: {preset_name}"
        expected_weights = dashboard_app.INVESTOR_ARCHETYPES[preset_name]
        for idx, opt in enumerate(dashboard_app.STRATEGY_OPTIONS):
            assert at.session_state[f"mpt_weight_{idx}"] == pytest.approx(
                expected_weights.get(opt.label, 0.0), abs=1e-9
            )
        metric_labels = [m.label for m in at.metric]
        assert "Portfolio Value" in metric_labels
        assert "Portfolio Vol (MPT)" in metric_labels
        assert "Portfolio Sharpe" in metric_labels
        assert "Vol Saved (MPT)" in metric_labels


def test_currency_formatting_helpers_and_tab_titles() -> None:
    """Verify signed USD helpers never output '$+'/'$-' and all 5 tab titles stay concise."""
    assert dashboard_app.format_signed_usd(64.8) == "+$64.80"
    assert dashboard_app.format_signed_usd(-33.71) == "-$33.71"
    assert dashboard_app.format_signed_usd(-0.0001) == "+$0.00"
    assert dashboard_app.format_usd(-14.98) == "-$14.98"
    assert dashboard_app.format_usd(1000.0) == "$1,000.00"

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "Simulator",
        "Risk & News",
        "Compare",
        "Portfolio",
        "Monte Carlo",
        "Export",
    ]
    assert any(b.label == "Refresh Data" for b in at.button)

    # Verify Tab 2 Live Crypto News & NLP Sentiment Pulse renders and ON/OFF toggle syncs cleanly.
    metric_labels = [m.label for m in at.metric]
    assert "Overall Sentiment" in metric_labels
    assert "BTC Sentiment" in metric_labels
    assert "ETH Sentiment" in metric_labels
    assert "DeFi Sentiment" in metric_labels

    # Set a manual price change first (+15%) and confirm toggle starts OFF.
    price_slider = at.sidebar.slider(key="volatile_price_change_pct")
    price_slider.set_value(15).run()
    assert not at.exception
    assert at.session_state["volatile_price_change_pct"] == 15
    assert at.session_state["sentiment_overlay_toggle"] is False

    # Flip sentiment toggle ON -> slider updates to sentiment move, previous value saved.
    toggle_widget = at.toggle(key="sentiment_overlay_toggle")
    toggle_widget.set_value(True).run()
    assert not at.exception
    assert at.session_state["sentiment_overlay_toggle"] is True
    assert at.session_state["sentiment_prev_price_change_pct"] == 15
    assert -30 <= at.session_state["volatile_price_change_pct"] <= 30

    # Flip sentiment toggle OFF -> restores previous +15% manual slider value.
    at.toggle(key="sentiment_overlay_toggle").set_value(False).run()
    assert not at.exception
    assert at.session_state["sentiment_overlay_toggle"] is False
    assert at.session_state["volatile_price_change_pct"] == 15

    # Flip ON again, then click a Sidebar Stress-Test Preset -> toggle auto-resets OFF.
    at.toggle(key="sentiment_overlay_toggle").set_value(True).run()
    assert at.session_state["sentiment_overlay_toggle"] is True
    bull_btn = next(b for b in at.sidebar.button if b.label == "Bull (+100%)")
    bull_btn.click().run()
    assert not at.exception
    assert at.session_state["volatile_price_change_pct"] == 100
    assert at.session_state["sentiment_overlay_toggle"] is False

    # Verify Tab 6 Monte Carlo renders and Live News Volatility Stress toggle works cleanly.
    mc_labels = [m.label for m in at.metric]
    assert "Median Final Value (P50)" in mc_labels
    assert "95% Value at Risk (VaR)" in mc_labels
    assert "95% Expected Shortfall (CVaR)" in mc_labels
    assert "Probability of Profit" in mc_labels
    assert "Prob. of Beating HODL" in mc_labels

    at.toggle(key="mc_news_stress_toggle").set_value(True).run()
    assert not at.exception
    assert at.session_state["mc_news_stress_toggle"] is True
    # Comparison table should appear in Tab 6 when stress toggle is ON.
    assert any(
        "Annualized Volatility" in df.value.get("Metric", pd.Series(dtype=str)).values
        for df in at.dataframe
    )


def test_build_client_tearsheet_html_and_no_secrets() -> None:
    """Verify build_client_tearsheet_html outputs valid report HTML with zero secret strings."""
    snapshot = _load_snapshot()
    assert snapshot is not None
    prices_df = _load_historical_prices_csv()
    opt = dashboard_app.OPTION_BY_LABEL["Aave V3 — Ethereum — WBTC (Wrapped BTC) Lending"]
    rec = dashboard_app._find_strategy_record(snapshot, opt)

    params = {
        "option": opt,
        "principal": 1000.0,
        "days": 180,
        "price_ratio": 1.0,
        "volatile_price_change_pct": 0,
        "comp_price_ratio": 1.0,
        "risk_free_rate": 0.04,
        "gas_fee": 15.0,
        "concentrated": False,
        "range_pct": 0.50,
    }
    sim = dashboard_app._run_strategy_simulation(
        option=opt,
        record=rec,
        principal=1000.0,
        days=180,
        price_ratio=1.0,
        comp_price_ratio=1.0,
        gas_fee=15.0,
    )
    backtest = run_historical_backtest(
        principal=1000.0,
        strategy_record=rec,
        historical_prices_df=prices_df,
        gas_fee=15.0,
        risk_free_rate=0.04,
    )
    mpt = simulate_portfolio_allocation(
        weights={
            "Aave V3 — Polygon — Native USDC Lending": 0.35,
            "Lido — Ethereum — ETH Liquid Staking (stETH)": 0.25,
            "Uniswap V3 — Ethereum — WETH / USDC (0.05% LP)": 0.20,
            "Uniswap V3 — Ethereum — WBTC / USDC (0.30% LP)": 0.20,
        },
        principal=1000.0,
        days=180,
        strategy_records=snapshot["strategies"],
        historical_prices_df=prices_df,
    )

    html_doc = build_client_tearsheet_html(
        snapshot=snapshot,
        strategy_label=opt.label,
        params=params,
        sim=sim,
        backtest=backtest,
        mpt_result=mpt,
    )

    assert html_doc.strip().startswith("<!DOCTYPE html>")
    assert "@media print" in html_doc
    assert "DeFi Yield &amp; Risk Simulator (v2 Pro) — Client Portfolio Tear-Sheet" in html_doc
    assert "Section 1 — Selected Strategy Analysis" in html_doc
    assert "Section 2 — Markowitz Diversified Portfolio" in html_doc
    assert "Section 3 — Live 10-Strategy Market Snapshot" in html_doc
    assert "Section 4 — Methodology Disclosure" in html_doc
    assert "WBTC (Wrapped BTC)" in html_doc
    assert "USDC.e" in html_doc
    assert "Not financial or investment advice." in html_doc

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        secrets = dotenv_values(env_path)
        for val in secrets.values():
            if val and len(val.strip()) >= 8:
                assert val.strip() not in html_doc
