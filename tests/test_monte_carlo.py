"""Unit tests for 365-day Monte Carlo VaR/CVaR engine, EWMA volatility, and news stress."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import calculate_annualized_volatility
from src.monte_carlo import (
    calculate_ewma_volatility,
    compute_news_stress_params,
    run_monte_carlo_simulation,
)


def _make_synthetic_365d_prices(seed: int = 7) -> pd.DataFrame:
    """Generate 365-day synthetic BTC, ETH, and USDC daily prices."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-12-14", periods=365, freq="D", tz="UTC")
    btc_rets = rng.normal(0.0, 0.03, size=364)
    eth_rets = rng.normal(0.0, 0.04, size=364)
    usdc_rets = rng.normal(0.0, 0.0005, size=364)

    btc = 50000.0 * np.exp(np.concatenate([[0.0], np.cumsum(btc_rets)]))
    eth = 2000.0 * np.exp(np.concatenate([[0.0], np.cumsum(eth_rets)]))
    usdc = 1.0 * np.exp(np.concatenate([[0.0], np.cumsum(usdc_rets)]))
    return pd.DataFrame({"BTC": btc, "ETH": eth, "USDC": usdc}, index=dates)


def test_ewma_and_equal_weight_volatility() -> None:
    """Verify EWMA and equal-weight volatility return positive finite values."""
    prices_df = _make_synthetic_365d_prices()
    ewma_vol = calculate_ewma_volatility(prices_df["ETH"], lam=0.94)
    eq_vol = calculate_annualized_volatility(prices_df["ETH"])
    assert 0.20 < ewma_vol < 1.50
    assert 0.20 < eq_vol < 1.50


def test_monte_carlo_reproducibility_and_risk_ordering() -> None:
    """Verify seed=42 reproducibility and P5 <= P25 <= P50 <= P75 <= P95 & CVaR <= VaR."""
    prices_df = _make_synthetic_365d_prices()
    lido_record = {
        "protocol": "Lido",
        "chain": "Ethereum",
        "strategy": "Liquid Staking",
        "asset": "ETH (stETH)",
        "apy": 0.025,
    }

    mc1 = run_monte_carlo_simulation(
        principal=1000.0,
        days=180,
        strategy_record=lido_record,
        prices_df=prices_df,
        gas_fee=15.0,
        n_sims=500,
        vol_model="EWMA (λ=0.94)",
        shock_dist="Historical Bootstrap (Fat Tails)",
        drift_mode="Neutral (0% Drift)",
        seed=42,
    )
    mc2 = run_monte_carlo_simulation(
        principal=1000.0,
        days=180,
        strategy_record=lido_record,
        prices_df=prices_df,
        gas_fee=15.0,
        n_sims=500,
        vol_model="EWMA (λ=0.94)",
        shock_dist="Historical Bootstrap (Fat Tails)",
        drift_mode="Neutral (0% Drift)",
        seed=42,
    )

    assert np.allclose(mc1["terminal_values"], mc2["terminal_values"])
    assert (mc1["p5"] <= mc1["p25"]).all()
    assert (mc1["p25"] <= mc1["p50"]).all()
    assert (mc1["p50"] <= mc1["p75"]).all()
    assert (mc1["p75"] <= mc1["p95"]).all()
    assert mc1["cvar_95_usd"] <= mc1["var_95_usd"] + 1e-9
    assert mc1["mean_il_pct"] == 0.0


def test_monte_carlo_lp_has_nonzero_il_vs_single_asset_zero_il() -> None:
    """Verify Uniswap LP simulations incur negative mean IL while Lido/Aave have 0% IL."""
    prices_df = _make_synthetic_365d_prices()
    uni_record = {
        "protocol": "Uniswap V3",
        "chain": "Ethereum",
        "strategy": "Liquidity Pool (LP)",
        "asset": "WBTC / USDC (0.30%)",
        "fee_apr": 0.10,
        "apy": 0.10,
    }
    aave_record = {
        "protocol": "Aave V3",
        "chain": "Ethereum",
        "strategy": "Lending",
        "asset": "WBTC (Wrapped BTC)",
        "apy": 0.01,
    }

    mc_lp = run_monte_carlo_simulation(
        principal=1000.0,
        days=180,
        strategy_record=uni_record,
        prices_df=prices_df,
        n_sims=500,
        shock_dist="Standard Normal (GBM)",
        seed=42,
    )
    mc_single = run_monte_carlo_simulation(
        principal=1000.0,
        days=180,
        strategy_record=aave_record,
        prices_df=prices_df,
        n_sims=500,
        shock_dist="Standard Normal (GBM)",
        seed=42,
    )

    assert mc_lp["is_lp"] is True
    assert mc_lp["mean_il_pct"] < 0.0
    assert mc_single["is_lp"] is False
    assert mc_single["mean_il_pct"] == 0.0


def test_compute_news_stress_params_clamping_and_alerts() -> None:
    """Verify news stress multiplier increases on alerts/bearish news and clamps to [0.85, 1.35]."""
    alert_bearish = {
        "overall_score": -0.80,
        "risk_alerts": [{"title": "Major exploit"}],
    }
    res_ab = compute_news_stress_params(alert_bearish)
    assert res_ab["vol_multiplier"] == pytest.approx(1.25, abs=1e-9)
    assert res_ab["annual_drift_tilt"] == pytest.approx(-0.15, abs=1e-9)

    extreme_bullish = {
        "overall_score": 0.90,
        "risk_alerts": [],
    }
    res_bull = compute_news_stress_params(extreme_bullish)
    assert res_bull["vol_multiplier"] == pytest.approx(0.95, abs=1e-9)
    assert res_bull["annual_drift_tilt"] == pytest.approx(0.10, abs=1e-9)

    neutral = {"overall_score": 0.0, "risk_alerts": []}
    res_neu = compute_news_stress_params(neutral)
    assert res_neu["vol_multiplier"] == 1.0
    assert res_neu["annual_drift_tilt"] == 0.0
    assert 0.85 <= res_ab["vol_multiplier"] <= 1.35
