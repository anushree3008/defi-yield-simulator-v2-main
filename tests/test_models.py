"""Unit tests verifying mathematical formulas and assumptions in src/models.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import (
    apr_to_apy,
    assign_protocol_risk_score,
    calculate_annualized_volatility,
    calculate_impermanent_loss,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    run_historical_backtest,
    simulate_liquidity_pool,
    simulate_portfolio_allocation,
    simulate_staking_or_lending,
    simulate_yield_farming,
)


def test_apr_to_apy() -> None:
    """Verify 10% APR compounded daily (n=365) equals ~10.5156% APY."""
    apy = apr_to_apy(0.10, n=365)
    assert apy == pytest.approx(0.105156, abs=0.0002)
    assert apr_to_apy(0.10, n=0) == 0.10


def test_impermanent_loss_doubles() -> None:
    """Verify 2.0x relative price move produces ~ -5.7191% impermanent loss."""
    assert calculate_impermanent_loss(2.0) == pytest.approx(-0.057191, abs=0.0001)


def test_impermanent_loss_halves() -> None:
    """Verify 0.5x relative price move also produces ~ -5.7191% impermanent loss."""
    assert calculate_impermanent_loss(0.5) == pytest.approx(-0.057191, abs=0.0001)


def test_impermanent_loss_no_change() -> None:
    """Verify unchanged relative price (1.0x) produces exactly 0.0% impermanent loss."""
    assert calculate_impermanent_loss(1.0) == 0.0


def test_staking_and_gas_erosion() -> None:
    """Verify $1,000 at 4% APY over 365 days with $15 gas yields $1,025 and 2.5% ROI."""
    result = simulate_staking_or_lending(
        principal=1000.0,
        apy=0.04,
        days=365,
        price_ratio=1.0,
        gas_fee=15.0,
    )
    assert result["final_value"] == pytest.approx(1025.0, abs=1e-9)
    assert result["roi_pct"] == pytest.approx(0.025, abs=1e-9)
    assert result["net_profit"] == pytest.approx(25.0, abs=1e-9)


def test_yield_farming_reward_sensitivity() -> None:
    """Verify reward-token price drop from 1.0x to 0.5x reduces Compound V3 farming profit."""
    base_case = simulate_yield_farming(
        principal=10000.0,
        base_apy=0.02,
        reward_apr=0.04,
        days=365,
        base_price_ratio=1.0,
        reward_price_ratio=1.0,
        gas_fee=10.0,
    )
    halved_reward_case = simulate_yield_farming(
        principal=10000.0,
        base_apy=0.02,
        reward_apr=0.04,
        days=365,
        base_price_ratio=1.0,
        reward_price_ratio=0.5,
        gas_fee=10.0,
    )
    assert base_case["reward_yield_usd"] == pytest.approx(400.0, abs=1e-9)
    assert halved_reward_case["reward_yield_usd"] == pytest.approx(200.0, abs=1e-9)
    assert halved_reward_case["net_profit"] == pytest.approx(
        base_case["net_profit"] - 200.0, abs=1e-9
    )


def test_lp_fees_vs_il() -> None:
    """Verify LP underperforms HODL by ~5.72% at 0% fees and beats HODL with high fees."""
    lp_zero_fees = simulate_liquidity_pool(
        principal=1000.0,
        fee_apr=0.0,
        days=365,
        price_ratio=2.0,
        gas_fee=0.0,
        concentrated=False,
    )
    relative_diff = (
        lp_zero_fees["final_value"] - lp_zero_fees["hodl_final_value"]
    ) / lp_zero_fees["hodl_final_value"]
    assert relative_diff == pytest.approx(-0.057191, abs=0.0001)
    assert lp_zero_fees["net_vs_hodl"] < 0

    lp_high_fees = simulate_liquidity_pool(
        principal=1000.0,
        fee_apr=0.15,
        days=365,
        price_ratio=2.0,
        gas_fee=0.0,
        concentrated=False,
    )
    assert lp_high_fees["net_vs_hodl"] > 0
    assert lp_high_fees["final_value"] > lp_high_fees["hodl_final_value"]


def test_volatility_constant_series() -> None:
    """Verify flat stablecoin prices give 0.0 volatility and trigger the 1.5% Sharpe floor."""
    flat_prices = pd.Series([1.0] * 30)
    vol = calculate_annualized_volatility(flat_prices)
    assert vol == 0.0

    sharpe_info = calculate_sharpe_ratio(
        annual_return=0.05,
        annual_volatility=vol,
        risk_free_rate=0.04,
        min_vol_floor=0.015,
    )
    assert sharpe_info["raw_volatility"] == 0.0
    assert sharpe_info["floor_applied"] is True
    assert sharpe_info["effective_volatility"] == pytest.approx(0.015, abs=1e-12)
    assert sharpe_info["sharpe_ratio"] == pytest.approx((0.05 - 0.04) / 0.015, rel=1e-9)


def test_protocol_risk_score_ordering() -> None:
    """Verify Uniswap V3 Polygon LP scores higher risk than Aave V3 Ethereum USDC Lending."""
    aave_eth = assign_protocol_risk_score(
        protocol="Aave V3",
        strategy="Lending",
        chain="Ethereum",
        tvl_usd=13_758_597_292.0,
    )
    uni_poly = assign_protocol_risk_score(
        protocol="Uniswap V3",
        strategy="Liquidity Pool (LP)",
        chain="Polygon",
        tvl_usd=2_603_278_573.0,
    )
    assert uni_poly["score"] > aave_eth["score"]


def test_calculate_max_drawdown() -> None:
    """Verify peak-to-trough drawdown (100 -> 120 -> 90 = -25.0%) and constant/empty safety."""
    assert calculate_max_drawdown(pd.Series([100.0, 120.0, 90.0])) == pytest.approx(-0.25, abs=1e-9)
    assert calculate_max_drawdown(pd.Series([100.0, 100.0, 100.0])) == 0.0
    assert calculate_max_drawdown(pd.Series([100.0, 110.0, 130.0])) == 0.0
    assert calculate_max_drawdown(pd.Series([], dtype=float)) == 0.0


def test_run_historical_backtest_lending_and_lp() -> None:
    """Verify run_historical_backtest outputs across WBTC lending, USDC lending, and LP."""
    dates = pd.date_range("2026-06-16", periods=6, freq="D", tz="UTC")
    prices_df = pd.DataFrame(
        {
            "BTC": [50000.0, 52000.0, 48000.0, 51000.0, 55000.0, 54000.0],
            "ETH": [2000.0, 2100.0, 1900.0, 2050.0, 2200.0, 2150.0],
            "USDC": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "COMP": [12.0, 12.5, 11.5, 12.0, 13.0, 12.8],
        },
        index=dates,
    )

    wbtc_record = {
        "protocol": "Aave V3",
        "chain": "Ethereum",
        "strategy": "Lending",
        "asset": "WBTC (Wrapped BTC)",
        "apy": 0.02,
    }
    bt_wbtc = run_historical_backtest(
        principal=1000.0,
        strategy_record=wbtc_record,
        historical_prices_df=prices_df,
        gas_fee=15.0,
    )
    assert bt_wbtc["asset_symbol"] == "BTC"
    assert len(bt_wbtc["daily_df"]) == len(dates)
    assert list(bt_wbtc["daily_df"].columns) == [
        "strategy_value",
        "hodl_value",
        "btc_benchmark_value",
        "drawdown_pct",
    ]
    assert bt_wbtc["final_value"] > 0.0
    assert bt_wbtc["btc_final_value"] == pytest.approx(1000.0 * (54000.0 / 50000.0), rel=1e-9)
    assert bt_wbtc["max_drawdown_pct"] <= 0.0
    assert (bt_wbtc["daily_df"]["drawdown_pct"] <= 0.0).all()

    usdc_record = {
        "protocol": "Aave V3",
        "chain": "Ethereum",
        "strategy": "Lending",
        "asset": "USDC",
        "apy": 0.05,
    }
    bt_usdc = run_historical_backtest(
        principal=1000.0,
        strategy_record=usdc_record,
        historical_prices_df=prices_df,
        gas_fee=0.0,
        risk_free_rate=0.04,
    )
    assert bt_usdc["asset_symbol"] == "USDC"
    assert bt_usdc["sharpe_floor_applied"] is True
    assert bt_usdc["max_drawdown_pct"] == 0.0

    lp_record = {
        "protocol": "Uniswap V3",
        "chain": "Ethereum",
        "strategy": "Liquidity Pool (LP)",
        "asset": "WETH / USDC (0.05%)",
        "fee_apr": 0.10,
        "apy": 0.10,
    }
    bt_lp = run_historical_backtest(
        principal=1000.0,
        strategy_record=lp_record,
        historical_prices_df=prices_df,
        gas_fee=15.0,
        concentrated_v3=True,
        range_pct=0.50,
    )
    assert bt_lp["asset_symbol"] == "ETH"
    assert len(bt_lp["daily_df"]) == len(dates)
    assert bt_lp["final_value"] > 0.0
    assert bt_lp["max_drawdown_pct"] <= 0.0


def test_simulate_portfolio_allocation_mpt_and_archetypes() -> None:
    """Verify Markowitz diversification inequality, Sharpe, Max DD, and all 3 investor archetypes."""
    dates = pd.date_range("2026-06-16", periods=30, freq="D", tz="UTC")
    # Create negatively/imperfectly correlated BTC and ETH swings + steady USDC for diversification test.
    btc_vals = [50000.0 * (1.0 + 0.02 * ((-1) ** i) + 0.002 * i) for i in range(30)]
    eth_vals = [2000.0 * (1.0 - 0.015 * ((-1) ** i) + 0.003 * (i % 5)) for i in range(30)]
    prices_df = pd.DataFrame(
        {
            "BTC": btc_vals,
            "ETH": eth_vals,
            "USDC": [1.0] * 30,
            "COMP": [12.0] * 30,
        },
        index=dates,
    )

    strategy_records = [
        {
            "protocol": "Lido",
            "chain": "Ethereum",
            "strategy": "Liquid Staking",
            "asset": "ETH (stETH)",
            "apy": 0.025,
            "protocol_tvl_usd": 14_000_000_000.0,
        },
        {
            "protocol": "Aave V3",
            "chain": "Ethereum",
            "strategy": "Lending",
            "asset": "USDC",
            "apy": 0.033,
            "protocol_tvl_usd": 13_700_000_000.0,
        },
        {
            "protocol": "Aave V3",
            "chain": "Polygon",
            "strategy": "Lending",
            "asset": "USDC (Native)",
            "apy": 0.022,
            "protocol_tvl_usd": 13_700_000_000.0,
        },
        {
            "protocol": "Uniswap V3",
            "chain": "Ethereum",
            "strategy": "Liquidity Pool (LP)",
            "asset": "WETH / USDC (0.05%)",
            "fee_apr": 0.075,
            "apy": 0.075,
            "protocol_tvl_usd": 2_600_000_000.0,
        },
        {
            "protocol": "Uniswap V3",
            "chain": "Ethereum",
            "strategy": "Liquidity Pool (LP)",
            "asset": "WBTC / USDC (0.30%)",
            "fee_apr": 0.103,
            "apy": 0.103,
            "protocol_tvl_usd": 2_600_000_000.0,
        },
    ]

    archetypes = [
        {
            "Aave V3 — Polygon — Native USDC Lending": 0.60,
            "Aave V3 — Ethereum — USDC Lending": 0.25,
            "Lido — Ethereum — ETH Liquid Staking (stETH)": 0.15,
        },
        {
            "Aave V3 — Polygon — Native USDC Lending": 0.35,
            "Lido — Ethereum — ETH Liquid Staking (stETH)": 0.25,
            "Uniswap V3 — Ethereum — WETH / USDC (0.05% LP)": 0.20,
            "Uniswap V3 — Ethereum — WBTC / USDC (0.30% LP)": 0.20,
        },
        {
            "Uniswap V3 — Ethereum — WBTC / USDC (0.30% LP)": 0.35,
            "Uniswap V3 — Ethereum — WETH / USDC (0.05% LP)": 0.35,
            "Lido — Ethereum — ETH Liquid Staking (stETH)": 0.30,
        },
    ]

    for weights in archetypes:
        mpt = simulate_portfolio_allocation(
            weights=weights,
            principal=10_000.0,
            days=180,
            strategy_records=strategy_records,
            historical_prices_df=prices_df,
            risk_free_rate=0.04,
        )
        assert mpt["portfolio_volatility"] <= mpt["weighted_avg_standalone_vol"] + 1e-9
        assert mpt["diversification_benefit"] >= 0.0
        assert mpt["portfolio_max_drawdown"] <= 0.0
        assert isinstance(mpt["portfolio_sharpe"], float)
        assert list(mpt["corr_df"].columns) == [
            "BTC",
            "ETH",
            "USDC",
            "ETH/USDC 50-50 LP",
            "WBTC/USDC 50-50 LP",
        ]
        assert len(mpt["portfolio_daily_df"]) == len(dates)
        assert mpt["holdings_df"]["Weight"].sum() == pytest.approx(1.0, abs=1e-9)
