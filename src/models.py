"""Quantitative financial, impermanent loss, volatility, and risk models for DeFi yield simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365


def _compute_return_metrics(final_value: float, principal: float, days: int) -> tuple[float, float, float]:
    """Compute net profit, ROI percentage (decimal), and annualized return."""
    net_profit = final_value - principal
    roi_pct = (net_profit / principal) if principal > 0 else 0.0
    if days > 0 and final_value > 0 and principal > 0:
        annualized_return = ((final_value / principal) ** (DAYS_PER_YEAR / days)) - 1.0
    else:
        annualized_return = 0.0
    return float(net_profit), float(roi_pct), float(annualized_return)


def apr_to_apy(apr: float, n: int = DAYS_PER_YEAR) -> float:
    """[STANDARD FORMULA] Convert nominal APR to APY with n compounding periods per year."""
    if n <= 0:
        return float(apr)
    return float((1.0 + apr / n) ** n - 1.0)


def simulate_staking_or_lending(
    principal: float,
    apy: float,
    days: int,
    price_ratio: float = 1.0,
    gas_fee: float = 0.0,
) -> dict[str, Any]:
    """[STANDARD FORMULA] Simulate daily compounded staking or lending against passive HODL."""
    if days < 0:
        raise ValueError("days must be non-negative")

    rows: list[dict[str, float | int]] = []
    for t in range(days + 1):
        token_multiplier = (1.0 + apy) ** (t / DAYS_PER_YEAR)
        p_t = 1.0 + (price_ratio - 1.0) * (t / days) if days > 0 else price_ratio
        fee_t = gas_fee if t > 0 else 0.0
        strategy_value_t = principal * p_t * token_multiplier - fee_t
        hodl_value_t = principal * p_t
        rows.append(
            {
                "day": t,
                "strategy_value": float(strategy_value_t),
                "hodl_value": float(hodl_value_t),
            }
        )

    daily_df = pd.DataFrame(rows)
    final_value = float(daily_df["strategy_value"].iloc[-1])
    hodl_final_value = float(daily_df["hodl_value"].iloc[-1])
    yield_only_profit = float(
        principal * price_ratio * (((1.0 + apy) ** (days / DAYS_PER_YEAR)) - 1.0)
    )
    net_profit, roi_pct, annualized_return = _compute_return_metrics(final_value, principal, days)

    return {
        "final_value": final_value,
        "hodl_final_value": hodl_final_value,
        "yield_only_profit": yield_only_profit,
        "net_profit": net_profit,
        "roi_pct": roi_pct,
        "annualized_return": annualized_return,
        "daily_df": daily_df,
    }


def simulate_yield_farming(
    principal: float,
    base_apy: float,
    reward_apr: float,
    days: int,
    base_price_ratio: float = 1.0,
    reward_price_ratio: float = 1.0,
    gas_fee: float = 0.0,
) -> dict[str, Any]:
    """[STANDARD FORMULA + UNCOMPOUNDED REWARD CLAIM ASSUMPTION] Simulate lending plus linear reward tokens."""
    if days < 0:
        raise ValueError("days must be non-negative")

    rows: list[dict[str, float | int]] = []
    for t in range(days + 1):
        p_base_t = 1.0 + (base_price_ratio - 1.0) * (t / days) if days > 0 else base_price_ratio
        p_rew_t = 1.0 + (reward_price_ratio - 1.0) * (t / days) if days > 0 else reward_price_ratio
        base_t = principal * p_base_t * ((1.0 + base_apy) ** (t / DAYS_PER_YEAR))
        reward_t = principal * reward_apr * (t / DAYS_PER_YEAR) * p_rew_t
        fee_t = gas_fee if t > 0 else 0.0
        rows.append(
            {
                "day": t,
                "strategy_value": float(base_t + reward_t - fee_t),
                "hodl_value": float(principal * p_base_t),
            }
        )

    daily_df = pd.DataFrame(rows)
    base_final = principal * base_price_ratio * ((1.0 + base_apy) ** (days / DAYS_PER_YEAR))
    reward_value = principal * reward_apr * (days / DAYS_PER_YEAR) * reward_price_ratio
    final_value = float(base_final + reward_value - gas_fee)
    hodl_final_value = float(principal * base_price_ratio)
    base_yield_usd = float(base_final - hodl_final_value)
    reward_yield_usd = float(reward_value)
    net_profit, roi_pct, annualized_return = _compute_return_metrics(final_value, principal, days)

    return {
        "final_value": final_value,
        "base_yield_usd": base_yield_usd,
        "reward_yield_usd": reward_yield_usd,
        "hodl_final_value": hodl_final_value,
        "net_profit": net_profit,
        "roi_pct": roi_pct,
        "annualized_return": annualized_return,
        "daily_df": daily_df,
    }


def calculate_impermanent_loss(price_ratio: float) -> float:
    """[STANDARD 50/50 AMM FORMULA] Return impermanent loss as a negative decimal for price_ratio > 0."""
    if price_ratio <= 0:
        raise ValueError("price_ratio must be strictly greater than 0")
    return float((2.0 * np.sqrt(price_ratio)) / (1.0 + price_ratio) - 1.0)


def calculate_concentrated_il_approx(
    price_ratio: float,
    range_pct: float = 0.50,
) -> dict[str, Any]:
    """[PROJECT MODELING ASSUMPTION — EDUCATIONAL APPROXIMATION] Approximate Uniswap V3 concentrated IL."""
    if price_ratio <= 0:
        raise ValueError("price_ratio must be strictly greater than 0")
    if range_pct <= 0:
        raise ValueError("range_pct must be strictly greater than 0")

    p_min = max(0.05, 1.0 - range_pct)
    p_max = 1.0 + range_pct
    multiplier = float(1.0 / (1.0 - np.sqrt(p_min / p_max)))
    il_v2 = calculate_impermanent_loss(price_ratio)
    il_v3 = float(max(-0.99, il_v2 * multiplier))

    if p_min <= price_ratio <= p_max:
        in_range = True
        note = (
            f"In range [{p_min:.2f}x, {p_max:.2f}x]: active capital efficiency "
            f"multiplier is {multiplier:.2f}x."
        )
    else:
        in_range = False
        note = (
            f"Out of range [{p_min:.2f}x, {p_max:.2f}x]: position converted 100% to the "
            "underperforming asset and fee accrual stops outside range."
        )

    return {
        "il_v2": il_v2,
        "il_v3": il_v3,
        "multiplier": multiplier,
        "in_range": in_range,
        "note": note,
    }


def simulate_liquidity_pool(
    principal: float,
    fee_apr: float,
    days: int,
    price_ratio: float = 1.0,
    gas_fee: float = 0.0,
    concentrated: bool = False,
    range_pct: float = 0.50,
) -> dict[str, Any]:
    """[STANDARD LP FORMULA + OPTIONAL V3 ASSUMPTION] Simulate 50/50 AMM LP performance vs HODL."""
    if days < 0:
        raise ValueError("days must be non-negative")
    if price_ratio <= 0:
        raise ValueError("price_ratio must be strictly greater than 0")

    hodl_value = float(principal * (1.0 + price_ratio) / 2.0)

    if not concentrated:
        il_pct = calculate_impermanent_loss(price_ratio)
        fees_earned = float(principal * fee_apr * (days / DAYS_PER_YEAR))
        in_range = True
        multiplier = 1.0
        note = "Full-range 50/50 AMM liquidity position."
    else:
        v3 = calculate_concentrated_il_approx(price_ratio, range_pct)
        il_pct = float(v3["il_v3"])
        multiplier = float(v3["multiplier"])
        in_range = bool(v3["in_range"])
        fees_earned = float(
            principal * fee_apr * (multiplier if in_range else 0.5) * (days / DAYS_PER_YEAR)
        )
        note = str(v3["note"])

    lp_value_no_fees = float(hodl_value * (1.0 + il_pct))
    final_value = float(lp_value_no_fees + fees_earned - gas_fee)
    il_usd = float(lp_value_no_fees - hodl_value)
    net_vs_hodl = float(final_value - hodl_value)
    net_profit, roi_pct, annualized_return = _compute_return_metrics(final_value, principal, days)

    rows: list[dict[str, float | int]] = []
    for t in range(days + 1):
        p_t = 1.0 + (price_ratio - 1.0) * (t / days) if days > 0 else price_ratio
        hodl_t = principal * (1.0 + p_t) / 2.0
        if not concentrated:
            il_t = calculate_impermanent_loss(p_t)
        else:
            il_t = calculate_concentrated_il_approx(p_t, range_pct)["il_v3"]
        fees_t = fees_earned * (t / days) if days > 0 else 0.0
        fee_t = gas_fee if t > 0 else 0.0
        strategy_t = hodl_t * (1.0 + il_t) + fees_t - fee_t
        rows.append(
            {
                "day": t,
                "strategy_value": float(strategy_t),
                "hodl_value": float(hodl_t),
            }
        )

    return {
        "final_value": final_value,
        "hodl_final_value": hodl_value,
        "lp_value_no_fees": lp_value_no_fees,
        "fees_earned": fees_earned,
        "il_pct": il_pct,
        "il_usd": il_usd,
        "net_vs_hodl": net_vs_hodl,
        "net_profit": net_profit,
        "roi_pct": roi_pct,
        "annualized_return": annualized_return,
        "concentrated": concentrated,
        "multiplier": multiplier,
        "in_range": in_range,
        "note": note,
        "daily_df": pd.DataFrame(rows),
    }


def calculate_annualized_volatility(price_series: pd.Series) -> float:
    """[STANDARD QUANT FORMULA — 365-DAY CRYPTO CALENDAR] Annualized log-return volatility."""
    if price_series is None or len(price_series) < 2:
        return 0.0
    clean = pd.to_numeric(price_series, errors="coerce").dropna()
    clean = clean[clean > 0]
    if len(clean) < 2:
        return 0.0
    log_ret = np.log(clean / clean.shift(1)).dropna()
    if len(log_ret) < 2:
        return 0.0
    std = log_ret.std(ddof=1)
    if pd.isna(std):
        return 0.0
    return float(std * np.sqrt(DAYS_PER_YEAR))


def calculate_lp_portfolio_volatility(
    series_a: pd.Series,
    series_b: pd.Series,
    w_a: float = 0.5,
    w_b: float = 0.5,
) -> float:
    """[STANDARD QUANT FORMULA — 365-DAY CRYPTO CALENDAR] Two-asset LP portfolio volatility."""
    vol_a = calculate_annualized_volatility(series_a)
    vol_b = calculate_annualized_volatility(series_b)

    clean_a = pd.to_numeric(series_a, errors="coerce").where(lambda s: s > 0)
    clean_b = pd.to_numeric(series_b, errors="coerce").where(lambda s: s > 0)
    log_a = np.log(clean_a / clean_a.shift(1))
    log_b = np.log(clean_b / clean_b.shift(1))
    aligned = pd.concat([log_a, log_b], axis=1).dropna()

    if len(aligned) >= 2 and vol_a > 0 and vol_b > 0:
        corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
        corr_val = 0.0 if pd.isna(corr) else float(corr)
    else:
        corr_val = 0.0

    variance = (
        (w_a**2) * (vol_a**2)
        + (w_b**2) * (vol_b**2)
        + 2.0 * w_a * w_b * corr_val * vol_a * vol_b
    )
    return float(np.sqrt(max(0.0, variance)))


def calculate_sharpe_ratio(
    annual_return: float,
    annual_volatility: float,
    risk_free_rate: float = 0.04,
    min_vol_floor: float = 0.015,
) -> dict[str, Any]:
    """[STANDARD SHARPE FORMULA + 1.5% STABLECOIN VOLATILITY FLOOR ASSUMPTION] Compute Sharpe ratio."""
    raw_vol = float(annual_volatility)
    effective_vol = max(raw_vol, float(min_vol_floor))
    floor_applied = raw_vol < float(min_vol_floor)
    sharpe = (float(annual_return) - float(risk_free_rate)) / effective_vol if effective_vol > 0 else 0.0

    return {
        "sharpe_ratio": float(sharpe),
        "raw_volatility": raw_vol,
        "effective_volatility": float(effective_vol),
        "floor_applied": floor_applied,
        "risk_free_rate": float(risk_free_rate),
    }


def assign_protocol_risk_score(
    protocol: str,
    strategy: str,
    chain: str,
    tvl_usd: float,
) -> dict[str, Any]:
    """[PROJECT MODELING ASSUMPTION — TRANSPARENT HEURISTIC RUBRIC] Score protocol risk from 1 to 10."""
    base_score = 2.0
    breakdown: list[str] = [f"Base protocol score: {base_score:.1f}"]

    if tvl_usd >= 10_000_000_000:
        tvl_adj = 0.0
        tvl_desc = "TVL >= $10B (+0.0: deep liquidity and battle-tested scale)"
    elif tvl_usd >= 2_000_000_000:
        tvl_adj = 0.8
        tvl_desc = "TVL $2B-$10B (+0.8: established liquidity)"
    else:
        tvl_adj = 1.8
        tvl_desc = "TVL < $2B (+1.8: smaller TVL depth)"
    breakdown.append(tvl_desc)

    strat_lower = strategy.lower()
    if "liquidity" in strat_lower or "lp" in strat_lower:
        strat_adj = 3.0
        strat_desc = "Liquidity Pool / IL exposure (+3.0)"
    elif "farming" in strat_lower:
        strat_adj = 1.5
        strat_desc = "Yield Farming with reward token emission risk (+1.5)"
    elif "staking" in strat_lower:
        strat_adj = 1.2
        strat_desc = "Liquid Staking validator & depeg risk (+1.2)"
    else:
        strat_adj = 0.5
        strat_desc = "Lending smart contract & utilization risk (+0.5)"
    breakdown.append(strat_desc)

    chain_lower = chain.lower()
    if "polygon" in chain_lower:
        chain_adj = 0.8
        chain_desc = "Polygon chain (+0.8: bridge/sidechain & USDC.e risk)"
    else:
        chain_adj = 0.0
        chain_desc = "Ethereum Mainnet (+0.0: highest settlement security)"
    breakdown.append(chain_desc)

    raw_score = base_score + tvl_adj + strat_adj + chain_adj
    score = float(min(10.0, max(1.0, raw_score)))

    if score <= 3.5:
        label = "Low Risk"
    elif score <= 6.5:
        label = "Moderate Risk"
    else:
        label = "High Risk"

    return {
        "protocol": protocol,
        "strategy": strategy,
        "chain": chain,
        "tvl_usd": float(tvl_usd),
        "score": round(score, 2),
        "label": label,
        "breakdown": breakdown,
    }


def calculate_max_drawdown(value_series: pd.Series) -> float:
    """[STANDARD QUANT FORMULA] Compute peak-to-trough max drawdown as a negative decimal."""
    if value_series is None or len(value_series) < 2:
        return 0.0
    clean = pd.to_numeric(value_series, errors="coerce").dropna()
    if len(clean) < 2:
        return 0.0

    running_max = clean.cummax()
    valid = running_max > 0
    if not valid.any():
        return 0.0

    drawdowns = (clean[valid] - running_max[valid]) / running_max[valid]
    min_dd = float(drawdowns.min())
    return min_dd if min_dd < 0.0 else 0.0


def _resolve_backtest_asset(strategy_record: dict[str, Any]) -> str:
    """Map a live strategy record to its historical CoinGecko price column."""
    asset_str = str(strategy_record.get("asset", "")).upper()
    if "WBTC" in asset_str or "BTC" in asset_str:
        return "BTC"
    if "ETH" in asset_str or "STETH" in asset_str or "WETH" in asset_str:
        return "ETH"
    return "USDC"


def run_historical_backtest(
    principal: float,
    strategy_record: dict[str, Any],
    historical_prices_df: pd.DataFrame,
    gas_fee: float,
    risk_free_rate: float = 0.04,
    concentrated_v3: bool = False,
    range_pct: float = 0.50,
) -> dict[str, Any]:
    """[STANDARD EMPIRICAL BACKTEST + CONSTANT CURRENT RATE ASSUMPTION] Replay 180-day market path."""
    if principal <= 0:
        raise ValueError("principal must be strictly greater than 0")
    if historical_prices_df is None or historical_prices_df.empty:
        raise ValueError("historical_prices_df must contain historical price rows")
    if "BTC" not in historical_prices_df.columns:
        raise ValueError("historical_prices_df must contain 'BTC' column")

    asset_symbol = _resolve_backtest_asset(strategy_record)
    if asset_symbol not in historical_prices_df.columns:
        raise ValueError(f"historical_prices_df must contain '{asset_symbol}' column")

    df_sorted = historical_prices_df.sort_index()
    cols_needed = [asset_symbol] if asset_symbol == "BTC" else [asset_symbol, "BTC"]
    if "COMP" in df_sorted.columns and "COMP" not in cols_needed:
        cols_needed.append("COMP")

    valid_df = df_sorted[cols_needed].apply(pd.to_numeric, errors="coerce").dropna(
        subset=[asset_symbol, "BTC"]
    )
    valid_df = valid_df[(valid_df[asset_symbol] > 0) & (valid_df["BTC"] > 0)]
    if len(valid_df) < 2:
        raise ValueError("Need at least 2 valid historical price rows for backtesting")

    dates = valid_df.index
    asset_prices = valid_df[asset_symbol].astype(float).to_numpy()
    btc_prices = valid_df["BTC"].astype(float).to_numpy()
    p0 = float(asset_prices[0])
    btc0 = float(btc_prices[0])

    has_comp = "COMP" in valid_df.columns and valid_df["COMP"].notna().all() and (valid_df["COMP"] > 0).all()
    if has_comp:
        comp_prices = valid_df["COMP"].astype(float).to_numpy()
        comp0 = float(comp_prices[0])
    else:
        comp_prices = None
        comp0 = 1.0

    strategy_lower = str(strategy_record.get("strategy", "")).lower()
    is_lp = "liquidity" in strategy_lower or "lp" in strategy_lower
    is_farming = "farming" in strategy_lower

    apy = float(strategy_record.get("apy", 0.0))
    base_apy = float(strategy_record.get("base_apy", apy))
    reward_apr = float(strategy_record.get("comp_reward_apr", strategy_record.get("reward_apr", 0.0)))
    fee_apr = float(strategy_record.get("fee_apr", apy))

    if isinstance(dates, pd.DatetimeIndex):
        elapsed_days = ((dates - dates[0]).total_seconds() / 86_400.0).to_numpy()
    else:
        elapsed_days = np.arange(len(valid_df), dtype=float)

    strategy_values: list[float] = []
    gross_strategy_values: list[float] = []
    hodl_values: list[float] = []
    btc_values: list[float] = []

    cum_lp_fees = 0.0
    for idx in range(len(valid_df)):
        t_days = float(elapsed_days[idx])
        dt_days = float(elapsed_days[idx] - elapsed_days[idx - 1]) if idx > 0 else 0.0
        p_ratio = float(asset_prices[idx] / p0)
        btc_ratio = float(btc_prices[idx] / btc0)
        fee_t = float(gas_fee) if idx >= 1 else 0.0

        btc_val = float(principal * btc_ratio)

        if is_lp:
            hodl_val = float(principal * (0.5 * p_ratio + 0.5))
            if not concentrated_v3:
                il_t = calculate_impermanent_loss(p_ratio)
                cum_lp_fees += float(principal * fee_apr * (dt_days / DAYS_PER_YEAR))
            else:
                v3 = calculate_concentrated_il_approx(p_ratio, range_pct)
                il_t = float(v3["il_v3"])
                multiplier = float(v3["multiplier"])
                in_range = bool(v3["in_range"])
                cum_lp_fees += float(
                    principal * fee_apr * (multiplier if in_range else 0.5) * (dt_days / DAYS_PER_YEAR)
                )
            gross_val = float(hodl_val * (1.0 + il_t) + cum_lp_fees)
        elif is_farming:
            hodl_val = float(principal * p_ratio)
            comp_ratio = float(comp_prices[idx] / comp0) if comp_prices is not None else 1.0
            base_val = float(principal * p_ratio * ((1.0 + base_apy) ** (t_days / DAYS_PER_YEAR)))
            reward_val = float(principal * reward_apr * (t_days / DAYS_PER_YEAR) * comp_ratio)
            gross_val = base_val + reward_val
        else:
            hodl_val = float(principal * p_ratio)
            gross_val = float(principal * p_ratio * ((1.0 + apy) ** (t_days / DAYS_PER_YEAR)))

        strat_val = float(gross_val - fee_t)
        gross_strategy_values.append(gross_val)
        strategy_values.append(strat_val)
        hodl_values.append(hodl_val)
        btc_values.append(btc_val)

    daily_df = pd.DataFrame(
        {
            "strategy_value": strategy_values,
            "hodl_value": hodl_values,
            "btc_benchmark_value": btc_values,
        },
        index=dates,
    )
    daily_df.index.name = "date"

    running_max = daily_df["strategy_value"].cummax()
    daily_df["drawdown_pct"] = np.where(
        running_max > 0,
        (daily_df["strategy_value"] - running_max) / running_max,
        0.0,
    )

    final_value = float(daily_df["strategy_value"].iloc[-1])
    hodl_final_value = float(daily_df["hodl_value"].iloc[-1])
    btc_final_value = float(daily_df["btc_benchmark_value"].iloc[-1])
    horizon_days = max(1, int(round(float(elapsed_days[-1]))))
    _, total_return_pct, annualized_return_pct = _compute_return_metrics(
        final_value, principal, horizon_days
    )
    max_drawdown_pct = calculate_max_drawdown(daily_df["strategy_value"])

    gross_series = pd.Series(gross_strategy_values, index=dates)
    realized_volatility = calculate_annualized_volatility(gross_series)
    sharpe_info = calculate_sharpe_ratio(
        annual_return=annualized_return_pct,
        annual_volatility=realized_volatility,
        risk_free_rate=risk_free_rate,
        min_vol_floor=0.015,
    )

    start_date = (
        str(pd.Timestamp(dates[0]).date()) if isinstance(dates, pd.DatetimeIndex) else str(dates[0])
    )
    end_date = (
        str(pd.Timestamp(dates[-1]).date()) if isinstance(dates, pd.DatetimeIndex) else str(dates[-1])
    )

    return {
        "asset_symbol": asset_symbol,
        "final_value": final_value,
        "hodl_final_value": hodl_final_value,
        "btc_final_value": btc_final_value,
        "total_return_pct": total_return_pct,
        "annualized_return_pct": annualized_return_pct,
        "max_drawdown_pct": max_drawdown_pct,
        "realized_volatility": realized_volatility,
        "realized_sharpe": float(sharpe_info["sharpe_ratio"]),
        "sharpe_floor_applied": bool(sharpe_info["floor_applied"]),
        "vs_hodl_usd": float(final_value - hodl_final_value),
        "vs_btc_usd": float(final_value - btc_final_value),
        "start_date": start_date,
        "end_date": end_date,
        "daily_df": daily_df,
    }


CANONICAL_STRATEGY_LABELS: dict[tuple[str, str, str], str] = {
    ("Lido", "Ethereum", "ETH (stETH)"): "Lido — Ethereum — ETH Liquid Staking (stETH)",
    ("Aave V3", "Ethereum", "USDC"): "Aave V3 — Ethereum — USDC Lending",
    ("Aave V3", "Ethereum", "WETH"): "Aave V3 — Ethereum — WETH Lending",
    ("Aave V3", "Ethereum", "WBTC (Wrapped BTC)"): "Aave V3 — Ethereum — WBTC (Wrapped BTC) Lending",
    ("Aave V3", "Polygon", "USDC (Native)"): "Aave V3 — Polygon — Native USDC Lending",
    ("Aave V3", "Polygon", "WETH"): "Aave V3 — Polygon — WETH Lending",
    ("Compound V3", "Ethereum", "USDC"): "Compound V3 — Ethereum — USDC Lending + COMP Farming",
    ("Uniswap V3", "Ethereum", "WETH / USDC (0.05%)"): "Uniswap V3 — Ethereum — WETH / USDC (0.05% LP)",
    ("Uniswap V3", "Ethereum", "WBTC / USDC (0.30%)"): "Uniswap V3 — Ethereum — WBTC / USDC (0.30% LP)",
    ("Uniswap V3", "Polygon", "WETH / USDC.e (0.05%)"): "Uniswap V3 — Polygon — WETH / USDC.e (0.05% LP)",
}


def _index_strategy_records(strategy_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index strategy records by explicit label, canonical label, and tuple keys."""
    lookup: dict[str, dict[str, Any]] = {}
    for rec in strategy_records:
        explicit_label = rec.get("label")
        if isinstance(explicit_label, str) and explicit_label:
            lookup[explicit_label] = rec
        proto = str(rec.get("protocol", ""))
        chain = str(rec.get("chain", ""))
        asset = str(rec.get("asset", ""))
        canonical = CANONICAL_STRATEGY_LABELS.get((proto, chain, asset))
        if canonical:
            lookup[canonical] = rec
        lookup[f"{proto} — {chain} — {asset}"] = rec
        lookup[f"{proto} ({chain} - {asset})"] = rec
    return lookup


def _is_stablecoin_strategy(record: dict[str, Any]) -> bool:
    """Return True if a strategy record represents a stablecoin-only deposit."""
    asset_upper = str(record.get("asset", "")).upper()
    return (
        "USDC" in asset_upper
        and "WETH" not in asset_upper
        and "WBTC" not in asset_upper
        and "ETH" not in asset_upper
        and "BTC" not in asset_upper
    )


def _build_asset_log_returns(historical_prices_df: pd.DataFrame) -> pd.DataFrame:
    """Construct aligned daily log-return series for BTC, ETH, USDC, and 50/50 LP blends."""
    required = ("BTC", "ETH", "USDC")
    for col in required:
        if col not in historical_prices_df.columns:
            raise ValueError(f"historical_prices_df must contain '{col}' column")

    clean = (
        historical_prices_df[["BTC", "ETH", "USDC"]]
        .sort_index()
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
    )
    clean = clean[(clean["BTC"] > 0) & (clean["ETH"] > 0) & (clean["USDC"] > 0)]
    if len(clean) < 3:
        raise ValueError("Need at least 3 valid historical price rows for MPT covariance")

    r_btc = np.log(clean["BTC"] / clean["BTC"].shift(1))
    r_eth = np.log(clean["ETH"] / clean["ETH"].shift(1))
    r_usdc = np.log(clean["USDC"] / clean["USDC"].shift(1))

    ret_df = pd.DataFrame(
        {
            "BTC": r_btc,
            "ETH": r_eth,
            "USDC": r_usdc,
            "ETH/USDC 50-50 LP": 0.5 * r_eth + 0.5 * r_usdc,
            "WBTC/USDC 50-50 LP": 0.5 * r_btc + 0.5 * r_usdc,
        },
        index=clean.index,
    ).dropna()

    if len(ret_df) < 2:
        raise ValueError("Need at least 2 daily return observations for MPT covariance")
    return ret_df


def _resolve_strategy_return_key(record: dict[str, Any]) -> str:
    """Map a strategy record to its daily log-return column name."""
    strategy_lower = str(record.get("strategy", "")).lower()
    asset_upper = str(record.get("asset", "")).upper()
    is_lp = "liquidity" in strategy_lower or "lp" in strategy_lower

    if is_lp:
        if "WBTC" in asset_upper or "BTC" in asset_upper:
            return "WBTC/USDC 50-50 LP"
        return "ETH/USDC 50-50 LP"
    if "WBTC" in asset_upper or "BTC" in asset_upper:
        return "BTC"
    if "ETH" in asset_upper or "STETH" in asset_upper or "WETH" in asset_upper:
        return "ETH"
    return "USDC"


def simulate_portfolio_allocation(
    weights: dict[str, float],
    principal: float,
    days: int,
    strategy_records: list[dict[str, Any]],
    historical_prices_df: pd.DataFrame,
    price_change_pct: float = 0.0,
    comp_change_pct: float = 0.0,
    risk_free_rate: float = 0.04,
    eth_gas: float = 15.0,
    poly_gas: float = 0.10,
) -> dict[str, Any]:
    """[STANDARD MARKOWITZ MPT FORMULA + PROJECT MODELING ASSUMPTIONS] Simulate multi-strategy portfolio."""
    if principal <= 0:
        raise ValueError("principal must be strictly greater than 0")
    if days < 0:
        raise ValueError("days must be non-negative")

    active_raw = {lbl: float(w) for lbl, w in weights.items() if float(w) > 0.0}
    total_weight = sum(active_raw.values())
    if not active_raw or total_weight <= 0.0:
        raise ValueError("weights must include at least one strategy with positive weight")

    norm_weights = {lbl: w / total_weight for lbl, w in active_raw.items()}
    record_lookup = _index_strategy_records(strategy_records)

    base_returns_df = _build_asset_log_returns(historical_prices_df)
    corr_df = base_returns_df.corr()

    labels_order = list(norm_weights.keys())
    holding_rows: list[dict[str, Any]] = []
    strategy_ret_cols: dict[str, pd.Series] = {}
    is_stable_flags: list[bool] = []

    portfolio_final_value = 0.0
    blended_apy = 0.0
    weighted_risk_score = 0.0
    portfolio_backtest_series: pd.Series | None = None

    for idx, label in enumerate(labels_order):
        if label not in record_lookup:
            raise KeyError(f"Strategy record not found for label: {label}")
        rec = record_lookup[label]
        w_i = norm_weights[label]
        slice_principal = float(principal * w_i)
        chain = str(rec.get("chain", "Ethereum"))
        gas_i = float(eth_gas) if chain == "Ethereum" else float(poly_gas)

        strategy_lower = str(rec.get("strategy", "")).lower()
        is_lp = "liquidity" in strategy_lower or "lp" in strategy_lower
        is_farming = "farming" in strategy_lower
        is_stable = _is_stablecoin_strategy(rec)
        is_stable_flags.append(is_stable)

        price_ratio_i = 1.0 if is_stable else 1.0 + (float(price_change_pct) / 100.0)
        comp_ratio_i = 1.0 + (float(comp_change_pct) / 100.0)

        if is_lp:
            rate_i = float(rec.get("fee_apr", rec.get("apy", 0.0)))
            sim_i = simulate_liquidity_pool(
                principal=slice_principal,
                fee_apr=rate_i,
                days=days,
                price_ratio=price_ratio_i,
                gas_fee=gas_i,
            )
        elif is_farming:
            base_apy_i = float(rec.get("base_apy", rec.get("apy", 0.0)))
            reward_apr_i = float(rec.get("comp_reward_apr", rec.get("reward_apr", 0.0)))
            rate_i = float(rec.get("total_apy", rec.get("apy", base_apy_i)))
            sim_i = simulate_yield_farming(
                principal=slice_principal,
                base_apy=base_apy_i,
                reward_apr=reward_apr_i,
                days=days,
                base_price_ratio=1.0,
                reward_price_ratio=comp_ratio_i,
                gas_fee=gas_i,
            )
        else:
            rate_i = float(rec.get("apy", 0.0))
            sim_i = simulate_staking_or_lending(
                principal=slice_principal,
                apy=rate_i,
                days=days,
                price_ratio=price_ratio_i,
                gas_fee=gas_i,
            )

        tvl_usd = float(rec.get("protocol_tvl_usd") or 0.0)
        risk_i = float(
            assign_protocol_risk_score(
                protocol=str(rec.get("protocol", "")),
                strategy=str(rec.get("strategy", "")),
                chain=chain,
                tvl_usd=tvl_usd,
            )["score"]
        )

        portfolio_final_value += float(sim_i["final_value"])
        blended_apy += w_i * rate_i
        weighted_risk_score += w_i * risk_i

        ret_key = _resolve_strategy_return_key(rec)
        strategy_ret_cols[f"s_{idx}"] = base_returns_df[ret_key]

        bt_i = run_historical_backtest(
            principal=slice_principal,
            strategy_record=rec,
            historical_prices_df=historical_prices_df,
            gas_fee=gas_i,
            risk_free_rate=risk_free_rate,
        )
        slice_series = bt_i["daily_df"]["strategy_value"]
        if portfolio_backtest_series is None:
            portfolio_backtest_series = slice_series.copy()
        else:
            portfolio_backtest_series = portfolio_backtest_series.add(slice_series, fill_value=0.0)

        standalone_raw_vol = float(base_returns_df[ret_key].std(ddof=1) * np.sqrt(DAYS_PER_YEAR))
        standalone_vol = max(standalone_raw_vol, 0.015) if is_stable else standalone_raw_vol

        holding_rows.append(
            {
                "Strategy": label,
                "Protocol": str(rec.get("protocol", "")),
                "Chain": chain,
                "Asset": str(rec.get("asset", "")),
                "Weight": w_i,
                "Weight (%)": round(w_i * 100.0, 2),
                "Allocation (USD)": round(slice_principal, 2),
                "Live Rate (%)": round(rate_i * 100.0, 2),
                "Projected Final (USD)": round(float(sim_i["final_value"]), 2),
                "Standalone Vol (%)": round(standalone_vol * 100.0, 2),
                "Risk Score (1-10)": round(risk_i, 1),
            }
        )

    portfolio_net_profit, portfolio_roi_pct, portfolio_annualized_return = _compute_return_metrics(
        portfolio_final_value, principal, days
    )

    strat_ret_df = pd.DataFrame(strategy_ret_cols)
    cov_annual = strat_ret_df.cov(ddof=1).to_numpy(dtype=float) * DAYS_PER_YEAR
    for idx, is_stable in enumerate(is_stable_flags):
        if is_stable:
            cov_annual[idx, idx] = max(cov_annual[idx, idx], 0.015**2)

    w_vec = np.array([norm_weights[lbl] for lbl in labels_order], dtype=float)
    standalone_vols = np.sqrt(np.maximum(0.0, np.diag(cov_annual)))
    weighted_avg_standalone_vol = float(np.sum(w_vec * standalone_vols))

    portfolio_variance = max(0.0, float(w_vec @ cov_annual @ w_vec))
    portfolio_volatility = float(np.sqrt(portfolio_variance))
    diversification_benefit = float(max(0.0, weighted_avg_standalone_vol - portfolio_volatility))
    portfolio_sharpe = float(
        (portfolio_annualized_return - float(risk_free_rate)) / max(portfolio_volatility, 0.015)
    )

    assert portfolio_backtest_series is not None
    clean_prices = (
        historical_prices_df[["BTC", "ETH"]]
        .sort_index()
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
    )
    bt_index = portfolio_backtest_series.index
    btc_aligned = clean_prices["BTC"].reindex(bt_index).ffill().bfill()
    eth_aligned = clean_prices["ETH"].reindex(bt_index).ffill().bfill()

    portfolio_daily_df = pd.DataFrame(
        {
            "portfolio_value": portfolio_backtest_series.astype(float),
            "btc_hodl_value": (principal * (btc_aligned / float(btc_aligned.iloc[0]))).astype(float),
            "eth_hodl_value": (principal * (eth_aligned / float(eth_aligned.iloc[0]))).astype(float),
        },
        index=bt_index,
    )
    portfolio_daily_df.index.name = "date"

    portfolio_max_drawdown = calculate_max_drawdown(portfolio_daily_df["portfolio_value"])
    btc_max_drawdown = calculate_max_drawdown(portfolio_daily_df["btc_hodl_value"])
    eth_max_drawdown = calculate_max_drawdown(portfolio_daily_df["eth_hodl_value"])

    return {
        "normalized_weights": norm_weights,
        "portfolio_final_value": float(portfolio_final_value),
        "portfolio_net_profit": float(portfolio_net_profit),
        "portfolio_roi_pct": float(portfolio_roi_pct),
        "portfolio_annualized_return": float(portfolio_annualized_return),
        "blended_apy": float(blended_apy),
        "weighted_risk_score": float(weighted_risk_score),
        "covariance_matrix": cov_annual,
        "portfolio_volatility": portfolio_volatility,
        "weighted_avg_standalone_vol": weighted_avg_standalone_vol,
        "diversification_benefit": diversification_benefit,
        "portfolio_sharpe": portfolio_sharpe,
        "portfolio_max_drawdown": float(portfolio_max_drawdown),
        "btc_max_drawdown": float(btc_max_drawdown),
        "eth_max_drawdown": float(eth_max_drawdown),
        "portfolio_daily_df": portfolio_daily_df,
        "corr_df": corr_df,
        "holdings_df": pd.DataFrame(holding_rows),
    }
