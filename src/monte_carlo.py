"""Quantitative Monte Carlo VaR/CVaR simulation engine with EWMA and news stress overlay."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models import DAYS_PER_YEAR, _resolve_backtest_asset, calculate_annualized_volatility

EWMA_LAMBDA = 0.94


def _extract_log_returns(price_series: pd.Series) -> pd.Series:
    """Return clean daily log returns from a positive price series."""
    clean = pd.to_numeric(price_series, errors="coerce").dropna()
    clean = clean[clean > 0]
    if len(clean) < 3:
        raise ValueError("Need at least 3 positive price points for Monte Carlo calibration.")
    log_ret = np.log(clean / clean.shift(1)).dropna()
    if len(log_ret) < 2:
        raise ValueError("Need at least 2 daily log-return points for Monte Carlo calibration.")
    return log_ret


def calculate_ewma_volatility(price_series: pd.Series, lam: float = EWMA_LAMBDA) -> float:
    """[RISKMETRICS EWMA VOLATILITY] Compute recency-weighted annualized log-return volatility."""
    log_ret = _extract_log_returns(price_series)
    var = float(log_ret.var(ddof=1))
    for ret in log_ret.to_numpy(dtype=float):
        var = lam * var + (1.0 - lam) * (ret**2)
    return float(np.sqrt(max(0.0, var) * DAYS_PER_YEAR))


def compute_news_stress_params(
    sentiment_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """[BEHAVIORAL VOLATILITY OVERLAY] Compute deterministic stress multiplier from VADER news."""
    vol_multiplier = 1.0
    annual_drift_tilt = 0.0
    reasons: list[str] = []

    if sentiment_summary:
        risk_alerts = sentiment_summary.get("risk_alerts") or []
        overall_score = float(sentiment_summary.get("overall_score", 0.0))

        if len(risk_alerts) > 0:
            vol_multiplier += 0.15
            reasons.append("Exploit/Risk Alert Active (+15% Vol)")

        if overall_score <= -0.05:
            vol_multiplier += 0.10
            annual_drift_tilt += overall_score * 0.25
            reasons.append("Bearish Regime (+10% Vol)")
        elif overall_score >= 0.05:
            vol_multiplier -= 0.05
            annual_drift_tilt += overall_score * 0.15
            reasons.append("Bullish Regime (-5% Vol)")

    vol_multiplier = float(np.clip(vol_multiplier, 0.85, 1.35))
    annual_drift_tilt = float(np.clip(annual_drift_tilt, -0.15, 0.10))

    pct_adj = (vol_multiplier - 1.0) * 100.0
    if reasons:
        summary_text = f"Live News Stress: {pct_adj:+.0f}% Vol ({', '.join(reasons)})"
    else:
        summary_text = "Live News Stress: 0% Vol (Neutral News Regime)"

    return {
        "vol_multiplier": vol_multiplier,
        "annual_drift_tilt": annual_drift_tilt,
        "reasons": reasons,
        "summary_text": summary_text,
    }


def run_monte_carlo_simulation(
    principal: float,
    days: int,
    strategy_record: dict[str, Any],
    prices_df: pd.DataFrame,
    gas_fee: float = 15.0,
    n_sims: int = 1000,
    vol_model: str = "EWMA (λ=0.94)",
    shock_dist: str = "Historical Bootstrap (Fat Tails)",
    drift_mode: str = "Neutral (0% Drift)",
    news_stress_enabled: bool = False,
    sentiment_summary: dict[str, Any] | None = None,
    concentrated: bool = False,
    range_pct: float = 0.50,
    seed: int = 42,
) -> dict[str, Any]:
    """Run DeFi strategy-aware Monte Carlo path simulation with VaR/CVaR and HODL benchmark."""
    if principal <= 0:
        raise ValueError("principal must be strictly greater than 0")
    if days <= 0:
        raise ValueError("days must be strictly greater than 0")
    if n_sims < 20:
        raise ValueError("n_sims must be at least 20")

    asset_symbol = _resolve_backtest_asset(strategy_record)
    if asset_symbol not in prices_df.columns:
        raise ValueError(f"prices_df must contain '{asset_symbol}' column")

    price_series = prices_df[asset_symbol]
    log_ret = _extract_log_returns(price_series)

    if "ewma" in vol_model.lower():
        base_annual_vol = calculate_ewma_volatility(price_series)
    else:
        base_annual_vol = calculate_annualized_volatility(price_series)

    if "empirical" in drift_mode.lower():
        base_annual_drift = float(np.clip(float(log_ret.mean()) * DAYS_PER_YEAR, -0.50, 0.50))
    else:
        base_annual_drift = 0.0

    stress_info = compute_news_stress_params(sentiment_summary)
    if news_stress_enabled:
        effective_annual_vol = base_annual_vol * stress_info["vol_multiplier"]
        effective_annual_drift = float(
            np.clip(base_annual_drift + stress_info["annual_drift_tilt"], -0.60, 0.60)
        )
    else:
        effective_annual_vol = base_annual_vol
        effective_annual_drift = base_annual_drift

    sigma_daily = effective_annual_vol / np.sqrt(DAYS_PER_YEAR)
    mu_daily = effective_annual_drift / DAYS_PER_YEAR

    rng = np.random.default_rng(seed)
    if "bootstrap" in shock_dist.lower():
        ret_arr = log_ret.to_numpy(dtype=float)
        ret_std_val = float(ret_arr.std(ddof=1))
        standardized_shocks = (
            (ret_arr - float(ret_arr.mean())) / ret_std_val
            if ret_std_val > 1e-12
            else np.zeros_like(ret_arr)
        )
        shocks = rng.choice(standardized_shocks, size=(n_sims, days), replace=True)
    else:
        shocks = rng.standard_normal(size=(n_sims, days))

    daily_log_rets = (mu_daily - 0.5 * (sigma_daily**2)) + sigma_daily * shocks
    cum_log_rets = np.concatenate(
        [np.zeros((n_sims, 1), dtype=float), np.cumsum(daily_log_rets, axis=1)],
        axis=1,
    )
    price_paths = np.exp(cum_log_rets)

    t_days = np.arange(days + 1, dtype=float)
    fee_arr = np.where(t_days >= 1.0, float(gas_fee), 0.0)

    strategy_lower = str(strategy_record.get("strategy", "")).lower()
    is_lp = "liquidity" in strategy_lower or "lp" in strategy_lower
    is_farming = "farming" in strategy_lower

    if is_lp:
        fee_apr = float(strategy_record.get("fee_apr", strategy_record.get("apy", 0.0)))
        hodl_paths = principal * (0.5 * price_paths + 0.5)
        il_factor_paths = (2.0 * np.sqrt(price_paths)) / (1.0 + price_paths)
        if not concentrated:
            fees_paths = principal * fee_apr * (t_days / DAYS_PER_YEAR)
            strategy_paths = hodl_paths * il_factor_paths + fees_paths - fee_arr
            mean_il_pct = float(np.mean(il_factor_paths[:, -1] - 1.0))
        else:
            p_min = max(0.05, 1.0 - range_pct)
            p_max = 1.0 + range_pct
            multiplier = float(1.0 / (1.0 - np.sqrt(p_min / p_max)))
            il_v3_paths = np.maximum(-0.99, (il_factor_paths - 1.0) * multiplier)
            in_range_daily = (price_paths[:, 1:] >= p_min) & (price_paths[:, 1:] <= p_max)
            daily_fees = (
                principal * fee_apr * np.where(in_range_daily, multiplier, 0.5) / DAYS_PER_YEAR
            )
            cum_fees = np.concatenate(
                [np.zeros((n_sims, 1), dtype=float), np.cumsum(daily_fees, axis=1)],
                axis=1,
            )
            strategy_paths = hodl_paths * (1.0 + il_v3_paths) + cum_fees - fee_arr
            mean_il_pct = float(np.mean(il_v3_paths[:, -1]))
    elif is_farming:
        base_apy = float(strategy_record.get("base_apy", strategy_record.get("apy", 0.0)))
        reward_apr = float(
            strategy_record.get("comp_reward_apr", strategy_record.get("reward_apr", 0.0))
        )
        hodl_paths = principal * price_paths
        strategy_paths = (
            principal * price_paths * ((1.0 + base_apy) ** (t_days / DAYS_PER_YEAR))
            + principal * reward_apr * (t_days / DAYS_PER_YEAR)
            - fee_arr
        )
        mean_il_pct = 0.0
    else:
        apy = float(strategy_record.get("apy", 0.0))
        hodl_paths = principal * price_paths
        strategy_paths = (
            principal * price_paths * ((1.0 + apy) ** (t_days / DAYS_PER_YEAR)) - fee_arr
        )
        mean_il_pct = 0.0

    p5, p25, p50, p75, p95 = np.percentile(strategy_paths, [5, 25, 50, 75, 95], axis=0)
    hodl_p50 = np.percentile(hodl_paths, 50, axis=0)
    sample_paths = strategy_paths[: min(15, n_sims), :]

    terminal_values = strategy_paths[:, -1]
    terminal_hodl = hodl_paths[:, -1]
    terminal_pnl = terminal_values - principal

    median_value = float(np.percentile(terminal_values, 50))
    median_roi_pct = float((median_value - principal) / principal)
    var_95_cutoff_value = float(np.percentile(terminal_values, 5))
    var_95_usd = float(var_95_cutoff_value - principal)
    var_95_pct = float(var_95_usd / principal)

    worst_mask = terminal_values <= var_95_cutoff_value
    cvar_95_usd = float(np.mean(terminal_pnl[worst_mask]))
    cvar_95_pct = float(cvar_95_usd / principal)

    prob_profit_pct = float(np.mean(terminal_values > principal) * 100.0)
    prob_beat_hodl_pct = float(np.mean(terminal_values > terminal_hodl) * 100.0)

    return {
        "asset_symbol": asset_symbol,
        "is_lp": is_lp,
        "days": days,
        "n_sims": n_sims,
        "t_days": t_days,
        "p5": p5,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p95": p95,
        "hodl_p50": hodl_p50,
        "sample_paths": sample_paths,
        "terminal_values": terminal_values,
        "median_value": median_value,
        "median_roi_pct": median_roi_pct,
        "var_95_cutoff_value": var_95_cutoff_value,
        "var_95_usd": var_95_usd,
        "var_95_pct": var_95_pct,
        "cvar_95_usd": cvar_95_usd,
        "cvar_95_pct": cvar_95_pct,
        "prob_profit_pct": prob_profit_pct,
        "prob_beat_hodl_pct": prob_beat_hodl_pct,
        "annual_vol_used_pct": float(effective_annual_vol * 100.0),
        "annual_drift_used_pct": float(effective_annual_drift * 100.0),
        "mean_il_pct": mean_il_pct,
        "stress_info": stress_info,
    }
