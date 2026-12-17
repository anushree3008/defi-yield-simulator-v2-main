"""Master data coordinator with live fetching and graceful JSON/CSV caching."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fetchers.aave_fetcher import fetch_aave_v3_yields
from src.fetchers.coingecko_fetcher import fetch_historical_token_prices
from src.fetchers.compound_fetcher import fetch_compound_v3_yield
from src.fetchers.defillama_fetcher import fetch_all_protocol_tvls
from src.fetchers.lido_fetcher import fetch_lido_yield
from src.fetchers.uniswap_fetcher import fetch_uniswap_v3_yields

DATA_DIR = PROJECT_ROOT / "data"
SNAPSHOT_PATH = DATA_DIR / "protocol_snapshot.json"
HISTORICAL_PRICES_PATH = DATA_DIR / "historical_prices.csv"

SNAPSHOT_TTL_SECONDS = 300
PRICE_CACHE_TTL_SECONDS = 3600


def get_secret(key_name: str) -> str:
    """Read a secret from environment/.env first, falling back to Streamlit st.secrets."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    value = os.getenv(key_name, "").strip()
    if value:
        return value

    try:
        import streamlit as st

        secret_val = st.secrets.get(key_name, "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass

    return ""


def _load_snapshot() -> dict[str, Any] | None:
    """Load the cached protocol snapshot JSON if present and valid."""
    if not SNAPSHOT_PATH.exists():
        return None
    try:
        with SNAPSHOT_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _save_snapshot(payload: dict[str, Any]) -> None:
    """Persist the protocol snapshot payload to data/protocol_snapshot.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with SNAPSHOT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _is_snapshot_fresh(snapshot: dict[str, Any], ttl_seconds: int) -> bool:
    """Return True if the snapshot timestamp is within ttl_seconds of UTC now."""
    fetched_at = snapshot.get("fetched_at")
    if not isinstance(fetched_at, str):
        return False
    try:
        ts = datetime.fromisoformat(fetched_at)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        age_seconds = (datetime.now(timezone.utc) - ts).total_seconds()
        return 0 <= age_seconds <= ttl_seconds
    except ValueError:
        return False


def _normalize_strategy_record(
    record: dict[str, Any],
    protocol_tvls: dict[str, float],
    source: str,
) -> dict[str, Any]:
    """Ensure unified APR, reward APR, APY, DefiLlama TVL, and data_source fields."""
    normalized = dict(record)
    base_apr = (
        normalized.get("apr")
        if normalized.get("apr") is not None
        else normalized.get("apr_7d_sma")
        if normalized.get("apr_7d_sma") is not None
        else normalized.get("base_apr")
        if normalized.get("base_apr") is not None
        else normalized.get("fee_apr")
        if normalized.get("fee_apr") is not None
        else 0.0
    )
    reward_apr = (
        normalized.get("reward_apr")
        if normalized.get("reward_apr") is not None
        else normalized.get("comp_reward_apr")
        if normalized.get("comp_reward_apr") is not None
        else 0.0
    )
    apy = (
        normalized.get("apy")
        if normalized.get("apy") is not None
        else normalized.get("total_apy")
        if normalized.get("total_apy") is not None
        else 0.0
    )

    normalized["apr"] = float(base_apr)
    normalized["reward_apr"] = float(reward_apr)
    normalized["apy"] = float(apy)
    normalized["protocol_tvl_usd"] = protocol_tvls.get(normalized.get("protocol", ""))
    normalized["data_source"] = source
    return normalized


def _cached_strategies_by_protocol(
    cached_snapshot: dict[str, Any] | None,
) -> dict[str, list[dict[str, Any]]]:
    """Group cached strategy entries by protocol name for per-fetcher fallback."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    if not cached_snapshot:
        return grouped
    for item in cached_snapshot.get("strategies", []):
        proto = item.get("protocol")
        if isinstance(proto, str):
            grouped.setdefault(proto, []).append(dict(item))
    return grouped


def fetch_all_protocol_data(force_refresh: bool = False) -> dict[str, Any]:
    """Fetch live yield and TVL metrics across all protocols, with JSON cache fallback."""
    cached_snapshot = _load_snapshot()
    if not force_refresh and cached_snapshot and _is_snapshot_fresh(cached_snapshot, SNAPSHOT_TTL_SECONDS):
        result = dict(cached_snapshot)
        fresh_source = result.get("data_source", "Live")
        result["data_source"] = fresh_source
        result["strategies"] = [
            _normalize_strategy_record(
                s,
                result.get("protocol_tvls", {}),
                s.get("data_source", fresh_source),
            )
            for s in result.get("strategies", [])
        ]
        return result

    cached_by_protocol = _cached_strategies_by_protocol(cached_snapshot)
    cached_tvls = (cached_snapshot or {}).get("protocol_tvls", {})

    errors: dict[str, str] = {}
    live_count = 0
    cached_count = 0

    try:
        protocol_tvls = fetch_all_protocol_tvls()
        live_count += 1
    except Exception as exc:
        errors["DefiLlama"] = type(exc).__name__
        protocol_tvls = dict(cached_tvls)
        cached_count += 1

    fetchers: tuple[tuple[str, Callable[[], list[dict[str, Any]]]], ...] = (
        ("Lido", lambda: [fetch_lido_yield()]),
        ("Aave V3", fetch_aave_v3_yields),
        ("Compound V3", lambda: [fetch_compound_v3_yield()]),
        ("Uniswap V3", fetch_uniswap_v3_yields),
    )

    strategies: list[dict[str, Any]] = []
    any_yield_live = False

    for protocol_name, fn in fetchers:
        try:
            records = fn()
            any_yield_live = True
            live_count += 1
            for rec in records:
                strategies.append(_normalize_strategy_record(rec, protocol_tvls, "Live"))
        except Exception as exc:
            errors[protocol_name] = type(exc).__name__
            fallback_records = cached_by_protocol.get(protocol_name, [])
            if fallback_records:
                cached_count += 1
                for rec in fallback_records:
                    strategies.append(_normalize_strategy_record(rec, protocol_tvls, "Cached"))

    if live_count == 0 and cached_snapshot:
        fallback = dict(cached_snapshot)
        fallback["data_source"] = "Cached"
        fallback["errors"] = errors
        return fallback

    if live_count == 0 and not strategies:
        raise RuntimeError(f"All live fetchers failed and no cache exists: {errors}")

    if cached_count == 0 and not errors:
        overall_source = "Live"
    elif any_yield_live or live_count > 0:
        overall_source = "Partial Live / Cached"
    else:
        overall_source = "Cached"

    payload: dict[str, Any] = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "data_source": overall_source,
        "protocol_tvls": protocol_tvls,
        "strategies": strategies,
    }
    if errors:
        payload["errors"] = errors

    if any_yield_live or "DefiLlama" not in errors:
        _save_snapshot(payload)

    return payload


def _load_historical_prices_csv() -> pd.DataFrame:
    """Load cached daily token prices from data/historical_prices.csv."""
    df = pd.read_csv(HISTORICAL_PRICES_PATH, index_col="date", parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "date"
    df.attrs["data_source"] = "Cached"
    return df


def _is_file_fresh(path: Path, ttl_seconds: int) -> bool:
    """Return True if path exists and its modification time is within ttl_seconds."""
    if not path.exists():
        return False
    age_seconds = datetime.now(timezone.utc).timestamp() - path.stat().st_mtime
    return 0 <= age_seconds <= ttl_seconds


def fetch_historical_prices(days: int = 180, force_refresh: bool = False) -> pd.DataFrame:
    """Fetch 180-day token prices from CoinGecko and persist/fallback to CSV."""
    if not force_refresh and _is_file_fresh(HISTORICAL_PRICES_PATH, PRICE_CACHE_TTL_SECONDS):
        return _load_historical_prices_csv()

    try:
        api_key = get_secret("COINGECKO_DEMO_API_KEY")
        df = fetch_historical_token_prices(days=days, api_key=api_key or None)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(HISTORICAL_PRICES_PATH, index_label="date")
        df.attrs["data_source"] = "Live"
        return df
    except Exception:
        if HISTORICAL_PRICES_PATH.exists():
            return _load_historical_prices_csv()
        raise


def main() -> None:
    """Generate cached protocol snapshot and historical prices, then print a summary."""
    snapshot = fetch_all_protocol_data(force_refresh=True)
    strategies = snapshot.get("strategies", [])

    print(
        f"Protocol Snapshot ({snapshot['data_source']}) | "
        f"Fetched: {snapshot['fetched_at']} | Strategies: {len(strategies)}"
    )
    print("=" * 98)
    print(
        f"{'Protocol':<13} | {'Chain':<9} | {'Asset':<22} | "
        f"{'Base APR':>8} | {'Rew APR':>8} | {'APY':>8} | {'Protocol TVL':>15}"
    )
    print("-" * 98)
    for row in strategies:
        tvl = row.get("protocol_tvl_usd")
        tvl_str = f"${tvl:,.0f}" if isinstance(tvl, (int, float)) else "N/A"
        print(
            f"{row['protocol']:<13} | {row['chain']:<9} | {row['asset']:<22} | "
            f"{row['apr'] * 100:7.2f}% | {row['reward_apr'] * 100:7.2f}% | "
            f"{row['apy'] * 100:7.2f}% | {tvl_str:>15}"
        )

    prices_df = fetch_historical_prices(days=180, force_refresh=True)
    print("\nHistorical Token Prices")
    print("=" * 48)
    print(f"Source   : {prices_df.attrs.get('data_source', 'Unknown')}")
    print(f"Row count: {len(prices_df)}")
    print(f"Columns  : {list(prices_df.columns)}")
    print(f"Range    : {prices_df.index.min().date()} -> {prices_df.index.max().date()}")


if __name__ == "__main__":
    main()
