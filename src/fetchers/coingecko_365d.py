"""Fetch and cache 365-day daily USD prices for BTC, ETH, and USDC for Monte Carlo calibration."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.fetchers.coingecko_fetcher import fetch_historical_token_prices

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PRICES_365D_SNAPSHOT_PATH = PROJECT_ROOT / "data" / "prices_365d_snapshot.json"

COINGECKO_365D_TOKENS: dict[str, str] = {
    "bitcoin": "BTC",
    "ethereum": "ETH",
    "usd-coin": "USDC",
}
STAGGER_SECONDS = 0.35


def _save_365d_snapshot(df: pd.DataFrame, snapshot_path: Path) -> str:
    """Persist 365-day price DataFrame to JSON for offline/rate-limit fallback."""
    fetched_at_utc = datetime.now(timezone.utc).isoformat()
    payload = {
        "fetched_at_utc": fetched_at_utc,
        "window_days": len(df),
        "dates": [ts.isoformat() for ts in df.index],
        "prices": {col: [float(v) for v in df[col].tolist()] for col in ("BTC", "ETH", "USDC")},
    }
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    with snapshot_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return fetched_at_utc


def _load_365d_snapshot(snapshot_path: Path) -> tuple[pd.DataFrame, str] | None:
    """Load cached 365-day price DataFrame from JSON snapshot if valid."""
    if not snapshot_path.exists():
        return None
    try:
        with snapshot_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        dates = pd.to_datetime(payload["dates"], utc=True)
        prices = payload["prices"]
        df = pd.DataFrame(
            {
                "BTC": [float(v) for v in prices["BTC"]],
                "ETH": [float(v) for v in prices["ETH"]],
                "USDC": [float(v) for v in prices["USDC"]],
            },
            index=dates,
        )
        df.index.name = "date"
        df = df.sort_index().dropna()
        if len(df) < 30:
            return None
        return df, str(payload.get("fetched_at_utc", ""))
    except Exception:
        return None


def fetch_365d_prices(
    fallback_180d_df: pd.DataFrame | None = None,
    snapshot_path: Path = PRICES_365D_SNAPSHOT_PATH,
    pause_seconds: float = STAGGER_SECONDS,
) -> dict[str, Any]:
    """Fetch 365-day CoinGecko prices with JSON snapshot and 180-day fallback."""
    try:
        df = fetch_historical_token_prices(
            days=365,
            tokens=COINGECKO_365D_TOKENS,
            pause_seconds=pause_seconds,
        )
        fetched_at_utc = _save_365d_snapshot(df, snapshot_path=snapshot_path)
        return {
            "df": df,
            "window_days": len(df),
            "window_label": "365-Day CoinGecko Prices",
            "source": "Live",
            "fetched_at_utc": fetched_at_utc,
        }
    except Exception:
        cached = _load_365d_snapshot(snapshot_path=snapshot_path)
        if cached is not None:
            df_cached, fetched_at_utc = cached
            return {
                "df": df_cached,
                "window_days": len(df_cached),
                "window_label": "365-Day Cached CoinGecko Prices",
                "source": "Cached 365d",
                "fetched_at_utc": fetched_at_utc,
            }

        if fallback_180d_df is not None and not fallback_180d_df.empty:
            cols = [c for c in ("BTC", "ETH", "USDC") if c in fallback_180d_df.columns]
            df_180 = fallback_180d_df[cols].copy().dropna()
            return {
                "df": df_180,
                "window_days": len(df_180),
                "window_label": f"{len(df_180)}-Day Fallback CoinGecko Prices",
                "source": "Fallback 180d",
                "fetched_at_utc": "",
            }
        raise
