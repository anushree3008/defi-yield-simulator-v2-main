"""Fetch 180-day daily USD price history for core DeFi tokens from CoinGecko."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Mapping

import pandas as pd
import requests
from dotenv import load_dotenv

COINGECKO_MARKET_CHART_URL = "https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
TIMEOUT_SECONDS = 15
REQUEST_PAUSE_SECONDS = 1.5
DEFAULT_DAYS = 180

COINGECKO_TOKENS: dict[str, str] = {
    "bitcoin": "BTC",
    "ethereum": "ETH",
    "usd-coin": "USDC",
    "polygon-ecosystem-token": "POL",
    "aave": "AAVE",
    "compound-governance-token": "COMP",
    "uniswap": "UNI",
}


def _resolve_api_key(api_key: str | None = None) -> str:
    """Resolve the CoinGecko Demo API key from argument, .env, or Streamlit secrets."""
    if api_key and api_key.strip():
        return api_key.strip()

    project_root = Path(__file__).resolve().parent.parent.parent
    load_dotenv(dotenv_path=project_root / ".env")
    env_key = os.getenv("COINGECKO_DEMO_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        import streamlit as st

        secret_val = st.secrets.get("COINGECKO_DEMO_API_KEY", "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass

    raise ValueError("Missing COINGECKO_DEMO_API_KEY in .env and Streamlit secrets.")


def _fetch_coin_daily_series(
    coin_id: str,
    symbol: str,
    api_key: str,
    days: int = DEFAULT_DAYS,
    timeout: int = TIMEOUT_SECONDS,
) -> pd.Series:
    """Fetch daily USD prices for a single CoinGecko ID as a UTC-date-indexed Series."""
    url = COINGECKO_MARKET_CHART_URL.format(coin_id=coin_id)
    params = {"vs_currency": "usd", "days": str(days), "interval": "daily"}
    headers = {"x-cg-demo-api-key": api_key}

    try:
        response = requests.get(url, params=params, headers=headers, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to fetch CoinGecko history for {coin_id} ({type(exc).__name__})"
        ) from None

    prices = payload.get("prices")
    if not isinstance(prices, list) or not prices:
        raise ValueError(f"CoinGecko returned no price points for {coin_id}.")

    frame = pd.DataFrame(prices, columns=["unix_ms", symbol])
    dates = pd.to_datetime(frame["unix_ms"], unit="ms", utc=True).dt.normalize()
    series = pd.Series(frame[symbol].astype(float).values, index=dates, name=symbol)
    series.index.name = "date"
    # Keep the latest observation if CoinGecko includes an intraday point on today's UTC date.
    return series.groupby(level=0).last()


def fetch_historical_token_prices(
    days: int = DEFAULT_DAYS,
    tokens: Mapping[str, str] = COINGECKO_TOKENS,
    api_key: str | None = None,
    pause_seconds: float = REQUEST_PAUSE_SECONDS,
    timeout: int = TIMEOUT_SECONDS,
) -> pd.DataFrame:
    """Fetch daily USD price histories for all configured tokens into one aligned DataFrame."""
    resolved_key = _resolve_api_key(api_key)
    series_list: list[pd.Series] = []

    token_items = list(tokens.items())
    for idx, (coin_id, symbol) in enumerate(token_items):
        series = _fetch_coin_daily_series(
            coin_id=coin_id,
            symbol=symbol,
            api_key=resolved_key,
            days=days,
            timeout=timeout,
        )
        series_list.append(series)
        if idx < len(token_items) - 1 and pause_seconds > 0:
            time.sleep(pause_seconds)

    df = pd.concat(series_list, axis=1).sort_index()
    df.index.name = "date"
    df = df.ffill().dropna()
    return df[list(tokens.values())]


def main() -> None:
    """Fetch 180-day token prices and print shape and summary."""
    df = fetch_historical_token_prices()
    print(f"Fetched {len(df)} daily rows across {list(df.columns)}")
    print(df.tail(5).to_string())


if __name__ == "__main__":
    main()
