"""Fetch live Ethereum liquid staking yield data from the Lido public API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import requests

LIDO_SMA_URL = "https://eth-api.lido.fi/v1/protocol/steth/apr/sma"
LIDO_LAST_URL = "https://eth-api.lido.fi/v1/protocol/steth/apr/last"
TIMEOUT_SECONDS = 15
COMPOUNDS_PER_YEAR = 365


def _fetch_json(url: str, timeout: int = TIMEOUT_SECONDS) -> dict[str, Any]:
    """Fetch and decode a JSON object from the given URL."""
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(payload).__name__}")
    return payload


def _percentage_to_decimal(percentage_value: float) -> float:
    """Convert a Lido API percentage value (e.g. 2.95 -> 0.0295) to a decimal."""
    return float(percentage_value) / 100.0


def apr_to_apy(apr: float, compounds_per_year: int = COMPOUNDS_PER_YEAR) -> float:
    """Convert a decimal APR to APY using discrete compounding."""
    if compounds_per_year <= 0:
        raise ValueError("compounds_per_year must be positive")
    return (1.0 + apr / compounds_per_year) ** compounds_per_year - 1.0


def fetch_lido_yield(timeout: int = TIMEOUT_SECONDS) -> dict[str, Any]:
    """Fetch Lido stETH 7-day SMA and latest APR, returning normalized decimal metrics."""
    sma_payload = _fetch_json(LIDO_SMA_URL, timeout=timeout)
    last_payload = _fetch_json(LIDO_LAST_URL, timeout=timeout)

    # Lido v1 API returns percentage points (e.g. 2.953 for 2.953%), so divide by 100.
    raw_sma_apr = sma_payload["data"]["smaApr"]
    raw_last_apr = last_payload["data"]["apr"]

    apr_7d_sma = _percentage_to_decimal(raw_sma_apr)
    apr_latest = _percentage_to_decimal(raw_last_apr)
    apy = apr_to_apy(apr_7d_sma, compounds_per_year=COMPOUNDS_PER_YEAR)

    return {
        "protocol": "Lido",
        "chain": "Ethereum",
        "strategy": "Liquid Staking",
        "asset": "ETH (stETH)",
        "apr_7d_sma": apr_7d_sma,
        "apr_latest": apr_latest,
        "apy": apy,
        "reward_apr": 0.0,
        "source_url": LIDO_SMA_URL,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    """Run the Lido yield fetcher and print formatted output."""
    result = fetch_lido_yield()
    print("Lido stETH Liquid Staking Yield")
    print("-" * 40)
    print(f"Protocol   : {result['protocol']}")
    print(f"Chain      : {result['chain']}")
    print(f"Strategy   : {result['strategy']}")
    print(f"Asset      : {result['asset']}")
    print(f"7D SMA APR : {result['apr_7d_sma']:.6f} ({result['apr_7d_sma'] * 100:.2f}%)")
    print(f"Latest APR : {result['apr_latest']:.6f} ({result['apr_latest'] * 100:.2f}%)")
    print(f"APY (365d) : {result['apy']:.6f} ({result['apy'] * 100:.2f}%)")
    print(f"Reward APR : {result['reward_apr']:.6f} ({result['reward_apr'] * 100:.2f}%)")
    print(f"Source URL : {result['source_url']}")
    print(f"Fetched At : {result['fetched_at']}")


if __name__ == "__main__":
    main()
