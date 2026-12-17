"""Fetch protocol-wide Total Value Locked (TVL) in USD from DefiLlama."""

from __future__ import annotations

import requests

DEFILLAMA_TVL_BASE_URL = "https://api.llama.fi/tvl"
TIMEOUT_SECONDS = 15

PROTOCOL_SLUGS: dict[str, str] = {
    "lido": "Lido",
    "aave": "Aave V3",
    "compound-finance": "Compound V3",
    "uniswap": "Uniswap V3",
}


def fetch_protocol_tvl(slug: str, timeout: int = TIMEOUT_SECONDS) -> float:
    """Fetch protocol-wide TVL in USD for a single DefiLlama protocol slug."""
    url = f"{DEFILLAMA_TVL_BASE_URL}/{slug}"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return float(response.json())


def fetch_all_protocol_tvls(timeout: int = TIMEOUT_SECONDS) -> dict[str, float]:
    """Fetch protocol-wide TVLs in USD mapped by protocol display name."""
    return {
        protocol_name: fetch_protocol_tvl(slug, timeout=timeout)
        for slug, protocol_name in PROTOCOL_SLUGS.items()
    }


def main() -> None:
    """Fetch and print protocol-wide TVLs from DefiLlama."""
    tvls = fetch_all_protocol_tvls()
    print("DefiLlama Protocol-Wide TVL (USD)")
    print("=" * 48)
    for protocol_name, tvl_usd in tvls.items():
        print(f"{protocol_name:<14}: ${tvl_usd:,.2f}")


if __name__ == "__main__":
    main()
