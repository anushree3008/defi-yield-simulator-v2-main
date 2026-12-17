"""Fetch live Uniswap V3 liquidity pool metrics via the GeckoTerminal public API."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests

GECKOTERMINAL_HEADERS = {"Accept": "application/json;version=20230203"}
TIMEOUT_SECONDS = 15
FEE_TIER_5BPS = 0.0005
FEE_TIER_30BPS = 0.003
DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class PoolTarget:
    """Configuration for a Uniswap V3 pool queried on GeckoTerminal."""

    chain: str
    network_slug: str
    pool_address: str
    asset: str
    fee_tier: float
    token_note: str


UNISWAP_V3_POOLS: tuple[PoolTarget, ...] = (
    PoolTarget(
        chain="Ethereum",
        network_slug="eth",
        pool_address="0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640",
        asset="WETH / USDC (0.05%)",
        fee_tier=FEE_TIER_5BPS,
        token_note="Uses native Ethereum USDC (0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48).",
    ),
    PoolTarget(
        chain="Ethereum",
        network_slug="eth",
        pool_address="0x99ac8cA7087fA4A2A1FB6357269965A2014ABc35",
        asset="WBTC / USDC (0.30%)",
        fee_tier=FEE_TIER_30BPS,
        token_note=(
            "WBTC (0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599, 8 decimals) provides 1:1 "
            "Bitcoin-backed ERC-20 liquidity on Ethereum, paired with native Ethereum USDC."
        ),
    ),
    PoolTarget(
        chain="Polygon",
        network_slug="polygon_pos",
        pool_address="0x45dDa9cb7c25131DF268515131f647d726f50608",
        asset="WETH / USDC.e (0.05%)",
        fee_tier=FEE_TIER_5BPS,
        token_note=(
            "Uses bridged PoS USDC.e 0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174, "
            "unlike Aave V3 Polygon which uses native USDC."
        ),
    ),
)


def _fetch_pool_attributes(pool: PoolTarget, timeout: int = TIMEOUT_SECONDS) -> dict[str, Any]:
    """Fetch pool attributes from GeckoTerminal for a given network and pool address."""
    url = (
        f"https://api.geckoterminal.com/api/v2/networks/"
        f"{pool.network_slug}/pools/{pool.pool_address}"
    )
    response = requests.get(url, headers=GECKOTERMINAL_HEADERS, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    return payload["data"]["attributes"]


def fetch_uniswap_v3_yields(timeout: int = TIMEOUT_SECONDS) -> list[dict[str, Any]]:
    """Fetch live Uniswap V3 pool TVL, 24h volume, and estimated fee APRs."""
    results: list[dict[str, Any]] = []

    for pool in UNISWAP_V3_POOLS:
        attrs = _fetch_pool_attributes(pool, timeout=timeout)

        pool_tvl_usd = float(attrs["reserve_in_usd"])
        volume_24h_usd = float(attrs["volume_usd"]["h24"])
        base_token_price_usd = float(attrs["base_token_price_usd"])
        quote_token_price_usd = float(attrs["quote_token_price_usd"])

        if pool_tvl_usd > 0:
            fee_apr = (volume_24h_usd * pool.fee_tier * DAYS_PER_YEAR) / pool_tvl_usd
        else:
            fee_apr = 0.0

        # Reference daily-compounded APY; real Uniswap V3 fees do not auto-compound.
        fee_apy = (1.0 + fee_apr / DAYS_PER_YEAR) ** DAYS_PER_YEAR - 1.0

        results.append(
            {
                "protocol": "Uniswap V3",
                "chain": pool.chain,
                "strategy": "Liquidity Pool (LP)",
                "asset": pool.asset,
                "fee_tier": pool.fee_tier,
                "pool_tvl_usd": pool_tvl_usd,
                "volume_24h_usd": volume_24h_usd,
                "base_token_price_usd": base_token_price_usd,
                "quote_token_price_usd": quote_token_price_usd,
                "fee_apr": fee_apr,
                "fee_apy": fee_apy,
                "apy": fee_apr,
                "pool_address": pool.pool_address,
                "token_note": pool.token_note,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    return results


def main() -> None:
    """Fetch and print live Uniswap V3 pool metrics."""
    pools = fetch_uniswap_v3_yields()
    print("Uniswap V3 Pool Fee Yields (GeckoTerminal)")
    print("=" * 72)
    for item in pools:
        print(f"{item['chain']} | {item['asset']}")
        print(f"  Pool Address    : {item['pool_address']}")
        print(f"  Pool TVL (USD)  : ${item['pool_tvl_usd']:,.2f}")
        print(f"  24h Volume (USD): ${item['volume_24h_usd']:,.2f}")
        print(
            f"  Token Prices    : Base=${item['base_token_price_usd']:,.4f}, "
            f"Quote=${item['quote_token_price_usd']:,.4f}"
        )
        print(f"  Fee APR (Primary): {item['fee_apr']:.6f} ({item['fee_apr'] * 100:.2f}%)")
        print(
            f"  Fee APY (Daily Reinvest Ref): {item['fee_apy']:.6f} ({item['fee_apy'] * 100:.2f}%)"
        )
        print(f"  Note            : {item['token_note']}")
        print(f"  Fetched At      : {item['fetched_at']}")


if __name__ == "__main__":
    main()
