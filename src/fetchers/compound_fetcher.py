"""Fetch live Compound V3 (Comet) USDC base supply APY and COMP reward APR on Ethereum."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from web3 import Web3

COMET_USDC_ADDRESS = "0xc3d688B66703497DAA19211EEdff47f25384cdc3"
COMET_REWARDS_ADDRESS = "0x1B0e765F6224C21223AeA2af16c1C46E38885a40"
COINGECKO_SIMPLE_PRICE_URL = "https://api.coingecko.com/api/v3/simple/price"

SECONDS_PER_YEAR = 31_536_000
SCALE_1E18 = 10**18
TIMEOUT_SECONDS = 15

COMET_MINIMAL_ABI: list[dict[str, Any]] = [
    {
        "inputs": [],
        "name": "getUtilization",
        "outputs": [{"internalType": "uint256", "name": "", "type": "uint256"}],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [{"internalType": "uint256", "name": "utilization", "type": "uint256"}],
        "name": "getSupplyRate",
        "outputs": [{"internalType": "uint64", "name": "", "type": "uint64"}],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [],
        "name": "totalSupply",
        "outputs": [{"internalType": "uint256", "name": "", "type": "uint256"}],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [],
        "name": "decimals",
        "outputs": [{"internalType": "uint8", "name": "", "type": "uint8"}],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [],
        "name": "baseTrackingSupplySpeed",
        "outputs": [{"internalType": "uint256", "name": "", "type": "uint256"}],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [],
        "name": "trackingIndexScale",
        "outputs": [{"internalType": "uint256", "name": "", "type": "uint256"}],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [],
        "name": "baseMinForRewards",
        "outputs": [{"internalType": "uint256", "name": "", "type": "uint256"}],
        "stateMutability": "view",
        "type": "function",
    },
]


def _get_secret(env_var: str) -> str:
    """Resolve a secret from environment/.env, falling back to Streamlit st.secrets."""
    project_root = Path(__file__).resolve().parent.parent.parent
    load_dotenv(dotenv_path=project_root / ".env")

    value = os.getenv(env_var, "").strip()
    if value:
        return value

    try:
        import streamlit as st

        secret_val = st.secrets.get(env_var, "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass

    raise ValueError(f"Missing {env_var} in .env and Streamlit secrets.")


def fetch_token_prices_usd(timeout: int = TIMEOUT_SECONDS) -> tuple[float, float]:
    """Fetch live COMP and USDC USD prices via the CoinGecko Demo API."""
    api_key = _get_secret("COINGECKO_DEMO_API_KEY")
    params = {
        "ids": "compound-governance-token,usd-coin",
        "vs_currencies": "usd",
    }
    headers = {"x-cg-demo-api-key": api_key}

    try:
        response = requests.get(
            COINGECKO_SIMPLE_PRICE_URL,
            params=params,
            headers=headers,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to fetch CoinGecko token prices ({type(exc).__name__})"
        ) from None

    comp_price = payload.get("compound-governance-token", {}).get("usd")
    if comp_price is None:
        raise ValueError("CoinGecko response missing USD price for compound-governance-token.")

    usdc_price = payload.get("usd-coin", {}).get("usd")
    return float(comp_price), float(usdc_price) if usdc_price is not None else 1.0


def fetch_compound_v3_yield(timeout: int = TIMEOUT_SECONDS) -> dict[str, Any]:
    """Fetch Compound V3 Comet USDC base APY and live COMP reward APR on Ethereum."""
    eth_rpc_url = _get_secret("ALCHEMY_ETH_URL")

    try:
        w3 = Web3(Web3.HTTPProvider(eth_rpc_url, request_kwargs={"timeout": timeout}))
        comet = w3.eth.contract(
            address=Web3.to_checksum_address(COMET_USDC_ADDRESS),
            abi=COMET_MINIMAL_ABI,
        )
        utilization = comet.functions.getUtilization().call()
        supply_rate_per_sec = comet.functions.getSupplyRate(utilization).call()
        total_supply_raw = comet.functions.totalSupply().call()
        min_for_rewards = comet.functions.baseMinForRewards().call()
        dec = comet.functions.decimals().call()
        speed = comet.functions.baseTrackingSupplySpeed().call()
        scale = comet.functions.trackingIndexScale().call()
    except Exception as exc:
        # Never expose raw Web3/HTTP exceptions that may contain the RPC URL.
        raise RuntimeError(
            f"Failed to query Compound V3 Comet contract ({type(exc).__name__})"
        ) from None

    base_apr = (supply_rate_per_sec * SECONDS_PER_YEAR) / SCALE_1E18
    base_apy = ((1.0 + (base_apr / SECONDS_PER_YEAR)) ** SECONDS_PER_YEAR) - 1.0

    comp_price_usd, usdc_price_usd = fetch_token_prices_usd(timeout=timeout)
    total_supply_usd = (total_supply_raw / (10**dec)) * usdc_price_usd

    if total_supply_raw < min_for_rewards or total_supply_usd <= 0 or scale <= 0:
        comp_reward_apr = 0.0
    else:
        comp_per_year = (speed / scale) * SECONDS_PER_YEAR
        comp_reward_apr = (comp_per_year * comp_price_usd) / total_supply_usd

    # Simple uncompounded reward claim assumption: base APY + COMP reward APR.
    total_yield_farming_apy = base_apy + comp_reward_apr

    return {
        "protocol": "Compound V3",
        "chain": "Ethereum",
        "strategy": "Yield Farming (Lending + COMP)",
        "asset": "USDC",
        "base_apr": base_apr,
        "base_apy": base_apy,
        "reward_token": "COMP",
        "comp_price_usd": comp_price_usd,
        "comp_reward_apr": comp_reward_apr,
        "total_apy": total_yield_farming_apy,
        "total_supply_usd": total_supply_usd,
        "utilization_pct": utilization / SCALE_1E18,
        "contract_address": COMET_USDC_ADDRESS,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    """Fetch and print all Compound V3 USDC yield and reward metrics."""
    data = fetch_compound_v3_yield()
    print("Compound V3 (Comet) Ethereum USDC Yield")
    print("=" * 68)
    print(f"Protocol         : {data['protocol']}")
    print(f"Chain            : {data['chain']}")
    print(f"Strategy         : {data['strategy']}")
    print(f"Asset            : {data['asset']}")
    print(f"Comet Proxy      : {data['contract_address']}")
    print(f"CometRewards Ref : {COMET_REWARDS_ADDRESS}")
    print(f"Utilization      : {data['utilization_pct']:.6f} ({data['utilization_pct'] * 100:.2f}%)")
    print(f"Total Supply USD : ${data['total_supply_usd']:,.2f}")
    print(f"Base Supply APR  : {data['base_apr']:.6f} ({data['base_apr'] * 100:.4f}%)")
    print(f"Base Supply APY  : {data['base_apy']:.6f} ({data['base_apy'] * 100:.4f}%)")
    print(f"COMP Price (USD) : ${data['comp_price_usd']:,.4f}")
    print(f"COMP Reward APR  : {data['comp_reward_apr']:.6f} ({data['comp_reward_apr'] * 100:.4f}%)")
    print(
        f"Total Yield APY  : {data['total_apy']:.6f} ({data['total_apy'] * 100:.4f}%) "
        "[Base APY + uncompounded COMP reward APR]"
    )
    print(f"Fetched At       : {data['fetched_at']}")


if __name__ == "__main__":
    main()
