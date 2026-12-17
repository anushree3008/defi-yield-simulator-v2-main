"""Fetch live on-chain Aave V3 lending supply and borrow APYs on Ethereum and Polygon."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from web3 import Web3

RAY = 10**27
SECONDS_PER_YEAR = 31_536_000
RPC_TIMEOUT_SECONDS = 15

# Minimal Aave V3 IPool ABI matching DataTypes.ReserveDataLegacy (15-field struct tuple).
# Index 2 = currentLiquidityRate (uint128), Index 4 = currentVariableBorrowRate (uint128).
AAVE_V3_POOL_ABI: list[dict[str, Any]] = [
    {
        "inputs": [{"internalType": "address", "name": "asset", "type": "address"}],
        "name": "getReserveData",
        "outputs": [
            {
                "components": [
                    {"internalType": "uint256", "name": "configuration", "type": "uint256"},
                    {"internalType": "uint128", "name": "liquidityIndex", "type": "uint128"},
                    {"internalType": "uint128", "name": "currentLiquidityRate", "type": "uint128"},
                    {"internalType": "uint128", "name": "variableBorrowIndex", "type": "uint128"},
                    {"internalType": "uint128", "name": "currentVariableBorrowRate", "type": "uint128"},
                    {"internalType": "uint128", "name": "currentStableBorrowRate", "type": "uint128"},
                    {"internalType": "uint40", "name": "lastUpdateTimestamp", "type": "uint40"},
                    {"internalType": "uint16", "name": "id", "type": "uint16"},
                    {"internalType": "address", "name": "aTokenAddress", "type": "address"},
                    {"internalType": "address", "name": "stableDebtTokenAddress", "type": "address"},
                    {"internalType": "address", "name": "variableDebtTokenAddress", "type": "address"},
                    {"internalType": "address", "name": "interestRateStrategyAddress", "type": "address"},
                    {"internalType": "uint128", "name": "accruedToTreasury", "type": "uint128"},
                    {"internalType": "uint128", "name": "unbacked", "type": "uint128"},
                    {"internalType": "uint128", "name": "isolationModeTotalDebt", "type": "uint128"},
                ],
                "internalType": "struct DataTypes.ReserveDataLegacy",
                "name": "",
                "type": "tuple",
            }
        ],
        "stateMutability": "view",
        "type": "function",
    }
]


@dataclass(frozen=True)
class ReserveTarget:
    """Configuration for a single Aave V3 reserve to query."""

    chain: str
    env_var: str
    pool_address: str
    asset_name: str
    asset_address: str


AAVE_V3_TARGETS: tuple[ReserveTarget, ...] = (
    ReserveTarget(
        chain="Ethereum",
        env_var="ALCHEMY_ETH_URL",
        pool_address="0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2",
        asset_name="USDC",
        asset_address="0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
    ),
    ReserveTarget(
        chain="Ethereum",
        env_var="ALCHEMY_ETH_URL",
        pool_address="0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2",
        asset_name="WETH",
        asset_address="0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
    ),
    ReserveTarget(
        chain="Ethereum",
        env_var="ALCHEMY_ETH_URL",
        pool_address="0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2",
        asset_name="WBTC (Wrapped BTC)",
        # Verified Ethereum WBTC ERC-20 contract (8 decimals).
        asset_address="0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
    ),
    ReserveTarget(
        chain="Polygon",
        env_var="ALCHEMY_POLYGON_URL",
        pool_address="0x794a61358D6845594F94dc1DB02A252b5b4814aD",
        asset_name="USDC (Native)",
        asset_address="0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359",
    ),
    ReserveTarget(
        chain="Polygon",
        env_var="ALCHEMY_POLYGON_URL",
        pool_address="0x794a61358D6845594F94dc1DB02A252b5b4814aD",
        asset_name="WETH",
        asset_address="0x7ceB23fD6bC0adD59E62ac25578270cFf1b9f619",
    ),
)


def _get_rpc_url(env_var: str) -> str:
    """Resolve an RPC URL from environment/.env, falling back to Streamlit st.secrets."""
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

    raise ValueError(f"Missing RPC URL for {env_var} in .env and Streamlit secrets.")


def ray_to_apr_and_apy(ray_rate: int) -> tuple[float, float]:
    """Convert an Aave 27-decimal RAY rate to decimal APR and per-second compounded APY."""
    apr = float(ray_rate) / RAY
    apy = ((1.0 + (apr / SECONDS_PER_YEAR)) ** SECONDS_PER_YEAR) - 1.0
    return apr, apy


def _get_pool_contract(
    clients: dict[str, Web3],
    target: ReserveTarget,
    timeout: int,
) -> Any:
    """Return a Web3 Pool contract instance, reusing one Web3 client per RPC env var."""
    if target.env_var not in clients:
        rpc_url = _get_rpc_url(target.env_var)
        provider = Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": timeout})
        clients[target.env_var] = Web3(provider)

    w3 = clients[target.env_var]
    pool_checksum = Web3.to_checksum_address(target.pool_address)
    return w3.eth.contract(address=pool_checksum, abi=AAVE_V3_POOL_ABI)


def fetch_aave_v3_yields(timeout: int = RPC_TIMEOUT_SECONDS) -> list[dict[str, Any]]:
    """Fetch live Aave V3 supply APR, supply APY, and variable borrow APY across configured markets."""
    clients: dict[str, Web3] = {}
    results: list[dict[str, Any]] = []

    for target in AAVE_V3_TARGETS:
        try:
            pool_contract = _get_pool_contract(clients, target, timeout=timeout)
            asset_checksum = Web3.to_checksum_address(target.asset_address)
            reserve_data = pool_contract.functions.getReserveData(asset_checksum).call()
        except Exception as exc:
            # Avoid propagating raw HTTP/Web3 exceptions that may embed the secret RPC URL.
            raise RuntimeError(
                f"Failed to query Aave V3 {target.chain} {target.asset_name} ({type(exc).__name__})"
            ) from None

        current_liquidity_rate = reserve_data[2]
        current_variable_borrow_rate = reserve_data[4]

        supply_apr, supply_apy = ray_to_apr_and_apy(current_liquidity_rate)
        _, variable_borrow_apy = ray_to_apr_and_apy(current_variable_borrow_rate)

        results.append(
            {
                "protocol": "Aave V3",
                "chain": target.chain,
                "strategy": "Lending",
                "asset": target.asset_name,
                "apr": supply_apr,
                "apy": supply_apy,
                "borrow_apy": variable_borrow_apy,
                "reward_apr": 0.0,
                "contract_address": target.pool_address,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    return results


def main() -> None:
    """Fetch and print all configured Aave V3 lending rates."""
    markets = fetch_aave_v3_yields()
    print("Aave V3 On-Chain Lending Rates")
    print("=" * 72)
    for item in markets:
        print(
            f"{item['chain']:<10} | {item['asset']:<14} | "
            f"Supply APR: {item['apr'] * 100:6.2f}% | "
            f"Supply APY: {item['apy'] * 100:6.2f}% | "
            f"Borrow APY: {item['borrow_apy'] * 100:6.2f}%"
        )
        print(f"           Pool: {item['contract_address']} | Fetched: {item['fetched_at']}")


if __name__ == "__main__":
    main()
