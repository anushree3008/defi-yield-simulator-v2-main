"""Verify RPC and public API connectivity without exposing secrets."""

from __future__ import annotations

import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from web3 import Web3

TIMEOUT_SECONDS = 15

PUBLIC_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("Lido API", "https://eth-api.lido.fi/v1/protocol/steth/apr/sma"),
    (
        "GeckoTerminal",
        "https://api.geckoterminal.com/api/v2/networks/eth/pools/0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640",
    ),
    ("DefiLlama TVL", "https://api.llama.fi/tvl/aave"),
)


def check_web3_rpc(label: str, env_var: str) -> bool:
    """Check a Web3 HTTP RPC endpoint and print only connection status and block number."""
    rpc_url = os.getenv(env_var, "").strip()
    if not rpc_url:
        print(f"{label}: missing {env_var} in .env")
        return False

    try:
        provider = Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": TIMEOUT_SECONDS})
        w3 = Web3(provider)
        connected = w3.is_connected()
        if not connected:
            print(f"{label}: connected=False")
            return False
        block_number = w3.eth.block_number
        print(f"{label}: connected=True, latest_block={block_number}")
        return True
    except Exception as exc:
        # Print only the exception type so an RPC URL/key is never leaked in output.
        print(f"{label}: connected=False (error={type(exc).__name__})")
        return False


def check_http_get(
    label: str,
    url: str,
    headers: dict[str, str] | None = None,
) -> bool:
    """Perform an HTTP GET request and print only the status code (or error type)."""
    try:
        response = requests.get(url, headers=headers, timeout=TIMEOUT_SECONDS)
        print(f"{label}: status_code={response.status_code}")
        return response.ok
    except requests.RequestException as exc:
        print(f"{label}: request_failed (error={type(exc).__name__})")
        return False


def check_coingecko(env_var: str = "COINGECKO_DEMO_API_KEY") -> bool:
    """Ping the CoinGecko Demo API using the header key without printing the key."""
    api_key = os.getenv(env_var, "").strip()
    if not api_key:
        print(f"CoinGecko Demo API: missing {env_var} in .env")
        return False

    return check_http_get(
        "CoinGecko Demo API",
        "https://api.coingecko.com/api/v3/ping",
        headers={"x-cg-demo-api-key": api_key},
    )


def main() -> int:
    """Load .env from the project root and run all connectivity checks."""
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(dotenv_path=project_root / ".env")

    results = [
        check_web3_rpc("Ethereum RPC", "ALCHEMY_ETH_URL"),
        check_web3_rpc("Polygon RPC", "ALCHEMY_POLYGON_URL"),
        check_coingecko(),
        *(check_http_get(label, url) for label, url in PUBLIC_ENDPOINTS),
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
