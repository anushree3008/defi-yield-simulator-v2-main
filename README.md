# DeFi Yield & Risk Simulator (v2 Pro Edition)

**VESIM FIN Project 2** — An interactive DeFi yield, impermanent loss, 180-day empirical backtest, Markowitz MPT portfolio allocator, and client tear-sheet simulator built with Python, Web3.py, pandas, NumPy, Plotly, and Streamlit.

Live Demo: **[https://vesim-defi-yield-simulator-v2.streamlit.app](https://vesim-defi-yield-simulator-v2.streamlit.app)**

---

## Project Overview

This v2 Pro Edition pulls live on-chain smart contract rates and public DeFi API metrics across **Ethereum Mainnet** and **Polygon PoS**, pairs them with **180-day historical token prices** (`BTC`, `ETH`, `USDC`, `POL`, `AAVE`, `COMP`, `UNI`), and evaluates **10 real DeFi strategies** (including **Bitcoin / WBTC** lending and LP pools) against a passive **HODL** benchmark, **100% BTC HODL**, and a **US T-Bill risk-free rate**.

Key capabilities:
- **Sidebar One-Click Stress-Test Presets:** Instant `Crash (-50%)`, `Sideways (0%)`, and `Bull (+100%)` scenario buttons adjusting price moves, `COMP` reward sensitivity, and chain-specific gas costs.
- **Tab 1 — ROI & Yield Simulator (Forward + 180-Day Backtest):** Switch between **Forward Scenario Projection** (daily compounding, COMP rewards, LP fees vs. IL, gas erosion) and **180-Day Historical Backtest (Real Market Replay)** with realized Sharpe, peak-to-trough underwater drawdown chart, and outperformance vs. BTC HODL.
- **Tab 2 — Risk & IL Lab:** Computes 180-day annualized volatility (365-day crypto calendar, mapped to `BTC` for WBTC strategies and `50/50 BTC + USDC` for WBTC/USDC LP), Sharpe ratio (with a 1.5% stablecoin floor), 1–10 protocol risk score breakdown, interactive `-80%` to `+300%` Impermanent Loss curve (with optional Uniswap V3 concentrated approximation), 30-day rolling volatility charts, and the **Live Crypto News & NLP Sentiment Pulse** risk overlay.
- **Tab 3 — Protocol Comparison:** Benchmarks all 10 live strategies simultaneously in a sortable comparison table, interactive Risk-vs-Return TVL bubble plot, and automatic **Best Risk-Adjusted (Highest Sharpe)** vs. **Highest Raw Yield** callouts.
- **Tab 4 — Portfolio:** Modern Portfolio Theory allocator with 3 one-click investor archetypes (**Conservative Yield**, **Balanced Growth**, **Crypto-Native Alpha**), custom 0–100% strategy weights, annualized covariance-adjusted portfolio volatility ($\sigma_p = \sqrt{w^T \Sigma w}$), diversification benefit, 5-asset correlation heatmap, allocation donut, and 180-day portfolio backtest vs. 100% BTC & 100% ETH HODL.
- **Tab 5 — Monte Carlo:** 365-day **Monte Carlo VaR/CVaR Risk Engine** (`500` / `1,000` / `2,000` paths) calibrating EWMA ($\lambda=0.94$) or 365d equal-weight volatility, Historical Bootstrap fat-tail shocks or Normal GBM, fan chart + terminal distribution histogram, and an opt-in **Live News Volatility Stress** comparison table.
- **Tab 6 — Live Blockchain Data & Export:** Displays live contract/API provenance with one-click **Etherscan / Polygonscan verification links**, clarifies Ethereum `WBTC` (1:1 Bitcoin-backed ERC-20) and Polygon `USDC` vs. bridged `USDC.e` differences, and provides one-click exports for `simulation_results.csv`, `protocol_comparison.csv`, and print-ready **`defi_client_tearsheet.html`** (saveable as a 2-page PDF memo via browser `Ctrl+P`).

---

## Architecture Overview

```text
+-----------------------------------------------------------------------+
| 1. Data Layer (src/fetchers/* + src/data_fetcher.py)                  |
|    - On-chain RPC reads (Web3.py -> Alchemy Ethereum & Polygon)       |
|    - Public APIs (Lido, GeckoTerminal, DefiLlama, CoinGecko Demo)     |
|    - API-key-free Official RSS Feeds (CoinDesk, Cointelegraph, Decrypt)|
|    - Automatic JSON/CSV cache fallback (data/protocol_snapshot.json,  |
|      data/historical_prices.csv, data/news_snapshot.json)             |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
| 2. Modeling & NLP Engine (src/models.py, src/sentiment.py, report)   |
|    - APR -> APY compounding, RAY & per-second rate conversions        |
|    - Staking/Lending, Yield Farming, and 50/50 + V3 LP simulations    |
|    - 180-day Empirical Backtest, Max Drawdown & Markowitz MPT engine  |
|    - 365-day Monte Carlo VaR/CVaR engine (EWMA + Historical Bootstrap)  |
|    - VADER + CRYPTO_LEXICON NLP sentiment & tail-risk alert scorer    |
|    - Print-ready Client Investment Tear-Sheet HTML generator          |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
| 3. Interactive Dashboard (app.py)                                     |
|    - Sidebar controls + 3 Stress-Test Presets + @st.cache_data        |
|    - 6 interactive tabs with Plotly charts, CSV & HTML/PDF exports    |
+-----------------------------------------------------------------------+
```

Optional educational reference contract: [`contracts/YieldVaultSimulator.sol`](contracts/YieldVaultSimulator.sol) (Solidity `^0.8.20`, demonstrating `1e18`-scaled per-second yield accrual math for teaching purposes only).

---

## Verified Protocols, Networks & Data Sources

| Protocol | Network | Strategy / Asset | Data Source / Verified Contract Address |
| :--- | :--- | :--- | :--- |
| **Lido** | Ethereum | Liquid Staking — `ETH (stETH)` | Lido Public API (`eth-api.lido.fi/v1/protocol/steth/apr/sma` & `/last`) |
| **Aave V3** | Ethereum | Lending — `USDC`, `WETH` & `WBTC (Wrapped BTC)` | On-chain Pool `0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2` (`getReserveData`; WBTC token `0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599`, 8 decimals) |
| **Aave V3** | Polygon PoS | Lending — `USDC (Native)` & `WETH` | On-chain Pool `0x794a61358D6845594F94dc1DB02A252b5b4814aD` (`getReserveData`) |
| **Compound V3** | Ethereum | Yield Farming — `USDC` + live `COMP` rewards | On-chain Comet `0xc3d688B66703497DAA19211EEdff47f25384cdc3` + CoinGecko `COMP`/`USDC` spot price |
| **Uniswap V3** | Ethereum | LP (0.05%) — `WETH / USDC (0.05%)` | GeckoTerminal v2 pool `0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640` |
| **Uniswap V3** | Ethereum | LP (0.30%) — `WBTC / USDC (0.30%)` | GeckoTerminal v2 pool `0x99ac8cA7087fA4A2A1FB6357269965A2014ABc35` (1:1 Bitcoin-backed WBTC + native USDC) |
| **Uniswap V3** | Polygon PoS | LP (0.05%) — `WETH / USDC.e (0.05%)` | GeckoTerminal v2 pool `0x45dDa9cb7c25131DF268515131f647d726f50608` (uses bridged PoS `USDC.e` `0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174`, unlike Aave V3 Polygon which uses native `USDC` `0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359`) |
| **DefiLlama** | Cross-Chain | Protocol-Wide TVL (USD) | DefiLlama API (`api.llama.fi/tvl/{slug}` for `lido`, `aave`, `compound-finance`, `uniswap`) |
| **CoinGecko** | Market Data | 180-day daily price history & `COMP`/`USDC` prices | CoinGecko Demo API (`BTC`, `ETH`, `USDC`, `POL`, `AAVE`, `COMP`, `UNI`) |
| **Crypto RSS + VADER** | News & Sentiment | Live headline NLP & tail-risk alerts | Official RSS feeds (CoinDesk, Cointelegraph, Decrypt) + `vaderSentiment` (`src/fetchers/news_fetcher.py`, `src/sentiment.py`) |

---

## Live RSS + VADER NLP Sentiment Risk Overlay

Inside **Tab 2 (`2. Risk & News`)**, [`src/fetchers/news_fetcher.py`](src/fetchers/news_fetcher.py) and [`src/sentiment.py`](src/sentiment.py) provide an API-key-free behavioral risk overlay:
- **Official RSS Ingestion:** Parses up to 45 recent deduplicated headlines from **CoinDesk**, **Cointelegraph**, and **Decrypt** using Python's built-in `xml.etree.ElementTree`, auto-tagging each article as `BTC`, `ETH`, `DeFi`, or `Macro / Crypto` with automatic fallback to `data/news_snapshot.json`.
- **Transparent VADER + Crypto Lexicon:** Uses *VADER* (Hutto & Gilbert, 2014) augmented with a documented `CRYPTO_LEXICON` (`hack`, `exploit`, `depeg`, `drained`, `insolvency`, `bankrupt`, `slashing`, `liquidation`, `rugpull`, `inflow`, `approval`, `adoption`, `audited`, etc.) to score polarity in `[-1.0, +1.0]` and surface protocol tail-risk alerts.
- **Opt-In Behavioral Scenario Only:** Provides an ON/OFF `st.toggle` with instant strategy impact preview (`round(clamp(score * 40, -30, +30))`) synced with the sidebar price slider — core on-chain APY, Impermanent Loss, Backtest, Sharpe, and Markowitz MPT formulas remain 100% independent and unmutated.

---

## Tab 5: 365-Day Monte Carlo & VaR/CVaR Risk Engine

[`src/fetchers/coingecko_365d.py`](src/fetchers/coingecko_365d.py) and [`src/monte_carlo.py`](src/monte_carlo.py) calibrate forward simulation paths from 365 days of CoinGecko daily prices (`data/prices_365d_snapshot.json` fallback, then 180-day fallback):
- **Calibration & Shocks:** Supports RiskMetrics **EWMA ($\lambda=0.94$)** or **365d Equal-Weight** volatility, **Historical Bootstrap (Fat Tails)** or **Standard Normal (GBM)** shocks, and **Neutral (0% Drift)** or clamped **365d Empirical Drift** (`[-50%, +50%]`).
- **Strategy-Aware Path Mechanics:** Applies exact compounded APY, 50/50 AMM Impermanent Loss ($2\sqrt{r}/(1+r)$), optional V3 concentrated band multipliers, and gas fees across `500`–`2,000` trajectories, reporting **Median (P50)**, **95% VaR (P5 P&L)**, **95% CVaR (Worst 5% Mean)**, **Probability of Profit**, and **Prob. of Beating HODL**.
- **Live News Volatility Stress:** Opt-in `st.toggle` applies a clamped volatility multiplier (`[0.85x, 1.35x]`) and drift tilt (`[-15%, +10%]`) driven by active tail-risk alerts and VADER regime, displaying a side-by-side **Baseline vs. News-Stressed** comparison table.

---

## Standard Formulas vs. Project Modeling Assumptions

Every function in [`src/models.py`](src/models.py) is explicitly tagged in its docstring as `[STANDARD FORMULA]` or `[PROJECT MODELING ASSUMPTION]`:

| Component | Category | Formula / Rule Used |
| :--- | :--- | :--- |
| **APR to APY Compounding** | Standard Formula | `(1 + APR / n)^n - 1` (`n = 365` for Lido; `n = 31,536,000` seconds/yr for Aave V3 & Compound V3) |
| **Aave V3 Rate Conversion** | Standard Formula | `supply_apr = currentLiquidityRate / 1e27` (27-decimal RAY format) |
| **Compound V3 Base & COMP APR** | Standard Formula | `base_apr = (getSupplyRate * 31,536,000) / 1e18`; `comp_apr = (speed / scale * 31,536,000 * COMP_USD) / total_supply_usd` |
| **Uniswap V3 Fee APR** | Standard Formula | `(volume_24h_usd * fee_tier * 365) / pool_tvl_usd` (`0.0005` for 0.05% WETH pools, `0.003` for 0.30% WBTC/USDC) |
| **50/50 AMM Impermanent Loss** | Standard Formula | `(2 * sqrt(price_ratio)) / (1 + price_ratio) - 1` (`-5.72%` at `2.0x`) |
| **365-Day Volatility & Sharpe** | Standard Formula | `std(ln(P_t / P_{t-1})) * sqrt(365)`; `Sharpe = (annual_return - risk_free_rate) / effective_vol` |
| **Peak-to-Trough Max Drawdown** | Standard Formula | `min((V_t - running_max_t) / running_max_t)` over the 180-day empirical replay |
| **Markowitz Portfolio Vol** | Standard Formula | `sigma_p = sqrt(w^T * Sigma * w)` with `Sigma = 365 * Cov(r_daily)` |
| **1.5% Stablecoin Vol Floor** | Modeling Assumption | `effective_vol = max(raw_vol, 0.015)` and diagonal `Sigma[i,i] >= 0.015^2` on USDC strategies |
| **Constant-Rate Historical Replay** | Modeling Assumption | 180-day backtest replays real CoinGecko prices with constant current APY/Fee APR (DefiLlama discontinued free historical yield charts in Nov 2026) |
| **4.0% Risk-Free Benchmark** | Modeling Assumption | Default US T-Bill benchmark rate (user-adjustable `0.0%`–`10.0%`) |
| **Uncompounded Reward Claim** | Modeling Assumption | Compound V3 `total_apy = base_apy + comp_reward_apr` (rewards valued linearly without auto-compounding) |
| **Concentrated V3 Approx.** | Modeling Assumption | Educational symmetric band multiplier `1 / (1 - sqrt(P_min / P_max))`; fee accrual drops out of range |
| **1–10 Protocol Risk Score** | Modeling Assumption | Base `2.0` + TVL depth (`+0.0` / `+0.8` / `+1.8`) + Strategy (`+0.5` to `+3.0`) + Chain (`+0.0` Eth / `+0.8` Polygon) |

---

## Local Setup

1. **Prerequisites:** Python **3.12+** (tested on Python 3.12+ / 3.14.6) and free API credentials for Alchemy (Ethereum + Polygon) and CoinGecko Demo.

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Upgrade pip and install dependencies:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Configure local secrets (never commit `.env`):**
   Copy `.env.example` to `.env` and fill in your credentials:
   ```env
   ALCHEMY_ETH_URL=
   ALCHEMY_POLYGON_URL=
   COINGECKO_DEMO_API_KEY=
   ```

5. **Populate local cache / verify connections (optional):**
   ```bash
   python src/check_connections.py
   python src/data_fetcher.py
   ```

6. **Run the unit test suite:**
   ```bash
   pytest -v
   ```

7. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## Streamlit Community Cloud Deployment

`src/data_fetcher.py` uses `get_secret(key_name)`, which reads `os.getenv()` first and automatically falls back to `st.secrets` when deployed on Streamlit Community Cloud.

1. Push the repository to GitHub (`.gitignore` excludes `.env`, `.streamlit/secrets.toml`, and `.venv/`).
2. In Streamlit Community Cloud, create a new app pointing to `app.py`.
3. Open **App Settings -> Secrets** and paste the following TOML template with your real credentials:
   ```toml
   ALCHEMY_ETH_URL = ""
   ALCHEMY_POLYGON_URL = ""
   COINGECKO_DEMO_API_KEY = ""
   ```
4. Deploy the app and copy the generated public URL into the **Live Demo** placeholder at the top of this README.

---

*Disclaimer: Educational financial simulation tool for academic analysis (VESIM FIN Project 2). Not financial or investment advice.*
