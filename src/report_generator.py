"""Generate self-contained, print-ready executive HTML client tear-sheets."""

from __future__ import annotations

from datetime import datetime
import html
from typing import Any

import pandas as pd


def _format_utc(iso_str: str | None) -> str:
    """Format an ISO-8601 UTC timestamp cleanly."""
    if not iso_str:
        return "Unknown"
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return str(iso_str)


def _esc(value: Any) -> str:
    """Escape any dynamic text safely for HTML output."""
    return html.escape(str(value), quote=True)


def _fmt_usd(val: float) -> str:
    """Format a USD amount with minus sign before '$' when negative."""
    rounded = round(float(val), 2)
    return f"-${abs(rounded):,.2f}" if rounded < 0 else f"${abs(rounded):,.2f}"


def _fmt_signed_usd(val: float) -> str:
    """Format a signed USD delta with '+'/'-' before '$'."""
    rounded = round(float(val), 2)
    return f"-${abs(rounded):,.2f}" if rounded < 0 else f"+${abs(rounded):,.2f}"


def build_client_tearsheet_html(
    snapshot: dict[str, Any],
    strategy_label: str,
    params: dict[str, Any],
    sim: dict[str, Any],
    backtest: dict[str, Any],
    mpt_result: dict[str, Any] | None,
) -> str:
    """Build a self-contained, print-ready 2-page client portfolio tear-sheet HTML memo."""
    data_source = str(snapshot.get("data_source", "Cached"))
    fetched_label = _format_utc(snapshot.get("fetched_at"))
    badge_class = "badge-live" if data_source == "Live" else "badge-cached"

    principal = float(params.get("principal", 1000.0))
    days = int(params.get("days", 180))
    price_change_pct = float(params.get("volatile_price_change_pct", 0.0))
    gas_fee = float(params.get("gas_fee", 0.0))
    risk_free_rate_pct = float(params.get("risk_free_rate", 0.04)) * 100.0
    option = params.get("option")
    is_stable_selected = bool(getattr(option, "is_stablecoin_only", False))
    price_note = "1.00x (Stablecoin)" if is_stable_selected else f"{price_change_pct:+.0f}%"

    # Section 2: Markowitz Diversified Portfolio HTML
    if mpt_result and not mpt_result["holdings_df"].empty:
        holdings_rows_html = []
        for _, row in mpt_result["holdings_df"].iterrows():
            holdings_rows_html.append(
                "<tr>"
                f"<td>{_esc(row['Strategy'])}</td>"
                f"<td class='num'>{row['Weight (%)']:.1f}%</td>"
                f"<td class='num'>${row['Allocation (USD)']:,.2f}</td>"
                f"<td class='num'>{row['Live Rate (%)']:.2f}%</td>"
                f"<td class='num'>${row['Projected Final (USD)']:,.2f}</td>"
                f"<td class='num'>{row['Standalone Vol (%)']:.2f}%</td>"
                f"<td class='num'>{row['Risk Score (1-10)']:.1f}</td>"
                "</tr>"
            )
        holdings_table_html = "\n".join(holdings_rows_html)
        mpt_kpis_html = f"""
        <div class="kpi-grid kpi-grid-6">
          <div class="kpi-card">
            <div class="kpi-label">Projected Final Value</div>
            <div class="kpi-value">${mpt_result['portfolio_final_value']:,.2f}</div>
            <div class="kpi-sub">ROI: {mpt_result['portfolio_roi_pct'] * 100:+.2f}%</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Cov-Adjusted Volatility</div>
            <div class="kpi-value">{mpt_result['portfolio_volatility'] * 100:.2f}%</div>
            <div class="kpi-sub">Standalone Avg: {mpt_result['weighted_avg_standalone_vol'] * 100:.2f}%</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Diversification Benefit</div>
            <div class="kpi-value">{mpt_result['diversification_benefit'] * 100:.2f}%</div>
            <div class="kpi-sub">Vol Saved via MPT</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Portfolio Sharpe Ratio</div>
            <div class="kpi-value">{mpt_result['portfolio_sharpe']:.2f}</div>
            <div class="kpi-sub">Rf: {risk_free_rate_pct:.2f}%</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Portfolio Max Drawdown</div>
            <div class="kpi-value">{mpt_result['portfolio_max_drawdown'] * 100:.2f}%</div>
            <div class="kpi-sub">BTC DD: {mpt_result['btc_max_drawdown'] * 100:.2f}%</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Weighted Risk Score</div>
            <div class="kpi-value">{mpt_result['weighted_risk_score']:.1f} / 10</div>
            <div class="kpi-sub">Blended APY: {mpt_result['blended_apy'] * 100:.2f}%</div>
          </div>
        </div>
        <table>
          <thead>
            <tr>
              <th>Strategy Holding</th>
              <th class="num">Weight</th>
              <th class="num">Allocation</th>
              <th class="num">Live Rate</th>
              <th class="num">Proj. Final</th>
              <th class="num">Standalone Vol</th>
              <th class="num">Risk (1–10)</th>
            </tr>
          </thead>
          <tbody>
            {holdings_table_html}
          </tbody>
        </table>
        """
    else:
        mpt_kpis_html = (
            "<p class='muted'>No active Portfolio tab allocation selected (total weight = 0%).</p>"
        )

    # Section 3: Live 10-Strategy Snapshot Table
    snapshot_rows_html = []
    for rec in snapshot.get("strategies", []):
        proto = str(rec.get("protocol", ""))
        chain = str(rec.get("chain", ""))
        strat = str(rec.get("strategy", ""))
        asset = str(rec.get("asset", ""))
        base_rate_pct = float(rec.get("base_apy", rec.get("apy", 0.0))) * 100.0
        reward_apr_pct = float(rec.get("comp_reward_apr", rec.get("reward_apr", 0.0))) * 100.0
        tvl_usd = float(rec.get("protocol_tvl_usd") or 0.0)
        endpoint = (
            rec.get("contract_address")
            or rec.get("pool_address")
            or rec.get("source_url")
            or "N/A"
        )
        if "WBTC" in asset:
            provenance = "WBTC 1:1 BTC-backed ERC-20 (0x2260...C599, 8 dec)"
        elif chain == "Polygon" and "USDC.e" in asset:
            provenance = "Bridged PoS USDC.e (0x2791...4174)"
        elif chain == "Polygon" and "USDC (Native)" in asset:
            provenance = "Circle Native Polygon USDC (0x3c49...3359)"
        else:
            provenance = "Ethereum Mainnet / Canonical Asset"

        snapshot_rows_html.append(
            "<tr>"
            f"<td><strong>{_esc(proto)}</strong></td>"
            f"<td>{_esc(chain)}</td>"
            f"<td>{_esc(strat)}</td>"
            f"<td>{_esc(asset)}</td>"
            f"<td class='num'>{base_rate_pct:.2f}%</td>"
            f"<td class='num'>{reward_apr_pct:.2f}%</td>"
            f"<td class='num'>${tvl_usd / 1e9:.2f}B</td>"
            f"<td class='mono'>{_esc(endpoint)}</td>"
            f"<td>{_esc(provenance)}</td>"
            "</tr>"
        )
    snapshot_table_body = "\n".join(snapshot_rows_html)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DeFi Yield &amp; Risk Simulator (v2 Pro) — Client Portfolio Tear-Sheet</title>
  <style>
    :root {{
      --navy: #0f172a;
      --slate: #334155;
      --muted: #64748b;
      --border: #cbd5e1;
      --bg-soft: #f8fafc;
      --accent: #0f766e;
      --red: #b91c1c;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: var(--navy);
      background: #ffffff;
      margin: 0;
      padding: 24px;
      line-height: 1.42;
      font-size: 12px;
    }}
    .page {{
      max-width: 1020px;
      margin: 0 auto;
    }}
    .header {{
      background: var(--navy);
      color: #f8fafc;
      padding: 18px 22px;
      border-radius: 6px;
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      margin-bottom: 16px;
    }}
    .header h1 {{
      margin: 0 0 4px 0;
      font-size: 18px;
      letter-spacing: -0.01em;
    }}
    .header .subtitle {{
      margin: 0;
      color: #cbd5e1;
      font-size: 11.5px;
    }}
    .header-meta {{
      text-align: right;
      font-size: 11px;
      white-space: nowrap;
    }}
    .badge {{
      display: inline-block;
      padding: 3px 8px;
      border-radius: 999px;
      font-weight: 600;
      font-size: 10.5px;
      margin-bottom: 4px;
    }}
    .badge-live {{ background: #10b981; color: #052e16; }}
    .badge-cached {{ background: #f59e0b; color: #451a03; }}
    .section {{
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 14px 16px;
      margin-bottom: 14px;
      page-break-inside: avoid;
    }}
    .section h2 {{
      margin: 0 0 10px 0;
      font-size: 13.5px;
      color: var(--navy);
      border-bottom: 2px solid var(--navy);
      padding-bottom: 4px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .subhead {{
      margin: 10px 0 6px 0;
      font-size: 11.5px;
      font-weight: 700;
      color: var(--slate);
      text-transform: uppercase;
      letter-spacing: 0.02em;
    }}
    .params-bar {{
      background: var(--bg-soft);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 8px 10px;
      margin-bottom: 10px;
      font-size: 11px;
      color: var(--slate);
    }}
    .kpi-grid {{
      display: grid;
      gap: 8px;
      margin-bottom: 10px;
    }}
    .kpi-grid-5 {{ grid-template-columns: repeat(5, minmax(0, 1fr)); }}
    .kpi-grid-6 {{ grid-template-columns: repeat(6, minmax(0, 1fr)); }}
    .kpi-card {{
      background: var(--bg-soft);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 8px 9px;
    }}
    .kpi-label {{
      font-size: 10px;
      color: var(--muted);
      font-weight: 600;
      text-transform: uppercase;
    }}
    .kpi-value {{
      font-size: 14px;
      font-weight: 700;
      color: var(--navy);
      margin-top: 2px;
      font-variant-numeric: tabular-nums;
    }}
    .kpi-sub {{
      font-size: 10px;
      color: var(--slate);
      margin-top: 2px;
      font-variant-numeric: tabular-nums;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 10.5px;
      margin-top: 6px;
    }}
    th, td {{
      border-bottom: 1px solid var(--border);
      padding: 5px 6px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #e2e8f0;
      color: var(--navy);
      font-weight: 700;
      font-size: 10px;
      text-transform: uppercase;
    }}
    td.num, th.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    td.mono {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 9.5px;
      word-break: break-all;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }}
    .disclosure-box {{
      background: var(--bg-soft);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 9px 11px;
      font-size: 10.5px;
    }}
    .disclosure-box ul {{
      margin: 4px 0 0 16px;
      padding: 0;
    }}
    .disclosure-box li {{ margin-bottom: 3px; }}
    .muted {{ color: var(--muted); }}
    .footer {{
      text-align: center;
      font-size: 10px;
      color: var(--muted);
      border-top: 1px solid var(--border);
      padding-top: 8px;
      margin-top: 10px;
    }}
    .page-break {{ page-break-before: always; }}
    @media print {{
      @page {{
        size: letter;
        margin: 0.45in;
      }}
      body {{
        padding: 0;
        -webkit-print-color-adjust: exact;
        print-color-adjust: exact;
      }}
      .page {{ max-width: 100%; }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <header class="header">
      <div>
        <h1>DeFi Yield &amp; Risk Simulator (v2 Pro) — Client Portfolio Tear-Sheet</h1>
        <p class="subtitle">VESIM FIN Project 2 | On-Chain Yield, Empirical Backtest &amp; Markowitz MPT Advisory Memo</p>
      </div>
      <div class="header-meta">
        <span class="badge {badge_class}">Data Feed: {_esc(data_source)}</span><br />
        <span>Snapshot UTC: {_esc(fetched_label)}</span>
      </div>
    </header>

    <section class="section">
      <h2>Section 1 — Selected Strategy Analysis: {_esc(strategy_label)}</h2>
      <div class="params-bar">
        <strong>Active Inputs:</strong>
        Principal: <strong>${principal:,.2f}</strong> &nbsp;|&nbsp;
        Horizon: <strong>{days} days</strong> &nbsp;|&nbsp;
        Expected Price Move: <strong>{_esc(price_note)}</strong> &nbsp;|&nbsp;
        Gas Fee: <strong>${gas_fee:,.2f}</strong> &nbsp;|&nbsp;
        Risk-Free Rate (Rf): <strong>{risk_free_rate_pct:.2f}%</strong>
      </div>

      <div class="subhead">Forward Scenario Projection KPIs</div>
      <div class="kpi-grid kpi-grid-5">
        <div class="kpi-card">
          <div class="kpi-label">Projected Final Value</div>
          <div class="kpi-value">{_fmt_usd(sim['final_value'])}</div>
          <div class="kpi-sub">vs HODL: {_fmt_signed_usd(sim['final_value'] - sim['hodl_final_value'])}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Net Profit (USD)</div>
          <div class="kpi-value">{_fmt_usd(sim['net_profit'])}</div>
          <div class="kpi-sub">After {_fmt_usd(gas_fee)} gas</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Total ROI (%)</div>
          <div class="kpi-value">{sim['roi_pct'] * 100:.2f}%</div>
          <div class="kpi-sub">Ann: {sim['annualized_return'] * 100:.2f}%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">{_esc(sim['effective_rate_label'])}</div>
          <div class="kpi-value">{sim['effective_rate'] * 100:.2f}%</div>
          <div class="kpi-sub">Live protocol rate</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Impermanent Loss</div>
          <div class="kpi-value">{_esc(sim['il_display'])}</div>
          <div class="kpi-sub">{_esc(sim['il_delta'] or 'Single-asset (0% IL)')}</div>
        </div>
      </div>

      <div class="subhead">180-Day Historical Backtest KPIs ({_esc(backtest['start_date'])} &rarr; {_esc(backtest['end_date'])})</div>
      <div class="kpi-grid kpi-grid-5">
        <div class="kpi-card">
          <div class="kpi-label">Backtest Final Value</div>
          <div class="kpi-value">{_fmt_usd(backtest['final_value'])}</div>
          <div class="kpi-sub">vs HODL: {_fmt_signed_usd(backtest['vs_hodl_usd'])}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Realized Return</div>
          <div class="kpi-value">{backtest['total_return_pct'] * 100:.2f}%</div>
          <div class="kpi-sub">Ann: {backtest['annualized_return_pct'] * 100:.2f}%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Max Drawdown</div>
          <div class="kpi-value">{backtest['max_drawdown_pct'] * 100:.2f}%</div>
          <div class="kpi-sub">Peak-to-trough</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Realized Sharpe</div>
          <div class="kpi-value">{backtest['realized_sharpe']:.2f}</div>
          <div class="kpi-sub">Vol: {backtest['realized_volatility'] * 100:.2f}%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">vs. BTC HODL</div>
          <div class="kpi-value">{_fmt_signed_usd(backtest['vs_btc_usd'])}</div>
          <div class="kpi-sub">BTC Final: {_fmt_usd(backtest['btc_final_value'])}</div>
        </div>
      </div>
    </section>

    <section class="section">
      <h2>Section 2 — Markowitz Diversified Portfolio (Portfolio Tab MPT Allocation)</h2>
      {mpt_kpis_html}
    </section>

    <div class="page-break"></div>

    <section class="section">
      <h2>Section 3 — Live 10-Strategy Market Snapshot</h2>
      <p class="muted" style="margin: 0 0 6px 0; font-size: 10.5px;">
        <strong>Asset Provenance Note:</strong> Ethereum WBTC (<code>0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599</code>, 8 decimals) on Aave V3 and Uniswap V3 (0.30% pool <code>0x99ac8cA7087fA4A2A1FB6357269965A2014ABc35</code>) represents 1:1 Bitcoin-backed ERC-20 liquidity. On Polygon PoS, Uniswap V3 uses bridged <code>USDC.e</code> (<code>0x2791...4174</code>) whereas Aave V3 uses Circle native <code>USDC</code> (<code>0x3c49...3359</code>).
      </p>
      <table>
        <thead>
          <tr>
            <th>Protocol</th>
            <th>Chain</th>
            <th>Strategy</th>
            <th>Asset</th>
            <th class="num">Base Rate</th>
            <th class="num">Rew APR</th>
            <th class="num">Protocol TVL</th>
            <th>Contract / Pool / API</th>
            <th>Token Provenance</th>
          </tr>
        </thead>
        <tbody>
          {snapshot_table_body}
        </tbody>
      </table>
    </section>

    <section class="section">
      <h2>Section 4 — Methodology Disclosure</h2>
      <div class="two-col">
        <div class="disclosure-box">
          <strong>Standard Finance &amp; Markowitz Formulas (<code>[STANDARD FORMULA]</code>)</strong>
          <ul>
            <li><strong>APY Compounding:</strong> <code>(1 + APR / n)^n - 1</code> (Lido <code>n=365</code>; Aave V3 &amp; Compound V3 per-second <code>n=31,536,000</code>).</li>
            <li><strong>Uniswap V3 Fee APR:</strong> <code>(24h Volume &times; Fee Tier &times; 365) / Pool TVL</code> (<code>0.05%</code> WETH pools; <code>0.30%</code> WBTC/USDC).</li>
            <li><strong>50/50 AMM IL &amp; Max Drawdown:</strong> <code>IL = 2&radic;r/(1+r) - 1</code>; <code>MDD = min((V_t - max_t)/max_t)</code>.</li>
            <li><strong>Markowitz Portfolio Volatility &amp; Sharpe:</strong> <code>&sigma;_p = &radic;(w^T &Sigma; w)</code> where <code>&Sigma; = 365 &times; Cov(r_daily)</code>; <code>Sharpe = (R_p - R_f) / max(&sigma;_p, 0.015)</code>.</li>
          </ul>
        </div>
        <div class="disclosure-box">
          <strong>Project Modeling Assumptions (<code>[MODELING ASSUMPTION]</code>)</strong>
          <ul>
            <li><strong>1.5% Stablecoin Volatility Floor:</strong> Diagonal variance for USDC-only holdings is floored at <code>0.015&sup2;</code> so stablecoin Sharpe ratios remain interpretable.</li>
            <li><strong>Constant Current Yields in 180-Day Backtest:</strong> Replays real 180-day CoinGecko prices while holding today's live APY/Fee APR constant (DefiLlama discontinued free historical yield charts in Nov 2026).</li>
            <li><strong>Uncompounded Rewards &amp; V3 Band Approx.:</strong> Compound V3 COMP rewards accrue linearly without auto-compounding; concentrated V3 uses symmetric band multiplier <code>1 / (1 - &radic;(P_min/P_max))</code>.</li>
            <li><strong>1–10 Heuristic Risk Rubric:</strong> Weighted combination of protocol TVL depth, strategy complexity, and chain settlement/bridge risk.</li>
          </ul>
        </div>
      </div>
    </section>

    <footer class="footer">
      Educational financial simulation tool for academic analysis (VESIM FIN Project 2). Not financial or investment advice.
    </footer>
  </div>
</body>
</html>
"""
