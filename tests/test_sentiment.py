"""Offline unit tests for RSS news parsing, tagging, fallback cache, and VADER sentiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fetchers.news_fetcher import (
    deduplicate_and_sort_articles,
    fetch_crypto_news,
    parse_rss_xml,
    tag_headline_category,
)
from src.sentiment import (
    analyze_news_sentiment,
    map_sentiment_to_price_change_pct,
    score_headline,
)

SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8" ?>
<rss version="2.0">
  <channel>
    <title>Sample Crypto Feed</title>
    <item>
      <title>Institutional Bitcoin ETF inflows surge to record high</title>
      <link>https://example.com/btc-etf</link>
      <pubDate>Sun, 13 Dec 2026 08:00:00 GMT</pubDate>
      <description>&lt;p&gt;Spot &lt;b&gt;Bitcoin&lt;/b&gt; demand accelerates across funds.&lt;/p&gt;</description>
    </item>
    <item>
      <title>Institutional Bitcoin ETF inflows surge to record high!</title>
      <link>https://example.com/btc-etf-dup</link>
      <pubDate>Sun, 13 Dec 2026 07:30:00 GMT</pubDate>
      <description>Duplicate headline with trailing punctuation.</description>
    </item>
    <item>
      <title>Protocol exploit drains $50M and causes USDC depeg</title>
      <link>https://example.com/usdc-exploit</link>
      <pubDate>Sun, 13 Dec 2026 09:00:00 GMT</pubDate>
      <description>&lt;div&gt;DeFi liquidity pool drained.&lt;/div&gt;</description>
    </item>
    <item>
      <title>Ethereum Layer-2 activity climbs after network upgrade</title>
      <link>https://example.com/eth-l2</link>
      <pubDate>Sun, 13 Dec 2026 06:00:00 GMT</pubDate>
      <description>WETH and stETH gas costs fall.</description>
    </item>
    <item>
      <title>Central bank holds benchmark interest rates steady</title>
      <link>https://example.com/macro</link>
      <pubDate>Sun, 13 Dec 2026 05:00:00 GMT</pubDate>
      <description>Broad market macro update.</description>
    </item>
  </channel>
</rss>
"""


def test_parse_rss_xml_strips_html_and_deduplicates() -> None:
    """Verify XML parsing strips HTML tags, sorts newest-first, and deduplicates normalized titles."""
    parsed = parse_rss_xml(SAMPLE_RSS_XML, source_name="TestFeed")
    assert len(parsed) == 5
    assert "<p>" not in parsed[0]["summary"]
    assert "<b>" not in parsed[0]["summary"]

    deduped = deduplicate_and_sort_articles(parsed, max_items=45)
    assert len(deduped) == 4
    assert deduped[0]["title"] == "Protocol exploit drains $50M and causes USDC depeg"
    assert deduped[1]["title"] == "Institutional Bitcoin ETF inflows surge to record high"


def test_headline_category_tagging() -> None:
    """Verify word-boundary keyword matching assigns BTC, ETH, DeFi, or Macro / Crypto."""
    assert tag_headline_category("Spot Bitcoin ETF sees record BTC volume") == "BTC"
    assert tag_headline_category("Ethereum Layer-2 rollup lowers ETH fees") == "ETH"
    assert tag_headline_category("Aave and Uniswap DeFi TVL rises on Polygon") == "DeFi"
    assert tag_headline_category("Global bond yields steady ahead of CPI release") == "Macro / Crypto"
    # Ensure 'eth' inside unrelated words like 'whether' or 'together' does not falsely tag ETH.
    assert tag_headline_category("Debate continues over whether markets rally together") == "Macro / Crypto"


def test_vader_crypto_lexicon_and_risk_alerts() -> None:
    """Verify domain lexicon scores exploits Bearish with risk_alerts and inflows Bullish."""
    bearish = score_headline("Protocol exploit drains $50M and causes USDC depeg")
    assert bearish["regime"] == "Bearish"
    assert bearish["compound"] <= -0.5
    assert "exploit" in bearish["risk_keywords"]
    assert "depeg" in bearish["risk_keywords"]

    bullish = score_headline("Institutional Bitcoin ETF inflows surge to record high")
    assert bullish["regime"] == "Bullish"
    assert bullish["compound"] >= 0.3
    assert bullish["risk_keywords"] == []


def test_sentiment_scenario_mapping_clamping() -> None:
    """Verify sentiment-to-price move clamps strictly within [-30, +30]."""
    assert map_sentiment_to_price_change_pct(1.0) == 30
    assert map_sentiment_to_price_change_pct(0.9) == 30
    assert map_sentiment_to_price_change_pct(-1.0) == -30
    assert map_sentiment_to_price_change_pct(-0.85) == -30
    assert map_sentiment_to_price_change_pct(0.25) == 10
    assert map_sentiment_to_price_change_pct(0.0) == 0


def test_offline_news_snapshot_fallback_and_analysis(tmp_path: Path) -> None:
    """Verify fetch_crypto_news falls back cleanly to data/news_snapshot.json when feeds fail."""
    fixture_snapshot = tmp_path / "news_snapshot.json"
    sample_articles = deduplicate_and_sort_articles(
        parse_rss_xml(SAMPLE_RSS_XML, source_name="OfflineFeed")
    )
    fixture_snapshot.write_text(
        json.dumps({"fetched_at_utc": "2026-12-13T09:00:00+00:00", "articles": sample_articles}),
        encoding="utf-8",
    )

    fallback_payload = fetch_crypto_news(
        feeds=(("BrokenFeed", "http://127.0.0.1:9/unreachable.xml"),),
        snapshot_path=fixture_snapshot,
        timeout=1,
    )
    assert fallback_payload["is_fallback"] is True
    assert len(fallback_payload["articles"]) == 4

    summary = analyze_news_sentiment(fallback_payload)
    assert summary["article_count"] == 4
    assert summary["is_fallback"] is True
    assert len(summary["risk_alerts"]) == 1
    assert summary["category_scores"]["BTC"]["count"] >= 1
    assert summary["category_scores"]["ETH"]["count"] >= 1
    assert summary["category_scores"]["DeFi"]["count"] >= 1
    assert -30 <= summary["suggested_price_change_pct"] <= 30

    # Also verify the repository's real cached snapshot loads cleanly if present.
    repo_snapshot = PROJECT_ROOT / "data" / "news_snapshot.json"
    if repo_snapshot.exists():
        real_fallback = fetch_crypto_news(
            feeds=(("BrokenFeed", "http://127.0.0.1:9/unreachable.xml"),),
            snapshot_path=repo_snapshot,
            timeout=1,
        )
        assert real_fallback["is_fallback"] is True
        assert len(real_fallback["articles"]) > 0
