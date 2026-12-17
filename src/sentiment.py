"""VADER NLP + transparent DeFi/crypto lexicon sentiment & risk alert engine."""

from __future__ import annotations

import re
from typing import Any

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Transparent domain-specific DeFi/crypto lexicon augmenting VADER (Hutto & Gilbert, 2014).
# Scores reflect VADER's standard [-4.0, +4.0] valence scale.
CRYPTO_LEXICON: dict[str, float] = {
    # High-severity protocol/market risk & negative flow terms
    "hack": -3.5,
    "exploit": -3.5,
    "depeg": -3.5,
    "drained": -3.2,
    "drains": -3.2,
    "insolvency": -3.5,
    "bankrupt": -3.5,
    "slashing": -3.0,
    "liquidation": -2.4,
    "liquidations": -2.4,
    "rugpull": -3.8,
    "lawsuit": -2.2,
    "outflow": -1.8,
    "outflows": -1.8,
    "plunge": -2.5,
    "crash": -2.8,
    "bearish": -2.2,
    # Constructive flow, adoption, and institutional catalyst terms
    "inflow": 1.8,
    "inflows": 1.8,
    "approval": 2.2,
    "approved": 2.2,
    "adoption": 2.0,
    "institutional": 1.5,
    "upgrade": 1.8,
    "bullish": 2.2,
    "rally": 2.4,
    "surge": 2.2,
    "record": 1.4,
    "audited": 1.8,
}

RISK_ALERT_KEYWORDS: tuple[str, ...] = (
    "hack",
    "exploit",
    "depeg",
    "drained",
    "insolvency",
    "bankrupt",
    "slashing",
    "rugpull",
    "sec lawsuit",
)


def create_crypto_sentiment_analyzer() -> SentimentIntensityAnalyzer:
    """Return a VADER SentimentIntensityAnalyzer augmented with CRYPTO_LEXICON."""
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(CRYPTO_LEXICON)
    return analyzer


def classify_regime(compound_score: float) -> str:
    """Classify a VADER compound score [-1, +1] into Bullish, Bearish, or Neutral."""
    if compound_score >= 0.05:
        return "Bullish"
    if compound_score <= -0.05:
        return "Bearish"
    return "Neutral"


def detect_risk_keywords(headline: str) -> list[str]:
    """Return matched high-severity risk-alert keywords for a headline."""
    hits: list[str] = []
    for kw in RISK_ALERT_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", headline, flags=re.IGNORECASE):
            hits.append(kw)
    return hits


def score_headline(
    headline: str,
    analyzer: SentimentIntensityAnalyzer | None = None,
) -> dict[str, Any]:
    """Score a single headline using VADER + CRYPTO_LEXICON and flag risk alerts."""
    engine = analyzer or create_crypto_sentiment_analyzer()
    scores = engine.polarity_scores(headline)
    compound = float(scores["compound"])
    return {
        "compound": compound,
        "regime": classify_regime(compound),
        "risk_keywords": detect_risk_keywords(headline),
    }


def map_sentiment_to_price_change_pct(overall_score: float) -> int:
    """[BEHAVIORAL SENTIMENT SCENARIO] Map overall score [-1, +1] to clamped [-30%, +30%] move."""
    return int(round(max(-30.0, min(30.0, float(overall_score) * 40.0))))


def analyze_news_sentiment(news_data: dict[str, Any] | list[dict[str, Any]]) -> dict[str, Any]:
    """Score all headlines, compute category averages, flag risk alerts, and suggest scenario move."""
    if isinstance(news_data, dict):
        articles = list(news_data.get("articles", []))
        fetched_at_utc = str(news_data.get("fetched_at_utc", ""))
        is_fallback = bool(news_data.get("is_fallback", False))
    else:
        articles = list(news_data)
        fetched_at_utc = ""
        is_fallback = False

    analyzer = create_crypto_sentiment_analyzer()
    scored_articles: list[dict[str, Any]] = []
    risk_alerts: list[dict[str, Any]] = []

    bullish_count = 0
    neutral_count = 0
    bearish_count = 0

    for art in articles:
        title = str(art.get("title", "")).strip()
        if not title:
            continue
        scored = score_headline(title, analyzer=analyzer)
        compound = scored["compound"]
        regime = scored["regime"]
        risk_keywords = scored["risk_keywords"]

        if regime == "Bullish":
            bullish_count += 1
        elif regime == "Bearish":
            bearish_count += 1
        else:
            neutral_count += 1

        enriched = dict(art)
        enriched["score"] = round(compound, 4)
        enriched["sentiment"] = regime
        enriched["risk_keywords"] = risk_keywords
        scored_articles.append(enriched)

        if risk_keywords:
            risk_alerts.append(
                {
                    "title": title,
                    "source": str(art.get("source", "")),
                    "category": str(art.get("category", "Macro / Crypto")),
                    "score": round(compound, 4),
                    "matched_keywords": risk_keywords,
                    "link": str(art.get("link", "")),
                    "published_display": str(art.get("published_display", "")),
                }
            )

    article_count = len(scored_articles)
    overall_score = (
        sum(a["score"] for a in scored_articles) / article_count if article_count > 0 else 0.0
    )
    overall_regime = classify_regime(overall_score)

    category_scores: dict[str, dict[str, Any]] = {}
    for cat in ("BTC", "ETH", "DeFi"):
        cat_items = [
            a
            for a in scored_articles
            if a.get("category") == cat or cat in (a.get("matched_categories") or [])
        ]
        if cat_items:
            avg = sum(a["score"] for a in cat_items) / len(cat_items)
            category_scores[cat] = {
                "score": round(avg, 4),
                "regime": classify_regime(avg),
                "count": len(cat_items),
            }
        else:
            category_scores[cat] = {
                "score": 0.0,
                "regime": "Neutral",
                "count": 0,
            }

    suggested_price_change_pct = map_sentiment_to_price_change_pct(overall_score)

    return {
        "fetched_at_utc": fetched_at_utc,
        "is_fallback": is_fallback,
        "overall_score": round(overall_score, 4),
        "overall_regime": overall_regime,
        "article_count": article_count,
        "bullish_count": bullish_count,
        "neutral_count": neutral_count,
        "bearish_count": bearish_count,
        "category_scores": category_scores,
        "risk_alerts": risk_alerts,
        "suggested_price_change_pct": suggested_price_change_pct,
        "scored_articles": scored_articles,
    }
