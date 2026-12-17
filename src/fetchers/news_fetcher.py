"""Fetch and normalize live crypto & DeFi headlines from official public RSS feeds."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import html
import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
NEWS_SNAPSHOT_PATH = PROJECT_ROOT / "data" / "news_snapshot.json"

TIMEOUT_SECONDS = 8
MAX_HEADLINES = 45
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
RSS_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}

RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
)

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "BTC": ("bitcoin", "btc", "wbtc", "satoshi", "spot bitcoin"),
    "ETH": ("ethereum", "eth", "ether", "steth", "weth", "vitalik", "layer-2", "l2"),
    "DeFi": (
        "defi",
        "aave",
        "lido",
        "uniswap",
        "compound",
        "polygon",
        "usdc",
        "stablecoin",
        "staking",
        "liquidity",
        "tvl",
        "yield",
        "dex",
        "amm",
        "smart contract",
    ),
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _strip_html(raw_text: str | None) -> str:
    """Remove HTML tags, unescape entities, and collapse extra whitespace."""
    if not raw_text:
        return ""
    unescaped = html.unescape(raw_text)
    cleaned = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _normalize_title(title: str) -> str:
    """Normalize headline text for case-insensitive deduplication."""
    return _NON_ALNUM_RE.sub(" ", title.lower()).strip()


def _parse_pub_date(raw_date: str | None) -> datetime:
    """Parse an RSS RFC-2822 or ISO-8601 publication timestamp into UTC datetime."""
    if raw_date and raw_date.strip():
        text = raw_date.strip()
        try:
            dt = parsedate_to_datetime(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            try:
                dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc)
            except Exception:
                pass
    return datetime.now(timezone.utc)


def _count_keyword_hits(text: str, keywords: tuple[str, ...]) -> int:
    """Count distinct keyword matches using whole-word boundaries."""
    hits = 0
    for kw in keywords:
        pattern = rf"\b{re.escape(kw)}\b"
        if re.search(pattern, text, flags=re.IGNORECASE):
            hits += 1
    return hits


def tag_headline_category(title: str, summary: str = "") -> str:
    """Tag a headline with BTC, ETH, DeFi, or Macro / Crypto using word-boundary keywords."""
    title_counts = {
        cat: _count_keyword_hits(title, kws) for cat, kws in CATEGORY_KEYWORDS.items()
    }
    max_title = max(title_counts.values())
    if max_title > 0:
        for cat in ("DeFi", "BTC", "ETH"):
            if title_counts[cat] == max_title:
                return cat

    combined = f"{title} {summary}".strip()
    combined_counts = {
        cat: _count_keyword_hits(combined, kws) for cat, kws in CATEGORY_KEYWORDS.items()
    }
    max_combined = max(combined_counts.values())
    if max_combined > 0:
        for cat in ("DeFi", "BTC", "ETH"):
            if combined_counts[cat] == max_combined:
                return cat

    return "Macro / Crypto"


def _matched_categories(title: str, summary: str = "") -> list[str]:
    """Return all asset/category tags matched in title or summary."""
    combined = f"{title} {summary}".strip()
    matched = [
        cat for cat, kws in CATEGORY_KEYWORDS.items() if _count_keyword_hits(combined, kws) > 0
    ]
    return matched or ["Macro / Crypto"]


def _child_text(element: ET.Element, *tag_names: str) -> str:
    """Extract first matching child element text, ignoring XML namespaces if present."""
    for name in tag_names:
        direct = element.find(name)
        if direct is not None and direct.text:
            return direct.text
    for child in element:
        local = child.tag.split("}")[-1]
        if local in tag_names and child.text:
            return child.text
    return ""


def parse_rss_xml(xml_text: str, source_name: str) -> list[dict[str, Any]]:
    """Parse RSS XML bytes/string into normalized article dictionaries."""
    root = ET.fromstring(xml_text)
    items = root.findall(".//item")
    if not items:
        items = [el for el in root.iter() if el.tag.split("}")[-1] == "entry"]

    articles: list[dict[str, Any]] = []
    for item in items:
        title = _strip_html(_child_text(item, "title"))
        if not title:
            continue

        link = _child_text(item, "link").strip()
        if not link:
            for child in item:
                if child.tag.split("}")[-1] == "link" and child.attrib.get("href"):
                    link = child.attrib["href"].strip()
                    break

        description = _strip_html(_child_text(item, "description", "summary", "content"))
        pub_raw = _child_text(item, "pubDate", "published", "updated")
        pub_dt = _parse_pub_date(pub_raw)
        category = tag_headline_category(title, description)

        articles.append(
            {
                "source": source_name,
                "title": title,
                "summary": description[:280],
                "link": link,
                "category": category,
                "matched_categories": _matched_categories(title, description),
                "published_utc": pub_dt.isoformat(),
                "published_display": pub_dt.strftime("%Y-%m-%d %H:%M UTC"),
            }
        )

    return articles


def _load_news_snapshot(snapshot_path: Path = NEWS_SNAPSHOT_PATH) -> dict[str, Any] | None:
    """Load cached news snapshot from disk if present and valid."""
    if not snapshot_path.exists():
        return None
    try:
        with snapshot_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("articles"), list):
            return data
    except Exception:
        return None
    return None


def _save_news_snapshot(payload: dict[str, Any], snapshot_path: Path = NEWS_SNAPSHOT_PATH) -> None:
    """Persist fetched news headlines to data/news_snapshot.json."""
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    with snapshot_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def deduplicate_and_sort_articles(
    articles: list[dict[str, Any]],
    max_items: int = MAX_HEADLINES,
) -> list[dict[str, Any]]:
    """Sort articles newest-first, deduplicate by normalized title, and cap to max_items."""
    sorted_articles = sorted(
        articles,
        key=lambda a: str(a.get("published_utc", "")),
        reverse=True,
    )
    seen_titles: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for art in sorted_articles:
        norm = _normalize_title(str(art.get("title", "")))
        if not norm or norm in seen_titles:
            continue
        seen_titles.add(norm)
        deduped.append(art)
        if len(deduped) >= max_items:
            break
    return deduped


def fetch_crypto_news(
    feeds: tuple[tuple[str, str], ...] = RSS_FEEDS,
    snapshot_path: Path = NEWS_SNAPSHOT_PATH,
    timeout: int = TIMEOUT_SECONDS,
    max_items: int = MAX_HEADLINES,
) -> dict[str, Any]:
    """Fetch live RSS crypto headlines across configured feeds, with JSON cache fallback."""
    collected: list[dict[str, Any]] = []
    sources_ok: list[str] = []
    sources_failed: list[str] = []

    for source_name, url in feeds:
        try:
            response = requests.get(url, headers=RSS_HEADERS, timeout=timeout)
            response.raise_for_status()
            parsed = parse_rss_xml(response.text, source_name=source_name)
            if parsed:
                collected.extend(parsed)
                sources_ok.append(source_name)
            else:
                sources_failed.append(source_name)
        except Exception:
            sources_failed.append(source_name)

    deduped = deduplicate_and_sort_articles(collected, max_items=max_items)
    if deduped:
        fetched_at = datetime.now(timezone.utc).isoformat()
        snapshot_payload = {
            "fetched_at_utc": fetched_at,
            "articles": deduped,
        }
        _save_news_snapshot(snapshot_payload, snapshot_path=snapshot_path)
        return {
            "fetched_at_utc": fetched_at,
            "is_fallback": False,
            "sources_ok": sources_ok,
            "sources_failed": sources_failed,
            "articles": deduped,
        }

    cached = _load_news_snapshot(snapshot_path=snapshot_path)
    if cached:
        return {
            "fetched_at_utc": str(cached.get("fetched_at_utc", "")),
            "is_fallback": True,
            "sources_ok": [],
            "sources_failed": sources_failed,
            "articles": list(cached.get("articles", []))[:max_items],
        }

    return {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_fallback": True,
        "sources_ok": [],
        "sources_failed": sources_failed,
        "articles": [],
    }
