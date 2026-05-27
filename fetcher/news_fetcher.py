"""
news_fetcher.py — Fetches news articles from multiple sources.

Two modes:
  Platform mode — runs all queries in config.SEARCH_QUERIES across NewsAPI
                  and pulls from config.RSS_FEEDS (curated per platform)
  Custom mode   — single keyword query, falls back to Google News RSS

Deduplication is by URL across all sources and queries.
"""

import requests
import feedparser
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
import re
import config


def _strip_html(text: str) -> str:
    return BeautifulSoup(text, "lxml").get_text(separator=" ").strip()


# ── NewsAPI ────────────────────────────────────────────────────────────────────

def _fetch_newsapi_query(query: str) -> list[dict]:
    if not config.NEWS_API_KEY:
        return []
    try:
        response = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q":        query,
                "language": "en",
                "sortBy":   "publishedAt",
                "pageSize": 20,
                "from":     (datetime.utcnow() - timedelta(days=14)).strftime("%Y-%m-%d"),
                "apiKey":   config.NEWS_API_KEY,
            },
            timeout=10,
        )
        response.raise_for_status()
        return [_normalize_newsapi(a) for a in response.json().get("articles", [])]
    except Exception as e:
        print(f"[NewsAPI] Error for '{query[:45]}': {e}")
        return []


def _normalize_newsapi(item: dict) -> dict:
    return {
        "title":        item.get("title", ""),
        "description":  item.get("description", ""),
        "content":      re.sub(r"\[\+\d+ chars\]", "", item.get("content") or ""),
        "url":          item.get("url", ""),
        "source":       item.get("source", {}).get("name", "Unknown"),
        "published_at": item.get("publishedAt", ""),
    }


# ── RSS feeds ──────────────────────────────────────────────────────────────────

def _fetch_rss(url: str) -> list[dict]:
    try:
        feed = feedparser.parse(url)
        results = []
        for entry in feed.entries[:15]:
            results.append({
                "title":        entry.get("title", ""),
                "description":  _strip_html(entry.get("summary", "")),
                "content":      "",
                "url":          entry.get("link", ""),
                "source":       feed.feed.get("title", url),
                "published_at": entry.get("published", ""),
            })
        return results
    except Exception as e:
        print(f"[RSS] Error {url[:55]}: {e}")
        return []


def _fetch_google_rss(query: str) -> list[dict]:
    q = query.replace(" ", "+")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    results = _fetch_rss(url)
    for r in results:
        r["source"] = r["source"] or "Google News"
    return results


# ── Deduplication ──────────────────────────────────────────────────────────────

def _deduplicate(articles: list[dict], limit: int) -> list[dict]:
    seen, unique = set(), []
    for a in articles:
        key = a["url"] or a["title"]
        if key and key not in seen and (a["title"] or a["description"]):
            seen.add(key)
            unique.append(a)
    return unique[:limit]


# ── Public API ─────────────────────────────────────────────────────────────────

def fetch_articles(industry: str | None = None) -> list[dict]:
    """
    Pass industry=None to run the configured platform scan (uses config.SEARCH_QUERIES
    and config.RSS_FEEDS). Pass a custom string for a focused single-topic scan.
    """
    articles: list[dict] = []
    slugs = [s.lower() for s in config.PLATFORM_INDUSTRY_SLUGS]

    is_platform_scan = (
        industry is None or
        (industry.lower() in slugs)
    )

    if is_platform_scan:
        print(f"[Fetcher] Running {config.PLATFORM_NAME} multi-query scan...")

        if config.NEWS_API_KEY:
            for query in config.SEARCH_QUERIES:
                batch = _fetch_newsapi_query(query)
                print(f"  NewsAPI '{query[:50]}' → {len(batch)} articles")
                articles += batch
        else:
            print("[Fetcher] No NEWS_API_KEY — using RSS only.")

        for rss_url in config.RSS_FEEDS:
            batch = _fetch_rss(rss_url)
            print(f"  RSS {rss_url[:55]} → {len(batch)} articles")
            articles += batch

        # Always add Google News for the platform topic as a rich fallback
        for q in config.SEARCH_QUERIES[:4]:
            articles += _fetch_google_rss(q)

    else:
        print(f"[Fetcher] Custom scan: '{industry}'")
        if config.NEWS_API_KEY:
            articles += _fetch_newsapi_query(industry)
        if len(articles) < 5:
            print("[Fetcher] Falling back to Google News RSS...")
            articles += _fetch_google_rss(industry)

    result = _deduplicate(articles, config.MAX_ARTICLES)
    print(f"[Fetcher] {len(result)} unique articles after deduplication.")
    return result
