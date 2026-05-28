"""
data_collection.py
Fetches trend signals from multiple sources.

Real sources (always active)
  Google Trends   — pytrends
  Reddit          — public JSON API (no auth)
  NewsAPI         — requires NEWS_API_KEY in .env

Real sources (active when credentials are present in .env)
  TikTok          — TikTok Research API  (TIKTOK_CLIENT_KEY + TIKTOK_CLIENT_SECRET)
  Instagram       — instagrapi           (INSTAGRAM_USERNAME + INSTAGRAM_PASSWORD)

Simulated fallback
  All of the above fall back to SocialMediaSimulator when credentials
  are absent or an API call fails.

All collectors implement:
    .collect(keywords: list[str]) -> dict[str, float]   (scores 0–100)
"""

import time
import random
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from salon_intelligence import config


# ── Helpers ───────────────────────────────────────────────────────────────────

def _day_seed() -> int:
    """Seed based on today's date so simulated scores are stable within a day."""
    return int(datetime.now().strftime("%Y%m%d"))


def _normalize_dict(scores: dict, lo: float = 0, hi: float = 100) -> dict:
    """Min-max normalize a score dict to [lo, hi]."""
    values = list(scores.values())
    vmin, vmax = min(values), max(values)
    if vmax == vmin:
        return {k: 50.0 for k in scores}
    return {
        k: lo + (v - vmin) / (vmax - vmin) * (hi - lo)
        for k, v in scores.items()
    }


# ── 1. Google Trends ──────────────────────────────────────────────────────────

class GoogleTrendsCollector:
    """
    Pulls relative search interest (0–100) from Google Trends via pytrends.
    Uses Korean geo and language by default.
    Falls back to simulated scores when the API is rate-limited or unavailable.
    """

    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            from pytrends.request import TrendReq
            self._client = TrendReq(
                hl=config.GTRENDS_LANGUAGE,
                tz=540,          # KST (UTC+9)
                timeout=(10, 25),
                retries=1,
                backoff_factor=0.5,
            )
        return self._client

    def _fetch_batch(self, keywords: list) -> dict:
        """Fetch ≤5 keywords in one API call."""
        try:
            pt = self._get_client()
            pt.build_payload(
                keywords,
                timeframe=config.GTRENDS_TIMEFRAME,
                geo=config.GTRENDS_GEO,
            )
            df = pt.interest_over_time()

            if df.empty:
                return {kw: 0.0 for kw in keywords}
            if "isPartial" in df.columns:
                df = df.drop(columns=["isPartial"])

            return {kw: float(df[kw].mean()) if kw in df.columns else 0.0
                    for kw in keywords}

        except Exception as exc:
            print(f"  [GoogleTrends] Batch failed ({type(exc).__name__}): {exc}")
            return {kw: None for kw in keywords}  # None flags fallback needed

    def collect(self, keywords: list) -> dict:
        print("[GoogleTrends] Fetching data...")
        all_scores: dict = {}
        batches = [keywords[i:i + 5] for i in range(0, len(keywords), 5)]

        for i, batch in enumerate(batches):
            scores = self._fetch_batch(batch)
            all_scores.update(scores)
            if i < len(batches) - 1:
                time.sleep(2)

        # If any scores are None (API error), fall back to simulated
        failed = [kw for kw, v in all_scores.items() if v is None]
        if failed:
            print(f"  [GoogleTrends] Falling back to simulation for: {failed}")
            fallback = SocialMediaSimulator().collect_google_fallback(failed)
            for kw in failed:
                all_scores[kw] = fallback[kw]

        # Replace any remaining None/NaN
        all_scores = {kw: v if v is not None else 50.0 for kw, v in all_scores.items()}
        print(f"  [GoogleTrends] Done — {len(all_scores)} keywords")
        return all_scores


# ── 2. Reddit ─────────────────────────────────────────────────────────────────

class RedditCollector:
    """
    Searches Reddit for keyword mentions using the public JSON API.
    No OAuth required; returns normalized mention score (0–100).
    """

    _SEARCH_URL = "https://www.reddit.com/search.json"
    _HEADERS    = {"User-Agent": "SalonTrendScanner/1.0 (research)"}

    def _query(self, keyword: str) -> dict:
        params = {
            "q":    keyword,
            "sort": "new",
            "limit": 100,
            "t":    "month",
        }
        try:
            resp = requests.get(
                self._SEARCH_URL,
                params=params,
                headers=self._HEADERS,
                timeout=10,
            )
            if resp.status_code == 429:
                print(f"  [Reddit] Rate-limited on '{keyword}' — will simulate")
                return None
            if resp.status_code == 200:
                posts = resp.json().get("data", {}).get("children", [])
                scores = [p["data"].get("score", 0) for p in posts]
                return {
                    "count":     len(posts),
                    "avg_score": float(np.mean(scores)) if scores else 0.0,
                }
        except Exception as exc:
            print(f"  [Reddit] Error for '{keyword}': {exc}")
        return None

    def collect(self, keywords: list) -> dict:
        print("[Reddit] Fetching data...")
        raw: dict = {}
        for kw in keywords:
            result = self._query(kw)
            raw[kw] = result
            time.sleep(0.8)  # stay within free-tier rate limit

        # Separate successful and failed
        ok    = {kw: r["count"] for kw, r in raw.items() if r is not None}
        failed = [kw for kw, r in raw.items() if r is None]

        if failed:
            sim = SocialMediaSimulator().collect_reddit_fallback(failed)
            ok.update(sim)

        if not ok:
            return {kw: 30.0 for kw in keywords}

        normalized = _normalize_dict(ok)
        print(f"  [Reddit] Done — {len(normalized)} keywords")
        return normalized


# ── 3. News ───────────────────────────────────────────────────────────────────

class NewsCollector:
    """
    Counts beauty-industry news mentions via NewsAPI.
    Falls back to simulated counts if no API key is set.
    """

    _ENDPOINT = "https://newsapi.org/v2/everything"

    def __init__(self, api_key: str = None):
        self.api_key = api_key

    def _fetch(self, keyword: str) -> int:
        params = {
            "q":        f'"{keyword}" salon OR beauty OR hair',
            "language": "en",
            "sortBy":   "relevancy",
            "pageSize": 100,
            "from":     (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d"),
            "apiKey":   self.api_key,
        }
        try:
            resp = requests.get(self._ENDPOINT, params=params, timeout=10)
            if resp.status_code == 200:
                return int(resp.json().get("totalResults", 0))
        except Exception as exc:
            print(f"  [News] Error for '{keyword}': {exc}")
        return 0

    def collect(self, keywords: list) -> dict:
        if not self.api_key:
            print("[News] No NEWS_API_KEY found — using simulated scores")
            return SocialMediaSimulator().collect_news_fallback(keywords)

        print("[News] Fetching from NewsAPI...")
        raw = {kw: self._fetch(kw) for kw in keywords}
        normalized = _normalize_dict({kw: max(v, 1) for kw, v in raw.items()})
        print(f"  [News] Done — {len(normalized)} keywords")
        return normalized


# ── 4. Real TikTok collector (credential-gated) ───────────────────────────────

class TikTokRealCollector:
    """
    Wraps social_collectors.TikTokCollector.
    Falls back to SocialMediaSimulator if credentials are missing or any
    API call fails, so the pipeline is never blocked.
    """

    def collect(self, keywords: list) -> dict:
        from salon_intelligence.social_collectors import collect_tiktok_scores
        try:
            print("[TikTok] Attempting real collection via Research API…")
            scores = collect_tiktok_scores(keywords)
            print(f"  [TikTok] Real collection succeeded — {len(scores)} keywords")
            return scores
        except RuntimeError as e:
            print(f"[TikTok] {e}")
            print("[TikTok] Falling back to simulation")
            return SocialMediaSimulator().collect_tiktok(keywords)
        except Exception as e:
            print(f"[TikTok] Real collection failed ({type(e).__name__}: {e})")
            print("[TikTok] Falling back to simulation")
            return SocialMediaSimulator().collect_tiktok(keywords)


# ── 5. Real Instagram collector (credential-gated) ────────────────────────────

class InstagramRealCollector:
    """
    Wraps social_collectors.InstagramCollector.
    Falls back to SocialMediaSimulator on any failure.
    """

    def collect(self, keywords: list) -> dict:
        from salon_intelligence.social_collectors import collect_instagram_scores
        try:
            print("[Instagram] Attempting real collection via instagrapi…")
            scores = collect_instagram_scores(keywords)
            print(f"  [Instagram] Real collection succeeded — {len(scores)} keywords")
            return scores
        except RuntimeError as e:
            print(f"[Instagram] {e}")
            print("[Instagram] Falling back to simulation")
            return SocialMediaSimulator().collect_instagram(keywords)
        except Exception as e:
            print(f"[Instagram] Real collection failed ({type(e).__name__}: {e})")
            print("[Instagram] Falling back to simulation")
            return SocialMediaSimulator().collect_instagram(keywords)


# ── 6. Social Media Simulator (TikTok + Instagram + fallbacks) ───────────────

class SocialMediaSimulator:
    """
    Produces realistic simulated scores for sources without public APIs.

    TikTok   : Official API requires approved developer access
    Instagram: Graph API requires business account + approved app
    Naver    : DataLab API requires Korean business registration

    Seeds are date-based so outputs are stable within a day.
    """

    # Industry-knowledge base scores (0–100)
    _BASES = {
        "hair coloring":      70,
        "balayage":           84,
        "scalp treatment":    66,
        "men's perm":         55,
        "keratin treatment":  68,
        "Korean hair trend":  87,
        "premium salon":      61,
        "hair damage repair": 57,
    }

    def _score(self, keyword: str, offset: int = 0, sigma: float = 8) -> float:
        """Reproducible score with daily variation."""
        rng = random.Random(_day_seed() + hash(keyword) + offset)
        base = self._BASES.get(keyword, 50)
        return max(0.0, min(100.0, base + rng.gauss(0, sigma)))

    def collect_tiktok(self, keywords: list) -> dict:
        print("[TikTok] Using simulated scores (no public API)")
        return {kw: round(self._score(kw, offset=1), 2) for kw in keywords}

    def collect_instagram(self, keywords: list) -> dict:
        print("[Instagram] Using simulated scores (no public API)")
        return {kw: round(self._score(kw, offset=2, sigma=10), 2) for kw in keywords}

    def collect_google_fallback(self, keywords: list) -> dict:
        return {kw: round(self._score(kw, offset=10, sigma=12), 2) for kw in keywords}

    def collect_reddit_fallback(self, keywords: list) -> dict:
        return {kw: round(self._score(kw, offset=20, sigma=15), 2) for kw in keywords}

    def collect_news_fallback(self, keywords: list) -> dict:
        return {kw: round(self._score(kw, offset=30, sigma=10), 2) for kw in keywords}


# ── 5. Naver DataLab Simulator ────────────────────────────────────────────────

class NaverDataLabSimulator:
    """
    Simulates Naver DataLab search trend scores.

    Real API: https://developers.naver.com/docs/datalab/search/
    Requires Korean business registration and API approval.
    Korean keywords receive a realistic domestic-market boost.
    """

    _KOREAN_BOOST = {
        "Korean hair trend": 22,
        "men's perm":        28,
        "scalp treatment":   16,
        "premium salon":     12,
        "balayage":          10,
    }

    def collect(self, keywords: list) -> dict:
        print("[NaverDataLab] Using simulated scores (requires KR business API)")
        sim = SocialMediaSimulator()
        scores = {}
        for kw in keywords:
            base = sim._score(kw, offset=40, sigma=8)
            boost = self._KOREAN_BOOST.get(kw, 0)
            scores[kw] = round(min(100.0, base + boost), 2)
        return scores


# ── Convenience: collect all sources ─────────────────────────────────────────

def collect_all_sources(
    keywords:     list,
    news_api_key: str  = None,
    use_google:   bool = True,
    use_reddit:   bool = True,
    use_real_social: bool = True,
) -> dict:
    """
    Collects signals from all sources and returns a dict of source → scores.

    Parameters
    ----------
    use_google      : False skips live Google Trends calls (demo mode).
    use_reddit      : False skips live Reddit calls (demo mode).
    use_real_social : False forces simulation for TikTok and Instagram
                      regardless of whether credentials are present.

    TikTok / Instagram automatically fall back to simulation when
    credentials are absent — callers need not handle that themselves.
    """
    sim = SocialMediaSimulator()

    google    = GoogleTrendsCollector().collect(keywords) if use_google \
                else sim.collect_google_fallback(keywords)

    if use_real_social:
        tiktok    = TikTokRealCollector().collect(keywords)
        instagram = InstagramRealCollector().collect(keywords)
    else:
        tiktok    = sim.collect_tiktok(keywords)
        instagram = sim.collect_instagram(keywords)

    naver  = NaverDataLabSimulator().collect(keywords)
    news   = NewsCollector(api_key=news_api_key).collect(keywords)
    reddit = RedditCollector().collect(keywords) if use_reddit \
             else sim.collect_reddit_fallback(keywords)

    return {
        "google_trends":        google,
        "tiktok_mentions":      tiktok,
        "instagram_engagement": instagram,
        "news_mentions":        news,
        "reddit_mentions":      reddit,
        "naver_trend":          naver,
    }
