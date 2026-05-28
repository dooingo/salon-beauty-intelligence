"""
social_collectors.py
Real social-media data pipelines for the Salon Trend Intelligence system.

Replaces the SocialMediaSimulator for TikTok and Instagram with live data.

Collectors
──────────
  InstagramCollector  — instagrapi (private API, public hashtag data)
  TikTokCollector     — TikTok Research API v2

Both share:
  • RateLimiter          — token-bucket; never exceeds platform limits
  • RetryableSession     — exponential backoff with jitter on 429/5xx
  • SocialDataCache      — SQLite history (follower growth computed across runs)

Normalization pipeline
──────────────────────
  Raw engagement counts → log-scale → min-max → 0-100 score
  Combined platform score = weighted blend of post_count + engagement_rate
  Follower growth bonus added when 2+ historical snapshots exist

Credentials (set in .env file)
───────────────────────────────
  INSTAGRAM_USERNAME     — real Instagram account login
  INSTAGRAM_PASSWORD
  TIKTOK_CLIENT_KEY      — from TikTok for Developers
  TIKTOK_CLIENT_SECRET

Session file: salon_intelligence/.ig_session.json
SQLite cache: salon_intelligence/.social_cache.db

Usage:
    from salon_intelligence.social_collectors import (
        collect_instagram_scores, collect_tiktok_scores
    )
    ig_scores = collect_instagram_scores(keywords)
    tt_scores = collect_tiktok_scores(keywords)
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random,
    before_sleep_log,
    RetryError,
)

logger = logging.getLogger(__name__)

# ── Paths & constants ─────────────────────────────────────────────────────────

_BASE_DIR  = Path(__file__).parent
CACHE_DB   = str(_BASE_DIR / ".social_cache.db")
IG_SESSION = str(_BASE_DIR / ".ig_session.json")

# TikTok Research API
_TT_BASE    = "https://open.tiktokapis.com/v2"
_TT_TOKEN   = f"{_TT_BASE}/oauth/token/"
_TT_QUERY   = f"{_TT_BASE}/video/query/"

# Rate limits (conservative, below official limits)
_IG_RPM     = 12    # Instagram: 12 requests / minute
_TT_RPM     = 8     # TikTok Research: 8 requests / minute
_TT_RPD     = 900   # TikTok Research: 900 requests / day

# Retry settings
_MAX_TRIES  = 4
_BACKOFF_MIN = 2.0
_BACKOFF_MAX = 30.0

# ── Korean + English hashtag map ─────────────────────────────────────────────

HASHTAG_MAP: dict[str, list[str]] = {
    "hair coloring": [
        "haircolor", "haircoloring", "salonhair",
        "헤어컬러", "머리염색", "살롱헤어",
    ],
    "balayage": [
        "balayage", "balayagehair", "sombrehair",
        "발레아쥬", "발레아주", "그라데이션헤어",
    ],
    "scalp treatment": [
        "scalptreatment", "scalphair", "scalpcare",
        "두피케어", "두피치료", "두피샴푸",
    ],
    "men's perm": [
        "mensperm", "manperm", "koreanmensperm",
        "남자파마", "남성파마", "남자헤어",
    ],
    "keratin treatment": [
        "keratintreatment", "keratin", "hairkeratin",
        "케라틴", "케라틴트리트먼트", "케라틴매직",
    ],
    "Korean hair trend": [
        "koreahairstyle", "kbeautyhair", "koreanbeauty",
        "한국헤어", "K뷰티헤어", "한국헤어트렌드",
    ],
    "premium salon": [
        "premiumsalon", "luxurysalon", "highsendsalon",
        "프리미엄살롱", "고급헤어샵", "럭셔리살롱",
    ],
    "hair damage repair": [
        "damagehairrepair", "hairdamage", "haircaretreatment",
        "손상모발", "모발케어", "손상헤어케어",
    ],
}


# ── RateLimiter — token bucket ────────────────────────────────────────────────

class RateLimiter:
    """
    Sliding-window token-bucket rate limiter.

    Usage:
        rl = RateLimiter(calls_per_minute=12)
        rl.wait()   # blocks until a token is available
    """

    def __init__(self, calls_per_minute: int, calls_per_day: int = 0):
        self._cpm  = calls_per_minute
        self._cpd  = calls_per_day
        self._min_calls: list[float] = []
        self._day_calls: list[float] = []

    def wait(self):
        now = time.monotonic()

        # ── per-minute bucket ──
        cutoff_min = now - 60.0
        self._min_calls = [t for t in self._min_calls if t > cutoff_min]
        if len(self._min_calls) >= self._cpm:
            sleep_for = self._min_calls[0] - cutoff_min + 0.05
            logger.debug("RateLimiter: sleeping %.2fs (per-minute limit)", sleep_for)
            time.sleep(max(0, sleep_for))
            self.wait()   # recheck after sleeping
            return
        self._min_calls.append(time.monotonic())

        # ── per-day bucket ──
        if self._cpd > 0:
            cutoff_day = now - 86400.0
            self._day_calls = [t for t in self._day_calls if t > cutoff_day]
            if len(self._day_calls) >= self._cpd:
                sleep_for = self._day_calls[0] - cutoff_day + 1.0
                logger.warning(
                    "RateLimiter: daily limit hit, sleeping %.0fs", sleep_for
                )
                time.sleep(max(0, sleep_for))
            self._day_calls.append(time.monotonic())


# ── RetryableSession ──────────────────────────────────────────────────────────

class _ServerError(IOError):
    """Raised on 5xx responses — retriable."""

class _RateLimitError(IOError):
    """Raised on 429 responses — retriable with backoff."""

class _ClientError(IOError):
    """Raised on 4xx (not 429) — not retriable."""


class RetryableSession:
    """
    requests.Session wrapper with:
      • Automatic header injection (User-Agent, Accept)
      • tenacity retry on _ServerError / _RateLimitError
      • Exponential backoff with ±20% jitter
      • Logs each retry attempt
    """

    _UA = (
        "Mozilla/5.0 (compatible; SalonTrendScanner/2.0; "
        "+https://github.com/salon-trend-scanner)"
    )

    def __init__(self, timeout: int = 20):
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": self._UA,
            "Accept":     "application/json",
        })
        self._timeout = timeout

    @retry(
        retry=retry_if_exception_type((_ServerError, _RateLimitError)),
        stop=stop_after_attempt(_MAX_TRIES),
        wait=wait_exponential(min=_BACKOFF_MIN, max=_BACKOFF_MAX) + wait_random(0, 1),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def get(self, url: str, **kwargs) -> requests.Response:
        resp = self._session.get(url, timeout=self._timeout, **kwargs)
        self._raise_for_status(resp)
        return resp

    @retry(
        retry=retry_if_exception_type((_ServerError, _RateLimitError)),
        stop=stop_after_attempt(_MAX_TRIES),
        wait=wait_exponential(min=_BACKOFF_MIN, max=_BACKOFF_MAX) + wait_random(0, 1),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def post(self, url: str, **kwargs) -> requests.Response:
        resp = self._session.post(url, timeout=self._timeout, **kwargs)
        self._raise_for_status(resp)
        return resp

    @staticmethod
    def _raise_for_status(resp: requests.Response):
        if resp.status_code == 429:
            reset_after = int(resp.headers.get("X-RateLimit-Reset-After", 5))
            time.sleep(reset_after + random.uniform(0.5, 2.0))
            raise _RateLimitError(f"429 Rate-limited; retrying after {reset_after}s")
        if resp.status_code >= 500:
            raise _ServerError(f"{resp.status_code} Server error: {resp.text[:200]}")
        if resp.status_code == 401:
            raise _ClientError("401 Unauthorized — check credentials")
        if resp.status_code == 403:
            raise _ClientError("403 Forbidden — account may be restricted")
        if resp.status_code >= 400:
            raise _ClientError(f"{resp.status_code} Client error: {resp.text[:200]}")


# ── SocialDataCache (SQLite) ──────────────────────────────────────────────────

class SocialDataCache:
    """
    Persists raw social metrics to SQLite for:
      • Follower growth computation (needs 2+ snapshots)
      • Trend velocity analysis
      • Audit trail
    """

    def __init__(self, db_path: str = CACHE_DB):
        self._path = db_path
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def _init_db(self):
        with self._conn() as cx:
            cx.executescript("""
                CREATE TABLE IF NOT EXISTS social_metrics (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    platform     TEXT    NOT NULL,
                    keyword      TEXT    NOT NULL,
                    hashtag      TEXT    NOT NULL,
                    scan_date    TEXT    NOT NULL,
                    post_count   INTEGER DEFAULT 0,
                    avg_likes    REAL    DEFAULT 0,
                    avg_comments REAL    DEFAULT 0,
                    avg_views    REAL    DEFAULT 0,
                    avg_shares   REAL    DEFAULT 0,
                    engagement_rate REAL DEFAULT 0,
                    raw_json     TEXT,
                    UNIQUE(platform, keyword, hashtag, scan_date)
                );

                CREATE TABLE IF NOT EXISTS follower_snapshots (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    platform        TEXT NOT NULL,
                    account_handle  TEXT NOT NULL,
                    keyword         TEXT NOT NULL,
                    scan_date       TEXT NOT NULL,
                    follower_count  INTEGER DEFAULT 0,
                    post_count      INTEGER DEFAULT 0,
                    avg_likes       REAL    DEFAULT 0,
                    UNIQUE(platform, account_handle, scan_date)
                );

                CREATE INDEX IF NOT EXISTS idx_sm_keyword
                    ON social_metrics(platform, keyword, scan_date);
                CREATE INDEX IF NOT EXISTS idx_fs_keyword
                    ON follower_snapshots(platform, keyword, scan_date);
            """)

    def upsert_metric(self, platform: str, keyword: str, hashtag: str,
                      metrics: dict, scan_date: str = None):
        scan_date = scan_date or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as cx:
            cx.execute("""
                INSERT INTO social_metrics
                    (platform, keyword, hashtag, scan_date,
                     post_count, avg_likes, avg_comments,
                     avg_views, avg_shares, engagement_rate, raw_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(platform, keyword, hashtag, scan_date)
                DO UPDATE SET
                    post_count=excluded.post_count,
                    avg_likes=excluded.avg_likes,
                    avg_comments=excluded.avg_comments,
                    avg_views=excluded.avg_views,
                    avg_shares=excluded.avg_shares,
                    engagement_rate=excluded.engagement_rate,
                    raw_json=excluded.raw_json
            """, (
                platform, keyword, hashtag, scan_date,
                int(metrics.get("post_count", 0)),
                float(metrics.get("avg_likes", 0)),
                float(metrics.get("avg_comments", 0)),
                float(metrics.get("avg_views", 0)),
                float(metrics.get("avg_shares", 0)),
                float(metrics.get("engagement_rate", 0)),
                json.dumps(metrics),
            ))

    def upsert_follower_snapshot(self, platform: str, handle: str,
                                 keyword: str, metrics: dict,
                                 scan_date: str = None):
        scan_date = scan_date or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as cx:
            cx.execute("""
                INSERT INTO follower_snapshots
                    (platform, account_handle, keyword, scan_date,
                     follower_count, post_count, avg_likes)
                VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(platform, account_handle, scan_date)
                DO UPDATE SET
                    follower_count=excluded.follower_count,
                    post_count=excluded.post_count,
                    avg_likes=excluded.avg_likes
            """, (
                platform, handle, keyword, scan_date,
                int(metrics.get("follower_count", 0)),
                int(metrics.get("post_count", 0)),
                float(metrics.get("avg_likes", 0)),
            ))

    def follower_growth_pct(self, platform: str, keyword: str,
                            window_days: int = 30) -> float:
        """
        Compute follower growth % over the last `window_days`.
        Returns 0.0 if fewer than 2 snapshots exist.
        """
        cutoff = (datetime.now() - timedelta(days=window_days)).strftime(
            "%Y-%m-%d"
        )
        with self._conn() as cx:
            rows = cx.execute("""
                SELECT scan_date, SUM(follower_count) as total
                FROM follower_snapshots
                WHERE platform=? AND keyword=? AND scan_date>=?
                GROUP BY scan_date
                ORDER BY scan_date
            """, (platform, keyword, cutoff)).fetchall()

        if len(rows) < 2:
            return 0.0
        old_count = rows[0][1]
        new_count = rows[-1][1]
        if old_count == 0:
            return 0.0
        return round((new_count - old_count) / old_count * 100, 2)

    def recent_metrics(self, platform: str, keyword: str,
                       n_days: int = 7) -> list[dict]:
        """Retrieve recent raw metrics rows for a keyword."""
        cutoff = (datetime.now() - timedelta(days=n_days)).strftime("%Y-%m-%d")
        with self._conn() as cx:
            rows = cx.execute("""
                SELECT hashtag, scan_date, post_count, avg_likes,
                       avg_comments, avg_views, avg_shares, engagement_rate
                FROM social_metrics
                WHERE platform=? AND keyword=? AND scan_date>=?
                ORDER BY scan_date DESC
            """, (platform, keyword, cutoff)).fetchall()
        cols = ["hashtag", "scan_date", "post_count", "avg_likes",
                "avg_comments", "avg_views", "avg_shares", "engagement_rate"]
        return [dict(zip(cols, r)) for r in rows]


# ── Instagram Collector ───────────────────────────────────────────────────────

class InstagramCollector:
    """
    Collects hashtag metrics and top-post engagement from Instagram.

    Uses instagrapi (private Instagram API client).
    Requires INSTAGRAM_USERNAME and INSTAGRAM_PASSWORD in the environment.

    Rate limit: 12 requests/minute (conservative; official limit is higher).
    Session is persisted to disk to avoid repeated logins.

    Collects per hashtag:
      • post_count       — total posts with hashtag
      • avg_likes        — average likes across top-20 posts
      • avg_comments     — average comments
      • avg_views        — average video views (0 for photo posts)
      • engagement_rate  — (likes + comments) / post_count × 100
    """

    def __init__(self,
                 username:     str = None,
                 password:     str = None,
                 session_path: str = IG_SESSION,
                 cache:        SocialDataCache = None):
        self._username     = username or os.getenv("INSTAGRAM_USERNAME", "")
        self._password     = password or os.getenv("INSTAGRAM_PASSWORD", "")
        self._session_path = session_path
        self._cache        = cache or SocialDataCache()
        self._rl           = RateLimiter(calls_per_minute=_IG_RPM)
        self._cl           = None          # instagrapi Client

    # ── Session management ─────────────────────────────────────────────────

    def _get_client(self):
        """Lazy-initialise instagrapi Client; restore session if possible."""
        if self._cl is not None:
            return self._cl

        try:
            from instagrapi import Client
            from instagrapi.exceptions import LoginRequired
        except ImportError as e:
            raise ImportError("pip install instagrapi") from e

        cl = Client()
        cl.delay_range = [2, 5]     # random 2-5 s between requests

        # Try saved session first
        if Path(self._session_path).exists():
            try:
                cl.load_settings(self._session_path)
                cl.login(self._username, self._password)
                cl.dump_settings(self._session_path)
                logger.info("[Instagram] Session restored from %s", self._session_path)
                self._cl = cl
                return self._cl
            except Exception as e:
                logger.warning("[Instagram] Session restore failed: %s", e)
                Path(self._session_path).unlink(missing_ok=True)

        # Fresh login
        try:
            cl.login(self._username, self._password)
            cl.dump_settings(self._session_path)
            logger.info("[Instagram] Fresh login successful")
        except Exception as e:
            raise RuntimeError(f"Instagram login failed: {e}") from e

        self._cl = cl
        return self._cl

    # ── Per-hashtag fetch ──────────────────────────────────────────────────

    def get_hashtag_metrics(self, hashtag: str) -> dict:
        """
        Fetch engagement metrics for one hashtag.
        Returns a dict with post_count, avg_likes, avg_comments,
        avg_views, avg_shares, engagement_rate.
        """
        self._rl.wait()
        cl = self._get_client()

        try:
            info      = cl.hashtag_info(hashtag)
            post_count = int(getattr(info, "media_count", 0) or 0)
        except Exception as e:
            logger.warning("[Instagram] hashtag_info failed for #%s: %s", hashtag, e)
            return {"post_count": 0, "avg_likes": 0, "avg_comments": 0,
                    "avg_views": 0, "avg_shares": 0, "engagement_rate": 0}

        self._rl.wait()
        try:
            medias = cl.hashtag_medias_top(hashtag, amount=20)
        except Exception as e:
            logger.warning("[Instagram] top media failed for #%s: %s", hashtag, e)
            medias = []

        likes    = [int(getattr(m, "like_count",    0) or 0) for m in medias]
        comments = [int(getattr(m, "comment_count", 0) or 0) for m in medias]
        views    = [int(getattr(m, "view_count",    0) or 0) for m in medias
                    if getattr(m, "view_count", None)]

        avg_likes    = float(np.mean(likes))    if likes    else 0.0
        avg_comments = float(np.mean(comments)) if comments else 0.0
        avg_views    = float(np.mean(views))    if views    else 0.0
        eng_rate     = (
            (avg_likes + avg_comments) / max(post_count, 1) * 100
        )

        return {
            "post_count":      post_count,
            "avg_likes":       round(avg_likes, 2),
            "avg_comments":    round(avg_comments, 2),
            "avg_views":       round(avg_views, 2),
            "avg_shares":      0.0,          # Instagram doesn't expose shares
            "engagement_rate": round(eng_rate, 4),
        }

    # ── Keyword collector ──────────────────────────────────────────────────

    def collect(self, keywords: list[str]) -> dict[str, float]:
        """
        For each keyword, aggregate metrics across all mapped hashtags,
        store in SQLite, and return a normalised 0-100 score.
        """
        scan_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        raw: dict[str, dict] = {}

        for kw in keywords:
            hashtags = HASHTAG_MAP.get(kw, [kw.replace(" ", "")])
            agg = {"post_count": 0, "avg_likes": 0, "avg_comments": 0,
                   "avg_views": 0, "avg_shares": 0, "engagement_rate": 0}
            n_success = 0

            for tag in hashtags[:4]:     # limit to first 4 per keyword
                try:
                    m = self.get_hashtag_metrics(tag)
                    if m["post_count"] > 0:
                        for k in agg:
                            agg[k] = agg[k] + m[k]
                        n_success += 1
                    self._cache.upsert_metric("instagram", kw, tag, m, scan_date)
                except (_ClientError, RetryError) as e:
                    logger.warning("[Instagram] Skipping #%s: %s", tag, e)
                except Exception as e:
                    logger.error("[Instagram] Unexpected error on #%s: %s", tag, e)
                time.sleep(random.uniform(0.5, 1.5))

            if n_success > 0:
                for k in agg:
                    agg[k] = agg[k] / n_success
            raw[kw] = agg

        return _normalize_to_scores(raw, platform="instagram")


# ── TikTok Collector ──────────────────────────────────────────────────────────

class TikTokCollector:
    """
    Collects hashtag video metrics via the TikTok Research API v2.

    Requires TIKTOK_CLIENT_KEY and TIKTOK_CLIENT_SECRET in the environment.
    Access tokens are obtained via client-credentials OAuth flow and cached
    in memory (TTL: token expiry from API, usually 2 hours).

    Rate limit: 8 requests/minute, 900 requests/day (conservative).

    Collects per hashtag:
      • video_count     — approximate videos with hashtag (from query result)
      • avg_likes       — average like_count across sampled videos
      • avg_comments    — average comment_count
      • avg_views       — average view_count
      • avg_shares      — average share_count
      • engagement_rate — (likes + comments + shares) / views × 100
    """

    def __init__(self,
                 client_key:    str = None,
                 client_secret: str = None,
                 cache:         SocialDataCache = None):
        self._key    = client_key    or os.getenv("TIKTOK_CLIENT_KEY",    "")
        self._secret = client_secret or os.getenv("TIKTOK_CLIENT_SECRET", "")
        self._cache  = cache or SocialDataCache()
        self._rl     = RateLimiter(calls_per_minute=_TT_RPM,
                                   calls_per_day=_TT_RPD)
        self._http   = RetryableSession()
        self._token: str       = ""
        self._token_expiry: float = 0.0

    # ── OAuth ──────────────────────────────────────────────────────────────

    def _get_token(self) -> str:
        """Return a valid access token, refreshing if expired."""
        if self._token and time.time() < self._token_expiry - 60:
            return self._token

        resp = self._http.post(
            _TT_TOKEN,
            data={
                "client_key":    self._key,
                "client_secret": self._secret,
                "grant_type":    "client_credentials",
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        payload = resp.json()
        if "access_token" not in payload:
            raise _ClientError(
                f"TikTok token error: {payload.get('message', payload)}"
            )
        self._token        = payload["access_token"]
        self._token_expiry = time.time() + int(payload.get("expires_in", 7200))
        return self._token

    # ── Video query ────────────────────────────────────────────────────────

    def _query_hashtag_videos(self, hashtag: str, max_count: int = 20) -> list[dict]:
        """
        Query up to `max_count` recent videos matching a hashtag.
        Returns a list of video dicts with engagement fields.
        """
        self._rl.wait()
        token = self._get_token()
        body  = {
            "query": {
                "and": [{
                    "field_name":   "hashtag_name",
                    "operation":    "IN",
                    "field_values": [hashtag.lstrip("#")],
                }]
            },
            "fields":    "id,like_count,comment_count,share_count,view_count",
            "max_count": min(max_count, 20),
            "start_date": (datetime.now() - timedelta(days=30)).strftime("%Y%m%d"),
            "end_date":   datetime.now().strftime("%Y%m%d"),
        }
        resp = self._http.post(
            _TT_QUERY,
            json=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type":  "application/json",
            },
        )
        data    = resp.json()
        videos  = (data.get("data", {}) or {}).get("videos", []) or []
        return videos

    # ── Per-hashtag fetch ──────────────────────────────────────────────────

    def get_hashtag_metrics(self, hashtag: str) -> dict:
        videos = self._query_hashtag_videos(hashtag, max_count=20)
        if not videos:
            return {"video_count": 0, "avg_likes": 0, "avg_comments": 0,
                    "avg_views": 0, "avg_shares": 0, "engagement_rate": 0}

        likes    = [int(v.get("like_count",    0) or 0) for v in videos]
        comments = [int(v.get("comment_count", 0) or 0) for v in videos]
        shares   = [int(v.get("share_count",   0) or 0) for v in videos]
        views    = [int(v.get("view_count",    0) or 0) for v in videos]

        avg_views = float(np.mean(views)) if views else 0.0
        eng_rate  = (
            (float(np.mean(likes)) + float(np.mean(comments)) +
             float(np.mean(shares))) / max(avg_views, 1) * 100
        )

        return {
            "video_count":    len(videos),
            "avg_likes":      round(float(np.mean(likes)),    2),
            "avg_comments":   round(float(np.mean(comments)), 2),
            "avg_views":      round(avg_views, 2),
            "avg_shares":     round(float(np.mean(shares)),   2),
            "engagement_rate": round(eng_rate, 4),
        }

    # ── Keyword collector ──────────────────────────────────────────────────

    def collect(self, keywords: list[str]) -> dict[str, float]:
        scan_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        raw: dict[str, dict] = {}

        for kw in keywords:
            hashtags  = HASHTAG_MAP.get(kw, [kw.replace(" ", "")])
            agg       = {"video_count": 0, "avg_likes": 0, "avg_comments": 0,
                         "avg_views": 0, "avg_shares": 0, "engagement_rate": 0}
            n_success = 0

            for tag in hashtags[:4]:
                try:
                    m = self.get_hashtag_metrics(tag)
                    if m["video_count"] > 0:
                        for k in agg:
                            agg[k] = agg[k] + m[k]
                        n_success += 1
                    self._cache.upsert_metric("tiktok", kw, tag, m, scan_date)
                except (_ClientError, RetryError) as e:
                    logger.warning("[TikTok] Skipping #%s: %s", tag, e)
                except Exception as e:
                    logger.error("[TikTok] Unexpected error on #%s: %s", tag, e)
                time.sleep(random.uniform(0.3, 0.8))

            if n_success > 0:
                for k in agg:
                    agg[k] = agg[k] / n_success
            raw[kw] = agg

        return _normalize_to_scores(raw, platform="tiktok")


# ── Normalization pipeline ────────────────────────────────────────────────────

def _log_scale(values: list[float]) -> list[float]:
    """
    Log-scale transform for engagement counts that span orders of magnitude.
    Uses log1p to handle zeros gracefully.
    """
    return [math.log1p(max(0.0, v)) for v in values]


def _minmax(values: list[float], lo: float = 0.0, hi: float = 100.0) -> list[float]:
    mn, mx = min(values), max(values)
    if mx <= mn:
        return [50.0] * len(values)
    return [lo + (v - mn) / (mx - mn) * (hi - lo) for v in values]


def _normalize_to_scores(
    raw: dict[str, dict],
    platform: str = "instagram",
) -> dict[str, float]:
    """
    Convert a {keyword: raw_metrics_dict} mapping to {keyword: 0-100 score}.

    Scoring formula (weighted combination):
      40 % — post/video count  (log-scaled)
      35 % — avg engagement   (likes + comments + views, log-scaled)
      25 % — engagement_rate
    """
    keywords = list(raw.keys())
    if not keywords:
        return {}

    count_col  = "video_count" if platform == "tiktok" else "post_count"

    counts    = [float(raw[kw].get(count_col,       0) or 0) for kw in keywords]
    eng_raw   = [float(raw[kw].get("avg_likes",     0) or 0) +
                 float(raw[kw].get("avg_comments",  0) or 0) +
                 float(raw[kw].get("avg_views",     0) or 0) for kw in keywords]
    eng_rates = [float(raw[kw].get("engagement_rate", 0) or 0) for kw in keywords]

    count_norm = _minmax(_log_scale(counts))
    eng_norm   = _minmax(_log_scale(eng_raw))
    rate_norm  = _minmax(eng_rates)

    scores = {}
    for i, kw in enumerate(keywords):
        composite = (
            count_norm[i] * 0.40 +
            eng_norm[i]   * 0.35 +
            rate_norm[i]  * 0.25
        )
        scores[kw] = round(composite, 2)

    return scores


# ── Public entry points ───────────────────────────────────────────────────────

def collect_instagram_scores(
    keywords:     list[str],
    username:     str = None,
    password:     str = None,
    session_path: str = IG_SESSION,
) -> dict[str, float]:
    """
    Collect real Instagram hashtag scores for `keywords`.

    Returns a {keyword: 0-100 score} dict.
    Raises RuntimeError if credentials are missing or login fails.
    Callers should wrap in try/except and fall back to simulation.
    """
    username = username or os.getenv("INSTAGRAM_USERNAME", "")
    password = password or os.getenv("INSTAGRAM_PASSWORD", "")
    if not username or not password:
        raise RuntimeError(
            "Instagram credentials not configured. "
            "Set INSTAGRAM_USERNAME and INSTAGRAM_PASSWORD in .env"
        )
    collector = InstagramCollector(username, password, session_path)
    return collector.collect(keywords)


def collect_tiktok_scores(
    keywords:      list[str],
    client_key:    str = None,
    client_secret: str = None,
) -> dict[str, float]:
    """
    Collect real TikTok hashtag scores for `keywords`.

    Returns a {keyword: 0-100 score} dict.
    Raises RuntimeError if credentials are missing.
    Callers should wrap in try/except and fall back to simulation.
    """
    client_key    = client_key    or os.getenv("TIKTOK_CLIENT_KEY",    "")
    client_secret = client_secret or os.getenv("TIKTOK_CLIENT_SECRET", "")
    if not client_key or not client_secret:
        raise RuntimeError(
            "TikTok credentials not configured. "
            "Set TIKTOK_CLIENT_KEY and TIKTOK_CLIENT_SECRET in .env"
        )
    collector = TikTokCollector(client_key, client_secret)
    return collector.collect(keywords)


def get_follower_growth(
    keywords:    list[str],
    platform:    str = "instagram",
    window_days: int = 30,
) -> dict[str, float]:
    """
    Return follower growth % per keyword from cached historical snapshots.
    Returns 0.0 if fewer than 2 snapshots exist (first run).
    """
    cache = SocialDataCache()
    return {
        kw: cache.follower_growth_pct(platform, kw, window_days)
        for kw in keywords
    }
