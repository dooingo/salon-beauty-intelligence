"""
config.py — Central configuration for the Salon Trend Intelligence pipeline.
Edit this file to change keywords, weights, thresholds, and file paths.
"""

# ── Keywords to track ─────────────────────────────────────────────────────────
SALON_KEYWORDS = [
    "hair coloring",
    "balayage",
    "scalp treatment",
    "men's perm",
    "keratin treatment",
    "Korean hair trend",
    "premium salon",
    "hair damage repair",
]

# ── Source weights (must sum to 1.0) ──────────────────────────────────────────
TREND_WEIGHTS = {
    "google_trends":        0.40,
    "tiktok_mentions":      0.20,
    "instagram_engagement": 0.15,
    "news_mentions":        0.10,
    "reddit_mentions":      0.10,
    "naver_trend":          0.05,
}

# ── Momentum classification thresholds ───────────────────────────────────────
MOMENTUM_THRESHOLDS = {
    "accelerating":  0.10,   # momentum > +10%
    "declining":    -0.10,   # momentum < -10%
}

# ── Keyword → internal service category mapping ───────────────────────────────
# Must match the service_type values in your KPI CSV
KEYWORD_TO_SERVICE = {
    "hair coloring":      "hair_coloring",
    "balayage":           "balayage",
    "scalp treatment":    "scalp_treatment",
    "men's perm":         "mens_perm",
    "keratin treatment":  "keratin",
    "Korean hair trend":  "korean_style",
    "premium salon":      "premium_package",
    "hair damage repair": "damage_treatment",
}

# ── File paths ────────────────────────────────────────────────────────────────
OUTPUT_DIR    = "salon_intelligence/outputs"
KPI_DATA_PATH = "salon_intelligence/sample_kpi_data.csv"
HISTORY_PATH  = "salon_intelligence/outputs/trend_history.csv"

# ── Google Trends geography & language ───────────────────────────────────────
GTRENDS_GEO       = "KR"   # Korea
GTRENDS_LANGUAGE  = "ko"
GTRENDS_TIMEFRAME = "today 3-m"

# ── Social media collector settings ──────────────────────────────────────────
# Credentials are read from .env — set them there, not here.
# See: salon_intelligence/social_collectors.py for the full collector code.
SOCIAL_CACHE_DB   = "salon_intelligence/.social_cache.db"
IG_SESSION_FILE   = "salon_intelligence/.ig_session.json"
SOCIAL_HISTORY_WINDOW_DAYS = 30   # window for follower-growth computation
