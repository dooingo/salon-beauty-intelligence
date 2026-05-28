"""
generate_sample_competitors.py
Generates realistic fictional Korean salon competitor data for testing.

Creates two output files:
  salon_intelligence/competitor_profiles.csv   — static competitor definitions
  salon_intelligence/competitor_history.csv    — 6-month metric snapshots

Run once:
    python -m salon_intelligence.generate_sample_competitors
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime


# ── Competitor definitions ────────────────────────────────────────────────────

COMPETITORS = [
    {
        "name":             "GlamHair Studio",
        "name_ko":          "글램헤어스튜디오",
        "location":         "Gangnam-gu",
        "tier":             "premium",
        "instagram_handle": "glamhair_kr",
        "google_place_id":  "ChIJ_SAMPLE_001",
        "specialty":        "K-beauty trends, balayage",
        "price_tier_index": 1.20,   # multiplier vs our salon
        "ig_followers_base": 45_000,
        "ig_posts_base":    620,
        "google_rating":    4.7,
        "google_reviews_base": 380,
        "avg_weekly_posts": 4.5,
        "eng_rate":         0.031,
    },
    {
        "name":             "Hair Republic",
        "name_ko":          "헤어리퍼블릭",
        "location":         "Mapo-gu",
        "tier":             "mid",
        "instagram_handle": "hairrepublic_seoul",
        "google_place_id":  "ChIJ_SAMPLE_002",
        "specialty":        "High volume, all services",
        "price_tier_index": 0.93,
        "ig_followers_base": 12_000,
        "ig_posts_base":    440,
        "google_rating":    4.3,
        "google_reviews_base": 520,
        "avg_weekly_posts": 3.0,
        "eng_rate":         0.018,
    },
    {
        "name":             "Scalp & Soul",
        "name_ko":          "스캘프앤소울",
        "location":         "Yongsan-gu",
        "tier":             "specialist",
        "instagram_handle": "scalp_soul_kr",
        "google_place_id":  "ChIJ_SAMPLE_003",
        "specialty":        "Scalp diagnostics, damage treatment",
        "price_tier_index": 1.28,
        "ig_followers_base": 8_400,
        "ig_posts_base":    280,
        "google_rating":    4.8,
        "google_reviews_base": 210,
        "avg_weekly_posts": 2.5,
        "eng_rate":         0.054,
    },
    {
        "name":             "K-Style Lab",
        "name_ko":          "케이스타일랩",
        "location":         "Seongsu-dong",
        "tier":             "mid-premium",
        "instagram_handle": "kstylelab_seoul",
        "google_place_id":  "ChIJ_SAMPLE_004",
        "specialty":        "Korean hair trends, colour design",
        "price_tier_index": 1.10,
        "ig_followers_base": 28_000,
        "ig_posts_base":    510,
        "google_rating":    4.5,
        "google_reviews_base": 195,
        "avg_weekly_posts": 6.0,
        "eng_rate":         0.042,
    },
    {
        "name":             "Budget Trim",
        "name_ko":          "버젯트림",
        "location":         "Nowon-gu",
        "tier":             "budget",
        "instagram_handle": "budgettrim_seoul",
        "google_place_id":  "ChIJ_SAMPLE_005",
        "specialty":        "High volume, basic colouring",
        "price_tier_index": 0.68,
        "ig_followers_base": 3_100,
        "ig_posts_base":    310,
        "google_rating":    4.1,
        "google_reviews_base": 640,
        "avg_weekly_posts": 2.0,
        "eng_rate":         0.009,
    },
]

# ── Service offerings per competitor ─────────────────────────────────────────
# True = offers the service; False = does not

_SERVICE_MENU = {
    "hair_coloring":    [True,  True,  False, True,  True ],
    "balayage":         [True,  True,  False, True,  False],
    "scalp_treatment":  [True,  True,  True,  False, False],
    "mens_perm":        [True,  True,  False, True,  True ],
    "keratin":          [True,  True,  True,  True,  False],
    "korean_style":     [True,  False, False, True,  False],
    "premium_package":  [True,  False, False, False, False],
    "damage_treatment": [True,  True,  True,  True,  False],
}

# Our salon avg ticket sizes (KRW) — used to build competitor pricing
_OUR_PRICES = {
    "hair_coloring":    104_000,
    "balayage":         174_000,
    "scalp_treatment":   91_000,
    "mens_perm":         89_000,
    "keratin":          142_000,
    "korean_style":     108_000,
    "premium_package":  335_000,
    "damage_treatment": 100_000,
}


def generate(seed: int = 99) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng   = np.random.default_rng(seed)
    dates = pd.date_range("2025-11-01", periods=6, freq="MS")

    # ── Profiles (static) ──────────────────────────────────────────────────
    profiles = pd.DataFrame(COMPETITORS).drop(columns=[
        "ig_followers_base", "ig_posts_base", "google_reviews_base",
        "avg_weekly_posts", "eng_rate", "price_tier_index",
    ])

    # ── Pricing table ──────────────────────────────────────────────────────
    pricing_rows = []
    for i, comp in enumerate(COMPETITORS):
        multi = comp["price_tier_index"]
        for svc, our_p in _OUR_PRICES.items():
            if not _SERVICE_MENU[svc][i]:
                continue
            svc_noise = float(rng.normal(1.0, 0.04))
            mid_price = int(our_p * multi * svc_noise / 1000) * 1000
            pricing_rows.append({
                "competitor":   comp["name"],
                "service_type": svc,
                "price":        mid_price,
                "price_min":    int(mid_price * 0.90),
                "price_max":    int(mid_price * 1.20),
            })
    pricing_df = pd.DataFrame(pricing_rows)

    # ── Historical metrics (monthly snapshots) ─────────────────────────────
    hist_rows = []
    for comp in COMPETITORS:
        ig_f   = comp["ig_followers_base"]
        ig_p   = comp["ig_posts_base"]
        g_rev  = comp["google_reviews_base"]

        for mo_i, date in enumerate(dates):
            # Organic growth
            ig_f_now  = int(ig_f   * (1 + rng.normal(0.025, 0.008)) ** (mo_i + 1))
            ig_p_now  = int(ig_p   + comp["avg_weekly_posts"] * 4.3 * (mo_i + 1))
            g_rev_now = int(g_rev  + rng.integers(12, 40) * (mo_i + 1))
            g_rat_now = float(np.clip(
                comp["google_rating"] + rng.normal(0, 0.06), 3.5, 5.0
            ))

            # Engagement (varies with posting frequency)
            base_likes = ig_f_now * comp["eng_rate"]
            avg_likes  = int(base_likes * rng.normal(1.0, 0.12))
            avg_comments = max(1, int(avg_likes * rng.normal(0.06, 0.01)))

            hist_rows.append({
                "competitor":           comp["name"],
                "date":                 date.strftime("%Y-%m-%d"),
                "ig_followers":         ig_f_now,
                "ig_posts":             ig_p_now,
                "ig_avg_likes":         avg_likes,
                "ig_avg_comments":      avg_comments,
                "ig_engagement_rate":   round((avg_likes + avg_comments) / max(ig_f_now, 1) * 100, 4),
                "ig_posts_per_week":    round(comp["avg_weekly_posts"] * rng.normal(1.0, 0.1), 2),
                "google_rating":        round(g_rat_now, 1),
                "google_review_count":  g_rev_now,
                "google_review_growth": int(rng.integers(12, 40)),
            })

    history_df = pd.DataFrame(hist_rows)
    return profiles, pricing_df, history_df


def main():
    os.makedirs("salon_intelligence", exist_ok=True)
    profiles, pricing, history = generate()

    profiles.to_csv("salon_intelligence/competitor_profiles.csv",  index=False)
    pricing.to_csv( "salon_intelligence/competitor_pricing.csv",   index=False)
    history.to_csv( "salon_intelligence/competitor_history.csv",   index=False)

    print(f"Generated {len(profiles)} competitor profiles → competitor_profiles.csv")
    print(f"Generated {len(pricing)} pricing rows        → competitor_pricing.csv")
    print(f"Generated {len(history)} history rows        → competitor_history.csv")
    print()
    print(profiles[["name", "location", "tier", "specialty"]].to_string(index=False))


if __name__ == "__main__":
    main()
