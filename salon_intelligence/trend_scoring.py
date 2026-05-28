"""
trend_scoring.py
Computes the weighted composite trend score for each keyword.

Formula:
    TrendScore = 0.40 * GoogleTrends
               + 0.20 * TikTokMentions
               + 0.15 * InstagramEngagement
               + 0.10 * NewsMentions
               + 0.10 * RedditMentions
               + 0.05 * NaverTrend

All source scores must already be normalized to [0, 100] before calling
compute_trend_scores(). The function also produces a min-max rescaled
trend_score_normalized column so scores fill the 0–100 range across keywords.
"""

import numpy as np
import pandas as pd

from salon_intelligence import config

SOURCE_COLS = [
    "google_trends",
    "tiktok_mentions",
    "instagram_engagement",
    "news_mentions",
    "reddit_mentions",
    "naver_trend",
]


def compute_trend_scores(
    google:    dict,
    tiktok:    dict,
    instagram: dict,
    news:      dict,
    reddit:    dict,
    naver:     dict,
    weights:   dict = None,
) -> pd.DataFrame:
    """
    Build the weighted trend score table.

    Parameters
    ----------
    google, tiktok, instagram, news, reddit, naver
        Dicts mapping keyword → score (0–100)
    weights
        Override config.TREND_WEIGHTS if provided

    Returns
    -------
    pd.DataFrame with columns:
        keyword, google_trends, tiktok_mentions, instagram_engagement,
        news_mentions, reddit_mentions, naver_trend,
        trend_score, trend_score_normalized, tier
    """
    if weights is None:
        weights = config.TREND_WEIGHTS

    keywords = list(google.keys())
    rows = []

    for kw in keywords:
        g  = float(google.get(kw, 0) or 0)
        tt = float(tiktok.get(kw, 0) or 0)
        ig = float(instagram.get(kw, 0) or 0)
        nw = float(news.get(kw, 0) or 0)
        rd = float(reddit.get(kw, 0) or 0)
        nv = float(naver.get(kw, 0) or 0)

        score = (
            weights["google_trends"]        * g
            + weights["tiktok_mentions"]      * tt
            + weights["instagram_engagement"] * ig
            + weights["news_mentions"]        * nw
            + weights["reddit_mentions"]      * rd
            + weights["naver_trend"]          * nv
        )

        rows.append({
            "keyword":               kw,
            "google_trends":         round(g, 2),
            "tiktok_mentions":       round(tt, 2),
            "instagram_engagement":  round(ig, 2),
            "news_mentions":         round(nw, 2),
            "reddit_mentions":       round(rd, 2),
            "naver_trend":           round(nv, 2),
            "trend_score":           round(score, 2),
        })

    df = pd.DataFrame(rows)

    # Min-max normalize so the spread fills 0–100
    lo, hi = df["trend_score"].min(), df["trend_score"].max()
    rng = hi - lo if hi != lo else 1.0
    df["trend_score_normalized"] = ((df["trend_score"] - lo) / rng * 100).round(2)

    # Tier classification uses raw score (more meaningful than normalized)
    df["tier"] = df["trend_score"].apply(_classify_tier)

    df.sort_values("trend_score", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _classify_tier(score: float) -> str:
    if score >= 70:
        return "High"
    elif score >= 55:
        return "Medium"
    return "Low"


def source_contribution(row: pd.Series, weights: dict = None) -> pd.Series:
    """
    Return each source's absolute contribution to the trend score for a row.
    Useful for understanding which signal is driving a keyword's score.
    """
    if weights is None:
        weights = config.TREND_WEIGHTS

    return pd.Series({
        src: round(row[src] * weights[src], 2)
        for src in SOURCE_COLS
        if src in row.index
    })
