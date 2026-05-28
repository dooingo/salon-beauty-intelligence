"""
momentum_analysis.py
Computes trend momentum (acceleration) and confidence scores.

Momentum formula:
    momentum = (curr_score - prev_score) / prev_score

Classification:
    accelerating  if momentum >=  0.10  (+10%)
    stable        if -0.10 < momentum < +0.10
    declining     if momentum <= -0.10  (-10%)

Confidence scoring considers:
    - Number of data sources with non-zero values     (40 pts)
    - Cross-source consistency (1 - CV)               (35 pts)
    - Length of trend history (capped at 10 scans)    (25 pts)

    High   ≥ 60 pts
    Medium ≥ 35 pts
    Low    <  35 pts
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


# ── Momentum ──────────────────────────────────────────────────────────────────

def compute_momentum(
    current:   pd.DataFrame,
    previous:  pd.DataFrame,
    score_col: str = "trend_score",
) -> pd.DataFrame:
    """
    Compare current vs previous scan to produce momentum metrics.

    Returns DataFrame with:
        keyword, prev_score, curr_score, score_delta,
        momentum, momentum_pct, classification
    """
    merged = pd.merge(
        previous[["keyword", score_col]].rename(columns={score_col: "prev_score"}),
        current[["keyword", score_col]].rename(columns={score_col: "curr_score"}),
        on="keyword",
        how="outer",
    ).fillna(0)

    merged["score_delta"] = (merged["curr_score"] - merged["prev_score"]).round(2)

    denom = merged["prev_score"].replace(0, np.nan)
    merged["momentum"]     = (merged["score_delta"] / denom).fillna(0).round(4)
    merged["momentum_pct"] = (merged["momentum"] * 100).round(2)

    thresh = config.MOMENTUM_THRESHOLDS
    merged["classification"] = merged["momentum"].apply(
        lambda m: "accelerating" if m >= thresh["accelerating"]
                  else ("declining" if m <= thresh["declining"] else "stable")
    )

    return merged.sort_values("momentum", ascending=False).reset_index(drop=True)


def first_run_momentum(trend_df: pd.DataFrame) -> pd.DataFrame:
    """
    Placeholder momentum table used when no prior scan exists.
    All momentums are zero; classification is 'stable'.
    """
    return pd.DataFrame({
        "keyword":        trend_df["keyword"],
        "prev_score":     0.0,
        "curr_score":     trend_df["trend_score"],
        "score_delta":    0.0,
        "momentum":       0.0,
        "momentum_pct":   0.0,
        "classification": "stable",
    }).reset_index(drop=True)


# ── Confidence ────────────────────────────────────────────────────────────────

def compute_confidence(
    scores_df:  pd.DataFrame,
    history_df: pd.DataFrame = None,
    source_cols: list = None,
) -> pd.DataFrame:
    """
    Assign a confidence rating to each keyword.

    Parameters
    ----------
    scores_df
        Output of compute_trend_scores(); must include SOURCE_COLS
    history_df
        Optional trend history DataFrame (from trend_history.csv).
        Adds points for number of previous scans per keyword.
    source_cols
        Override default SOURCE_COLS if needed.

    Returns
    -------
    DataFrame with:
        keyword, num_sources, source_consistency, history_length,
        confidence_score, confidence_rating
    """
    if source_cols is None:
        source_cols = SOURCE_COLS

    rows = []
    for _, row in scores_df.iterrows():
        kw = row["keyword"]

        # Points component 1: source breadth (max 40)
        vals = [row[c] for c in source_cols if c in row and (row[c] or 0) > 0]
        n_sources = len(vals)
        source_pts = (n_sources / len(source_cols)) * 40

        # Points component 2: cross-source consistency (max 35)
        if vals and np.mean(vals) > 0:
            cv = np.std(vals) / np.mean(vals)          # coefficient of variation
            consistency = max(0.0, 1.0 - min(cv, 1.0))
        else:
            consistency = 0.0
        consistency_pts = consistency * 35

        # Points component 3: history depth (max 25, capped at 10 scans)
        hist_len = 0
        if history_df is not None and not history_df.empty and "keyword" in history_df.columns:
            hist_len = len(history_df[history_df["keyword"] == kw])
        history_pts = min(hist_len / 10, 1.0) * 25

        total = source_pts + consistency_pts + history_pts

        rating = "High" if total >= 60 else ("Medium" if total >= 35 else "Low")

        rows.append({
            "keyword":            kw,
            "num_sources":        n_sources,
            "source_consistency": round(consistency, 3),
            "history_length":     hist_len,
            "confidence_score":   round(total, 2),
            "confidence_rating":  rating,
        })

    return pd.DataFrame(rows)
