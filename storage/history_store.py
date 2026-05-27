"""
history_store.py — Append-only time-series store for trend history.

Each scan appends one row per category to:
    history/<industry>_trend_history.csv

Schema (one row = one category in one scan):
    scan_id         — unique ID for the scan run (slug + timestamp)
    scan_date       — human-readable datetime string
    industry        — industry name
    category        — trend category
    article_count   — how many articles fell in this category this scan
    avg_importance  — mean GPT importance score for articles in this category
    max_importance  — highest importance score seen in this category

Duplicate prevention:
    Before appending, we check whether the scan_id already exists in the
    file. If it does, we skip writing — so re-running the same scan twice
    in the same minute is safe.

Usage (called automatically by data_store.save_results):
    from storage.history_store import append_scan_to_history
    append_scan_to_history(articles, industry, scan_id, scan_date)
"""

import os
import pandas as pd
from datetime import datetime
import config

# Columns written to the history CSV — order matters for readability
HISTORY_COLUMNS = [
    "scan_id",
    "scan_date",
    "industry",
    "category",
    "article_count",
    "avg_importance",
    "max_importance",
]


def _history_path(industry: str) -> str:
    slug = industry.lower().replace(" ", "_")
    return os.path.join(config.HISTORY_DIR, f"{slug}_trend_history.csv")


def append_scan_to_history(
    articles: list[dict],
    industry: str,
    scan_id: str,
    scan_date: str,
) -> None:
    """
    Aggregate articles by category and append one row per category to the
    history CSV for this industry. Skips silently if scan_id already exists.
    """
    os.makedirs(config.HISTORY_DIR, exist_ok=True)
    path = _history_path(industry)

    # ── Duplicate check ───────────────────────────────────────────
    if os.path.exists(path):
        existing = pd.read_csv(path, usecols=["scan_id"])
        if scan_id in existing["scan_id"].values:
            print(f"[History] scan_id '{scan_id}' already recorded — skipping.")
            return

    # ── Aggregate articles → one row per category ─────────────────
    df = pd.DataFrame(articles)
    if df.empty or "category" not in df.columns:
        print("[History] No categorized articles to record.")
        return

    grouped = (
        df.groupby("category")["importance"]
        .agg(
            article_count="count",
            avg_importance="mean",
            max_importance="max",
        )
        .round(2)
        .reset_index()
    )

    grouped["scan_id"]   = scan_id
    grouped["scan_date"] = scan_date
    grouped["industry"]  = industry

    new_rows = grouped[HISTORY_COLUMNS]

    # ── Append (write header only if file is new) ─────────────────
    write_header = not os.path.exists(path)
    new_rows.to_csv(path, mode="a", header=write_header, index=False)
    print(f"[History] Appended {len(new_rows)} category rows → {path}")


def load_trend_history(industry: str) -> pd.DataFrame | None:
    """
    Load the full history CSV for an industry and parse scan_date as datetime.
    Returns None if no history exists yet.
    """
    path = _history_path(industry)
    if not os.path.exists(path):
        return None

    df = pd.read_csv(path)
    df["scan_date"] = pd.to_datetime(df["scan_date"])
    df.sort_values("scan_date", inplace=True)
    return df


def compute_trend_metrics(history: pd.DataFrame) -> dict:
    """
    Derive three consulting-style metrics from the history DataFrame.

    Returns a dict with keys:
        fastest_growing  — DataFrame: categories with the highest recent growth
        most_persistent  — DataFrame: categories present across the most scans
        recent_momentum  — DataFrame: all categories with direction + % change
    """
    scans = history["scan_date"].sort_values().unique()
    num_scans = len(scans)

    # ── Most persistent ───────────────────────────────────────────
    persistence = (
        history.groupby("category")["scan_id"]
        .nunique()
        .reset_index()
        .rename(columns={"scan_id": "scans_present"})
        .sort_values("scans_present", ascending=False)
    )
    persistence["persistence_pct"] = (
        (persistence["scans_present"] / num_scans * 100).round(1)
    )

    # ── Recent momentum (last scan vs previous scan) ──────────────
    if num_scans < 2:
        # Not enough history for momentum — return empty frames
        empty = pd.DataFrame(columns=["category", "delta", "pct_change", "direction"])
        return {
            "fastest_growing": empty,
            "most_persistent": persistence,
            "recent_momentum": empty,
            "num_scans": num_scans,
        }

    last_scan = scans[-1]
    prev_scan = scans[-2]

    last_df = history[history["scan_date"] == last_scan][["category", "article_count"]].copy()
    prev_df = history[history["scan_date"] == prev_scan][["category", "article_count"]].copy()

    # Outer join so categories that appeared/disappeared are captured
    merged = pd.merge(
        prev_df.rename(columns={"article_count": "prev_count"}),
        last_df.rename(columns={"article_count": "last_count"}),
        on="category",
        how="outer",
    ).fillna(0)

    merged["prev_count"] = merged["prev_count"].astype(int)
    merged["last_count"] = merged["last_count"].astype(int)
    merged["delta"]      = merged["last_count"] - merged["prev_count"]
    merged["pct_change"] = (
        merged["delta"] / merged["prev_count"].replace(0, 1) * 100
    ).round(1)

    merged["direction"] = merged["delta"].apply(
        lambda d: "↑ Growing" if d > 0 else ("↓ Declining" if d < 0 else "→ Stable")
    )

    momentum = merged[["category", "prev_count", "last_count", "delta", "pct_change", "direction"]]
    momentum = momentum.sort_values("delta", ascending=False)

    fastest_growing = momentum[momentum["delta"] > 0].head(5)

    return {
        "fastest_growing": fastest_growing,
        "most_persistent": persistence,
        "recent_momentum": momentum,
        "num_scans": num_scans,
        "last_scan": str(last_scan)[:16],
        "prev_scan": str(prev_scan)[:16],
    }
