"""
data_store.py — Saves analysis results to disk.

Article CSV schema:
  title, source, published_at, category, importance,
  key_trend, what_is_happening, why_it_matters, business_impact, actionable_insight,
  companies_mentioned, url
"""

import os
import pandas as pd
from datetime import datetime
import config
from storage.history_store import append_scan_to_history

ARTICLE_COLUMNS = [
    "title", "source", "published_at", "category", "importance",
    "key_trend", "what_is_happening", "why_it_matters",
    "business_impact", "actionable_insight",
    "companies_mentioned", "url",
]


def save_results(articles: list[dict], summary: str, industry: str) -> dict[str, str]:
    os.makedirs(config.DATA_DIR, exist_ok=True)

    now      = datetime.now()
    date_str = now.strftime("%Y%m%d_%H%M")
    slug     = _slug(industry)
    scan_id  = f"{slug}_{date_str}"

    rows = [{col: a.get(col, "") for col in ARTICLE_COLUMNS} for a in articles]
    df = pd.DataFrame(rows, columns=ARTICLE_COLUMNS)
    df.sort_values("importance", ascending=False, inplace=True)

    csv_path = os.path.join(config.DATA_DIR, f"{slug}_articles_{date_str}.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"[Storage] Saved {len(df)} articles → {csv_path}")

    txt_path = os.path.join(config.DATA_DIR, f"{slug}_summary_{date_str}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Salon & Beauty Industry Intelligence Report\n")
        f.write(f"Generated: {now.strftime('%Y-%m-%d %H:%M')}\n")
        f.write("=" * 60 + "\n\n")
        f.write(summary)
    print(f"[Storage] Saved summary → {txt_path}")

    append_scan_to_history(
        articles=articles,
        industry=industry,
        scan_id=scan_id,
        scan_date=now.strftime("%Y-%m-%d %H:%M"),
    )

    return {"csv": csv_path, "txt": txt_path}


def load_latest(industry: str) -> pd.DataFrame | None:
    if not os.path.isdir(config.DATA_DIR):
        return None
    s = _slug(industry)
    files = [f for f in os.listdir(config.DATA_DIR)
             if f.startswith(f"{s}_articles_") and f.endswith(".csv")]
    if not files:
        return None
    return pd.read_csv(os.path.join(config.DATA_DIR, sorted(files)[-1]))


def load_latest_summary(industry: str) -> str | None:
    if not os.path.isdir(config.DATA_DIR):
        return None
    s = _slug(industry)
    files = [f for f in os.listdir(config.DATA_DIR)
             if f.startswith(f"{s}_summary_") and f.endswith(".txt")]
    if not files:
        return None
    with open(os.path.join(config.DATA_DIR, sorted(files)[-1]), encoding="utf-8") as f:
        return f.read()


def list_available_industries() -> list[str]:
    if not os.path.isdir(config.DATA_DIR):
        return []
    slugs = set()
    for fname in os.listdir(config.DATA_DIR):
        if fname.endswith(".csv") and "_articles_" in fname:
            raw = fname.split("_articles_")[0]
            slugs.add(raw.replace("_", " ").title())
    return sorted(slugs)


def _slug(industry: str) -> str:
    return (
        industry.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("&", "and")
    )
