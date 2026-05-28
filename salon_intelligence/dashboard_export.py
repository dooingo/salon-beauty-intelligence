"""
dashboard_export.py
Produces all outputs: CSV exports, matplotlib charts, and executive summary.

CSV files (Power BI ready):
    trend_scores.csv            — keyword scores per source + composite
    momentum_analysis.csv       — momentum direction and %change
    confidence_scores.csv       — per-keyword confidence ratings
    recommendations.csv         — prioritized business recommendations
    kpi_correlation.csv         — Pearson r between trends and KPIs
    powerbi_master.csv          — flattened all-in-one fact table
    lagged_correlation_full.csv — all (keyword, kpi, lag) Pearson r results
    lagged_correlation_best.csv — best lag + predictive confidence per pair

Charts (PNG, 150 dpi):
    trend_scores_bar.png            — horizontal bar: composite scores
    momentum_chart.png              — diverging bar: momentum direction
    source_radar.png                — radar: source breakdown for top 3
    kpi_correlation_heatmap.png     — heatmap: Pearson r matrix
    lag_profiles.png                — r vs lag for each KPI metric
    lag_heatmap.png                 — best r + best lag per keyword×KPI
    predictive_confidence_chart.png — ranked bar: predictive confidence scores

Text:
    executive_summary.txt  — consulting-style summary
    powerbi_guide.txt      — step-by-step Power BI connection guide
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend — safe on all systems
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from salon_intelligence import config

# ── Palette ───────────────────────────────────────────────────────────────────
NAVY  = "#1B3A6B"
TEAL  = "#2E86AB"
GREEN = "#27AE60"
RED   = "#E74C3C"
AMBER = "#F39C12"
LIGHT = "#ECF0F1"

TIER_COLORS = {"High": GREEN, "Medium": TEAL, "Low": AMBER}


def _out(filename: str) -> str:
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    return os.path.join(config.OUTPUT_DIR, filename)


def _save_csv(df: pd.DataFrame, filename: str) -> str:
    path = _out(filename)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  [CSV] {path}")
    return path


# ── CSV Exports ───────────────────────────────────────────────────────────────

def export_csvs(
    trend_df:       pd.DataFrame,
    momentum_df:    pd.DataFrame,
    confidence_df:  pd.DataFrame,
    recommendation_df: pd.DataFrame,
    correlation_df: pd.DataFrame = None,
    scan_date:      str = None,
) -> dict:
    """Save all dataframes as CSVs. Returns {name: file_path}."""
    scan_date = scan_date or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("[Export] Writing CSVs...")
    files = {
        "trend_scores":    _save_csv(trend_df,         "trend_scores.csv"),
        "momentum":        _save_csv(momentum_df,      "momentum_analysis.csv"),
        "confidence":      _save_csv(confidence_df,    "confidence_scores.csv"),
        "recommendations": _save_csv(recommendation_df, "recommendations.csv"),
    }
    if correlation_df is not None and not correlation_df.empty:
        files["kpi_correlation"] = _save_csv(correlation_df, "kpi_correlation.csv")

    # Power BI master (wide format, all signals in one row per keyword)
    master = trend_df.copy()
    if not confidence_df.empty:
        master = master.merge(
            confidence_df[["keyword", "confidence_rating", "confidence_score"]],
            on="keyword", how="left",
        )
    if not momentum_df.empty and "momentum_pct" in momentum_df.columns:
        master = master.merge(
            momentum_df[["keyword", "momentum_pct", "classification"]],
            on="keyword", how="left",
        )
    master["scan_date"] = scan_date
    files["powerbi_master"] = _save_csv(master, "powerbi_master.csv")

    _write_powerbi_guide()
    return files


# ── Charts ────────────────────────────────────────────────────────────────────

def plot_trend_scores(df: pd.DataFrame) -> str:
    """Horizontal bar chart of trend scores per keyword, coloured by tier."""
    path = _out("trend_scores_bar.png")
    dfs  = df.sort_values("trend_score").copy()

    tier_col = dfs.get("tier", pd.Series(["Medium"] * len(dfs)))
    colors = [TIER_COLORS.get(t, TEAL) for t in tier_col]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(dfs["keyword"], dfs["trend_score"], color=colors, height=0.6)

    ax.set_xlabel("Trend Score (0–100)", fontsize=11, color=NAVY)
    ax.set_title("Salon Beauty Trend Scores", fontsize=14, fontweight="bold",
                 color=NAVY, pad=12)
    ax.set_xlim(0, 115)
    ax.axvline(70, color=GREEN, linestyle="--", alpha=0.4, linewidth=1.2, label="High threshold (70)")
    ax.axvline(40, color=AMBER, linestyle="--", alpha=0.4, linewidth=1.2, label="Low threshold (40)")

    for bar, val in zip(bars, dfs["trend_score"]):
        ax.text(bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", fontsize=9, color=NAVY)

    legend_patches = [
        mpatches.Patch(color=GREEN, label="High tier (≥70)"),
        mpatches.Patch(color=TEAL,  label="Medium tier (40–70)"),
        mpatches.Patch(color=AMBER, label="Low tier (<40)"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=NAVY)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_momentum(df: pd.DataFrame) -> str:
    """Diverging bar chart showing momentum % change per keyword."""
    path = _out("momentum_chart.png")

    if "momentum_pct" not in df.columns:
        print("  [Chart] momentum_pct column missing — skipping momentum chart")
        return ""

    dfs = df.sort_values("momentum_pct").copy()
    colors = [GREEN if v >= 0 else RED for v in dfs["momentum_pct"]]

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(dfs["keyword"], dfs["momentum_pct"], color=colors, height=0.6)
    ax.axvline(0, color=NAVY, linewidth=1.2)
    ax.set_xlabel("Momentum (%)", fontsize=11, color=NAVY)
    ax.set_title("Trend Momentum Analysis", fontsize=14, fontweight="bold",
                 color=NAVY, pad=12)

    for i, (val, kw) in enumerate(zip(dfs["momentum_pct"], dfs["keyword"])):
        offset = 0.8 if val >= 0 else -0.8
        ax.text(val + offset, i, f"{val:+.1f}%", va="center", fontsize=9, color=NAVY)

    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_source_radar(df: pd.DataFrame) -> str:
    """Radar chart showing source breakdown for the top 3 keywords."""
    path = _out("source_radar.png")

    source_cols = [
        "google_trends", "tiktok_mentions", "instagram_engagement",
        "news_mentions", "reddit_mentions", "naver_trend",
    ]
    labels   = ["Google", "TikTok", "Instagram", "News", "Reddit", "Naver"]
    n        = len(labels)
    angles   = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles  += angles[:1]

    top3   = df.nlargest(3, "trend_score")
    colors = [NAVY, TEAL, GREEN]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for (_, row), clr in zip(top3.iterrows(), colors):
        vals  = [float(row.get(c, 0) or 0) for c in source_cols]
        vals += vals[:1]
        ax.plot(angles, vals, color=clr, linewidth=2, label=row["keyword"])
        ax.fill(angles, vals, color=clr, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=10)
    ax.set_ylim(0, 100)
    ax.set_title("Source Breakdown — Top 3 Trends", size=13, fontweight="bold",
                 color=NAVY, pad=22)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12), fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_kpi_correlation_heatmap(df: pd.DataFrame) -> str:
    """Heatmap of Pearson r between trend signals and KPI metrics."""
    path = _out("kpi_correlation_heatmap.png")

    if df.empty:
        print("  [Chart] No correlation data — skipping heatmap")
        return ""

    pivot = df.pivot(index="keyword", columns="kpi_metric", values="pearson_r").fillna(0)

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_yticks(range(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(pivot.index, fontsize=10)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            txt_color = "white" if abs(val) >= 0.7 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=9, color=txt_color)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("KPI Correlation Matrix (Pearson r)", fontsize=13,
                 fontweight="bold", color=NAVY, pad=14)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_source_contribution_bars(df: pd.DataFrame) -> str:
    """Stacked bar chart showing each source's contribution to trend score."""
    path = _out("source_contribution_stacked.png")

    source_cols = [
        "google_trends", "tiktok_mentions", "instagram_engagement",
        "news_mentions", "reddit_mentions", "naver_trend",
    ]
    weights = {
        "google_trends": 0.40, "tiktok_mentions": 0.20,
        "instagram_engagement": 0.15, "news_mentions": 0.10,
        "reddit_mentions": 0.10, "naver_trend": 0.05,
    }
    src_labels = ["Google (40%)", "TikTok (20%)", "Instagram (15%)",
                  "News (10%)", "Reddit (10%)", "Naver (5%)"]
    palette = [NAVY, TEAL, GREEN, AMBER, "#9B59B6", "#E67E22"]

    contrib = df[["keyword"]].copy()
    for col in source_cols:
        contrib[col] = df[col].fillna(0) * weights[col]

    contrib = contrib.sort_values(
        by=source_cols, key=lambda s: contrib[source_cols].sum(axis=1), ascending=False
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    bottom = np.zeros(len(contrib))
    for col, label, clr in zip(source_cols, src_labels, palette):
        vals = contrib[col].values
        ax.bar(contrib["keyword"], vals, bottom=bottom, label=label, color=clr)
        bottom += vals

    ax.set_ylabel("Weighted Contribution to Score", fontsize=11, color=NAVY)
    ax.set_title("Source Contribution Breakdown per Keyword", fontsize=13,
                 fontweight="bold", color=NAVY, pad=12)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=25, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


# ── Executive Summary ─────────────────────────────────────────────────────────

def generate_executive_summary(
    trend_df:       pd.DataFrame,
    momentum_df:    pd.DataFrame,
    recommendation_df: pd.DataFrame,
    confidence_df:  pd.DataFrame,
    correlation_df: pd.DataFrame = None,
    scan_date:      str = None,
) -> str:
    scan_date = scan_date or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    top_kw    = trend_df.iloc[0]["keyword"]
    top_score = trend_df.iloc[0]["trend_score"]
    n_high    = int((trend_df.get("tier", pd.Series()) == "High").sum())

    accel = []
    if not momentum_df.empty and "classification" in momentum_df.columns:
        accel = momentum_df[momentum_df["classification"] == "accelerating"]["keyword"].tolist()

    high_conf = []
    if not confidence_df.empty and "confidence_rating" in confidence_df.columns:
        high_conf = confidence_df[confidence_df["confidence_rating"] == "High"]["keyword"].tolist()

    high_recs = pd.DataFrame()
    if not recommendation_df.empty and "priority" in recommendation_df.columns:
        high_recs = recommendation_df[recommendation_df["priority"] == "HIGH"]

    lines = [
        "=" * 76,
        "  SALON TREND INTELLIGENCE -- EXECUTIVE SUMMARY",
        f"  Scan date : {scan_date}",
        "=" * 76,
        "",
        "MARKET OVERVIEW",
        "---------------",
        f"  Top trending keyword   : {top_kw} (score: {top_score:.1f}/100)",
        f"  High-opportunity (>=70): {n_high} of {len(trend_df)} tracked keywords",
        f"  High-confidence signals: {', '.join(high_conf) if high_conf else 'None'}",
        "",
        "MOMENTUM SIGNALS",
        "----------------",
        f"  Accelerating trends: {', '.join(accel) if accel else 'None detected'}",
        f"  Keywords monitored : {len(trend_df)}",
        "",
        "TOP RECOMMENDATIONS (HIGH PRIORITY)",
        "------------------------------------",
    ]

    if not high_recs.empty:
        for _, r in high_recs.head(6).iterrows():
            lines.append(f"  [{r['action_type']:22s}] {r['recommendation']}")
    else:
        lines.append("  No high-priority recommendations at this time.")

    lines += ["", "TREND SCORE BREAKDOWN", "---------------------"]
    for _, row in trend_df.iterrows():
        conf_tag = ""
        if not confidence_df.empty and "confidence_rating" in confidence_df.columns:
            c_rows = confidence_df[confidence_df["keyword"] == row["keyword"]]
            if not c_rows.empty:
                conf_tag = f"  [{c_rows.iloc[0]['confidence_rating']} confidence]"
        tier = row.get("tier", "")
        lines.append(
            f"  {row['keyword']:<30} {row['trend_score']:>6.1f}/100"
            f"  {('↑' if row['keyword'] in accel else ' ')}  {tier}{conf_tag}"
        )

    if correlation_df is not None and not correlation_df.empty:
        lines += ["", "KPI CORRELATION HIGHLIGHTS", "--------------------------"]
        top_corr = correlation_df[
            (correlation_df["kpi_metric"] == "revenue") &
            (correlation_df["pearson_r"].abs() >= 0.5)
        ].sort_values("pearson_r", ascending=False)
        if not top_corr.empty:
            for _, r in top_corr.iterrows():
                lines.append(
                    f"  {r['keyword']:<28} revenue r={r['pearson_r']:+.3f} "
                    f"({r['correlation_strength']}, {r['significance']})"
                )
        else:
            lines.append("  No strong revenue correlations detected yet.")

    lines += ["", "=" * 76, ""]
    summary = "\n".join(lines)

    path = _out("executive_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"  [Text] {path}")
    return summary


# ── Power BI Guide ────────────────────────────────────────────────────────────

def _write_powerbi_guide():
    guide = """
POWER BI INTEGRATION GUIDE — Salon Trend Intelligence
======================================================

STEP 1 — Import CSVs
  Home → Get Data → Text/CSV
  Import each file from:  salon_intelligence/outputs/

  Recommended tables:
    powerbi_master.csv    — main fact table (use this as the base)
    recommendations.csv   — slicer by action_type or priority
    kpi_correlation.csv   — for heatmap visuals
    trend_history.csv     — for time-series line charts (after 2+ scans)

STEP 2 — Set data types
  scan_date   → Date/Time
  trend_score → Decimal Number
  pearson_r   → Decimal Number
  priority    → Text (add sort column: HIGH=1, MEDIUM=2, LOW=3)

STEP 3 — Recommended visuals
  a) Horizontal bar chart   : keyword vs trend_score  (from powerbi_master)
  b) Clustered bar           : keyword vs momentum_pct (color by classification)
  c) Matrix/table            : recommendations filtered by priority = HIGH
  d) Heatmap (custom visual) : kpi_metric × keyword using pearson_r
  e) Line chart              : scan_date × trend_score per keyword (history)

STEP 4 — Slicers
  Add slicers for: priority, confidence_rating, classification (momentum)

STEP 5 — Refresh schedule
  Run: python -m salon_intelligence.main   (weekly recommended)
  Power BI Desktop: Home → Refresh
  Power BI Service: Schedule refresh after publishing

STEP 6 — DAX measures (optional)
  High Trend Count  = COUNTROWS(FILTER(powerbi_master, [tier]="High"))
  Avg Trend Score   = AVERAGE(powerbi_master[trend_score])
  Accelerating Count= COUNTROWS(FILTER(powerbi_master, [classification]="accelerating"))

LAGGED CORRELATION TABLES
  lagged_correlation_full.csv — every (keyword, kpi_metric, lag_days) triple
  lagged_correlation_best.csv — best lag + predictive_confidence per pair
    Use predictive_confidence as a slicer threshold (e.g. >= 70 = High)
    Use lag_days as a slicer to filter by prediction horizon
"""
    path = _out("powerbi_guide.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(guide)
    print(f"  [Text] {path}")


# ── Lagged Correlation Exports ────────────────────────────────────────────────

def export_lagged_csvs(full_df: pd.DataFrame, best_df: pd.DataFrame) -> dict:
    """Save lagged correlation results to CSV."""
    files = {}
    if not full_df.empty:
        files["lagged_full"] = _save_csv(full_df, "lagged_correlation_full.csv")
    if not best_df.empty:
        files["lagged_best"] = _save_csv(best_df, "lagged_correlation_best.csv")
    return files


# ── Lagged Correlation Charts ─────────────────────────────────────────────────

def plot_lag_profiles(full_df: pd.DataFrame) -> str:
    """
    2×2 grid: one panel per KPI metric.
    Each panel plots r vs lag_days for every keyword (line per keyword).
    Highlights the point where |r| is maximised.
    """
    path     = _out("lag_profiles.png")
    kpi_cols = ["revenue", "booking_count", "avg_ticket_size",
                "customer_retention_rate"]
    kpi_labels = {
        "revenue":                  "Revenue",
        "booking_count":            "Booking Count",
        "avg_ticket_size":          "Avg Ticket Size",
        "customer_retention_rate":  "Customer Retention",
    }
    all_lags   = sorted(full_df["lag_days"].unique())
    keywords   = full_df["keyword"].unique()
    palette    = plt.cm.tab10(np.linspace(0, 1, len(keywords)))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    fig.suptitle("Lagged Correlation Profiles — Trend Score → KPI",
                 fontsize=14, fontweight="bold", color=NAVY, y=1.01)

    for ax, col in zip(axes.flat, kpi_cols):
        sub = full_df[full_df["kpi_metric"] == col]
        for kw, clr in zip(keywords, palette):
            kw_sub = sub[sub["keyword"] == kw].sort_values("lag_days")
            if kw_sub.empty:
                continue
            ax.plot(kw_sub["lag_days"], kw_sub["pearson_r"],
                    marker="o", linewidth=1.8, color=clr,
                    label=kw, markersize=5)
            # Mark the best lag
            best_idx = kw_sub["pearson_r"].abs().idxmax()
            bx = kw_sub.loc[best_idx, "lag_days"]
            by = kw_sub.loc[best_idx, "pearson_r"]
            ax.plot(bx, by, "*", color=clr, markersize=11, zorder=5)

        ax.axhline(0,    color="black",  linewidth=0.8, alpha=0.4)
        ax.axhline(0.7,  color=GREEN,    linewidth=0.8, linestyle="--",
                   alpha=0.5, label="_strong+")
        ax.axhline(-0.7, color=RED,      linewidth=0.8, linestyle="--", alpha=0.5)
        ax.axhline(0.4,  color=TEAL,     linewidth=0.6, linestyle=":",  alpha=0.4)
        ax.axhline(-0.4, color=TEAL,     linewidth=0.6, linestyle=":",  alpha=0.4)

        ax.set_title(kpi_labels.get(col, col), fontsize=11, color=NAVY)
        ax.set_xticks(all_lags)
        ax.set_xticklabels([f"{l}d" for l in all_lags], fontsize=9)
        ax.set_ylabel("Pearson r", fontsize=9, color=NAVY)
        ax.set_ylim(-1.05, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=NAVY)
        ax.grid(axis="y", alpha=0.25)

    # Shared legend
    handles, labels = axes.flat[0].get_legend_handles_labels()
    filtered = [(h, l) for h, l in zip(handles, labels) if not l.startswith("_")]
    fig.legend(
        [h for h, _ in filtered],
        [l for _, l in filtered],
        loc="lower center",
        ncol=4,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.04),
        frameon=True,
    )

    # Annotations
    fig.text(0.01, 0.5, "★ = best lag per keyword", fontsize=8,
             color=NAVY, va="center", rotation="vertical")
    fig.text(0.5, -0.06,
             "Lag (days) — trend score leads KPI by this many days",
             ha="center", fontsize=9, color=NAVY)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_lag_heatmap(best_df: pd.DataFrame) -> str:
    """
    Heatmap: rows = keywords, cols = KPI metrics.
    Cell colour = best Pearson r (RdYlGn).
    Cell text   = r value  +  best lag in parentheses.
    """
    path = _out("lag_heatmap.png")
    if best_df.empty:
        return ""

    kpi_order = ["revenue", "booking_count", "avg_ticket_size",
                 "customer_retention_rate"]
    kpi_labels = ["Revenue", "Bookings", "Ticket Size", "Retention"]

    pivot_r   = best_df.pivot(index="keyword", columns="kpi_metric",
                              values="pearson_r").reindex(columns=kpi_order)
    pivot_lag = best_df.pivot(index="keyword", columns="kpi_metric",
                              values="lag_days").reindex(columns=kpi_order)

    # Sort rows by mean |r| across all KPIs
    pivot_r = pivot_r.loc[pivot_r.abs().mean(axis=1).sort_values(ascending=False).index]
    pivot_lag = pivot_lag.reindex(index=pivot_r.index)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot_r.values.astype(float),
                   cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(len(kpi_order)))
    ax.set_yticks(range(len(pivot_r.index)))
    ax.set_xticklabels(kpi_labels, fontsize=10)
    ax.set_yticklabels(pivot_r.index, fontsize=10)

    for i, kw in enumerate(pivot_r.index):
        for j, col in enumerate(kpi_order):
            r_val   = pivot_r.loc[kw, col]
            lag_val = pivot_lag.loc[kw, col]
            if pd.isna(r_val):
                continue
            txt_clr = "white" if abs(r_val) >= 0.65 else "black"
            ax.text(j, i,
                    f"{r_val:.2f}\n({int(lag_val)}d)",
                    ha="center", va="center",
                    fontsize=9, color=txt_clr, fontweight="bold")

    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Best Pearson r", fontsize=9)
    ax.set_title("Best Lag Correlation Matrix\n(r value · optimal lag in days)",
                 fontsize=13, fontweight="bold", color=NAVY, pad=14)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_predictive_confidence(best_df: pd.DataFrame) -> str:
    """
    Horizontal bar chart: predictive confidence score per keyword,
    grouped by KPI metric.  Colour = confidence label (High/Medium/Low).
    """
    path = _out("predictive_confidence_chart.png")
    if best_df.empty or "predictive_confidence" not in best_df.columns:
        return ""

    # Focus on revenue as the primary metric; show all four as facets
    kpi_order  = ["revenue", "booking_count", "avg_ticket_size",
                  "customer_retention_rate"]
    kpi_labels = {"revenue": "Revenue", "booking_count": "Bookings",
                  "avg_ticket_size": "Ticket Size",
                  "customer_retention_rate": "Retention"}
    conf_colors = {"High": GREEN, "Medium": AMBER, "Low": RED}

    fig, axes = plt.subplots(1, 4, figsize=(16, 6), sharey=False)
    fig.suptitle("Predictive Confidence Score by Keyword & KPI",
                 fontsize=14, fontweight="bold", color=NAVY)

    for ax, col in zip(axes, kpi_order):
        sub = best_df[best_df["kpi_metric"] == col]\
            .sort_values("predictive_confidence", ascending=True)
        if sub.empty:
            ax.set_visible(False)
            continue

        colors = [conf_colors.get(c, TEAL) for c in sub["confidence_label"]]
        bars   = ax.barh(sub["keyword"], sub["predictive_confidence"],
                         color=colors, height=0.6)

        ax.axvline(72, color=GREEN, linestyle="--", alpha=0.5, linewidth=1.2)
        ax.axvline(48, color=AMBER, linestyle="--", alpha=0.5, linewidth=1.2)

        for bar, row in zip(bars, sub.itertuples()):
            lag_txt = f"{int(row.lag_days)}d"
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{row.predictive_confidence:.0f}  [{lag_txt}]",
                    va="center", fontsize=8, color=NAVY)

        ax.set_xlim(0, 115)
        ax.set_title(kpi_labels.get(col, col), fontsize=11, color=NAVY)
        ax.set_xlabel("Confidence (0–100)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=NAVY, labelsize=8)

    legend_patches = [
        mpatches.Patch(color=GREEN, label="High confidence (≥72)"),
        mpatches.Patch(color=AMBER, label="Medium (48–72)"),
        mpatches.Patch(color=RED,   label="Low (<48)"),
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


# ── Forecast Exports ──────────────────────────────────────────────────────────

def export_forecast_csvs(forecast_df: pd.DataFrame, summary_df: pd.DataFrame) -> dict:
    """Save forecast outputs as CSVs for Power BI."""
    files = {}
    if not forecast_df.empty:
        num_cols = forecast_df.select_dtypes(include="number").columns
        fc_out = forecast_df.copy()
        fc_out[num_cols] = fc_out[num_cols].round(4)
        files["forecast_detail"] = _save_csv(fc_out, "forecast_detail.csv")
    if not summary_df.empty:
        files["forecast_summary"] = _save_csv(summary_df, "forecast_summary.csv")
    return files


# ── Forecast Charts ───────────────────────────────────────────────────────────

_FC_PALETTE = {
    "historical": NAVY,
    "30d":        TEAL,
    "90d":        GREEN,
}

_METRIC_LABELS = {
    "revenue":                 "Revenue (KRW)",
    "booking_count":           "Bookings",
    "avg_ticket_size":         "Avg Ticket (KRW)",
    "customer_retention_rate": "Retention Rate",
    "trend_score_at_time":     "Trend Score",
}


def _draw_forecast_panel(ax, hist: pd.DataFrame, fc_df: pd.DataFrame,
                         metric: str, title: str):
    """Render one service panel: historical line + forecast lines + CI bands."""
    if hist.empty:
        ax.set_visible(False)
        return

    ax.plot(hist["date"], hist["yhat"],
            color=_FC_PALETTE["historical"], linewidth=2.2,
            marker="o", markersize=4, label="Historical", zorder=3)

    horizons = sorted(fc_df["horizon_days"].unique()) if not fc_df.empty else []
    h_colors = {30: _FC_PALETTE["30d"], 90: _FC_PALETTE["90d"]}

    for h in horizons:
        fc_h = fc_df[fc_df["horizon_days"] == h].sort_values("date")
        if fc_h.empty:
            continue
        clr = h_colors.get(h, AMBER)

        bridge_dates = [hist["date"].iloc[-1], fc_h["date"].iloc[0]]
        bridge_vals  = [hist["yhat"].iloc[-1],  fc_h["yhat"].iloc[0]]
        ax.plot(bridge_dates, bridge_vals,
                color=clr, linewidth=1.5, linestyle="--", alpha=0.6)

        ax.plot(fc_h["date"], fc_h["yhat"],
                color=clr, linewidth=2.2, linestyle="--",
                marker="D", markersize=4, label=f"{h}d forecast", zorder=3)

        ax.fill_between(
            fc_h["date"],
            fc_h["yhat_lower"],
            fc_h["yhat_upper"],
            color=clr, alpha=0.13, label=f"{h}d CI (90%)",
        )

        end_val  = fc_h["yhat"].iloc[-1]
        last_val = hist["yhat"].iloc[-1]
        pct = ((end_val - last_val) / last_val * 100) if last_val != 0 else 0
        ax.annotate(
            f"{pct:+.1f}%",
            xy=(fc_h["date"].iloc[-1], end_val),
            xytext=(6, 4), textcoords="offset points",
            fontsize=7.5, color=clr, fontweight="bold",
        )

    ax.axvline(hist["date"].max(), color="gray",
               linewidth=0.9, linestyle=":", alpha=0.7)
    ax.set_title(title, fontsize=9, color=NAVY, fontweight="bold", pad=4)
    ax.set_ylabel(_METRIC_LABELS.get(metric, metric), fontsize=7.5, color=NAVY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=25, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", alpha=0.2)
    if metric == "revenue":
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M")
        )


def plot_forecast_metric(forecast_df: pd.DataFrame, metric: str) -> str:
    """
    2×4 grid of service panels for a single metric.
    Each panel: historical + 30d and 90d forecast lines with 90% CI bands.
    """
    safe_name = metric.replace(" ", "_")
    path = _out(f"forecast_{safe_name}.png")

    services = sorted(forecast_df["service_type"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle(
        f"Forecast — {_METRIC_LABELS.get(metric, metric)}  "
        f"(30d & 90d horizons · 90% CI)",
        fontsize=13, fontweight="bold", color=NAVY, y=1.01,
    )

    for ax, svc in zip(axes.flat, services):
        hist = forecast_df[
            (forecast_df["service_type"] == svc) &
            (forecast_df["metric"] == metric) &
            (forecast_df["is_historical"] == True)
        ].sort_values("date")

        fc = forecast_df[
            (forecast_df["service_type"] == svc) &
            (forecast_df["metric"] == metric) &
            (forecast_df["is_historical"] == False)
        ].sort_values(["horizon_days", "date"])

        _draw_forecast_panel(ax, hist, fc, metric,
                             svc.replace("_", " ").title())

    for ax in axes.flat[len(services):]:
        ax.set_visible(False)

    for ax in axes.flat:
        if ax.get_visible() and ax.lines:
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center",
                       ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, -0.03))
            break

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_forecast_growth_summary(summary_df: pd.DataFrame) -> str:
    """
    Horizontal grouped bar chart: forecasted % growth per service,
    faceted by KPI metric (30d vs 90d side-by-side).
    """
    path = _out("forecast_growth_summary.png")
    if summary_df.empty:
        return ""

    metrics_show = ["revenue", "booking_count",
                    "avg_ticket_size", "customer_retention_rate"]
    h_colors = {30: TEAL, 90: GREEN}

    fig, axes = plt.subplots(1, len(metrics_show), figsize=(18, 7))
    fig.suptitle("Forecasted Growth by Service & KPI",
                 fontsize=14, fontweight="bold", color=NAVY)

    for ax, metric in zip(axes, metrics_show):
        sub      = summary_df[summary_df["metric"] == metric]
        services = sub["service_type"].unique()
        y_pos    = np.arange(len(services))
        bar_h    = 0.35

        for i, (h, clr) in enumerate(h_colors.items()):
            h_sub = sub[sub["horizon_days"] == h].set_index("service_type")
            vals  = [float(h_sub.loc[s, "pct_change"]) if s in h_sub.index else 0.0
                     for s in services]
            bars = ax.barh(y_pos + i * bar_h, vals,
                           height=bar_h, color=clr, label=f"{h}d", alpha=0.85)
            for bar, val in zip(bars, vals):
                if abs(val) > 0.3:
                    xpos = bar.get_width() + (0.3 if val >= 0 else -0.3)
                    ax.text(xpos, bar.get_y() + bar.get_height() / 2,
                            f"{val:+.1f}%", va="center", fontsize=7.5, color=NAVY)

        ax.axvline(0, color="black", linewidth=0.9, alpha=0.5)
        ax.set_yticks(y_pos + bar_h / 2)
        ax.set_yticklabels(
            [s.replace("_", " ").title() for s in services], fontsize=8
        )
        ax.set_title(_METRIC_LABELS.get(metric, metric), fontsize=10, color=NAVY)
        ax.set_xlabel("Forecasted Change (%)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=NAVY, labelsize=8)
        ax.grid(axis="x", alpha=0.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2,
               fontsize=9, bbox_to_anchor=(0.5, -0.03))

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_forecast_ci_overlay(forecast_df: pd.DataFrame) -> str:
    """
    Overlay chart for revenue: all 8 services on two panels (30d / 90d).
    Shows CI bands side-by-side to compare forecast uncertainty.
    """
    path   = _out("forecast_ci_overlay.png")
    metric = "revenue"
    services = sorted(forecast_df["service_type"].unique())
    palette  = plt.cm.tab10(np.linspace(0, 1, len(services)))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    titles = ["30-Day Revenue Forecast (90% CI)",
              "90-Day Revenue Forecast (90% CI)"]

    for ax, h_days, title in zip(axes, [30, 90], titles):
        for svc, clr in zip(services, palette):
            hist = forecast_df[
                (forecast_df["service_type"] == svc) &
                (forecast_df["metric"] == metric) &
                (forecast_df["is_historical"] == True)
            ].sort_values("date")

            fc = forecast_df[
                (forecast_df["service_type"] == svc) &
                (forecast_df["metric"] == metric) &
                (forecast_df["is_historical"] == False) &
                (forecast_df["horizon_days"] == h_days)
            ].sort_values("date")

            if hist.empty or fc.empty:
                continue

            label = svc.replace("_", " ").title()
            ax.plot(hist["date"], hist["yhat"],
                    color=clr, linewidth=1.2, alpha=0.45)
            ax.plot(fc["date"], fc["yhat"],
                    color=clr, linewidth=2.2, linestyle="--", label=label)
            ax.fill_between(
                pd.concat([hist["date"], fc["date"]]),
                pd.concat([hist["yhat"], fc["yhat_lower"]]),
                pd.concat([hist["yhat"], fc["yhat_upper"]]),
                color=clr, alpha=0.07,
            )

        today = forecast_df[forecast_df["is_historical"]]["date"].max()
        ax.axvline(today, color="gray", linewidth=1, linestyle=":", alpha=0.7)
        ax.set_title(title, fontsize=11, color=NAVY, fontweight="bold")
        ax.set_ylabel("Revenue (KRW)", fontsize=9)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M")
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.grid(axis="y", alpha=0.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


# ── Backtest Exports ──────────────────────────────────────────────────────────

def export_backtest_csvs(bt) -> dict:
    """Save all backtest DataFrames as Power BI-ready CSVs."""
    files = {}
    mapping = {
        "backtest_signal_metrics.csv": getattr(bt, "signal_df",    pd.DataFrame()),
        "backtest_walk_forward.csv":   getattr(bt, "walkfwd_df",   pd.DataFrame()),
        "backtest_threshold.csv":      getattr(bt, "threshold_df", pd.DataFrame()),
        "backtest_summary.csv":        getattr(bt, "summary_df",   pd.DataFrame()),
    }
    for fname, df in mapping.items():
        if df is not None and not df.empty:
            key = fname.replace(".csv", "").replace("backtest_", "bt_")
            files[key] = _save_csv(df, fname)
    return files


# ── Backtest Charts ───────────────────────────────────────────────────────────

def plot_backtest_confusion_grid(signal_df: pd.DataFrame) -> str:
    """
    2×4 grid of confusion matrices — one panel per service.
    Filtered to revenue, lag=1 month, threshold=0.
    Each cell is labelled TP/TN/FP/FN with count + row-normalised %.
    """
    path = _out("backtest_confusion_grid.png")
    if signal_df.empty:
        return ""

    sub = signal_df[
        (signal_df["kpi_metric"] == "revenue") &
        (signal_df["lag_months"] == 1)
    ]
    if sub.empty:
        return ""

    services = sorted(sub["service_type"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(
        "Signal Backtest — Confusion Matrices\n"
        "(Revenue · 1-month lag · threshold = 0%)",
        fontsize=13, fontweight="bold", color=NAVY,
    )

    _conf_labels = [["TN\n(Correct No-Growth)", "FP\n(False Alarm)"],
                    ["FN\n(Missed Opportunity)", "TP\n(Correct Growth)"]]
    _cell_colors = [[LIGHT, RED], [AMBER, GREEN]]

    for ax, svc in zip(axes.flat, services):
        row = sub[sub["service_type"] == svc]
        if row.empty:
            ax.set_visible(False)
            continue
        r  = row.iloc[0]
        tp, tn, fp, fn = int(r["tp"]), int(r["tn"]), int(r["fp"]), int(r["fn"])
        total = tp + tn + fp + fn

        matrix = [[tn, fp], [fn, tp]]
        for i in range(2):
            for j in range(2):
                val  = matrix[i][j]
                pct  = val / total * 100 if total > 0 else 0
                clr  = _cell_colors[i][j]
                ax.add_patch(plt.Rectangle(
                    (j, 1 - i), 1, 1,
                    facecolor=clr, edgecolor="white", linewidth=2,
                ))
                ax.text(j + 0.5, 1.5 - i,
                        f"{_conf_labels[i][j]}\n{val}  ({pct:.0f}%)",
                        ha="center", va="center",
                        fontsize=8.5, fontweight="bold", color=NAVY)

        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks([0.5, 1.5])
        ax.set_yticks([0.5, 1.5])
        ax.set_xticklabels(["Predicted No", "Predicted Yes"], fontsize=8)
        ax.set_yticklabels(["Actual Yes", "Actual No"], fontsize=8)
        ax.tick_params(length=0)
        prec = r["precision"]
        rec  = r["recall"]
        f1   = r["f1"]
        acc  = r["accuracy"]
        ax.set_title(
            f"{svc.replace('_',' ').title()}\n"
            f"P={prec:.2f}  R={rec:.2f}  F1={f1:.2f}  Acc={acc:.2f}",
            fontsize=8.5, color=NAVY, pad=6,
        )

    for ax in axes.flat[len(services):]:
        ax.set_visible(False)

    legend_patches = [
        mpatches.Patch(color=GREEN, label="TP — Correct growth signal"),
        mpatches.Patch(color=LIGHT, label="TN — Correct no-growth signal"),
        mpatches.Patch(color=RED,   label="FP — False alarm (wasted resources)"),
        mpatches.Patch(color=AMBER, label="FN — Missed opportunity"),
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.03))

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_backtest_metrics_heatmap(signal_df: pd.DataFrame) -> str:
    """
    Heatmap grid: rows = services, cols = (metric × lag).
    Cell colour = F1 score (RdYlGn).  Text = precision / recall.
    Gives an at-a-glance view of where the signal is trustworthy.
    """
    path = _out("backtest_metrics_heatmap.png")
    if signal_df.empty:
        return ""

    kpi_order = ["revenue", "booking_count", "avg_ticket_size",
                 "customer_retention_rate"]
    lag_order = [1, 2, 3]
    kpi_short = {"revenue": "Rev", "booking_count": "Book",
                 "avg_ticket_size": "Ticket",
                 "customer_retention_rate": "Ret"}

    services = sorted(signal_df["service_type"].unique())
    col_keys  = [(m, l) for m in kpi_order for l in lag_order]
    col_labels = [f"{kpi_short.get(m,m)}\n{l}m" for m, l in col_keys]

    f1_mat   = np.full((len(services), len(col_keys)), np.nan)
    prec_mat = np.full_like(f1_mat, np.nan)
    rec_mat  = np.full_like(f1_mat, np.nan)

    for i, svc in enumerate(services):
        for j, (m, l) in enumerate(col_keys):
            row = signal_df[
                (signal_df["service_type"] == svc) &
                (signal_df["kpi_metric"]   == m)   &
                (signal_df["lag_months"]   == l)
            ]
            if row.empty:
                continue
            r = row.iloc[0]
            f1_mat[i, j]   = r["f1"]
            prec_mat[i, j] = r["precision"]
            rec_mat[i, j]  = r["recall"]

    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(f1_mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(col_labels)))
    ax.set_yticks(range(len(services)))
    ax.set_xticklabels(col_labels, fontsize=8.5)
    ax.set_yticklabels([s.replace("_", " ").title() for s in services], fontsize=9)

    for i in range(len(services)):
        for j in range(len(col_keys)):
            f1   = f1_mat[i, j]
            prec = prec_mat[i, j]
            rec  = rec_mat[i, j]
            if np.isnan(f1):
                continue
            clr = "white" if f1 > 0.65 or f1 < 0.25 else "black"
            ax.text(j, i,
                    f"F1={f1:.2f}\nP={prec:.2f}\nR={rec:.2f}",
                    ha="center", va="center", fontsize=7, color=clr)

    # Column group separators
    for x in [3, 6, 9]:
        ax.axvline(x - 0.5, color="white", linewidth=2)

    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("F1 Score", fontsize=9)
    ax.set_title(
        "Backtest Metrics Heatmap  (F1 score · Precision · Recall)\n"
        "Columns: KPI metric × lag horizon",
        fontsize=12, fontweight="bold", color=NAVY, pad=12,
    )

    # KPI group labels
    for k, m in enumerate(kpi_order):
        cx = k * 3 + 1
        ax.text(cx, -1.1, kpi_short.get(m, m),
                ha="center", va="top", fontsize=9,
                fontweight="bold", color=NAVY,
                transform=ax.get_xaxis_transform())

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_backtest_walk_forward(walkfwd_df: pd.DataFrame) -> str:
    """
    2×4 grid: one panel per service showing predicted vs actual revenue
    across all walk-forward folds.  Annotates each point as hit/miss.
    """
    path = _out("backtest_walk_forward.png")
    if walkfwd_df.empty:
        return ""

    rev_df   = walkfwd_df[
        (walkfwd_df["kpi_metric"] == "revenue") &
        (walkfwd_df["fold"] >= 1)
    ]
    if rev_df.empty:
        return ""

    services = sorted(rev_df["service_type"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle(
        "Walk-Forward Backtest — Predicted vs Actual Revenue\n"
        "(MA + RollingTrend ensemble · 1-month ahead · rolling 6-month training)",
        fontsize=13, fontweight="bold", color=NAVY,
    )

    for ax, svc in zip(axes.flat, services):
        sub = rev_df[rev_df["service_type"] == svc].sort_values("date")
        if sub.empty:
            ax.set_visible(False)
            continue

        dates = sub["date"].values
        act   = sub["actual"].values.astype(float)
        pred  = sub["predicted"].values.astype(float)
        hits  = sub["direction_hit"].values

        ax.plot(dates, act,  color=NAVY, linewidth=2, marker="o",
                markersize=5, label="Actual",    zorder=3)
        ax.plot(dates, pred, color=TEAL, linewidth=2, marker="D",
                markersize=5, linestyle="--", label="Predicted", zorder=3)

        # Shade error band
        ax.fill_between(dates, act, pred,
                        where=(pred >= act), alpha=0.12, color=GREEN,
                        label="Over-forecast")
        ax.fill_between(dates, act, pred,
                        where=(pred < act),  alpha=0.12, color=RED,
                        label="Under-forecast")

        # Directional hit markers
        for d, a, p, hit in zip(dates, act, pred, hits):
            marker = "✓" if hit else "✗"
            color  = GREEN if hit else RED
            ax.annotate(marker, xy=(d, max(a, p)),
                        ha="center", va="bottom", fontsize=9,
                        color=color, fontweight="bold")

        # MAE annotation
        mae  = np.mean(np.abs(pred - act))
        mape = np.mean(np.abs((pred - act) / np.where(act == 0, 1, act))) * 100
        dacc = np.mean(hits) * 100
        ax.set_title(
            f"{svc.replace('_',' ').title()}\n"
            f"MAE={mae/1e6:.2f}M  MAPE={mape:.1f}%  Dir={dacc:.0f}%",
            fontsize=8.5, color=NAVY, pad=4,
        )

        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M")
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", alpha=0.2)

    for ax in axes.flat[len(services):]:
        ax.set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.03))

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_backtest_threshold_analysis(threshold_df: pd.DataFrame) -> str:
    """
    Precision-Recall curves for each service across signal thresholds.
    Revenue only.  Optimal threshold (max F1) is starred.
    """
    path = _out("backtest_threshold_analysis.png")
    if threshold_df.empty:
        return ""

    services = sorted(threshold_df["service_type"].unique())
    lags     = sorted(threshold_df["lag_months"].unique())
    palette  = [NAVY, TEAL, GREEN]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(
        "Precision–Recall Tradeoff by Signal Threshold\n"
        "(Revenue · lines = lag horizon · ★ = optimal F1 threshold)",
        fontsize=13, fontweight="bold", color=NAVY,
    )

    for ax, svc in zip(axes.flat, services):
        for lag, clr in zip(lags, palette):
            sub = threshold_df[
                (threshold_df["service_type"] == svc) &
                (threshold_df["lag_months"]   == lag)
            ].sort_values("threshold_pct")
            if sub.empty:
                continue

            ax.plot(sub["recall"], sub["precision"],
                    marker="o", color=clr, linewidth=1.8, markersize=5,
                    label=f"{lag}m lag")

            # Annotate threshold values
            for _, r in sub.iterrows():
                ax.annotate(
                    f"{int(r['threshold_pct'])}%",
                    xy=(r["recall"], r["precision"]),
                    xytext=(3, 3), textcoords="offset points",
                    fontsize=6.5, color=clr, alpha=0.8,
                )

            # Star the optimal threshold
            opt = sub[sub["is_optimal"] == True]
            if not opt.empty:
                o = opt.iloc[0]
                ax.plot(o["recall"], o["precision"],
                        "*", color=clr, markersize=14, zorder=5)

        ax.set_xlim(-0.05, 1.15)
        ax.set_ylim(-0.05, 1.15)
        ax.axhline(0.5, color="gray", linewidth=0.6, linestyle=":", alpha=0.5)
        ax.axvline(0.5, color="gray", linewidth=0.6, linestyle=":", alpha=0.5)
        ax.set_xlabel("Recall", fontsize=8)
        ax.set_ylabel("Precision", fontsize=8)
        ax.set_title(svc.replace("_", " ").title(), fontsize=9,
                     color=NAVY, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.15)

    for ax in axes.flat[len(services):]:
        ax.set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.03))

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


# ── Opportunity Engine Exports ────────────────────────────────────────────────

def export_opportunity_csvs(scores_df: pd.DataFrame,
                             actions_df: pd.DataFrame) -> dict:
    """Save opportunity scores and executive actions as Power BI CSVs."""
    files = {}
    if not scores_df.empty:
        files["opportunity_scores"]  = _save_csv(scores_df,  "opportunity_scores.csv")
    if not actions_df.empty:
        files["opportunity_actions"] = _save_csv(actions_df, "opportunity_actions.csv")
    return files


# ── Opportunity Engine Charts ─────────────────────────────────────────────────

_DIM_COLORS = {
    "revenue_impact_score": "#1B3A6B",
    "gross_margin_score":   "#2E86AB",
    "momentum_score":       "#27AE60",
    "confidence_dim_score": "#F39C12",
    "retention_score":      "#9B59B6",
    "ease_score":           "#E67E22",
}
_DIM_LABELS = {
    "revenue_impact_score": "Revenue Impact",
    "gross_margin_score":   "Gross Margin",
    "momentum_score":       "Trend Momentum",
    "confidence_dim_score": "Confidence",
    "retention_score":      "Retention",
    "ease_score":           "Ease",
}
_TIER_BAND = {
    "Tier 1 — Execute Immediately": GREEN,
    "Tier 2 — Plan This Quarter":   TEAL,
    "Tier 3 — Monitor & Prepare":   AMBER,
    "Tier 4 — Low Priority":        "#BDC3C7",
}
_LIGHT_BG  = "#F4F6FA"
_BORDER    = "#DDE3EE"


def plot_opportunity_rankings(scores_df: pd.DataFrame) -> str:
    """
    Horizontal stacked bar chart with weighted dimension contribution per service.
    Services ordered by composite score (highest at top).
    Tier badges and threshold lines included.
    """
    path = _out("opportunity_rankings.png")
    if scores_df.empty:
        return ""

    from salon_intelligence.opportunity_engine import WEIGHTS

    dim_cols = list(_DIM_COLORS.keys())
    weight_map = {
        "revenue_impact_score": WEIGHTS["revenue_impact"],
        "gross_margin_score":   WEIGHTS["gross_margin"],
        "momentum_score":       WEIGHTS["trend_momentum"],
        "confidence_dim_score": WEIGHTS["confidence"],
        "retention_score":      WEIGHTS["retention_impact"],
        "ease_score":           WEIGHTS["implementation_ease"],
    }

    df     = scores_df.sort_values("opportunity_score", ascending=True).copy()
    labels = [r["keyword"].replace("'", "") for _, r in df.iterrows()]

    fig, ax = plt.subplots(figsize=(14, 7))
    bottom = np.zeros(len(df))
    for col, clr in _DIM_COLORS.items():
        if col not in df.columns:
            continue
        vals = df[col].values * weight_map[col]
        ax.barh(labels, vals, left=bottom, color=clr,
                label=_DIM_LABELS[col], height=0.65)
        bottom += vals

    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(row["opportunity_score"] + 0.5, i,
                f"{row['opportunity_score']:.1f}",
                va="center", fontsize=9, fontweight="bold", color=NAVY)
        tier_clr = _TIER_BAND.get(row["strategic_priority"], "#BDC3C7")
        ax.add_patch(plt.Rectangle((-3.5, i - 0.33), 3.0, 0.66,
                                   color=tier_clr, zorder=3))
        tier_num = row["strategic_priority"].split("—")[0].strip()
        ax.text(-2.0, i, tier_num, va="center", ha="center",
                fontsize=7.5, color="white", fontweight="bold", zorder=4)

    ax.axvline(78, color=GREEN, linewidth=1.2, linestyle="--", alpha=0.55)
    ax.axvline(63, color=TEAL,  linewidth=1.2, linestyle="--", alpha=0.55)
    ax.axvline(48, color=AMBER, linewidth=1.2, linestyle="--", alpha=0.40)

    ax.set_xlim(-4, 115)
    ax.set_xlabel("Opportunity Score (0–100)", fontsize=11, color=NAVY)
    ax.set_title("Executive Opportunity Rankings — Score Breakdown by Dimension",
                 fontsize=13, fontweight="bold", color=NAVY, pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=NAVY, labelsize=9)
    ax.legend(loc="lower right", fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_opportunity_radar(scores_df: pd.DataFrame) -> str:
    """Radar chart — all 6 dimensions for the top 4 services."""
    path = _out("opportunity_radar.png")
    if scores_df.empty:
        return ""

    dim_cols = list(_DIM_LABELS.keys())
    n_dims   = len(dim_cols)
    angles   = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles  += angles[:1]

    top4    = scores_df.head(4)
    palette = [NAVY, TEAL, GREEN, AMBER]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    ax.set_facecolor("#F9FAFB")

    for (_, row), clr in zip(top4.iterrows(), palette):
        vals  = [float(row.get(c, 0)) for c in dim_cols]
        vals += vals[:1]
        ax.plot(angles, vals, color=clr, linewidth=2.2,
                label=row["keyword"].replace("'", ""))
        ax.fill(angles, vals, color=clr, alpha=0.10)
        peak_i = int(np.argmax(vals[:-1]))
        ax.plot(angles[peak_i], vals[peak_i], "*", color=clr, markersize=13, zorder=5)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(list(_DIM_LABELS.values()), size=10.5,
                       color=NAVY, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_title("Opportunity Dimension Radar — Top 4 Services\n★ = peak dimension",
                 fontsize=13, fontweight="bold", color=NAVY, pad=22)
    ax.legend(loc="lower right", bbox_to_anchor=(1.35, -0.05),
              fontsize=10, frameon=True)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_opportunity_matrix(scores_df: pd.DataFrame) -> str:
    """
    Strategic matrix: Revenue Impact (Y) vs Implementation Ease (X).
    Bubble size ∝ momentum score.  Quadrant labels guide resource decisions.
    """
    path = _out("opportunity_matrix.png")
    if scores_df.empty:
        return ""

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_facecolor("#FAFBFC")

    ax.axvspan(50, 105, ymin=0.5, ymax=1.0, color=GREEN, alpha=0.04, zorder=0)
    ax.axvspan(0,  50,  ymin=0.5, ymax=1.0, color=AMBER, alpha=0.04, zorder=0)
    ax.axvspan(50, 105, ymin=0.0, ymax=0.5, color=TEAL,  alpha=0.04, zorder=0)
    ax.axvspan(0,  50,  ymin=0.0, ymax=0.5, color=RED,   alpha=0.03, zorder=0)

    for txt, x, y in [
        ("QUICK WINS\n(high ease + high impact)",  75, 90),
        ("STRATEGIC BETS\n(hard + high impact)",    25, 90),
        ("LOW PRIORITY\n(easy + low impact)",        75, 10),
        ("AVOID\n(hard + low impact)",               25, 10),
    ]:
        ax.text(x, y, txt, ha="center", va="center", fontsize=8,
                color="gray", alpha=0.55, style="italic")

    ax.axvline(50, color="gray", linewidth=1, linestyle="--", alpha=0.4)
    ax.axhline(50, color="gray", linewidth=1, linestyle="--", alpha=0.4)

    for _, row in scores_df.iterrows():
        x   = float(row.get("ease_score", 50))
        y   = float(row.get("revenue_impact_score", 50))
        sz  = float(row.get("momentum_score", 50))
        clr = _TIER_BAND.get(row["strategic_priority"], "#BDC3C7")
        ax.scatter(x, y, s=sz * 12, color=clr, alpha=0.80,
                   edgecolors=NAVY, linewidths=0.8, zorder=3)
        kw_short = (row["keyword"].replace("'", "")
                    .replace(" hair ", " ").replace(" treatment", "").strip())
        ax.annotate(
            f"{kw_short}\n{row['opportunity_score']:.0f}",
            (x, y), xytext=(8, 5), textcoords="offset points",
            fontsize=8, color=NAVY, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.5),
        )

    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Implementation Ease Score", fontsize=11, color=NAVY, labelpad=8)
    ax.set_ylabel("Revenue Impact Score",      fontsize=11, color=NAVY, labelpad=8)
    ax.set_title(
        "Strategic Opportunity Matrix\n"
        "Bubble size = Trend Momentum · Colour = Priority Tier",
        fontsize=13, fontweight="bold", color=NAVY, pad=12,
    )
    legend_patches = [
        mpatches.Patch(color=GREEN, label="Tier 1 — Execute Immediately"),
        mpatches.Patch(color=TEAL,  label="Tier 2 — Plan This Quarter"),
        mpatches.Patch(color=AMBER, label="Tier 3 — Monitor & Prepare"),
        mpatches.Patch(color="#BDC3C7", label="Tier 4 — Low Priority"),
    ]
    ax.legend(handles=legend_patches, loc="lower left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=NAVY)
    ax.grid(alpha=0.15)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_executive_dashboard(scores_df: pd.DataFrame,
                              actions_df: pd.DataFrame) -> str:
    """
    Single-page executive summary:
      Top row  — 4 KPI cards
      Mid left — opportunity score bar chart
      Mid right — top-3 dimension radar
      Bottom   — 4 action cards (primary action, impact, risk, timeline)
    """
    path = _out("executive_dashboard.png")
    if scores_df.empty:
        return ""

    fig = plt.figure(figsize=(18, 13))
    fig.patch.set_facecolor(_LIGHT_BG)

    # Header bar
    hax = fig.add_axes([0, 0.93, 1, 0.07])
    hax.set_facecolor(NAVY)
    hax.text(0.02, 0.5, "SALON TREND INTELLIGENCE — EXECUTIVE OPPORTUNITY REPORT",
             transform=hax.transAxes, fontsize=14, fontweight="bold",
             color="white", va="center")
    hax.text(0.98, 0.5, f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}",
             transform=hax.transAxes, fontsize=9, color="white",
             va="center", ha="right", alpha=0.8)
    hax.axis("off")

    # KPI cards
    top       = scores_df.iloc[0]
    avg_score = scores_df["opportunity_score"].mean()
    t1_count  = int((scores_df["priority_rank"] == 1).sum())
    max_rev   = scores_df["revenue_pct_change_90d"].max()
    kpi_cards = [
        ("#1 Opportunity",        top["keyword"].replace("'", ""),
         f"Score: {top['opportunity_score']:.1f}", NAVY),
        ("Avg Opportunity Score", f"{avg_score:.1f} / 100",
         "across all services",   TEAL),
        ("Tier 1 Opportunities",  str(t1_count),
         "execute immediately",   GREEN),
        ("Max Revenue Upside",    f"+{max_rev:.1f}%",
         "90-day forecast",       AMBER),
    ]
    for i, (title, val, sub, clr) in enumerate(kpi_cards):
        cax = fig.add_axes([0.01 + i * 0.245, 0.79, 0.235, 0.13])
        cax.set_facecolor("white")
        for sp in cax.spines.values():
            sp.set_edgecolor(_BORDER)
        cax.add_patch(plt.Rectangle(
            (0, 0.86), 0.07, 0.14, color=clr,
            transform=cax.transAxes, clip_on=False,
        ))
        cax.text(0.5, 0.62, val,   transform=cax.transAxes, fontsize=20,
                 fontweight="bold", color=clr, ha="center", va="center")
        cax.text(0.5, 0.28, title, transform=cax.transAxes, fontsize=10,
                 color=NAVY, ha="center", va="center", fontweight="bold")
        cax.text(0.5, 0.09, sub,   transform=cax.transAxes, fontsize=8,
                 color="#6B7A99", ha="center", va="center")
        cax.axis("off")

    # Score bars
    bax = fig.add_axes([0.04, 0.38, 0.55, 0.38])
    dfs = scores_df.sort_values("opportunity_score", ascending=True)
    bcolors = [_TIER_BAND.get(r["strategic_priority"], "#BDC3C7")
               for _, r in dfs.iterrows()]
    kw_lbl  = [r["keyword"].replace("'", "").replace(" treatment", "")
                for _, r in dfs.iterrows()]
    bars = bax.barh(kw_lbl, dfs["opportunity_score"], color=bcolors,
                    height=0.65, edgecolor="white", linewidth=0.8)
    for bar, (_, row) in zip(bars, dfs.iterrows()):
        bax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"{row['opportunity_score']:.0f}", va="center",
                 fontsize=9, fontweight="bold", color=NAVY)
    bax.axvline(78, color=GREEN, linewidth=1.2, linestyle="--", alpha=0.5)
    bax.axvline(63, color=TEAL,  linewidth=1.2, linestyle="--", alpha=0.5)
    bax.set_xlim(0, 115)
    bax.set_title("Opportunity Score Rankings", fontsize=11,
                  fontweight="bold", color=NAVY, pad=8)
    bax.set_xlabel("Score (0–100)", fontsize=9)
    bax.spines[["top", "right"]].set_visible(False)
    bax.tick_params(labelsize=9)

    # Mini radar
    dim_cols = list(_DIM_LABELS.keys())
    n_dims   = len(dim_cols)
    angles   = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles  += angles[:1]
    rax = fig.add_axes([0.62, 0.38, 0.36, 0.38], polar=True)
    rax.set_facecolor("#F9FAFB")
    for (_, row), clr in zip(scores_df.head(3).iterrows(), [NAVY, TEAL, GREEN]):
        vals  = [float(row.get(c, 0)) for c in dim_cols] + [float(row.get(dim_cols[0], 0))]
        rax.plot(angles, vals, color=clr, linewidth=2,
                 label=row["keyword"].replace("'", ""))
        rax.fill(angles, vals, color=clr, alpha=0.08)
    rax.set_xticks(angles[:-1])
    rax.set_xticklabels(["Rev", "Margin", "Mom", "Conf", "Ret", "Ease"],
                        size=8.5, color=NAVY)
    rax.set_ylim(0, 105)
    rax.set_yticks([50, 100])
    rax.set_title("Top 3 Dimension Profiles", fontsize=10,
                  fontweight="bold", color=NAVY, pad=18)
    rax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)

    # Action cards
    if not actions_df.empty:
        for i, (_, arow) in enumerate(actions_df.head(4).iterrows()):
            aax = fig.add_axes([0.01 + i * 0.245, 0.02, 0.235, 0.33])
            aax.set_facecolor("white")
            for sp in aax.spines.values():
                sp.set_edgecolor(_BORDER)
            tc = _TIER_BAND.get(arow["strategic_priority"], "#BDC3C7")
            aax.add_patch(plt.Rectangle(
                (0, 0.92), 1, 0.08, color=tc,
                transform=aax.transAxes, clip_on=False,
            ))
            aax.text(0.5, 0.965,
                     f"#{arow['rank']}  {arow['keyword'].replace(chr(39),'')}  "
                     f"({arow['opportunity_score']:.0f})",
                     transform=aax.transAxes, fontsize=9,
                     fontweight="bold", color="white", ha="center", va="center")

            def wrap(s, w=40):
                import textwrap
                return "\n".join(textwrap.wrap(s, w))

            aax.text(0.04, 0.84, "ACTION",   transform=aax.transAxes,
                     fontsize=7.5, fontweight="bold", color=NAVY, va="top")
            aax.text(0.04, 0.77, wrap(arow["primary_action"]),
                     transform=aax.transAxes, fontsize=7.5,
                     color="#2C3E50", va="top", linespacing=1.3)
            aax.text(0.04, 0.48, "IMPACT",   transform=aax.transAxes,
                     fontsize=7.5, fontweight="bold", color=NAVY, va="top")
            aax.text(0.04, 0.41, wrap(arow["expected_impact"]),
                     transform=aax.transAxes, fontsize=7.5,
                     color="#27AE60", va="top", linespacing=1.3)
            aax.text(0.04, 0.22, "RISK",     transform=aax.transAxes,
                     fontsize=7.5, fontweight="bold", color=NAVY, va="top")
            aax.text(0.04, 0.15, wrap(arow["risk_assessment"]),
                     transform=aax.transAxes, fontsize=7.5,
                     color=RED, va="top", linespacing=1.3)
            aax.text(0.04, 0.04,
                     f"Timeline: {arow['timeline']}  |  {arow['urgency']}",
                     transform=aax.transAxes, fontsize=7,
                     color=TEAL, va="bottom", style="italic")
            aax.axis("off")

    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Chart] {path}")
    return path


# ── Profitability Exports ─────────────────────────────────────────────────────

def export_profitability_csvs(metrics_df: pd.DataFrame,
                               ranked_df:  pd.DataFrame,
                               recs_df:    pd.DataFrame) -> dict:
    """Save profitability analysis outputs as Power BI CSVs."""
    files = {}
    if not metrics_df.empty:
        files["profitability_metrics"] = _save_csv(metrics_df, "profitability_metrics.csv")
    if not ranked_df.empty:
        files["profitability_ranking"] = _save_csv(ranked_df,  "profitability_ranking.csv")
    if not recs_df.empty:
        files["profitability_recs"]    = _save_csv(recs_df,    "profitability_recommendations.csv")
    return files


# ── Profitability Charts ──────────────────────────────────────────────────────

_BCG_COLORS = {
    "Star":           GREEN,
    "Cash Cow":       TEAL,
    "Question Mark":  AMBER,
    "Dog":            RED,
}


def plot_profitability_overview(metrics_df: pd.DataFrame) -> str:
    """
    Three-panel horizontal bar chart:
      Panel 1: Gross margin % per service
      Panel 2: Contribution margin per booking (₩K)
      Panel 3: Contribution margin per hour (₩K)   ← the chair-time metric
    Services sorted by CM/hour (most valuable use of chair time at top).
    """
    path = _out("profitability_overview.png")
    if metrics_df.empty:
        return ""

    df = metrics_df.sort_values("contribution_margin_per_hour", ascending=True).copy()
    labels = [r["keyword"].replace("'", "") for _, r in df.iterrows()]

    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    fig.suptitle("Service Profitability Overview — sorted by CM/Hour",
                 fontsize=13, fontweight="bold", color=NAVY)

    panels = [
        ("gross_margin_pct",              "Gross Margin %",
         lambda v: f"{v*100:.1f}%",       100,  True),
        ("gross_margin_per_booking",      "CM per Booking (₩K)",
         lambda v: f"₩{v/1000:.0f}K",    None, False),
        ("contribution_margin_per_hour",  "CM per Hour (₩K)",
         lambda v: f"₩{v/1000:.0f}K",    None, False),
    ]

    for ax, (col, title, fmt, pct_max, is_pct) in zip(axes, panels):
        if col not in df.columns:
            ax.set_visible(False)
            continue

        vals   = df[col].values
        # Colour by GM% tier: >=50% green, 40-50% teal, <40% amber
        if col == "gross_margin_pct":
            colors = [GREEN if v >= 0.50 else (TEAL if v >= 0.43 else AMBER)
                      for v in vals]
        else:
            mx_v   = vals.max()
            colors = [GREEN if v >= mx_v * 0.80 else
                      (TEAL  if v >= mx_v * 0.55 else AMBER)
                      for v in vals]

        disp_vals = vals * 100 if is_pct else vals / 1000
        bars = ax.barh(labels, disp_vals, color=colors, height=0.65,
                       edgecolor="white", linewidth=0.6)

        for bar, v in zip(bars, vals):
            ax.text(bar.get_width() + (0.2 if is_pct else 0.3),
                    bar.get_y() + bar.get_height() / 2,
                    fmt(v), va="center", fontsize=8.5, color=NAVY)

        ax.set_title(title, fontsize=11, color=NAVY, fontweight="bold", pad=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_profitability_matrix(ranked_df: pd.DataFrame) -> str:
    """
    BCG-style strategic matrix:
      X axis: Demand growth score (trend × momentum × forecast)
      Y axis: Profitability score (GM% + CM/hour + margin safety)
      Bubble size: monthly gross margin (total value generated)
      Colour: BCG quadrant
    Quadrant lines drawn at the classification thresholds.
    """
    path = _out("profitability_matrix.png")
    if ranked_df.empty:
        return ""

    from salon_intelligence.profitability import _BCG_DEMAND_THRESHOLD, _BCG_PROFIT_THRESHOLD

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_facecolor("#FAFBFC")

    # Quadrant shading
    ax.axvspan(_BCG_DEMAND_THRESHOLD, 105, ymin=0.0, ymax=1.0,
               color=GREEN, alpha=0.03, zorder=0)
    ax.axvspan(0, _BCG_DEMAND_THRESHOLD, ymin=0.0, ymax=1.0,
               color=AMBER, alpha=0.03, zorder=0)

    # Quadrant labels
    label_pos = [
        ("STAR\n(invest aggressively)",            82, 88),
        ("QUESTION MARK\n(fix costs or grow vol)", 22, 88),
        ("CASH COW\n(defend + fund Stars)",        82, 18),
        ("DOG\n(restructure or exit)",             22, 18),
    ]
    for txt, x, y in label_pos:
        ax.text(x, y, txt, ha="center", va="center", fontsize=8,
                color="gray", alpha=0.5, style="italic", fontweight="bold")

    ax.axvline(_BCG_DEMAND_THRESHOLD, color="gray",
               linewidth=1.3, linestyle="--", alpha=0.45)
    ax.axhline(_BCG_PROFIT_THRESHOLD, color="gray",
               linewidth=1.3, linestyle="--", alpha=0.45)

    # Normalise bubble size
    mgm = ranked_df["monthly_gross_margin"].values
    sz  = (mgm - mgm.min()) / (mgm.max() - mgm.min() + 1) * 1800 + 200

    for (_, row), s in zip(ranked_df.iterrows(), sz):
        x   = float(row["demand_score"])
        y   = float(row["profitability_score"])
        clr = _BCG_COLORS.get(row["bcg_class"], "#BDC3C7")
        ax.scatter(x, y, s=s, color=clr, alpha=0.82,
                   edgecolors=NAVY, linewidths=0.9, zorder=3)

        kw_short = (row["keyword"].replace("'", "")
                    .replace(" treatment", "").replace(" hair ", " ").strip())
        gm_pct   = float(row["gross_margin_pct"]) * 100
        cmh      = int(row["contribution_margin_per_hour"])
        ax.annotate(
            f"{kw_short}\nGM {gm_pct:.0f}%  ₩{cmh/1000:.0f}K/hr",
            (x, y), xytext=(10, 6), textcoords="offset points",
            fontsize=8, color=NAVY, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.5),
        )

    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Demand Growth Score  (trend × momentum × forecast)",
                  fontsize=11, color=NAVY, labelpad=8)
    ax.set_ylabel("Profitability Score  (GM% + CM/hour + margin safety)",
                  fontsize=11, color=NAVY, labelpad=8)
    ax.set_title(
        "Strategic Profitability Matrix\n"
        "Bubble size = Monthly Gross Margin  ·  Colour = BCG Quadrant",
        fontsize=13, fontweight="bold", color=NAVY, pad=12,
    )

    legend_patches = [mpatches.Patch(color=c, label=k)
                      for k, c in _BCG_COLORS.items()]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=NAVY)
    ax.grid(alpha=0.12)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_profitability_waterfall(metrics_df: pd.DataFrame) -> str:
    """
    Stacked bar waterfall: for each service shows the revenue decomposition
    into labour cost, material cost, and gross margin per booking.
    Services sorted by gross margin per booking (descending).
    """
    path = _out("profitability_waterfall.png")
    if metrics_df.empty:
        return ""

    df = metrics_df.sort_values("gross_margin_per_booking", ascending=False).copy()
    labels = [r["keyword"].replace("'", "") for _, r in df.iterrows()]
    x      = np.arange(len(df))
    w      = 0.55

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Revenue Decomposition per Booking  &  per Hour",
                 fontsize=13, fontweight="bold", color=NAVY)

    # Left: per booking
    ax = axes[0]
    labor  = df["labor_cost_per_booking"].values / 1000
    mat    = df["material_cost_per_booking"].values / 1000
    gm_b   = df["gross_margin_per_booking"].values / 1000

    b1 = ax.bar(x, labor, w, label="Labour Cost",   color=RED,   alpha=0.85)
    b2 = ax.bar(x, mat,   w, bottom=labor,
                label="Material Cost", color=AMBER, alpha=0.85)
    b3 = ax.bar(x, gm_b,  w, bottom=labor + mat,
                label="Gross Margin",  color=GREEN, alpha=0.85)

    for bar, row in zip(b3, df.itertuples()):
        total = row.avg_ticket / 1000
        ax.text(bar.get_x() + bar.get_width() / 2,
                total + 1.5, f"₩{total:.0f}K",
                ha="center", fontsize=8, color=NAVY, fontweight="bold")
        gm_pct = row.gross_margin_pct * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_y() + bar.get_height() / 2,
                f"{gm_pct:.0f}%",
                ha="center", va="center", fontsize=8.5,
                color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Amount (₩K)", fontsize=10, color=NAVY)
    ax.set_title("Per Booking", fontsize=11, color=NAVY, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.2)

    # Right: per hour
    ax2   = axes[1]
    df_h  = metrics_df.sort_values("contribution_margin_per_hour",
                                    ascending=False).copy()
    lbl_h = [r["keyword"].replace("'", "") for _, r in df_h.iterrows()]
    x2    = np.arange(len(df_h))

    l_h = df_h["labor_cost_per_hour"].values / 1000
    m_h = df_h["material_cost_per_hour"].values / 1000
    g_h = df_h["contribution_margin_per_hour"].values / 1000

    ax2.bar(x2, l_h, w, label="Labour Cost",   color=RED,   alpha=0.85)
    ax2.bar(x2, m_h, w, bottom=l_h,
            label="Material Cost", color=AMBER, alpha=0.85)
    b3h = ax2.bar(x2, g_h,  w, bottom=l_h + m_h,
                  label="CM/Hour",  color=GREEN, alpha=0.85)

    for bar, row in zip(b3h, df_h.itertuples()):
        rev_hr = row.revenue_per_hour / 1000
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 rev_hr + 1.5, f"₩{rev_hr:.0f}K/hr",
                 ha="center", fontsize=8, color=NAVY, fontweight="bold")
        cmh = row.contribution_margin_per_hour / 1000
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_y() + bar.get_height() / 2,
                 f"₩{cmh:.0f}K",
                 ha="center", va="center", fontsize=8.5,
                 color="white", fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbl_h, rotation=30, ha="right", fontsize=9)
    ax2.set_ylabel("Amount (₩K per hour)", fontsize=10, color=NAVY)
    ax2.set_title("Per Chair Hour", fontsize=11, color=NAVY, fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_profitability_ranking(ranked_df: pd.DataFrame) -> str:
    """
    Four-panel ranking chart:
      Panel 1: Strategic attractiveness score (composite)
      Panel 2: Demand growth score
      Panel 3: Profitability score
      Panel 4: Break-even safety margin
    Rows coloured by BCG class.
    """
    path = _out("profitability_ranking.png")
    if ranked_df.empty:
        return ""

    df     = ranked_df.sort_values("strategic_score", ascending=True).copy()
    labels = [r["keyword"].replace("'", "") for _, r in df.iterrows()]
    colors = [_BCG_COLORS.get(r["bcg_class"], "#BDC3C7") for _, r in df.iterrows()]

    panels = [
        ("strategic_score",    "Strategic Score",        None),
        ("demand_score",       "Demand Growth Score",    None),
        ("profitability_score","Profitability Score",    None),
        ("margin_safety",      "Break-Even Safety",      "%"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 7), sharey=True)
    fig.suptitle(
        "Service Strategic Ranking  (Demand × Profitability × Volume)\n"
        "Colour = BCG Quadrant",
        fontsize=13, fontweight="bold", color=NAVY,
    )

    for ax, (col, title, unit) in zip(axes, panels):
        if col not in df.columns:
            ax.set_visible(False)
            continue
        vals = df[col].values * (100 if unit == "%" else 1)
        bars = ax.barh(labels, vals, color=colors, height=0.65,
                       edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{v:.1f}{'%' if unit == '%' else ''}",
                    va="center", fontsize=8, color=NAVY)
        ax.set_title(title, fontsize=10, color=NAVY, fontweight="bold", pad=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_xlim(0, 115)
        ax.grid(axis="x", alpha=0.2)

    # BCG legend
    legend_patches = [mpatches.Patch(color=c, label=k)
                      for k, c in _BCG_COLORS.items()]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.03))

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


# ── Competitor Intelligence Exports ──────────────────────────────────────────

def export_competitor_csvs(ci: dict) -> dict:
    """Save all competitor intelligence DataFrames as Power BI CSVs."""
    files = {}
    mapping = {
        "competitor_snapshot.csv":        ci.get("snapshot",         pd.DataFrame()),
        "competitor_positioning.csv":     ci.get("positioning",      pd.DataFrame()),
        "competitor_price_gaps.csv":      ci.get("price_gaps",       pd.DataFrame()),
        "competitor_service_gaps.csv":    ci.get("service_gaps",     pd.DataFrame()),
        "competitor_engagement_gaps.csv": ci.get("engagement_gaps",  pd.DataFrame()),
        "competitor_trend_comparison.csv":ci.get("trend_comparison", pd.DataFrame()),
        "competitor_strategic_gaps.csv":  ci.get("strategic_gaps",   pd.DataFrame()),
    }
    for fname, df in mapping.items():
        if df is not None and not df.empty:
            files[fname] = _save_csv(df, fname)
    return files


# ── Competitor Charts ─────────────────────────────────────────────────────────

_OUR_SALON_LABEL = "Our Salon"
_TIER_PALETTE = {
    "premium":      "#1B3A6B",
    "specialist":   "#9B59B6",
    "mid-premium":  "#2E86AB",
    "mid":          "#27AE60",
    "budget":       "#F39C12",
    "our salon":    "#E74C3C",
}


def plot_competitor_positioning_matrix(positioning: pd.DataFrame) -> str:
    """
    Market positioning matrix:
      X = Price Position,  Y = Engagement Position
      Bubble size = Google review count,  Colour = tier
    """
    path = _out("competitor_positioning_matrix.png")
    if positioning.empty:
        return ""

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_facecolor("#FAFBFC")

    med_x = positioning.loc[positioning["name"] != _OUR_SALON_LABEL,
                             "price_position"].median()
    med_y = positioning.loc[positioning["name"] != _OUR_SALON_LABEL,
                             "engagement_position"].median()

    ax.axvspan(med_x, 105, ymin=0.5, ymax=1.0, color=GREEN, alpha=0.04)
    ax.axvspan(0, med_x,   ymin=0.5, ymax=1.0, color=AMBER, alpha=0.04)
    ax.axvspan(med_x, 105, ymin=0.0, ymax=0.5, color=TEAL,  alpha=0.04)
    ax.axvspan(0, med_x,   ymin=0.0, ymax=0.5, color=RED,   alpha=0.03)

    for txt, x, y in [
        ("PREMIUM\nDIGITAL LEADER",   (med_x + 105) / 2, (med_y + 105) / 2),
        ("PREMIUM\nLOW-PROFILE",      (med_x + 105) / 2,  med_y / 2),
        ("VALUE\nDIGITAL LEADER",      med_x / 2,          (med_y + 105) / 2),
        ("VALUE\nLOW-PROFILE",         med_x / 2,           med_y / 2),
    ]:
        ax.text(x, y, txt, ha="center", va="center", fontsize=8,
                color="gray", alpha=0.5, style="italic", fontweight="bold")

    ax.axvline(med_x, color="gray", linewidth=1.2, linestyle="--", alpha=0.4)
    ax.axhline(med_y, color="gray", linewidth=1.2, linestyle="--", alpha=0.4)

    rev_vals = positioning["google_review_count"].fillna(100).values
    sz = (rev_vals - rev_vals.min()) / (rev_vals.max() - rev_vals.min() + 1) * 1600 + 200

    for (_, row), s in zip(positioning.iterrows(), sz):
        x   = float(row.get("price_position",      50) or 50)
        y   = float(row.get("engagement_position", 50) or 50)
        clr = _TIER_PALETTE.get(str(row.get("tier", "mid")).lower(), TEAL)
        is_us = row["name"] == _OUR_SALON_LABEL
        ax.scatter(x, y, s=s, color=clr, alpha=0.88,
                   edgecolors="white" if not is_us else NAVY,
                   linewidths=2.5 if is_us else 0.8, zorder=4)
        rat = row.get("google_rating", "")
        ax.annotate(
            f"{'★ ' if is_us else ''}{row['name']}\n☆{rat}" if rat else row["name"],
            (x, y), xytext=(8, 6), textcoords="offset points",
            fontsize=8.5, color=NAVY,
            fontweight="bold" if is_us else "normal",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.5, alpha=0.5),
        )

    ax.set_xlim(0, 105); ax.set_ylim(0, 105)
    ax.set_xlabel("Price Position  (0 = cheapest, 100 = most expensive)",
                  fontsize=11, color=NAVY, labelpad=8)
    ax.set_ylabel("Instagram Engagement Position",
                  fontsize=11, color=NAVY, labelpad=8)
    ax.set_title("Competitor Market Positioning Matrix\n"
                 "Bubble size = Google review count  ·  ★ = Our Salon",
                 fontsize=13, fontweight="bold", color=NAVY, pad=12)
    legend_patches = [mpatches.Patch(color=c, label=t.title())
                      for t, c in _TIER_PALETTE.items()]
    ax.legend(handles=legend_patches, loc="lower left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=NAVY); ax.grid(alpha=0.12)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_competitor_trend_comparison(history: pd.DataFrame) -> str:
    """
    Dual-panel: IG engagement rate + follower count over 6 months, one line per competitor.
    """
    path = _out("competitor_trend_comparison.png")
    if history.empty:
        return ""

    competitors = history["competitor"].unique()
    palette     = plt.cm.tab10(np.linspace(0, 1, len(competitors)))

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Competitor Social Intelligence — 6-Month Trajectory",
                 fontsize=13, fontweight="bold", color=NAVY)

    for ax, (col, ylabel, scale, fmt) in zip(axes, [
        ("ig_engagement_rate", "Engagement Rate (%)", 100, ".3f"),
        ("ig_followers",       "Followers (K)",       0.001, ".0f"),
    ]):
        for comp, clr in zip(competitors, palette):
            sub = history[history["competitor"] == comp].sort_values("date")
            vals = sub[col].values * scale
            ax.plot(sub["date"], vals, marker="o", markersize=4,
                    linewidth=2, color=clr, label=comp)
            if len(sub):
                last = sub.iloc[-1]
                ax.annotate(
                    f"{float(last[col]) * scale:{fmt}}",
                    (last["date"], float(last[col]) * scale),
                    xytext=(5, 3), textcoords="offset points",
                    fontsize=7.5, color=clr,
                )
        ax.set_ylabel(ylabel, fontsize=9, color=NAVY)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_title("Instagram Engagement Rate (%)", fontsize=11,
                      color=NAVY, fontweight="bold")
    axes[1].set_title("Instagram Followers (K)",       fontsize=11,
                      color=NAVY, fontweight="bold")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_competitor_price_gap_heatmap(price_gaps: pd.DataFrame) -> str:
    """
    Heatmap: service × competitor, colour = price gap %, annotated with ₩K price.
    Red = we charge more, Green = we charge less.
    """
    path = _out("competitor_price_gap_heatmap.png")
    if price_gaps.empty:
        return ""

    pivot_gap   = price_gaps.pivot(index="service_label", columns="competitor",
                                   values="price_gap_pct").fillna(0)
    pivot_price = price_gaps.pivot(index="service_label", columns="competitor",
                                   values="their_price").fillna(0)

    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(pivot_gap.values, cmap="RdYlGn_r",
                   vmin=-40, vmax=40, aspect="auto")

    ax.set_xticks(range(len(pivot_gap.columns)))
    ax.set_yticks(range(len(pivot_gap.index)))
    ax.set_xticklabels(pivot_gap.columns, fontsize=10, rotation=20, ha="right")
    ax.set_yticklabels(pivot_gap.index,   fontsize=10)

    for i, svc in enumerate(pivot_gap.index):
        for j, comp in enumerate(pivot_gap.columns):
            gap   = float(pivot_gap.iloc[i, j])
            their = float(pivot_price.iloc[i, j])
            if their == 0:
                ax.text(j, i, "N/A", ha="center", va="center",
                        fontsize=8, color="gray")
                continue
            txt_clr = "white" if abs(gap) > 25 else "black"
            ax.text(j, i, f"₩{int(their/1000)}K\n{gap:+.0f}%",
                    ha="center", va="center", fontsize=8, color=txt_clr)

    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Price Gap % (+ = we charge more)", fontsize=9)
    ax.set_title(
        "Competitor Price Gap Analysis\n(cell = their price · % = gap vs our price)",
        fontsize=12, fontweight="bold", color=NAVY, pad=12,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path


def plot_competitor_service_coverage(service_gaps: pd.DataFrame,
                                      pricing:      pd.DataFrame) -> str:
    """
    Left panel  — service presence heatmap with relative price colour coding
    Right panel — market coverage % per service
    """
    path = _out("competitor_service_coverage.png")
    if service_gaps.empty or pricing.empty:
        return ""

    competitors = pricing["competitor"].unique().tolist()
    services    = service_gaps["service_label"].tolist()
    svc_types   = service_gaps["service_type"].tolist()

    from salon_intelligence.competitor_intelligence import _OUR_PRICES
    presence  = np.zeros((len(services), len(competitors)))
    rel_price = np.full_like(presence, np.nan)

    for j, comp in enumerate(competitors):
        cp = pricing[pricing["competitor"] == comp]
        for i, svc in enumerate(svc_types):
            match = cp[cp["service_type"] == svc]
            if not match.empty:
                presence[i, j] = 1
                our_p   = _OUR_PRICES.get(svc, 0)
                their_p = float(match.iloc[0]["price"])
                if our_p > 0 and their_p > 0:
                    rel_price[i, j] = (their_p - our_p) / our_p * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 7),
                              gridspec_kw={"width_ratios": [3, 1]})
    fig.suptitle("Competitor Service Coverage & Relative Pricing",
                 fontsize=13, fontweight="bold", color=NAVY)

    ax = axes[0]
    ax.imshow(np.where(presence == 1, 0.6, 0.05),
              cmap="Greys", vmin=0, vmax=1, aspect="auto")

    for i in range(len(services)):
        for j in range(len(competitors)):
            if presence[i, j] == 1:
                rp = rel_price[i, j]
                cell_clr = GREEN if (not np.isnan(rp) and rp < -5) else \
                           RED   if (not np.isnan(rp) and rp >  5) else TEAL
                ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                                           color=cell_clr, alpha=0.55, zorder=2))
                ax.text(j, i, f"{rp:+.0f}%" if not np.isnan(rp) else "✓",
                        ha="center", va="center", fontsize=9,
                        color="white", fontweight="bold", zorder=3)
            else:
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=10, color="#CCCCCC")

    ax.set_xticks(range(len(competitors)))
    ax.set_yticks(range(len(services)))
    ax.set_xticklabels(competitors, fontsize=9, rotation=20, ha="right")
    ax.set_yticklabels(services, fontsize=9)
    ax.set_title("Service Presence  (% = their price vs ours)",
                 fontsize=10, color=NAVY, fontweight="bold")

    lp = [mpatches.Patch(color=GREEN, label="They're cheaper"),
          mpatches.Patch(color=TEAL,  label="At parity"),
          mpatches.Patch(color=RED,   label="They're pricier"),
          mpatches.Patch(color="#E0E0E0", label="Not offered")]
    ax.legend(handles=lp, loc="lower right", fontsize=7.5,
              bbox_to_anchor=(1.0, -0.18), ncol=2)

    ax2 = axes[1]
    mc  = service_gaps["market_coverage"].values
    ax2.barh(services, mc,
             color=[GREEN if v >= 60 else TEAL if v >= 40 else AMBER for v in mc],
             height=0.65)
    ax2.axvline(60, color=GREEN, linewidth=1, linestyle="--", alpha=0.5)
    for i, v in enumerate(mc):
        ax2.text(v + 1, i, f"{int(v)}%", va="center", fontsize=8.5, color=NAVY)
    ax2.set_xlim(0, 115)
    ax2.set_xlabel("Market coverage (%)", fontsize=9)
    ax2.set_title("% Competitors Offer", fontsize=10, color=NAVY,
                  fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(left=False, labelleft=False)
    ax2.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Chart] {path}")
    return path
