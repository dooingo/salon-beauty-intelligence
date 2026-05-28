"""
profitability.py
Service Profitability Analysis for the Salon Trend Intelligence Platform.

Connects each service's cost structure (labour, materials, duration) with
live KPI data and trend signals to produce:

  1. Profitability metrics    — GM%, CM/booking, CM/hour, monthly CM total
  2. Demand × profit ranking  — three-axis composite (demand / profit / volume)
  3. BCG classification       — Star / Cash Cow / Question Mark / Dog
  4. Profitability-adjusted recommendations  — quantified actions per service

Usage:
    from salon_intelligence.profitability import run_profitability_analysis
    metrics_df, ranked_df, recs_df = run_profitability_analysis(...)

    python -m salon_intelligence.profitability   # standalone demo
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

from salon_intelligence import config

# ── Paths ─────────────────────────────────────────────────────────────────────

PROFITABILITY_PATH = "salon_intelligence/sample_profitability_data.csv"

_SVC_TO_KW = {v: k for k, v in config.KEYWORD_TO_SERVICE.items()}
_KW_TO_SVC = config.KEYWORD_TO_SERVICE

# ── BCG thresholds ────────────────────────────────────────────────────────────

_BCG_DEMAND_THRESHOLD      = 55.0   # demand score ≥ this = "high growth"
_BCG_PROFIT_THRESHOLD      = 53.0   # profitability score ≥ this = "high margin"

_BCG_LABELS = {
    (True,  True):  "Star",
    (True,  False): "Question Mark",
    (False, True):  "Cash Cow",
    (False, False): "Dog",
}
_BCG_PRIORITY = {"Star": 1, "Question Mark": 2, "Cash Cow": 3, "Dog": 4}


# ── Data loaders ──────────────────────────────────────────────────────────────

def load_profitability_data(path: str = None) -> pd.DataFrame:
    """
    Load cost-structure data.  Auto-generates sample data if file not found.
    """
    path = path or PROFITABILITY_PATH
    if os.path.exists(path):
        return pd.read_csv(path)

    from salon_intelligence.generate_sample_profitability import generate
    df = generate()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ── Core metrics calculator ───────────────────────────────────────────────────

def calculate_profitability_metrics(
    kpi_df:  pd.DataFrame,
    prof_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join KPI averages with cost structure and compute:

      gross_margin_pct               1 - labor_cost_pct - material_cost_pct
      labor_cost_per_booking         avg_ticket × labor_cost_pct
      material_cost_per_booking      avg_ticket × material_cost_pct
      gross_margin_per_booking       avg_ticket × gross_margin_pct
      revenue_per_hour               (avg_ticket / duration) × 60
      labor_cost_per_hour            revenue_per_hour × labor_cost_pct
      material_cost_per_hour         revenue_per_hour × material_cost_pct
      contribution_margin_per_hour   revenue_per_hour × gross_margin_pct
      monthly_gross_margin           gross_margin_per_booking × avg_bookings
      monthly_labor_cost             labor_cost_per_booking × avg_bookings
      monthly_material_cost          material_cost_per_booking × avg_bookings
      break_even_bookings            monthly_fixed_cost / gross_margin_per_booking
      margin_safety                  (avg_bookings - break_even_bookings) / avg_bookings
    """
    kpi_df  = kpi_df.copy()
    prof_df = prof_df.copy()

    # KPI aggregates (last 3 months for recency)
    kpi_df["date"] = pd.to_datetime(kpi_df["date"])
    kpi_df.sort_values(["service_type", "date"], inplace=True)

    recent_rows = []
    for svc, grp in kpi_df.groupby("service_type"):
        tail = grp.tail(3)
        recent_rows.append({
            "service_type":   svc,
            "avg_ticket":     float(tail["avg_ticket_size"].mean()),
            "avg_bookings":   float(tail["booking_count"].mean()),
            "avg_revenue":    float(tail["revenue"].mean()),
            "avg_retention":  float(tail["customer_retention_rate"].mean()),
        })
    kpi_agg = pd.DataFrame(recent_rows)

    df = kpi_agg.merge(prof_df, on="service_type", how="left")
    df["keyword"] = df["service_type"].map(_SVC_TO_KW).fillna(df["service_type"])

    # Base margins
    df["gross_margin_pct"] = (
        1.0 - df["labor_cost_pct"] - df["material_cost_pct"]
    ).clip(0, 1)

    # Per-booking financials
    df["labor_cost_per_booking"]    = df["avg_ticket"] * df["labor_cost_pct"]
    df["material_cost_per_booking"] = df["avg_ticket"] * df["material_cost_pct"]
    df["gross_margin_per_booking"]  = df["avg_ticket"] * df["gross_margin_pct"]

    # Per-hour financials (chair time is the constrained resource)
    df["revenue_per_hour"]            = (df["avg_ticket"] / df["avg_duration_min"]) * 60
    df["labor_cost_per_hour"]         = df["revenue_per_hour"] * df["labor_cost_pct"]
    df["material_cost_per_hour"]      = df["revenue_per_hour"] * df["material_cost_pct"]
    df["contribution_margin_per_hour"]= df["revenue_per_hour"] * df["gross_margin_pct"]

    # Monthly totals
    df["monthly_revenue"]       = df["avg_revenue"]
    df["monthly_labor_cost"]    = df["avg_revenue"] * df["labor_cost_pct"]
    df["monthly_material_cost"] = df["avg_revenue"] * df["material_cost_pct"]
    df["monthly_gross_margin"]  = df["avg_revenue"] * df["gross_margin_pct"]

    # Break-even analysis
    df["break_even_bookings"] = (
        df["monthly_fixed_cost"] / df["gross_margin_per_booking"].replace(0, np.nan)
    ).fillna(9999)
    df["margin_safety"] = (
        (df["avg_bookings"] - df["break_even_bookings"]) /
        df["avg_bookings"].replace(0, np.nan)
    ).fillna(0).clip(-1, 1)

    # Round financial columns
    money_cols = [c for c in df.columns if any(
        k in c for k in ["cost", "margin", "revenue", "per_hour", "per_booking"]
    )]
    df[money_cols] = df[money_cols].round(2)
    df["gross_margin_pct"] = df["gross_margin_pct"].round(4)
    df["margin_safety"]    = df["margin_safety"].round(4)

    return df.reset_index(drop=True)


# ── Demand score builder ──────────────────────────────────────────────────────

def _demand_score(
    keyword:      str,
    trend_df:     pd.DataFrame,
    momentum_df:  pd.DataFrame,
    forecast_summ: pd.DataFrame,
) -> float:
    """
    Composite 0-100 demand growth score:
      40 % trend_score (current strength)
      35 % momentum_pct (rate of change)
      25 % 90-day forecast revenue % change
    """
    t_score = 50.0
    tr = trend_df[trend_df["keyword"] == keyword]
    if not tr.empty:
        t_score = float(tr.iloc[0]["trend_score"])

    mom_pct = 0.0
    if not momentum_df.empty and "momentum_pct" in momentum_df.columns:
        mo = momentum_df[momentum_df["keyword"] == keyword]
        if not mo.empty:
            mom_pct = float(mo.iloc[0]["momentum_pct"])
    # Scale momentum: -40% → 0, 0% → 50, +40% → 100
    mom_score = np.clip(50.0 + mom_pct * 1.25, 0, 100)

    fc_score = 50.0
    service  = _KW_TO_SVC.get(keyword)
    if service and not forecast_summ.empty:
        sub = forecast_summ[
            (forecast_summ["service_type"] == service) &
            (forecast_summ["metric"]        == "revenue") &
            (forecast_summ["horizon_days"]  == 90)
        ]
        if not sub.empty:
            pct = float(sub.iloc[0]["pct_change"])
            fc_score = np.clip(50.0 + pct * 1.5, 0, 100)

    return round(
        t_score * 0.40 + float(mom_score) * 0.35 + fc_score * 0.25, 2
    )


# ── Profitability score builder ───────────────────────────────────────────────

def _profitability_score(row: pd.Series, all_rows: pd.DataFrame) -> float:
    """
    Composite 0-100 profitability score:
      35 % gross_margin_pct          (normalised 0-1 range of all services)
      40 % contribution_margin/hour  (normalised)
      25 % margin_safety             (break-even distance)
    """
    def _norm(col):
        mn, mx = all_rows[col].min(), all_rows[col].max()
        return float((row[col] - mn) / (mx - mn)) * 100 if mx > mn else 50.0

    gm_score  = _norm("gross_margin_pct")
    cmh_score = _norm("contribution_margin_per_hour")
    saf_score = np.clip(float(row.get("margin_safety", 0)) * 100 + 50, 0, 100)

    return round(gm_score * 0.35 + cmh_score * 0.40 + saf_score * 0.25, 2)


# ── Service ranker ────────────────────────────────────────────────────────────

def rank_services(
    metrics_df:   pd.DataFrame,
    trend_df:     pd.DataFrame,
    momentum_df:  pd.DataFrame,
    forecast_summ: pd.DataFrame = None,
    correlation_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Three-axis composite ranking:
      35 % Demand growth score
      40 % Profitability score (CM/hour + GM% + margin safety)
      25 % Volume contribution (monthly gross margin relative to peers)

    Returns a ranked DataFrame with BCG classification.
    """
    df = metrics_df.copy()

    # Demand score
    forecast_summ = forecast_summ if forecast_summ is not None else pd.DataFrame()
    df["demand_score"] = df["keyword"].apply(
        lambda kw: _demand_score(kw, trend_df, momentum_df, forecast_summ)
    )

    # Profitability score
    df["profitability_score"] = df.apply(
        lambda r: _profitability_score(r, df), axis=1
    )

    # Volume contribution score (normalised monthly gross margin)
    mn = df["monthly_gross_margin"].min()
    mx = df["monthly_gross_margin"].max()
    df["volume_score"] = ((df["monthly_gross_margin"] - mn) / (mx - mn) * 100
                          if mx > mn else 50.0)

    # Retention signal (optional)
    df["retention_signal"] = 50.0
    if correlation_df is not None and not correlation_df.empty:
        for _, row in df.iterrows():
            kw  = row["keyword"]
            sub = correlation_df[
                (correlation_df["keyword"]    == kw) &
                (correlation_df["kpi_metric"] == "customer_retention_rate")
            ]
            if not sub.empty:
                r_val = float(sub.iloc[0]["pearson_r"])
                df.loc[df["keyword"] == kw, "retention_signal"] = (
                    (r_val + 1.0) / 2.0 * 100.0
                )

    # Composite strategic attractiveness
    df["strategic_score"] = (
        df["demand_score"]       * 0.35 +
        df["profitability_score"]* 0.40 +
        df["volume_score"]       * 0.25
    ).round(2)

    # BCG classification
    df["bcg_class"] = df.apply(
        lambda r: _BCG_LABELS[(
            r["demand_score"]       >= _BCG_DEMAND_THRESHOLD,
            r["profitability_score"]>= _BCG_PROFIT_THRESHOLD,
        )],
        axis=1,
    )
    df["bcg_priority"] = df["bcg_class"].map(_BCG_PRIORITY)

    # Demand rank, profit rank, composite rank
    df["demand_rank"]       = df["demand_score"].rank(ascending=False).astype(int)
    df["profit_rank"]       = df["profitability_score"].rank(ascending=False).astype(int)
    df["strategic_rank"]    = df["strategic_score"].rank(ascending=False).astype(int)

    df.sort_values("strategic_score", ascending=False, inplace=True)
    return df.reset_index(drop=True)


# ── Recommendation generator ──────────────────────────────────────────────────

def _quantify(row: pd.Series) -> dict:
    """Pre-compute numbers used in recommendation templates."""
    gm_pct       = row["gross_margin_pct"]
    cm_hour      = row["contribution_margin_per_hour"]
    cm_booking   = row["gross_margin_per_booking"]
    avg_bookings = row["avg_bookings"]
    avg_ticket   = row["avg_ticket"]
    be_bookings  = row["break_even_bookings"]
    monthly_gm   = row["monthly_gross_margin"]
    labor_pct    = row["labor_cost_pct"]
    mat_pct      = row["material_cost_pct"]
    service      = row["service_type"]
    dur          = row["avg_duration_min"]

    # How many bookings would move to next BCG quadrant?
    if row["bcg_class"] == "Question Mark":
        # Needs profit improvement: target 55-score → what GM% needed?
        target_gm_pct = gm_pct * 1.08   # 8% improvement
        mat_reduction = max(0, mat_pct - (mat_pct * 0.85))
        bookings_for_target = max(0, be_bookings * 1.1)
    elif row["bcg_class"] == "Cash Cow":
        target_gm_pct = gm_pct
        mat_reduction = 0
        bookings_for_target = avg_bookings * 0.95   # maintain
    elif row["bcg_class"] == "Star":
        target_gm_pct = min(0.65, gm_pct * 1.05)
        mat_reduction = 0
        bookings_for_target = avg_bookings * 1.15
    else:  # Dog
        target_gm_pct = 0.48
        mat_reduction = max(0, mat_pct - (target_gm_pct - gm_pct + mat_pct))
        bookings_for_target = be_bookings * 1.2

    price_increase_needed = max(0, (0.50 - gm_pct) * avg_ticket)

    return {
        "current_gm_pct":         round(gm_pct * 100, 1),
        "target_gm_pct":          round(target_gm_pct * 100, 1),
        "cm_hour_krw":            int(cm_hour),
        "cm_booking_krw":         int(cm_booking),
        "avg_bookings":           round(avg_bookings, 0),
        "target_bookings":        round(bookings_for_target, 0),
        "mat_reduction_pts":      round(mat_reduction * 100, 1),
        "price_increase_krw":     int(price_increase_needed),
        "monthly_gm_krw":         int(monthly_gm),
        "duration_min":           dur,
        "be_bookings":            round(be_bookings, 0),
        "labor_pct":              round(labor_pct * 100, 1),
        "mat_pct":                round(mat_pct * 100, 1),
    }


_RECS_BY_BCG = {
    "Star": [
        {
            "action_type": "Capacity Expansion",
            "priority":    "HIGH",
            "template": (
                "Maximise {kw} chair allocation — target {target_bookings:.0f} bookings/month "
                "(+{booking_delta:.0f} from current {avg_bookings:.0f}). "
                "CM/hour ₩{cm_hour_krw:,} justifies senior technician reallocation."
            ),
            "target_metric": "booking_count",
            "target_note":   "+15% booking volume",
        },
        {
            "action_type": "Premium Pricing",
            "priority":    "HIGH",
            "template": (
                "Introduce tiered pricing for {kw} — strong demand supports "
                "5-10% price uplift from current avg ticket. "
                "Current GM {current_gm_pct:.1f}% → target {target_gm_pct:.1f}%."
            ),
            "target_metric": "avg_ticket_size",
            "target_note":   "+5-10% ticket price",
        },
    ],
    "Question Mark": [
        {
            "action_type": "Cost Reduction",
            "priority":    "HIGH",
            "template": (
                "Reduce {kw} material cost by {mat_reduction_pts:.1f} pp "
                "(from {mat_pct:.1f}% → {target_mat_pct:.1f}%) — "
                "high demand momentum is undermined by thin margins (GM {current_gm_pct:.1f}%). "
                "Renegotiate supplier contracts or switch to equivalent-grade alternatives."
            ),
            "target_metric": "material_cost_pct",
            "target_note":   "-material cost ratio",
        },
        {
            "action_type": "Volume Threshold",
            "priority":    "MEDIUM",
            "template": (
                "Scale {kw} to {target_bookings:.0f} bookings/month to reach "
                "contribution break-even (current: {avg_bookings:.0f}, "
                "break-even: {be_bookings:.0f}). "
                "Paired marketing push recommended given positive trend momentum."
            ),
            "target_metric": "booking_count",
            "target_note":   "reach break-even volume",
        },
    ],
    "Cash Cow": [
        {
            "action_type": "Margin Defence",
            "priority":    "MEDIUM",
            "template": (
                "Defend {kw} profitability (GM {current_gm_pct:.1f}%, "
                "CM/hr ₩{cm_hour_krw:,}) against cost inflation — "
                "lock in supplier pricing; avoid discounting. "
                "Monthly GM ₩{monthly_gm_krw:,} funds high-growth service investment."
            ),
            "target_metric": "gross_margin_pct",
            "target_note":   "maintain margin floor",
        },
        {
            "action_type": "Cross-Sell",
            "priority":    "MEDIUM",
            "template": (
                "Use {kw} loyal customer base (retention high) as "
                "upsell channel for Star-quadrant services. "
                "Bundle {kw} with a complementary high-margin add-on to lift basket size."
            ),
            "target_metric": "revenue_per_booking",
            "target_note":   "upsell attach rate",
        },
    ],
    "Dog": [
        {
            "action_type": "Restructure",
            "priority":    "HIGH",
            "template": (
                "Restructure {kw} economics: raise price by ₩{price_increase_krw:,} "
                "OR reduce appointment duration to {reduced_dur:.0f} min to improve "
                "CM/hour (currently ₩{cm_hour_krw:,}, target ₩50,000+). "
                "If neither is feasible within 90 days, phase out."
            ),
            "target_metric": "contribution_margin_per_hour",
            "target_note":   "target CM/hour ≥ ₩50,000",
        },
        {
            "action_type": "Portfolio Decision",
            "priority":    "LOW",
            "template": (
                "Review {kw} retention in service menu — weak demand + low margin "
                "(GM {current_gm_pct:.1f}%) creates drag on overall portfolio. "
                "Consider converting chair-hours to {top_star} (CM/hr ₩{top_star_cmh:,})."
            ),
            "target_metric": "chair_allocation",
            "target_note":   "reallocate to Star service",
        },
    ],
}


def generate_profitability_recommendations(ranked_df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce specific, quantified recommendations for each service
    based on its BCG quadrant, cost structure, and demand signals.
    """
    # Identify the top Star for Dog cross-reference
    stars = ranked_df[ranked_df["bcg_class"] == "Star"]
    top_star     = stars.iloc[0]["keyword"] if not stars.empty else "scalp treatment"
    top_star_cmh = int(stars.iloc[0]["contribution_margin_per_hour"]) if not stars.empty else 40000

    recs = []
    for _, row in ranked_df.iterrows():
        kw    = row["keyword"]
        bcg   = row["bcg_class"]
        q     = _quantify(row)
        q["target_mat_pct"] = round(
            row["material_cost_pct"] * 100 - q["mat_reduction_pts"], 1
        )
        q["booking_delta"]  = round(
            q["target_bookings"] - q["avg_bookings"], 0
        )
        q["reduced_dur"]    = round(row["avg_duration_min"] * 0.85, 0)
        q["top_star"]       = top_star
        q["top_star_cmh"]   = top_star_cmh

        rule_set = _RECS_BY_BCG.get(bcg, _RECS_BY_BCG["Dog"])
        for rule in rule_set:
            try:
                text = rule["template"].format(kw=kw, **q)
            except (KeyError, ValueError):
                text = rule["template"]

            recs.append({
                "service_type":          row["service_type"],
                "keyword":               kw,
                "bcg_class":             bcg,
                "strategic_rank":        row.get("strategic_rank", 0),
                "priority":              rule["priority"],
                "action_type":           rule["action_type"],
                "recommendation":        text,
                "target_metric":         rule["target_metric"],
                "target_note":           rule["target_note"],
                "current_gm_pct":        q["current_gm_pct"],
                "cm_hour_krw":           q["cm_hour_krw"],
                "monthly_gm_krw":        q["monthly_gm_krw"],
                "demand_score":          round(float(row.get("demand_score", 0)), 2),
                "profitability_score":   round(float(row.get("profitability_score", 0)), 2),
            })

    if not recs:
        return pd.DataFrame()

    df = pd.DataFrame(recs)
    _prio_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    df["_sort"] = df["priority"].map(_prio_order)
    df.sort_values(["_sort", "strategic_rank"], inplace=True)
    df.drop(columns="_sort", inplace=True)
    return df.reset_index(drop=True)


# ── Main entry point ──────────────────────────────────────────────────────────

def run_profitability_analysis(
    trend_df:       pd.DataFrame,
    momentum_df:    pd.DataFrame,
    kpi_df:         pd.DataFrame,
    profitability_df: pd.DataFrame = None,
    forecast_summ:  pd.DataFrame   = None,
    correlation_df: pd.DataFrame   = None,
    prof_data_path: str             = None,
) -> tuple:
    """
    Full profitability analysis pipeline.

    Returns
    -------
    metrics_df  : per-service cost breakdown and per-hour/booking financials
    ranked_df   : demand × profitability × volume ranking with BCG class
    recs_df     : quantified profitability-adjusted recommendations
    """
    if profitability_df is None or profitability_df.empty:
        profitability_df = load_profitability_data(prof_data_path)

    metrics_df = calculate_profitability_metrics(kpi_df, profitability_df)

    ranked_df = rank_services(
        metrics_df, trend_df, momentum_df,
        forecast_summ  = forecast_summ  if forecast_summ  is not None else pd.DataFrame(),
        correlation_df = correlation_df if correlation_df is not None else pd.DataFrame(),
    )

    recs_df = generate_profitability_recommendations(ranked_df)

    return metrics_df, ranked_df, recs_df


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    keywords = list(config.KEYWORD_TO_SERVICE.keys())
    trend_df = pd.DataFrame({
        "keyword":     keywords,
        "trend_score": [89, 75, 68, 66, 66, 63, 62, 61],
        "tier":        ["High", "High"] + ["Medium"] * 6,
    })
    momentum_df = pd.DataFrame({
        "keyword":      keywords,
        "momentum_pct": [10.4, -4.9, 28.0, 6.7, 11.7, 9.2, -0.6, 0.3],
        "classification": ["accelerating", "stable", "accelerating",
                           "stable", "accelerating", "stable", "stable", "stable"],
    })

    kpi_path = config.KPI_DATA_PATH
    if not os.path.exists(kpi_path):
        raise FileNotFoundError("Run: python -m salon_intelligence.generate_sample_kpi")
    kpi_df = pd.read_csv(kpi_path, parse_dates=["date"])

    metrics_df, ranked_df, recs_df = run_profitability_analysis(
        trend_df, momentum_df, kpi_df
    )

    print("\n── Profitability Metrics ───────────────────────────────────────────")
    cols = ["keyword", "gross_margin_pct", "contribution_margin_per_hour",
            "gross_margin_per_booking", "monthly_gross_margin",
            "break_even_bookings", "margin_safety"]
    print(metrics_df[[c for c in cols if c in metrics_df.columns]].to_string(index=False))

    print("\n── Strategic Ranking (demand × profit × volume) ────────────────────")
    rank_cols = ["keyword", "bcg_class", "strategic_score",
                 "demand_score", "profitability_score", "volume_score",
                 "strategic_rank"]
    print(ranked_df[[c for c in rank_cols if c in ranked_df.columns]].to_string(index=False))

    print("\n── Profitability Recommendations (HIGH priority) ───────────────────")
    high = recs_df[recs_df["priority"] == "HIGH"]
    for _, r in high.iterrows():
        print(f"\n  [{r['bcg_class']:14s}] [{r['action_type']:20s}] {r['keyword']}")
        print(f"   {r['recommendation']}")
