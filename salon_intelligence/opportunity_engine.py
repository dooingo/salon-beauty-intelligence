"""
opportunity_engine.py
Executive Opportunity Scoring Engine for the Salon Intelligence Platform.

Synthesises every upstream signal into a single 0-100 opportunity score
with strategic priority rankings and executive action recommendations.

Scoring dimensions
──────────────────
  Revenue Impact       25 % — forecast 90-day revenue growth + KPI correlation
  Gross Margin         15 % — avg ticket size as margin proxy + revenue efficiency
  Trend Momentum       20 % — momentum % + trend score
  Confidence           15 % — pipeline confidence + backtest signal accuracy
  Retention Impact     15 % — correlation with customer retention rate
  Implementation Ease  10 % — current capacity + service complexity heuristic

Usage:
    from salon_intelligence.opportunity_engine import run_opportunity_engine
    scores_df, actions_df = run_opportunity_engine(...)

    python -m salon_intelligence.opportunity_engine   # standalone demo
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import datetime

from salon_intelligence import config

# ── Weights ───────────────────────────────────────────────────────────────────

WEIGHTS = {
    "revenue_impact":   0.25,
    "gross_margin":     0.15,
    "trend_momentum":   0.20,
    "confidence":       0.15,
    "retention_impact": 0.15,
    "implementation_ease": 0.10,
}

# ── Service complexity heuristics (100 = simplest to scale) ──────────────────

_COMPLEXITY = {
    "hair_coloring":    80,   # high-volume, well-trained staff
    "balayage":         58,   # artistic technique, senior colourists needed
    "scalp_treatment":  64,   # diagnostic assessment required
    "mens_perm":        74,   # standardised process
    "keratin":          52,   # chemical timing critical, ventilation needed
    "korean_style":     42,   # specialised trend training, product imports
    "premium_package":  88,   # upsell of existing services
    "damage_treatment": 70,   # treatment protocol, manageable
}

_SVC_TO_KW = {v: k for k, v in config.KEYWORD_TO_SERVICE.items()}
_KW_TO_SVC = config.KEYWORD_TO_SERVICE

# ── Priority tiers ────────────────────────────────────────────────────────────

def _priority_tier(score: float) -> str:
    if score >= 78:   return "Tier 1 — Execute Immediately"
    if score >= 63:   return "Tier 2 — Plan This Quarter"
    if score >= 48:   return "Tier 3 — Monitor & Prepare"
    return                   "Tier 4 — Low Priority"

def _priority_rank(tier: str) -> int:
    return {"Tier 1 — Execute Immediately": 1,
            "Tier 2 — Plan This Quarter":   2,
            "Tier 3 — Monitor & Prepare":   3,
            "Tier 4 — Low Priority":        4}.get(tier, 5)

def _urgency(score: float, momentum_pct: float) -> str:
    if score >= 78 and momentum_pct > 15:  return "URGENT — Act within 2 weeks"
    if score >= 78:                         return "HIGH — Act within 30 days"
    if score >= 63:                         return "MEDIUM — Plan within 60 days"
    return                                         "LOW — Review quarterly"

# ── Dimension scorers ─────────────────────────────────────────────────────────

def _score_revenue_impact(
    service:      str,
    forecast_summ: pd.DataFrame,
    correlation_df: pd.DataFrame,
) -> float:
    """25 %: 90-day revenue forecast pct_change + correlation bonus."""
    base = 40.0   # default if no forecast

    if not forecast_summ.empty:
        sub = forecast_summ[
            (forecast_summ["service_type"] == service) &
            (forecast_summ["metric"]        == "revenue") &
            (forecast_summ["horizon_days"]  == 90)
        ]
        if not sub.empty:
            pct = float(sub.iloc[0]["pct_change"])
            # Piecewise: <0 → [0,20], 0-5 → [20,40], 5-15 → [40,70], 15-30 → [70,90], >30 → [90,100]
            if pct < 0:
                base = max(0.0, 20.0 + pct * 0.8)
            elif pct < 5:
                base = 20.0 + (pct / 5.0) * 20.0
            elif pct < 15:
                base = 40.0 + ((pct - 5.0) / 10.0) * 30.0
            elif pct < 30:
                base = 70.0 + ((pct - 15.0) / 15.0) * 20.0
            else:
                base = min(100.0, 90.0 + (pct - 30.0) * 0.4)

    # Correlation bonus: strong revenue r adds up to 10 pts
    kw = _SVC_TO_KW.get(service, "")
    bonus = 0.0
    if not correlation_df.empty and kw:
        rev_row = correlation_df[
            (correlation_df["keyword"]    == kw) &
            (correlation_df["kpi_metric"] == "revenue")
        ]
        if not rev_row.empty:
            r = abs(float(rev_row.iloc[0]["pearson_r"]))
            bonus = r * 10.0

    return min(100.0, base + bonus)


def _score_gross_margin(
    service: str,
    kpi_df:  pd.DataFrame,
) -> float:
    """15 %: avg ticket size normalised + revenue-per-booking growth efficiency."""
    if kpi_df.empty or service not in kpi_df["service_type"].values:
        return 50.0

    svc = kpi_df[kpi_df["service_type"] == service].sort_values("date")

    # Ticket size component (70 %)
    avg_ticket = float(svc["avg_ticket_size"].mean()) if "avg_ticket_size" in svc.columns else 0
    all_tickets = kpi_df.groupby("service_type")["avg_ticket_size"].mean() \
                  if "avg_ticket_size" in kpi_df.columns else pd.Series()
    if not all_tickets.empty:
        t_min, t_max = all_tickets.min(), all_tickets.max()
        ticket_norm = (avg_ticket - t_min) / (t_max - t_min) * 100 if t_max > t_min else 50.0
    else:
        ticket_norm = 50.0

    # Revenue-per-booking growth efficiency (30 %)
    eff_score = 50.0
    if "revenue" in svc.columns and "booking_count" in svc.columns and len(svc) >= 3:
        rpb = svc["revenue"] / svc["booking_count"].replace(0, np.nan)
        if rpb.notna().sum() >= 3:
            trend = np.polyfit(np.arange(len(rpb.dropna())), rpb.dropna().values, 1)[0]
            # Positive slope = improving efficiency → higher score
            slope_norm = np.clip(trend / (rpb.mean() + 1e-9) * 500 + 50, 0, 100)
            eff_score  = float(slope_norm)

    return round(ticket_norm * 0.70 + eff_score * 0.30, 2)


def _score_trend_momentum(
    keyword:     str,
    trend_df:    pd.DataFrame,
    momentum_df: pd.DataFrame,
) -> float:
    """20 %: scaled momentum_pct + trend_score."""
    mom_pct = 0.0
    t_score = 50.0

    tr = trend_df[trend_df["keyword"] == keyword]
    if not tr.empty:
        t_score = float(tr.iloc[0]["trend_score"])

    mo = momentum_df[momentum_df["keyword"] == keyword] if not momentum_df.empty else pd.DataFrame()
    if not mo.empty and "momentum_pct" in mo.columns:
        mom_pct = float(mo.iloc[0]["momentum_pct"])

    # Momentum: sigmoid-like mapping centred at 0
    if mom_pct < -20:     mom_score = max(0.0, 5.0 + mom_pct)
    elif mom_pct < -10:   mom_score = 10.0 + (mom_pct + 20) * 2.0
    elif mom_pct < 0:     mom_score = 30.0 + (mom_pct + 10) * 2.0
    elif mom_pct < 10:    mom_score = 50.0 + mom_pct * 2.0
    elif mom_pct < 20:    mom_score = 70.0 + (mom_pct - 10) * 1.5
    elif mom_pct < 35:    mom_score = 85.0 + (mom_pct - 20) * 0.8
    else:                 mom_score = 97.0 + (mom_pct - 35) * 0.1

    return round(min(100.0, mom_score * 0.60 + t_score * 0.40), 2)


def _score_confidence(
    keyword:        str,
    confidence_df:  pd.DataFrame,
    backtest_summ:  pd.DataFrame,
    service:        str,
) -> float:
    """15 %: pipeline confidence + backtest signal accuracy + walk-forward MAPE penalty."""
    pipeline_conf = 65.0
    if not confidence_df.empty and "confidence_score" in confidence_df.columns:
        row = confidence_df[confidence_df["keyword"] == keyword]
        if not row.empty:
            pipeline_conf = float(row.iloc[0]["confidence_score"])

    if backtest_summ is None or backtest_summ.empty:
        return round(pipeline_conf, 2)

    bt = backtest_summ[backtest_summ["service_type"] == service]
    if bt.empty:
        return round(pipeline_conf, 2)

    bt_row = bt.iloc[0]
    sig_acc  = float(bt_row.get("signal_accuracy", 0.5) or 0.5) * 100.0
    wf_mape  = float(bt_row.get("wf_mape", 10.0) or 10.0)

    # MAPE penalty: >20% mape reduces confidence
    mape_penalty = max(0.0, (wf_mape - 10.0) * 1.5)

    combined = pipeline_conf * 0.55 + sig_acc * 0.45 - mape_penalty
    return round(np.clip(combined, 0.0, 100.0), 2)


def _score_retention_impact(
    keyword:       str,
    correlation_df: pd.DataFrame,
    kpi_df:        pd.DataFrame,
    service:       str,
) -> float:
    """15 %: Pearson r with retention + retention trend direction."""
    ret_r_score = 50.0
    if not correlation_df.empty:
        row = correlation_df[
            (correlation_df["keyword"]    == keyword) &
            (correlation_df["kpi_metric"] == "customer_retention_rate")
        ]
        if not row.empty:
            r = float(row.iloc[0]["pearson_r"])
            # Map r ∈ [-1,1] → [0,100]
            ret_r_score = (r + 1.0) / 2.0 * 100.0

    # Retention trend (30 %)
    ret_trend_score = 50.0
    if not kpi_df.empty and service in kpi_df["service_type"].values:
        svc = kpi_df[kpi_df["service_type"] == service].sort_values("date")
        if "customer_retention_rate" in svc.columns and len(svc) >= 3:
            y = svc["customer_retention_rate"].values.astype(float)
            slope = np.polyfit(np.arange(len(y)), y, 1)[0]
            # Positive slope → retention improving
            ret_trend_score = np.clip(50.0 + slope * 2000.0, 0.0, 100.0)

    return round(ret_r_score * 0.70 + ret_trend_score * 0.30, 2)


def _score_implementation_ease(
    service: str,
    kpi_df:  pd.DataFrame,
) -> float:
    """10 %: booking capacity + service complexity heuristic."""
    complexity = float(_COMPLEXITY.get(service, 60))

    booking_score = 50.0
    if not kpi_df.empty and service in kpi_df["service_type"].values:
        svc = kpi_df[kpi_df["service_type"] == service]
        if "booking_count" in svc.columns:
            avg_bookings = float(svc["booking_count"].mean())
            all_avg = kpi_df.groupby("service_type")["booking_count"].mean()
            b_min, b_max = all_avg.min(), all_avg.max()
            if b_max > b_min:
                booking_score = (avg_bookings - b_min) / (b_max - b_min) * 100.0
            else:
                booking_score = 50.0

    return round(complexity * 0.60 + booking_score * 0.40, 2)


# ── Composite score ───────────────────────────────────────────────────────────

def _composite(dim_scores: dict) -> float:
    total = sum(WEIGHTS[k] * dim_scores[k] for k in WEIGHTS)
    return round(float(np.clip(total, 0.0, 100.0)), 2)


# ── Executive action generator ────────────────────────────────────────────────

_ACTION_LIBRARY = {
    # (tier, top_driver) → (primary_action_template, secondary_action_template, timeline)
    ("T1", "revenue_impact"):   (
        "Launch {kw} premium package immediately — target {rev_pct:+.0f}% revenue uplift by {horizon}",
        "Allocate {staff_n} additional staff slots in next scheduling cycle",
        "30 days",
    ),
    ("T1", "trend_momentum"):   (
        "Urgently expand {kw} capacity — trend is accelerating ({mom_pct:+.0f}%/mo)",
        "Pre-order product inventory for 3-month demand surge",
        "2 weeks",
    ),
    ("T1", "retention_impact"): (
        "Build {kw} loyalty programme — strong retention correlation confirms repeat-customer potential",
        "Introduce loyalty card / subscription model for this service tier",
        "45 days",
    ),
    ("T1", "gross_margin"):     (
        "Introduce tiered pricing for {kw} — high margin service under-monetised vs trend demand",
        "Bundle with complementary lower-margin service to increase basket size",
        "30 days",
    ),
    ("T2", "revenue_impact"):   (
        "Plan {kw} revenue push for next quarter — {rev_pct:+.0f}% growth forecast in 90 days",
        "Prepare targeted social campaign aligned with trend peak",
        "60 days",
    ),
    ("T2", "trend_momentum"):   (
        "Schedule {kw} capacity review — steady momentum signals rising demand",
        "Brief stylists on trend developments; source training materials",
        "45 days",
    ),
    ("T2", "confidence"):       (
        "Increase {kw} booking slots by 15% — high-confidence signal warrants measured expansion",
        "Set up automated waitlist for overflow demand capture",
        "60 days",
    ),
    ("T3", "trend_momentum"):   (
        "Monitor {kw} weekly — momentum may inflect positively; prepare contingency resource plan",
        "Hold current capacity; review in 30 days before committing spend",
        "90 days",
    ),
    ("T3", "revenue_impact"):   (
        "Maintain {kw} service quality while forecasted growth materialises",
        "A/B test a small promotional push to validate demand elasticity",
        "90 days",
    ),
    ("T4", "revenue_impact"):   (
        "Deprioritise active investment in {kw} — weak revenue forecast and low momentum",
        "Retain service in menu but reallocate marketing budget to higher-tier opportunities",
        "Next cycle",
    ),
}

_RISK_MAP = {
    "Tier 1 — Execute Immediately": {
        "high":   "HIGH RISK — low backtest accuracy; validate with 2-week pilot before full rollout",
        "medium": "MODERATE RISK — medium signal confidence; monitor weekly KPIs post-launch",
        "low":    "LOW RISK — strong historical signal; proceed with standard monitoring",
    },
    "Tier 2 — Plan This Quarter":   {
        "high":   "ELEVATED RISK — test assumptions with limited pilot first",
        "medium": "MANAGED RISK — allocate contingency budget (10–15%)",
        "low":    "LOW RISK — plan with confidence, checkpoint at 30 days",
    },
    "Tier 3 — Monitor & Prepare":   {
        "high":   "HIGH UNCERTAINTY — do not commit resources until signal clarifies",
        "medium": "WATCH — low burn; revisit next scan cycle",
        "low":    "STABLE — safe to prepare quietly without full commitment",
    },
    "Tier 4 — Low Priority":        {
        "high":   "AVOID — weak signal + poor accuracy = significant waste risk",
        "medium": "MONITOR ONLY",
        "low":    "MONITOR ONLY",
    },
}


def _confidence_band(conf_score: float) -> str:
    if conf_score >= 72:  return "low"
    if conf_score >= 50:  return "medium"
    return "high"


def _generate_action(row: dict, rank: int) -> dict:
    tier_code = {1: "T1", 2: "T2", 3: "T3", 4: "T4"}.get(
        _priority_rank(row["strategic_priority"]), "T4"
    )

    # Identify the highest-scoring dimension (excluding ease — it's a modifier)
    dim_scores = {
        "revenue_impact":   row["revenue_impact_score"],
        "gross_margin":     row["gross_margin_score"],
        "trend_momentum":   row["momentum_score"],
        "confidence":       row["confidence_dim_score"],
        "retention_impact": row["retention_score"],
    }
    top_dim = max(dim_scores, key=dim_scores.get)

    key     = (tier_code, top_dim)
    fallback_key = (tier_code, "revenue_impact")
    tmpl    = _ACTION_LIBRARY.get(key) or _ACTION_LIBRARY.get(fallback_key, (
        "Review {kw} opportunity — score: {score:.0f}",
        "Include in next strategic review session",
        "Next cycle",
    ))

    kw       = row["keyword"]
    rev_pct  = row.get("revenue_pct_change_90d", 0.0) or 0.0
    mom_pct  = row.get("momentum_pct", 0.0) or 0.0
    horizon  = (datetime.now() + pd.DateOffset(days=90)).strftime("%b %Y")
    staff_n  = max(1, round(row.get("booking_count_avg", 20) * 0.15))

    def _fmt(t):
        try:
            return t.format(kw=kw, rev_pct=rev_pct, mom_pct=mom_pct,
                            horizon=horizon, staff_n=staff_n,
                            score=row["opportunity_score"])
        except Exception:
            return t

    primary   = _fmt(tmpl[0])
    secondary = _fmt(tmpl[1])
    timeline  = tmpl[2]

    # Expected impact statement
    if rev_pct > 5:
        impact = f"Expected revenue uplift: {rev_pct:+.1f}% (~₩{row.get('forecast_revenue_90d',0)/1e6:.1f}M) within 90 days"
    elif row.get("retention_score", 50) > 70:
        impact = "Expected to improve repeat-customer rate — high retention correlation confirmed"
    else:
        impact = "Incremental revenue contribution; strong trend signal supports allocation"

    conf_band = _confidence_band(row["confidence_dim_score"])
    risk      = _RISK_MAP.get(row["strategic_priority"], {}).get(conf_band, "MODERATE RISK")

    # Key drivers sentence
    top2 = sorted(dim_scores.items(), key=lambda x: x[1], reverse=True)[:2]
    driver_names = {"revenue_impact": "revenue forecast", "gross_margin": "margin profile",
                    "trend_momentum": "trend momentum", "confidence": "signal confidence",
                    "retention_impact": "retention correlation"}
    drivers_str = " + ".join(driver_names.get(d, d) for d, _ in top2)

    return {
        "rank":              rank,
        "keyword":           kw,
        "service_type":      row["service_type"],
        "opportunity_score": row["opportunity_score"],
        "strategic_priority": row["strategic_priority"],
        "urgency":           row["urgency"],
        "primary_action":    primary,
        "secondary_action":  secondary,
        "timeline":          timeline,
        "expected_impact":   impact,
        "risk_assessment":   risk,
        "key_drivers":       drivers_str,
        "top_dimension":     top_dim,
        "revenue_pct_change_90d": round(rev_pct, 2),
    }


# ── Main entry point ──────────────────────────────────────────────────────────

def run_opportunity_engine(
    trend_df:       pd.DataFrame,
    momentum_df:    pd.DataFrame,
    confidence_df:  pd.DataFrame,
    correlation_df: pd.DataFrame,
    forecast_summ:  pd.DataFrame,
    kpi_df:         pd.DataFrame,
    backtest_summ:  pd.DataFrame = None,
) -> tuple:
    """
    Score every service on six dimensions and produce ranked opportunity cards.

    Returns
    -------
    scores_df  : one row per service with all dimension scores + composite
    actions_df : one row per service with executive action recommendations
    """
    kpi_df   = kpi_df.copy() if not kpi_df.empty else pd.DataFrame()
    services = list(config.KEYWORD_TO_SERVICE.values())

    score_rows  = []
    for svc in services:
        kw = _SVC_TO_KW.get(svc, svc)

        # Booking count average (used in action text)
        booking_avg = 20.0
        if not kpi_df.empty and svc in kpi_df["service_type"].values:
            bc_col = kpi_df[kpi_df["service_type"] == svc]["booking_count"]
            if not bc_col.empty:
                booking_avg = float(bc_col.mean())

        # 90-day revenue forecast
        fc_rev_90 = np.nan
        if not forecast_summ.empty:
            sub = forecast_summ[
                (forecast_summ["service_type"] == svc) &
                (forecast_summ["metric"]        == "revenue") &
                (forecast_summ["horizon_days"]  == 90)
            ]
            if not sub.empty:
                fc_rev_90 = float(sub.iloc[0]["forecast_value"])

        # Momentum pct
        mom_pct = 0.0
        if not momentum_df.empty and "momentum_pct" in momentum_df.columns:
            mo = momentum_df[momentum_df["keyword"] == kw]
            if not mo.empty:
                mom_pct = float(mo.iloc[0]["momentum_pct"])

        # Revenue pct change
        rev_pct = 0.0
        if not forecast_summ.empty:
            sub = forecast_summ[
                (forecast_summ["service_type"] == svc) &
                (forecast_summ["metric"]        == "revenue") &
                (forecast_summ["horizon_days"]  == 90)
            ]
            if not sub.empty:
                rev_pct = float(sub.iloc[0]["pct_change"])

        # Score each dimension
        d_rev  = _score_revenue_impact(svc, forecast_summ, correlation_df)
        d_mar  = _score_gross_margin(svc, kpi_df)
        d_mom  = _score_trend_momentum(kw, trend_df, momentum_df)
        d_conf = _score_confidence(kw, confidence_df,
                                   backtest_summ if backtest_summ is not None else pd.DataFrame(),
                                   svc)
        d_ret  = _score_retention_impact(kw, correlation_df, kpi_df, svc)
        d_ease = _score_implementation_ease(svc, kpi_df)

        dim_scores = {
            "revenue_impact":      d_rev,
            "gross_margin":        d_mar,
            "trend_momentum":      d_mom,
            "confidence":          d_conf,
            "retention_impact":    d_ret,
            "implementation_ease": d_ease,
        }
        opp_score = _composite(dim_scores)
        priority  = _priority_tier(opp_score)
        urgency   = _urgency(opp_score, mom_pct)

        score_rows.append({
            "service_type":            svc,
            "keyword":                 kw,
            "opportunity_score":       opp_score,
            "strategic_priority":      priority,
            "priority_rank":           _priority_rank(priority),
            "urgency":                 urgency,
            # Dimension scores
            "revenue_impact_score":    round(d_rev, 2),
            "gross_margin_score":      round(d_mar, 2),
            "momentum_score":          round(d_mom, 2),
            "confidence_dim_score":    round(d_conf, 2),
            "retention_score":         round(d_ret, 2),
            "ease_score":              round(d_ease, 2),
            # Raw signals (for Power BI drill-through)
            "momentum_pct":            round(mom_pct, 2),
            "revenue_pct_change_90d":  round(rev_pct, 2),
            "forecast_revenue_90d":    round(fc_rev_90, 0) if not np.isnan(fc_rev_90) else None,
            "booking_count_avg":       round(booking_avg, 1),
        })

    scores_df = pd.DataFrame(score_rows)
    scores_df.sort_values("opportunity_score", ascending=False, inplace=True)
    scores_df.reset_index(drop=True, inplace=True)

    # Generate ranked action recommendations
    action_rows = []
    for rank, (_, row) in enumerate(scores_df.iterrows(), start=1):
        action_rows.append(_generate_action(row.to_dict(), rank))

    actions_df = pd.DataFrame(action_rows)
    actions_df.sort_values("rank", inplace=True)
    actions_df.reset_index(drop=True, inplace=True)

    return scores_df, actions_df


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    # Minimal stubs so the engine runs without the full pipeline
    keywords = list(config.KEYWORD_TO_SERVICE.keys())
    trend_df = pd.DataFrame({
        "keyword":     keywords,
        "trend_score": [89, 75, 68, 66, 66, 63, 62, 61],
        "tier":        ["High", "High"] + ["Medium"] * 6,
    })
    momentum_df = pd.DataFrame({
        "keyword":        keywords,
        "momentum_pct":   [10.4, -4.9, 28.0, 6.7, 11.7, 9.2, -0.6, 0.3],
        "classification": ["accelerating", "stable", "accelerating",
                           "stable", "accelerating", "stable", "stable", "stable"],
    })
    confidence_df = pd.DataFrame({
        "keyword":          keywords,
        "confidence_score": [70.3, 72.2, 73.5, 72.2, 72.4, 68.5, 71.8, 69.1],
        "confidence_rating": ["High"] * 8,
    })

    kpi_path = config.KPI_DATA_PATH
    if not os.path.exists(kpi_path):
        raise FileNotFoundError(
            "Run: python -m salon_intelligence.generate_sample_kpi"
        )
    kpi_df = pd.read_csv(kpi_path, parse_dates=["date"])

    scores_df, actions_df = run_opportunity_engine(
        trend_df, momentum_df, confidence_df,
        pd.DataFrame(), pd.DataFrame(), kpi_df,
    )

    print("\n── Opportunity Rankings ────────────────────────────────────────────")
    cols = ["keyword", "opportunity_score", "strategic_priority", "urgency"]
    print(scores_df[cols].to_string(index=False))

    print("\n── Executive Actions ───────────────────────────────────────────────")
    for _, r in actions_df.iterrows():
        print(f"\n  #{r['rank']:2d}  {r['keyword']} ({r['opportunity_score']:.0f})")
        print(f"       {r['strategic_priority']} | {r['urgency']}")
        print(f"       ACTION: {r['primary_action']}")
        print(f"       NEXT:   {r['secondary_action']}")
        print(f"       IMPACT: {r['expected_impact']}")
        print(f"       RISK:   {r['risk_assessment']}")
