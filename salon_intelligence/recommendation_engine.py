"""
recommendation_engine.py
Generates consulting-style business recommendations.

Each rule has:
    condition   — lambda(row_dict) -> bool
    template    — recommendation text with {keyword} placeholder
    priority    — HIGH / MEDIUM / LOW
    action_type — category for Power BI filtering
"""

import pandas as pd

# ── Rule definitions ──────────────────────────────────────────────────────────

RULES = [
    {
        "id": "vip_package",
        "condition": lambda r: r["trend_score"] >= 75 and r["confidence"] == "High",
        "template": "Introduce VIP / bundle package featuring '{keyword}' — high demand confirmed across sources",
        "priority": "HIGH",
        "action_type": "Package Development",
    },
    {
        "id": "expand_service",
        "condition": lambda r: r["momentum_class"] == "accelerating" and r["trend_score"] >= 65,
        "template": "Expand '{keyword}' service capacity — strong accelerating trend signals",
        "priority": "HIGH",
        "action_type": "Service Expansion",
    },
    {
        "id": "premium_reprice",
        "condition": lambda r: r.get("kpi_rev_corr", 0) >= 0.5 and r["trend_score"] >= 60,
        "template": "Consider premium repricing for '{keyword}' — strong trend-to-revenue correlation (r={kpi_rev_corr:.2f})",
        "priority": "HIGH",
        "action_type": "Pricing Strategy",
    },
    {
        "id": "increase_inventory",
        "condition": lambda r: r["trend_score"] >= 70,
        "template": "Increase product inventory for '{keyword}' treatments to prepare for demand surge",
        "priority": "HIGH",
        "action_type": "Inventory Management",
    },
    {
        "id": "launch_promotion",
        "condition": lambda r: r["momentum_class"] == "accelerating" and r["confidence"] in ("High", "Medium"),
        "template": "Launch targeted promotional campaign for '{keyword}' while momentum is accelerating",
        "priority": "MEDIUM",
        "action_type": "Marketing",
    },
    {
        "id": "staffing_increase",
        "condition": lambda r: r["momentum_class"] == "accelerating" and r["trend_score"] >= 58,
        "template": "Adjust staffing schedule to handle growing '{keyword}' demand — book additional shifts",
        "priority": "MEDIUM",
        "action_type": "Staffing",
    },
    {
        "id": "upsell_package",
        "condition": lambda r: r["trend_score"] >= 60 and r["momentum_class"] == "stable",
        "template": "Add '{keyword}' as an upsell option to existing appointment bookings",
        "priority": "MEDIUM",
        "action_type": "Revenue Optimization",
    },
    {
        "id": "reduce_marketing",
        "condition": lambda r: r["momentum_class"] == "declining" and r["trend_score"] < 45,
        "template": "Reduce marketing spend for '{keyword}' — declining signal across multiple sources",
        "priority": "LOW",
        "action_type": "Cost Optimization",
    },
    {
        "id": "monitor",
        "condition": lambda r: r["momentum_class"] == "stable" and r["confidence"] == "Low",
        "template": "Monitor '{keyword}' for 3–4 more weeks before committing budget — low data confidence",
        "priority": "LOW",
        "action_type": "Watch & Wait",
    },
]

_PRIORITY_ORDER = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


# ── Main entry point ──────────────────────────────────────────────────────────

def generate_recommendations(
    trend_df:       pd.DataFrame,
    momentum_df:    pd.DataFrame,
    confidence_df:  pd.DataFrame,
    correlation_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Merge trend, momentum, confidence, and correlation signals, then apply rules.

    Returns a DataFrame sorted by priority → trend_score with columns:
        keyword, priority, action_type, recommendation,
        trend_score, momentum_class, confidence, kpi_rev_corr
    """
    # Build combined signal table
    df = trend_df[["keyword", "trend_score"]].copy()

    if not momentum_df.empty and "classification" in momentum_df.columns:
        df = df.merge(
            momentum_df[["keyword", "classification"]].rename(
                columns={"classification": "momentum_class"}
            ),
            on="keyword", how="left",
        )
    else:
        df["momentum_class"] = "stable"

    if not confidence_df.empty and "confidence_rating" in confidence_df.columns:
        df = df.merge(
            confidence_df[["keyword", "confidence_rating"]].rename(
                columns={"confidence_rating": "confidence"}
            ),
            on="keyword", how="left",
        )
    else:
        df["confidence"] = "Medium"

    # Revenue correlation per keyword
    if correlation_df is not None and not correlation_df.empty:
        rev_corr = (
            correlation_df[correlation_df["kpi_metric"] == "revenue"]
            [["keyword", "pearson_r"]]
            .rename(columns={"pearson_r": "kpi_rev_corr"})
        )
        df = df.merge(rev_corr, on="keyword", how="left")
    df["kpi_rev_corr"] = df.get("kpi_rev_corr", pd.Series(0.0, index=df.index)).fillna(0.0)

    df["momentum_class"] = df["momentum_class"].fillna("stable")
    df["confidence"]     = df["confidence"].fillna("Medium")

    # Apply rules
    recs = []
    for _, row in df.iterrows():
        rd = row.to_dict()
        for rule in RULES:
            try:
                if rule["condition"](rd):
                    recs.append({
                        "keyword":        row["keyword"],
                        "priority":       rule["priority"],
                        "action_type":    rule["action_type"],
                        "recommendation": rule["template"].format(
                            keyword=row["keyword"],
                            kpi_rev_corr=rd["kpi_rev_corr"],
                        ),
                        "trend_score":    round(row["trend_score"], 1),
                        "momentum_class": row["momentum_class"],
                        "confidence":     row["confidence"],
                    })
            except Exception:
                pass

    if not recs:
        return pd.DataFrame()

    recs_df = pd.DataFrame(recs)
    recs_df["_sort"] = recs_df["priority"].map(_PRIORITY_ORDER)
    recs_df = (
        recs_df
        .sort_values(["_sort", "trend_score"], ascending=[True, False])
        .drop(columns="_sort")
        .reset_index(drop=True)
    )
    return recs_df
