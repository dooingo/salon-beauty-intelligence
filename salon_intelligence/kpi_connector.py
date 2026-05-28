"""
kpi_connector.py
Loads internal salon KPI data and correlates it with external trend scores.

Expected KPI CSV schema:
    date                       YYYY-MM-DD (first of month)
    service_type               e.g. balayage, scalp_treatment
    revenue                    integer (KRW)
    booking_count              integer
    avg_ticket_size            integer (KRW)
    customer_retention_rate    float 0-1
    new_customers              integer
    returning_customers        integer
    trend_score_at_time        float 0-100 (optional; filled from history if absent)

Correlation output (Pearson r):
    > 0.7  strong positive
    > 0.4  moderate positive
    < -0.4 moderate/strong negative
"""

import numpy as np
import pandas as pd
from scipy import stats

from salon_intelligence import config

KPI_COLS = [
    "revenue",
    "booking_count",
    "avg_ticket_size",
    "customer_retention_rate",
]


def load_kpi_data(path: str = None) -> pd.DataFrame:
    path = path or config.KPI_DATA_PATH
    df = pd.read_csv(path, parse_dates=["date"])
    df.sort_values(["service_type", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _label_correlation(r: float) -> str:
    a = abs(r)
    if a >= 0.70:
        return "strong"
    elif a >= 0.40:
        return "moderate"
    return "weak"


def correlate_trends_with_kpis(
    trend_scores: pd.DataFrame,
    kpi_df:       pd.DataFrame,
    kpi_cols:     list = None,
) -> pd.DataFrame:
    """
    For each keyword, correlate external trend signal with internal KPI metrics.

    The independent variable (x) is:
        - trend_score_at_time column if present in kpi_df
        - month index (0, 1, 2, …) otherwise

    Returns a long-format DataFrame with one row per (keyword, kpi_metric) pair.
    """
    if kpi_cols is None:
        kpi_cols = KPI_COLS

    results = []
    kw_map = config.KEYWORD_TO_SERVICE

    for _, t_row in trend_scores.iterrows():
        kw      = t_row["keyword"]
        service = kw_map.get(kw)
        if not service:
            continue

        svc_df = kpi_df[kpi_df["service_type"] == service].sort_values("date").copy()
        if len(svc_df) < 3:
            continue

        # Independent variable
        if "trend_score_at_time" in svc_df.columns and svc_df["trend_score_at_time"].notna().sum() >= 3:
            x = svc_df["trend_score_at_time"].values.astype(float)
        else:
            x = np.arange(len(svc_df), dtype=float)

        for col in kpi_cols:
            if col not in svc_df.columns:
                continue
            y = svc_df[col].values.astype(float)
            if len(y) < 3 or np.std(y) == 0:
                continue

            try:
                r, p = stats.pearsonr(x, y)
            except Exception:
                r, p = 0.0, 1.0

            results.append({
                "keyword":             kw,
                "service_type":        service,
                "kpi_metric":          col,
                "pearson_r":           round(r, 3),
                "p_value":             round(p, 4),
                "correlation_strength": _label_correlation(r),
                "direction":           "positive" if r >= 0 else "negative",
                "significance":        "significant" if p < 0.05 else "not significant",
                "n_observations":      len(y),
            })

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df.sort_values(["keyword", "pearson_r"], ascending=[True, False], inplace=True)
    return df.reset_index(drop=True)


def summarize_kpi_growth(kpi_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute month-over-month revenue growth per service.
    Useful for spotting which services are outpacing trend predictions.
    """
    rows = []
    for svc, grp in kpi_df.groupby("service_type"):
        grp = grp.sort_values("date")
        if len(grp) < 2 or "revenue" not in grp.columns:
            continue
        rev = grp["revenue"].values
        mom = np.diff(rev) / np.where(rev[:-1] == 0, 1, rev[:-1])
        rows.append({
            "service_type":       svc,
            "latest_revenue":     int(rev[-1]),
            "avg_monthly_growth": round(float(np.mean(mom)) * 100, 2),
            "peak_growth_pct":    round(float(np.max(mom)) * 100, 2),
            "n_months":           len(grp),
        })
    return pd.DataFrame(rows).sort_values("avg_monthly_growth", ascending=False)
