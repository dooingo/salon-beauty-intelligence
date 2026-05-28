"""
lagged_correlation.py
Tests 7-day, 14-day, and 30-day lagged Pearson correlations between
trend signals and salon KPI metrics to find the optimal prediction horizon.

Usage:
    from salon_intelligence.lagged_correlation import run_lagged_analysis
    full_df, best_df = run_lagged_analysis(trend_df, kpi_df)

    python -m salon_intelligence.lagged_correlation   # standalone demo
"""

import numpy as np
import pandas as pd
from scipy import stats

from salon_intelligence import config

# ── Constants ─────────────────────────────────────────────────────────────────

LAGS_DAYS  = [7, 14, 30]
ALL_LAGS   = [0] + LAGS_DAYS          # 0 = baseline (no lag)
KPI_COLS   = ["revenue", "booking_count", "avg_ticket_size",
              "customer_retention_rate"]

_LAG_LABELS = {0: "0d (baseline)", 7: "7d", 14: "14d", 30: "30d"}

# Actionability bonus: shorter lags are more useful for operational decisions
_LAG_ACTIONABILITY = {0: 1.00, 7: 0.95, 14: 0.80, 30: 0.60}


# ── Daily interpolation ───────────────────────────────────────────────────────

def interpolate_to_daily(kpi_df: pd.DataFrame) -> pd.DataFrame:
    """
    Upsample monthly KPI + trend data to daily via linear interpolation.
    Monthly data points are the anchor, every day between is filled linearly.
    """
    frames = []
    numeric_cols = kpi_df.select_dtypes(include="number").columns.tolist()

    for svc, grp in kpi_df.groupby("service_type"):
        grp = grp.copy()
        grp["date"] = pd.to_datetime(grp["date"])
        grp = grp.set_index("date").sort_index()[numeric_cols]

        daily = grp.resample("D").interpolate(method="linear")
        daily["service_type"] = svc
        frames.append(daily.reset_index())

    return pd.concat(frames, ignore_index=True)


# ── Core lag-correlation engine ───────────────────────────────────────────────

def _pearson_lagged(x: np.ndarray, y: np.ndarray, lag: int):
    """
    Compute Pearson r between x[:-lag] and y[lag:].

    x is the predictor (trend signal), shifted back in time relative to y,
    so positive lag means: 'trend at time t predicts KPI at time t+lag'.
    """
    if lag == 0:
        x_l, y_l = x, y
    else:
        x_l = x[:-lag]
        y_l = y[lag:]

    n = len(x_l)
    if n < 10 or np.nanstd(x_l) < 1e-9 or np.nanstd(y_l) < 1e-9:
        return 0.0, 1.0, n

    try:
        r, p = stats.pearsonr(x_l, y_l)
    except Exception:
        r, p = 0.0, 1.0

    return float(r), float(p), n


def _correlation_label(r: float) -> str:
    a = abs(r)
    if a >= 0.70:
        return "strong"
    if a >= 0.40:
        return "moderate"
    return "weak"


# ── Predictive confidence score ───────────────────────────────────────────────

def _predictive_confidence(row: pd.Series) -> float:
    """
    Composite 0-100 score blending three dimensions:
      40 % — |r| magnitude     (raw predictive power)
      35 % — statistical sig   (1 - p_value, capped)
      25 % — actionability     (shorter lag = more actionable)
    """
    r_component   = abs(row["pearson_r"]) * 100 * 0.40
    sig_component = max(0.0, 1.0 - row["p_value"]) * 100 * 0.35
    act_component = _LAG_ACTIONABILITY.get(row["lag_days"], 0.5) * 100 * 0.25
    return round(r_component + sig_component + act_component, 1)


def _confidence_label(score: float) -> str:
    if score >= 72:
        return "High"
    if score >= 48:
        return "Medium"
    return "Low"


# ── Main analysis entry point ─────────────────────────────────────────────────

def run_lagged_analysis(
    trend_df: pd.DataFrame,
    kpi_df:   pd.DataFrame,
    lags:     list = None,
    kpi_cols: list = None,
) -> tuple:
    """
    Run lagged Pearson correlation for every (keyword × KPI metric × lag) triple.

    Parameters
    ----------
    trend_df  : current trend scores (one row per keyword)
    kpi_df    : monthly KPI data with 'date', 'service_type', KPI columns,
                and optionally 'trend_score_at_time'
    lags      : list of day offsets to test (default: [7, 14, 30])
    kpi_cols  : KPI columns to test (default: all four)

    Returns
    -------
    full_df   : all (keyword, kpi_metric, lag) results — long format
    best_df   : best lag per (keyword, kpi_metric) pair + confidence scores
    """
    lags     = lags     or LAGS_DAYS
    kpi_cols = kpi_cols or KPI_COLS
    all_lags = [0] + [l for l in lags if l != 0]

    daily  = interpolate_to_daily(kpi_df)
    kw_map = config.KEYWORD_TO_SERVICE
    rows   = []

    for _, t_row in trend_df.iterrows():
        kw      = t_row["keyword"]
        service = kw_map.get(kw)
        if not service:
            continue

        svc = daily[daily["service_type"] == service].sort_values("date")
        if len(svc) < max(all_lags) + 10:
            continue

        # Prefer trend_score_at_time from KPI data; fall back to month index
        if "trend_score_at_time" in svc.columns and svc["trend_score_at_time"].notna().sum() >= 10:
            x = svc["trend_score_at_time"].values.astype(float)
        else:
            x = np.linspace(0, 100, len(svc))

        for col in kpi_cols:
            if col not in svc.columns:
                continue
            y = svc[col].values.astype(float)

            for lag in all_lags:
                r, p, n = _pearson_lagged(x, y, lag)
                rows.append({
                    "keyword":              kw,
                    "service_type":         service,
                    "kpi_metric":           col,
                    "lag_days":             lag,
                    "lag_label":            _LAG_LABELS.get(lag, f"{lag}d"),
                    "pearson_r":            round(r, 4),
                    "r_squared":            round(r ** 2, 4),
                    "p_value":              round(p, 4),
                    "n_observations":       n,
                    "correlation_strength": _correlation_label(r),
                    "direction":            "positive" if r >= 0 else "negative",
                    "significant":          p < 0.05,
                })

    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    full_df = pd.DataFrame(rows)

    # Best lag per (keyword, kpi_metric): maximise |r|
    idx     = full_df.groupby(["keyword", "kpi_metric"])["pearson_r"]\
                     .apply(lambda s: s.abs().idxmax())
    best_df = full_df.loc[idx].copy().reset_index(drop=True)

    # Predictive confidence
    best_df["predictive_confidence"] = best_df.apply(_predictive_confidence, axis=1)
    best_df["confidence_label"]      = best_df["predictive_confidence"].apply(_confidence_label)

    # Sort by confidence desc
    best_df.sort_values("predictive_confidence", ascending=False, inplace=True)
    best_df.reset_index(drop=True, inplace=True)

    return full_df, best_df


# ── Summary helpers ───────────────────────────────────────────────────────────

def summarize_best_lags(best_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a compact table showing the best-lag winner per keyword for revenue.
    """
    rev = best_df[best_df["kpi_metric"] == "revenue"].copy()
    cols = ["keyword", "lag_days", "pearson_r", "p_value",
            "correlation_strength", "significant",
            "predictive_confidence", "confidence_label"]
    return rev[[c for c in cols if c in rev.columns]].reset_index(drop=True)


def lag_pivot(full_df: pd.DataFrame, kpi_metric: str = "revenue") -> pd.DataFrame:
    """
    Wide-format pivot: rows = keywords, cols = lag labels, values = pearson_r.
    """
    sub = full_df[full_df["kpi_metric"] == kpi_metric].copy()
    return sub.pivot(index="keyword", columns="lag_label", values="pearson_r")\
              .round(3)


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    kpi_path = config.KPI_DATA_PATH
    if not os.path.exists(kpi_path):
        raise FileNotFoundError(
            f"KPI data not found at {kpi_path}. "
            "Run: python -m salon_intelligence.generate_sample_kpi"
        )

    # Minimal trend_df for demo
    keywords = list(config.KEYWORD_TO_SERVICE.keys())
    trend_df = pd.DataFrame({
        "keyword":     keywords,
        "trend_score": [89, 75, 68, 66, 66, 63, 62, 61],
        "tier":        ["High", "High"] + ["Medium"] * 6,
    })

    kpi_df = pd.read_csv(kpi_path, parse_dates=["date"])
    full_df, best_df = run_lagged_analysis(trend_df, kpi_df)

    print("\n── Full results (sample) ──────────────────────────────────────────")
    print(full_df.head(20).to_string(index=False))

    print("\n── Best lags (revenue) ────────────────────────────────────────────")
    print(summarize_best_lags(best_df).to_string(index=False))

    print("\n── Lag pivot (revenue) ────────────────────────────────────────────")
    print(lag_pivot(full_df, "revenue").to_string())
