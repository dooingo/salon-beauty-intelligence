"""
forecasting.py
Generates 30-day and 90-day forward forecasts for trend scores, revenue,
booking counts, avg ticket size, and customer retention.

Three methods are combined into a weighted ensemble:
  Prophet        — Bayesian structural time-series (trend + uncertainty)
  MovingAverage  — weighted EWM with slope extrapolation
  RollingTrend   — linear regression on recent window, projected forward

Usage:
    from salon_intelligence.forecasting import run_forecasts
    forecast_df, summary_df = run_forecasts(kpi_df)

    python -m salon_intelligence.forecasting   # standalone demo
"""

import warnings
import logging
import numpy as np
import pandas as pd

# Suppress Prophet / Stan verbosity
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

try:
    from prophet import Prophet
    _PROPHET_OK = True
except ImportError:
    _PROPHET_OK = False

from salon_intelligence import config

# ── Constants ─────────────────────────────────────────────────────────────────

FORECAST_METRICS = [
    "revenue",
    "booking_count",
    "avg_ticket_size",
    "customer_retention_rate",
    "trend_score_at_time",
]

HORIZONS = {30: 1, 90: 3}          # horizon_days -> months_ahead
CI_Z     = 1.645                    # 90% confidence interval z-score

# Prophet weights only activate when Prophet fit actually converges
_WEIGHTS_WITH_PROPHET    = {"prophet": 0.50, "ma": 0.25, "rolling": 0.25}
_WEIGHTS_WITHOUT_PROPHET = {"ma": 0.55, "rolling": 0.45}

# Metric display metadata
METRIC_META = {
    "revenue":                  {"label": "Revenue (KRW)",    "fmt": "{:,.0f}"},
    "booking_count":            {"label": "Booking Count",    "fmt": "{:.1f}"},
    "avg_ticket_size":          {"label": "Avg Ticket (KRW)", "fmt": "{:,.0f}"},
    "customer_retention_rate":  {"label": "Retention Rate",   "fmt": "{:.3f}"},
    "trend_score_at_time":      {"label": "Trend Score",      "fmt": "{:.1f}"},
}

_SVC_TO_KW = {v: k for k, v in config.KEYWORD_TO_SERVICE.items()}


# ── Individual forecasters ────────────────────────────────────────────────────

class _MovingAverageForecaster:
    """
    Exponential weighted moving average with trend slope extrapolation.
    Uncertainty grows as sqrt(h) * in-sample residual std.
    """

    def __init__(self, span: int = 4):
        self.span = span
        self._last: float = 0.0
        self._slope: float = 0.0
        self._sigma: float = 0.0

    def fit(self, y: np.ndarray) -> "_MovingAverageForecaster":
        ewm    = pd.Series(y).ewm(span=self.span, adjust=False).mean().values
        fitted = ewm[:-1]                       # one-step-ahead in-sample
        resid  = y[1:] - fitted
        self._sigma = float(np.std(resid)) if len(resid) > 1 else float(y.std() * 0.1)
        self._last  = float(ewm[-1])
        slopes      = np.diff(ewm[-4:])         # last 3 period-over-period changes
        self._slope = float(np.mean(slopes)) if len(slopes) else 0.0
        return self

    def predict(self, h: int) -> dict:
        yhat = np.array([self._last + self._slope * (i + 1) for i in range(h)])
        sigma_h = self._sigma * np.sqrt(np.arange(1, h + 1))
        return {
            "yhat":       yhat,
            "yhat_lower": yhat - CI_Z * sigma_h,
            "yhat_upper": yhat + CI_Z * sigma_h,
        }


class _RollingTrendForecaster:
    """
    OLS linear regression on a rolling window; projects the fitted line forward.
    Uncertainty: residual std, growing as sqrt(h).
    """

    def __init__(self, window: int = 6):
        self.window = window
        self._coeffs: np.ndarray = np.array([0.0, 0.0])
        self._sigma:  float = 0.0
        self._n:      int   = 0

    def fit(self, y: np.ndarray) -> "_RollingTrendForecaster":
        n          = min(self.window, len(y))
        self._n    = n
        x          = np.arange(n, dtype=float)
        y_win      = y[-n:]
        self._coeffs = np.polyfit(x, y_win, 1)
        fitted       = np.polyval(self._coeffs, x)
        resid        = y_win - fitted
        self._sigma  = float(np.std(resid)) if len(resid) > 1 else float(abs(y_win).mean() * 0.05)
        return self

    def predict(self, h: int) -> dict:
        x_fut  = np.arange(self._n, self._n + h, dtype=float)
        yhat   = np.polyval(self._coeffs, x_fut)
        sigma_h = self._sigma * np.sqrt(np.arange(1, h + 1))
        return {
            "yhat":       yhat,
            "yhat_lower": yhat - CI_Z * sigma_h,
            "yhat_upper": yhat + CI_Z * sigma_h,
        }


class _ProphetForecaster:
    """
    Wraps Facebook Prophet with settings tuned for monthly business data.
    Falls back gracefully if fit fails.
    """

    def __init__(self):
        self._model  = None
        self._fitted = False
        self._last_ds: pd.Timestamp = None

    def fit(self, ds: pd.Series, y: np.ndarray) -> "_ProphetForecaster":
        if not _PROPHET_OK or len(y) < 6:
            return self
        df = pd.DataFrame({"ds": pd.to_datetime(ds), "y": y.astype(float)})
        # Remove any rows where y is non-finite
        df = df[np.isfinite(df["y"])].reset_index(drop=True)
        if len(df) < 6:
            return self
        try:
            m = Prophet(
                yearly_seasonality  = False,
                weekly_seasonality  = False,
                daily_seasonality   = False,
                seasonality_mode    = "additive",
                interval_width      = 0.90,
                changepoint_prior_scale = 0.3,
                n_changepoints      = min(3, len(df) - 2),
            )
            m.fit(df, iter=300)
            self._model   = m
            self._fitted  = True
            self._last_ds = df["ds"].max()
        except Exception:
            self._fitted = False
        return self

    def predict(self, h: int) -> dict | None:
        if not self._fitted or self._model is None:
            return None
        try:
            future   = self._model.make_future_dataframe(periods=h, freq="MS",
                                                          include_history=False)
            forecast = self._model.predict(future)
            return {
                "yhat":       forecast["yhat"].values,
                "yhat_lower": forecast["yhat_lower"].values,
                "yhat_upper": forecast["yhat_upper"].values,
            }
        except Exception:
            return None


# ── Ensemble ──────────────────────────────────────────────────────────────────

def _ensemble(
    ma_pred: dict,
    rt_pred: dict,
    pr_pred: dict | None,
) -> dict:
    weights = _WEIGHTS_WITH_PROPHET if pr_pred else _WEIGHTS_WITHOUT_PROPHET

    def _w(key: str, fallback: dict) -> np.ndarray:
        if pr_pred and key == "prophet":
            return pr_pred
        return {"ma": ma_pred, "rolling": rt_pred}.get(key, fallback)

    # Weighted yhat
    yhat = sum(
        weights[k] * _w(k, ma_pred)["yhat"]
        for k in weights
    )

    # For CI: take widest lower and upper across methods
    lowers = [ma_pred["yhat_lower"], rt_pred["yhat_lower"]]
    uppers = [ma_pred["yhat_upper"], rt_pred["yhat_upper"]]
    if pr_pred:
        lowers.append(pr_pred["yhat_lower"])
        uppers.append(pr_pred["yhat_upper"])

    yhat_lower = np.minimum.reduce(lowers)
    yhat_upper = np.maximum.reduce(uppers)

    return {"yhat": yhat, "yhat_lower": yhat_lower, "yhat_upper": yhat_upper}


# ── Per-series forecast ───────────────────────────────────────────────────────

def _forecast_series(
    dates:  pd.Series,
    values: np.ndarray,
    metric: str,
    h_months: int,
) -> pd.DataFrame:
    """
    Forecast a single numeric time series h_months ahead.
    Returns a DataFrame with columns: date, yhat, yhat_lower, yhat_upper,
    method_ma, method_rolling, method_prophet, is_historical.
    """
    y = values.astype(float)

    ma = _MovingAverageForecaster().fit(y)
    rt = _RollingTrendForecaster().fit(y)
    pr = _ProphetForecaster().fit(dates, y)

    ma_p = ma.predict(h_months)
    rt_p = rt.predict(h_months)
    pr_p = pr.predict(h_months)

    ens = _ensemble(ma_p, rt_p, pr_p)

    # Future dates (monthly)
    last_date   = pd.to_datetime(dates.iloc[-1])
    future_dates = pd.date_range(
        start = last_date + pd.DateOffset(months=1),
        periods = h_months,
        freq = "MS",
    )

    rows = []
    for i, fd in enumerate(future_dates):
        rows.append({
            "date":           fd,
            "yhat":           float(ens["yhat"][i]),
            "yhat_lower":     float(ens["yhat_lower"][i]),
            "yhat_upper":     float(ens["yhat_upper"][i]),
            "yhat_ma":        float(ma_p["yhat"][i]),
            "yhat_rolling":   float(rt_p["yhat"][i]),
            "yhat_prophet":   float(pr_p["yhat"][i]) if pr_p else np.nan,
            "prophet_used":   pr_p is not None,
            "is_historical":  False,
        })

    return pd.DataFrame(rows)


# ── Main entry point ──────────────────────────────────────────────────────────

def run_forecasts(
    kpi_df:   pd.DataFrame,
    metrics:  list = None,
    horizons: dict = None,
) -> tuple:
    """
    Run ensemble forecasts for every service × metric × horizon combination.

    Parameters
    ----------
    kpi_df    : Monthly KPI DataFrame (date, service_type, metrics...)
    metrics   : List of column names to forecast (default: FORECAST_METRICS)
    horizons  : {horizon_days: months_ahead} mapping (default: {30:1, 90:3})

    Returns
    -------
    forecast_df : Long-format DataFrame — one row per (service, metric, date).
                  Contains both historical rows (is_historical=True) and
                  forecast rows (is_historical=False) with horizon_days label.
    summary_df  : Per-service, per-metric growth summary at each horizon.
    """
    metrics  = metrics  or FORECAST_METRICS
    horizons = horizons or HORIZONS

    kpi_df = kpi_df.copy()
    kpi_df["date"] = pd.to_datetime(kpi_df["date"])
    kpi_df.sort_values(["service_type", "date"], inplace=True)

    all_rows  = []
    sum_rows  = []

    for svc, grp in kpi_df.groupby("service_type"):
        grp   = grp.sort_values("date").reset_index(drop=True)
        dates = grp["date"]
        kw    = _SVC_TO_KW.get(svc, svc)

        # Historical rows (shared across all horizons)
        hist_base = []
        for _, row in grp.iterrows():
            hist_base.append({
                "service_type": svc,
                "keyword":      kw,
                "date":         row["date"],
                "is_historical": True,
                "horizon_days": 0,
                "horizon_label": "historical",
                "prophet_used":  False,
            })

        for metric in metrics:
            if metric not in grp.columns:
                continue
            y = grp[metric].values.astype(float)
            if np.all(np.isnan(y)) or len(y) < 4:
                continue

            last_val = float(y[~np.isnan(y)][-1])

            for h_days, h_months in horizons.items():
                fc = _forecast_series(dates, y, metric, h_months)
                end_val = float(fc["yhat"].iloc[-1])
                pct_chg = ((end_val - last_val) / last_val * 100) if last_val != 0 else 0.0

                # Append forecast rows
                for _, fr in fc.iterrows():
                    all_rows.append({
                        "service_type":  svc,
                        "keyword":       kw,
                        "metric":        metric,
                        "date":          fr["date"],
                        "yhat":          fr["yhat"],
                        "yhat_lower":    fr["yhat_lower"],
                        "yhat_upper":    fr["yhat_upper"],
                        "yhat_ma":       fr["yhat_ma"],
                        "yhat_rolling":  fr["yhat_rolling"],
                        "yhat_prophet":  fr["yhat_prophet"],
                        "prophet_used":  fr["prophet_used"],
                        "is_historical": False,
                        "horizon_days":  h_days,
                        "horizon_label": f"{h_days}d",
                    })

                sum_rows.append({
                    "service_type":      svc,
                    "keyword":           kw,
                    "metric":            metric,
                    "horizon_days":      h_days,
                    "current_value":     round(last_val, 4),
                    "forecast_value":    round(end_val, 4),
                    "pct_change":        round(pct_chg, 2),
                    "ci_lower":          round(float(fc["yhat_lower"].iloc[-1]), 4),
                    "ci_upper":          round(float(fc["yhat_upper"].iloc[-1]), 4),
                    "prophet_used":      bool(fc["prophet_used"].iloc[-1]),
                    "direction":         "up" if pct_chg > 0 else ("down" if pct_chg < 0 else "flat"),
                })

        # Add historical base rows (metric-agnostic)
        for hrow in hist_base:
            for metric in metrics:
                if metric not in grp.columns:
                    continue
                match = grp[grp["date"] == hrow["date"]]
                if match.empty:
                    continue
                all_rows.append({
                    **hrow,
                    "metric":        metric,
                    "yhat":          float(match[metric].values[0]),
                    "yhat_lower":    float(match[metric].values[0]),
                    "yhat_upper":    float(match[metric].values[0]),
                    "yhat_ma":       np.nan,
                    "yhat_rolling":  np.nan,
                    "yhat_prophet":  np.nan,
                    "horizon_label": "historical",
                })

    forecast_df = pd.DataFrame(all_rows).sort_values(
        ["service_type", "metric", "horizon_days", "date"]
    ).reset_index(drop=True)

    summary_df = pd.DataFrame(sum_rows).sort_values(
        ["metric", "horizon_days", "pct_change"], ascending=[True, True, False]
    ).reset_index(drop=True)

    return forecast_df, summary_df


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    kpi_path = config.KPI_DATA_PATH
    if not os.path.exists(kpi_path):
        raise FileNotFoundError(
            f"KPI data missing. Run: python -m salon_intelligence.generate_sample_kpi"
        )

    kpi_df = pd.read_csv(kpi_path, parse_dates=["date"])
    print(f"Prophet available: {_PROPHET_OK}")
    print("Running forecasts…")
    fc_df, summ_df = run_forecasts(kpi_df)

    print("\n── Forecast summary (revenue, 90d) ────────────────────────────────")
    rev90 = summ_df[(summ_df["metric"] == "revenue") & (summ_df["horizon_days"] == 90)]
    print(rev90[["service_type", "current_value", "forecast_value",
                 "pct_change", "direction"]].to_string(index=False))

    print("\n── Forecast sample rows ───────────────────────────────────────────")
    sample = fc_df[~fc_df["is_historical"] & (fc_df["metric"] == "revenue")
                   & (fc_df["horizon_days"] == 90)].head(8)
    print(sample[["service_type", "date", "yhat", "yhat_lower", "yhat_upper",
                  "prophet_used"]].to_string(index=False))
