"""
backtesting.py
Validates how reliably trend signals predict future KPI outcomes.

Two complementary tests:

  1. Signal backtest — binary classification
     At each month t, the "signal" fires if trend_score rose by > threshold %.
     The "outcome" is whether a KPI metric actually grew at t+lag months.
     Reports: TP / TN / FP / FN, precision, recall, F1, accuracy.

  2. Walk-forward backtest — regression accuracy
     Rolling-origin evaluation of the ensemble forecaster (MA + RollingTrend).
     Min 6 months of training; predicts one month ahead and compares to actuals.
     Reports: MAE, MAPE, RMSE, directional accuracy per (service, metric).

Both tests are run across lags [1, 2, 3 months] and thresholds [0–20 %].

Usage:
    from salon_intelligence.backtesting import run_all_backtests
    bt = run_all_backtests(kpi_df)
    # bt.signal_df, bt.walkfwd_df, bt.threshold_df, bt.summary_df

    python -m salon_intelligence.backtesting
"""

from __future__ import annotations

import warnings
import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

from salon_intelligence import config
from salon_intelligence.forecasting import _MovingAverageForecaster, _RollingTrendForecaster

# ── Constants ─────────────────────────────────────────────────────────────────

KPI_COLS      = ["revenue", "booking_count", "avg_ticket_size",
                 "customer_retention_rate"]
LAGS_MONTHS   = [1, 2, 3]
THRESHOLDS    = [0.00, 0.05, 0.10, 0.15, 0.20]   # trend change required to fire
MIN_TRAIN     = 6                                  # minimum months for walk-forward

_SVC_TO_KW    = {v: k for k, v in config.KEYWORD_TO_SERVICE.items()}

# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class BacktestBundle:
    signal_df:    pd.DataFrame = field(default_factory=pd.DataFrame)
    walkfwd_df:   pd.DataFrame = field(default_factory=pd.DataFrame)
    threshold_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary_df:   pd.DataFrame = field(default_factory=pd.DataFrame)


# ── Metric helpers ────────────────────────────────────────────────────────────

def _clf_metrics(tp: int, tn: int, fp: int, fn: int) -> dict:
    n = tp + tn + fp + fn
    prec    = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec     = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec    = tn / (tn + fp) if (tn + fp) > 0 else 0.0   # true negative rate
    f1      = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc     = (tp + tn) / n if n > 0 else 0.0
    fpr     = fp / (fp + tn) if (fp + tn) > 0 else 0.0   # false positive rate
    fnr     = fn / (fn + tp) if (fn + tp) > 0 else 0.0   # false negative rate
    return dict(tp=tp, tn=tn, fp=fp, fn=fn,
                precision=round(prec, 4), recall=round(rec, 4),
                specificity=round(spec, 4), f1=round(f1, 4),
                accuracy=round(acc, 4),
                false_positive_rate=round(fpr, 4),
                false_negative_rate=round(fnr, 4),
                n_samples=n)


def _reg_metrics(predicted: np.ndarray, actual: np.ndarray) -> dict:
    err       = predicted - actual
    mae       = float(np.mean(np.abs(err)))
    rmse      = float(np.sqrt(np.mean(err ** 2)))
    denom     = np.where(np.abs(actual) < 1e-9, np.nan, actual)
    mape      = float(np.nanmean(np.abs(err / denom)) * 100)
    dir_hit   = float(np.mean(np.sign(np.diff(predicted)) == np.sign(np.diff(actual)))) \
                if len(predicted) > 1 else np.nan
    # Direction accuracy: did predicted change match actual change vs prior actual?
    if len(predicted) >= 1 and len(actual) >= 1:
        # Compare direction of change: predicted[i] vs last_actual vs actual[i]
        pass
    return dict(mae=round(mae, 4), rmse=round(rmse, 4),
                mape=round(mape, 2), directional_accuracy=round(dir_hit, 4)
                if not np.isnan(dir_hit) else None)


# ── Signal backtest ───────────────────────────────────────────────────────────

def _classify_pairs(
    trend: np.ndarray,
    kpi:   np.ndarray,
    lag:   int,
    threshold: float,
) -> Optional[dict]:
    """
    Build signal/outcome pairs and compute classification metrics.

    signal[t]  = (trend[t] - trend[t-1]) / trend[t-1] > threshold
    outcome[t] = kpi[t+lag] > kpi[t]

    The comparison window is t = 1 .. (n - lag - 1) so we have both
    a prior trend period and a future KPI period available.
    """
    n = len(trend)
    if n < lag + 2:
        return None

    signals, outcomes = [], []
    for t in range(1, n - lag):
        if trend[t - 1] == 0:
            continue
        chg = (trend[t] - trend[t - 1]) / abs(trend[t - 1])
        sig = 1 if chg > threshold else 0

        kpi_chg = kpi[t + lag] - kpi[t]
        out = 1 if kpi_chg > 0 else 0

        signals.append(sig)
        outcomes.append(out)

    if not signals:
        return None

    s = np.array(signals)
    o = np.array(outcomes)

    tp = int(np.sum((s == 1) & (o == 1)))
    tn = int(np.sum((s == 0) & (o == 0)))
    fp = int(np.sum((s == 1) & (o == 0)))
    fn = int(np.sum((s == 0) & (o == 1)))

    # Directional accuracy: % of all t where trend direction = kpi direction
    trend_dir = np.sign(np.diff(trend))[:n - lag - 1]
    kpi_dir   = np.sign(kpi[lag + 1:] - kpi[1:n - lag])
    dir_acc   = float(np.mean(trend_dir == kpi_dir)) if len(trend_dir) > 0 else np.nan

    metrics = _clf_metrics(tp, tn, fp, fn)
    metrics["directional_accuracy"] = round(dir_acc, 4) if not np.isnan(dir_acc) else None
    metrics["signal_hit_rate"] = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    return metrics


def run_signal_backtest(
    kpi_df:    pd.DataFrame,
    kpi_cols:  list = None,
    lags:      list = None,
    threshold: float = 0.0,
) -> pd.DataFrame:
    """
    Test: does trend acceleration predict KPI growth?

    For each (service, kpi_metric, lag) triple:
      signal  = trend_score grew by > threshold % month-over-month
      outcome = KPI metric grew at t+lag months
    """
    kpi_cols = kpi_cols or KPI_COLS
    lags     = lags     or LAGS_MONTHS

    kpi_df = kpi_df.copy()
    kpi_df["date"] = pd.to_datetime(kpi_df["date"])
    kpi_df.sort_values(["service_type", "date"], inplace=True)

    rows = []
    for svc, grp in kpi_df.groupby("service_type"):
        grp   = grp.sort_values("date").reset_index(drop=True)
        kw    = _SVC_TO_KW.get(svc, svc)

        if "trend_score_at_time" not in grp.columns or len(grp) < 4:
            continue
        trend = grp["trend_score_at_time"].values.astype(float)

        for col in kpi_cols:
            if col not in grp.columns:
                continue
            kpi_vals = grp[col].values.astype(float)

            for lag in lags:
                result = _classify_pairs(trend, kpi_vals, lag, threshold)
                if result is None:
                    continue
                rows.append({
                    "service_type": svc,
                    "keyword":      kw,
                    "kpi_metric":   col,
                    "lag_months":   lag,
                    "threshold":    threshold,
                    **result,
                })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df.sort_values(["kpi_metric", "lag_months", "f1"], ascending=[True, True, False],
                   inplace=True)
    return df.reset_index(drop=True)


# ── Walk-forward (rolling-origin) backtest ────────────────────────────────────

def _one_step_forecast(y_train: np.ndarray) -> float:
    """Ensemble of MA + RollingTrend for a single step ahead."""
    ma  = _MovingAverageForecaster().fit(y_train).predict(1)
    rt  = _RollingTrendForecaster().fit(y_train).predict(1)
    return float(0.55 * ma["yhat"][0] + 0.45 * rt["yhat"][0])


def run_walk_forward_backtest(
    kpi_df:   pd.DataFrame,
    kpi_cols: list = None,
    min_train: int = MIN_TRAIN,
) -> pd.DataFrame:
    """
    Rolling-origin validation: train on t months, predict t+1, slide forward.

    For 12 months with min_train=6, this yields 6 test folds per series.
    Reports MAE, MAPE, RMSE and directional accuracy per (service, metric).
    Also returns per-fold rows so Power BI can render predicted vs actual.
    """
    kpi_cols = kpi_cols or KPI_COLS

    kpi_df = kpi_df.copy()
    kpi_df["date"] = pd.to_datetime(kpi_df["date"])
    kpi_df.sort_values(["service_type", "date"], inplace=True)

    rows = []
    for svc, grp in kpi_df.groupby("service_type"):
        grp = grp.sort_values("date").reset_index(drop=True)
        kw  = _SVC_TO_KW.get(svc, svc)
        n   = len(grp)

        for col in kpi_cols:
            if col not in grp.columns or n < min_train + 1:
                continue
            y = grp[col].values.astype(float)

            for t in range(min_train, n):
                y_train   = y[:t]
                y_actual  = y[t]
                y_pred    = _one_step_forecast(y_train)

                err = y_pred - y_actual
                mape_t = abs(err / y_actual * 100) if y_actual != 0 else np.nan

                # Directional: did the model correctly predict up vs down?
                dir_pred   = "up"   if y_pred   > y_train[-1] else "down"
                dir_actual = "up"   if y_actual > y_train[-1] else "down"

                rows.append({
                    "service_type":    svc,
                    "keyword":         kw,
                    "kpi_metric":      col,
                    "fold":            t - min_train + 1,
                    "train_months":    t,
                    "date":            grp.loc[t, "date"],
                    "actual":          round(float(y_actual), 4),
                    "predicted":       round(float(y_pred), 4),
                    "error":           round(float(err), 4),
                    "abs_error":       round(float(abs(err)), 4),
                    "pct_error":       round(float(mape_t), 2) if not np.isnan(mape_t) else None,
                    "direction_pred":  dir_pred,
                    "direction_actual": dir_actual,
                    "direction_hit":   dir_pred == dir_actual,
                })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Append per-(service, metric) aggregate rows for convenience
    agg_rows = []
    for (svc, col), grp in df.groupby(["service_type", "kpi_metric"]):
        kw = _SVC_TO_KW.get(svc, svc)
        pred = grp["predicted"].values.astype(float)
        act  = grp["actual"].values.astype(float)
        reg  = _reg_metrics(pred, act)
        dir_acc = grp["direction_hit"].mean()

        # Override directional_accuracy from per-step direction hits
        agg_rows.append({
            "service_type":    svc,
            "keyword":         kw,
            "kpi_metric":      col,
            "fold":            -1,        # sentinel: marks aggregate row
            "train_months":    -1,
            "date":            pd.NaT,
            "actual":          np.nan,
            "predicted":       np.nan,
            "error":           np.nan,
            "abs_error":       np.nan,
            "pct_error":       np.nan,
            "direction_pred":  None,
            "direction_actual": None,
            "direction_hit":   None,
            # Aggregate metrics in extra columns
            "mae":             reg["mae"],
            "rmse":            reg["rmse"],
            "mape":            reg["mape"],
            "directional_accuracy": round(dir_acc, 4),
            "n_folds":         len(grp),
        })

    agg_df = pd.DataFrame(agg_rows)
    return df, agg_df


# ── Threshold (precision-recall) analysis ────────────────────────────────────

def run_threshold_analysis(
    kpi_df:    pd.DataFrame,
    kpi_col:   str  = "revenue",
    lags:      list = None,
) -> pd.DataFrame:
    """
    Sweep signal thresholds [0, 5, 10, 15, 20 %] and compute the full
    precision-recall curve per (service, lag).

    The optimal threshold — highest F1 — is flagged with `is_optimal=True`.
    """
    lags = lags or LAGS_MONTHS

    kpi_df = kpi_df.copy()
    kpi_df["date"] = pd.to_datetime(kpi_df["date"])
    kpi_df.sort_values(["service_type", "date"], inplace=True)

    rows = []
    for svc, grp in kpi_df.groupby("service_type"):
        grp   = grp.sort_values("date").reset_index(drop=True)
        kw    = _SVC_TO_KW.get(svc, svc)

        if "trend_score_at_time" not in grp.columns or kpi_col not in grp.columns:
            continue
        trend    = grp["trend_score_at_time"].values.astype(float)
        kpi_vals = grp[kpi_col].values.astype(float)

        for lag in lags:
            for thr in THRESHOLDS:
                result = _classify_pairs(trend, kpi_vals, lag, thr)
                if result is None:
                    continue
                rows.append({
                    "service_type": svc,
                    "keyword":      kw,
                    "kpi_metric":   kpi_col,
                    "lag_months":   lag,
                    "threshold_pct": round(thr * 100, 0),
                    **result,
                })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Mark optimal threshold (max F1) per (service, lag)
    df["is_optimal"] = False
    for (svc, lag), grp in df.groupby(["service_type", "lag_months"]):
        if grp.empty:
            continue
        best_idx = grp["f1"].idxmax()
        df.loc[best_idx, "is_optimal"] = True

    df.sort_values(["service_type", "lag_months", "threshold_pct"], inplace=True)
    return df.reset_index(drop=True)


# ── Top-line summary ──────────────────────────────────────────────────────────

def build_summary(
    signal_df:  pd.DataFrame,
    agg_wf_df:  pd.DataFrame,
    threshold_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    One row per service_type with the headline metrics across all tests.
    Used for the executive overview and Power BI KPI cards.
    """
    rows = []
    services = []
    if not signal_df.empty:
        services = signal_df["service_type"].unique().tolist()
    elif not agg_wf_df.empty:
        services = agg_wf_df["service_type"].unique().tolist()

    for svc in services:
        kw = _SVC_TO_KW.get(svc, svc)
        row = {"service_type": svc, "keyword": kw}

        # Best signal accuracy (revenue, lag=1, threshold=0)
        if not signal_df.empty:
            sub = signal_df[
                (signal_df["service_type"] == svc) &
                (signal_df["kpi_metric"]   == "revenue") &
                (signal_df["lag_months"]   == 1)
            ]
            if not sub.empty:
                r = sub.iloc[0]
                row.update({
                    "signal_accuracy":         r["accuracy"],
                    "signal_precision":        r["precision"],
                    "signal_recall":           r["recall"],
                    "signal_f1":               r["f1"],
                    "signal_fp_rate":          r["false_positive_rate"],
                    "signal_fn_rate":          r["false_negative_rate"],
                    "directional_accuracy":    r.get("directional_accuracy"),
                    "tp": r["tp"], "tn": r["tn"],
                    "fp": r["fp"], "fn": r["fn"],
                })

        # Walk-forward accuracy (revenue)
        if not agg_wf_df.empty:
            sub = agg_wf_df[
                (agg_wf_df["service_type"] == svc) &
                (agg_wf_df["kpi_metric"]   == "revenue")
            ]
            if not sub.empty:
                r = sub.iloc[0]
                row.update({
                    "wf_mae":                  r.get("mae"),
                    "wf_mape":                 r.get("mape"),
                    "wf_rmse":                 r.get("rmse"),
                    "wf_directional_accuracy": r.get("directional_accuracy"),
                    "wf_n_folds":              r.get("n_folds"),
                })

        # Optimal threshold for revenue lag=1
        if not threshold_df.empty:
            sub = threshold_df[
                (threshold_df["service_type"] == svc) &
                (threshold_df["lag_months"]   == 1) &
                (threshold_df["is_optimal"]   == True)
            ]
            if not sub.empty:
                row["optimal_threshold_pct"] = sub.iloc[0]["threshold_pct"]
                row["optimal_f1"]            = sub.iloc[0]["f1"]

        rows.append(row)

    return pd.DataFrame(rows)


# ── Master entry point ────────────────────────────────────────────────────────

def run_all_backtests(kpi_df: pd.DataFrame) -> BacktestBundle:
    """
    Run the full backtest suite and return a BacktestBundle.

    Steps:
      1. Signal backtest (all KPI cols, all lags, threshold=0)
      2. Walk-forward regression backtest (all KPI cols)
      3. Threshold sweep (revenue only)
      4. Build summary table
    """
    print("  [Backtest] Signal accuracy (TP/TN/FP/FN)…")
    signal_df = run_signal_backtest(kpi_df, threshold=0.0)

    print("  [Backtest] Walk-forward regression (MA + RollingTrend)…")
    wf_result = run_walk_forward_backtest(kpi_df)
    if isinstance(wf_result, tuple):
        walkfwd_df, agg_wf_df = wf_result
    else:
        walkfwd_df = wf_result
        agg_wf_df  = pd.DataFrame()

    print("  [Backtest] Threshold sweep (revenue, lags 1–3)…")
    threshold_df = run_threshold_analysis(kpi_df, kpi_col="revenue")

    print("  [Backtest] Building summary…")
    summary_df = build_summary(signal_df, agg_wf_df, threshold_df)

    return BacktestBundle(
        signal_df    = signal_df,
        walkfwd_df   = walkfwd_df,
        threshold_df = threshold_df,
        summary_df   = summary_df,
    )


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    kpi_path = config.KPI_DATA_PATH
    if not os.path.exists(kpi_path):
        raise FileNotFoundError(
            f"KPI data missing. Run: python -m salon_intelligence.generate_sample_kpi"
        )

    kpi_df = pd.read_csv(kpi_path, parse_dates=["date"])
    bt     = run_all_backtests(kpi_df)

    print("\n── Signal backtest (revenue, lag=1m, threshold=0) ─────────────────")
    rev1 = bt.signal_df[
        (bt.signal_df["kpi_metric"] == "revenue") &
        (bt.signal_df["lag_months"] == 1)
    ]
    cols = ["service_type", "accuracy", "precision", "recall", "f1",
            "tp", "fp", "fn", "directional_accuracy"]
    print(rev1[[c for c in cols if c in rev1.columns]].to_string(index=False))

    print("\n── Walk-forward summary (revenue) ─────────────────────────────────")
    wf_result = run_walk_forward_backtest(kpi_df)
    if isinstance(wf_result, tuple):
        _, agg = wf_result
        rev_agg = agg[agg["kpi_metric"] == "revenue"]
        cols2 = ["service_type", "mae", "mape", "directional_accuracy", "n_folds"]
        print(rev_agg[[c for c in cols2 if c in rev_agg.columns]].to_string(index=False))

    print("\n── Optimal thresholds (revenue, lag=1m) ────────────────────────────")
    opt = bt.threshold_df[
        (bt.threshold_df["lag_months"] == 1) &
        (bt.threshold_df["is_optimal"] == True)
    ]
    print(opt[["service_type", "threshold_pct", "precision",
               "recall", "f1"]].to_string(index=False))

    print("\n── Summary ─────────────────────────────────────────────────────────")
    print(bt.summary_df.to_string(index=False))
