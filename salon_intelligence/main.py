"""
main.py — Salon Trend Intelligence Pipeline
Orchestrates all modules from data collection to export.

Usage:
    python -m salon_intelligence.main              # full pipeline
    python -m salon_intelligence.main --demo       # skip live API calls
    python -m salon_intelligence.main --skip-google --skip-reddit
    python -m salon_intelligence.main --kpi-path path/to/kpi.csv
"""

import argparse
import os
import sys

# Force UTF-8 stdout so Unicode characters print correctly on Windows (CP949)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from salon_intelligence import config
from salon_intelligence.data_collection import collect_all_sources
from salon_intelligence.trend_scoring import compute_trend_scores
from salon_intelligence.momentum_analysis import compute_momentum, compute_confidence, first_run_momentum
from salon_intelligence.kpi_connector import load_kpi_data, correlate_trends_with_kpis, summarize_kpi_growth
from salon_intelligence.lagged_correlation import run_lagged_analysis, summarize_best_lags, lag_pivot
from salon_intelligence.forecasting import run_forecasts, FORECAST_METRICS
from salon_intelligence.backtesting import run_all_backtests
from salon_intelligence.opportunity_engine import run_opportunity_engine
from salon_intelligence.profitability import run_profitability_analysis
from salon_intelligence.competitor_intelligence import run_competitor_intelligence
from salon_intelligence.recommendation_engine import generate_recommendations
from salon_intelligence.dashboard_export import (
    export_csvs,
    export_lagged_csvs,
    export_forecast_csvs,
    export_backtest_csvs,
    export_opportunity_csvs,
    plot_trend_scores,
    plot_momentum,
    plot_source_radar,
    plot_kpi_correlation_heatmap,
    plot_source_contribution_bars,
    plot_lag_profiles,
    plot_lag_heatmap,
    plot_predictive_confidence,
    plot_forecast_metric,
    plot_forecast_growth_summary,
    plot_forecast_ci_overlay,
    plot_backtest_confusion_grid,
    plot_backtest_metrics_heatmap,
    plot_backtest_walk_forward,
    plot_backtest_threshold_analysis,
    plot_opportunity_rankings,
    plot_opportunity_radar,
    plot_opportunity_matrix,
    plot_executive_dashboard,
    export_profitability_csvs,
    plot_profitability_overview,
    plot_profitability_matrix,
    plot_profitability_waterfall,
    plot_profitability_ranking,
    export_competitor_csvs,
    plot_competitor_positioning_matrix,
    plot_competitor_trend_comparison,
    plot_competitor_price_gap_heatmap,
    plot_competitor_service_coverage,
    generate_executive_summary,
)


# ── History helpers ───────────────────────────────────────────────────────────

def _load_history() -> pd.DataFrame:
    if os.path.exists(config.HISTORY_PATH):
        return pd.read_csv(config.HISTORY_PATH)
    return pd.DataFrame()


def _save_to_history(trend_df: pd.DataFrame, scan_date: str):
    os.makedirs(os.path.dirname(config.HISTORY_PATH), exist_ok=True)
    snapshot = trend_df.copy()
    snapshot["scan_date"] = scan_date
    if os.path.exists(config.HISTORY_PATH):
        existing = pd.read_csv(config.HISTORY_PATH)
        combined = pd.concat([existing, snapshot], ignore_index=True)
    else:
        combined = snapshot
    combined.to_csv(config.HISTORY_PATH, index=False)


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(
    use_google:      bool = True,
    use_reddit:      bool = True,
    use_real_social: bool = True,
    kpi_path:        str  = None,
) -> dict:
    """
    Run the full Salon Trend Intelligence pipeline.

    Returns a dict with all intermediate DataFrames and output file paths.
    """
    scan_date   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    keywords    = config.SALON_KEYWORDS
    news_api_key = os.getenv("NEWS_API_KEY")

    print(f"\n{'=' * 60}")
    print("  SALON TREND INTELLIGENCE PIPELINE")
    print(f"  {scan_date}")
    print(f"{'=' * 60}\n")

    # ── Step 1 : Collect data ─────────────────────────────────────
    print("[ 1 / 7 ]  Collecting trend signals...")
    sources = collect_all_sources(
        keywords,
        news_api_key    = news_api_key,
        use_google      = use_google,
        use_reddit      = use_reddit,
        use_real_social = use_real_social,
    )

    # ── Step 2 : Trend scores ─────────────────────────────────────
    print("\n[ 2 / 7 ]  Computing weighted trend scores...")
    trend_df = compute_trend_scores(
        google    = sources["google_trends"],
        tiktok    = sources["tiktok_mentions"],
        instagram = sources["instagram_engagement"],
        news      = sources["news_mentions"],
        reddit    = sources["reddit_mentions"],
        naver     = sources["naver_trend"],
    )
    print(trend_df[["keyword", "trend_score", "tier"]].to_string(index=False))

    # ── Step 3 : Momentum ─────────────────────────────────────────
    print("\n[ 3 / 7 ]  Momentum analysis...")
    history = _load_history()
    if not history.empty:
        prev_latest = (
            history.sort_values("scan_date")
            .groupby("keyword")
            .last()
            .reset_index()
        )
        momentum_df = compute_momentum(trend_df, prev_latest)
        print(momentum_df[["keyword", "momentum_pct", "classification"]].to_string(index=False))
    else:
        print("  No prior scan found — initialising with zero momentum.")
        momentum_df = first_run_momentum(trend_df)

    _save_to_history(trend_df.copy(), scan_date)

    # ── Step 4 : Confidence ───────────────────────────────────────
    print("\n[ 4 / 7 ]  Confidence scoring...")
    confidence_df = compute_confidence(trend_df, history_df=history if not history.empty else None)
    print(confidence_df[["keyword", "confidence_score", "confidence_rating"]].to_string(index=False))

    # ── Step 5 : KPI correlation ──────────────────────────────────
    print("\n[ 5 / 7 ]  KPI correlation analysis...")
    correlation_df = pd.DataFrame()
    kpi_path = kpi_path or config.KPI_DATA_PATH

    lagged_full_df = pd.DataFrame()
    lagged_best_df = pd.DataFrame()
    forecast_df    = pd.DataFrame()
    forecast_summ  = pd.DataFrame()
    backtest_bundle  = None
    opportunity_df   = pd.DataFrame()
    actions_df       = pd.DataFrame()
    profit_metrics   = pd.DataFrame()
    profit_ranked    = pd.DataFrame()
    profit_recs      = pd.DataFrame()
    competitor_intel = {}

    if os.path.exists(kpi_path):
        kpi_df = load_kpi_data(kpi_path)
        correlation_df = correlate_trends_with_kpis(trend_df, kpi_df)
        growth_summary = summarize_kpi_growth(kpi_df)
        print("\n  KPI Growth Summary:")
        print(growth_summary.to_string(index=False))
        if not correlation_df.empty:
            print("\n  Top Revenue Correlations:")
            top = correlation_df[correlation_df["kpi_metric"] == "revenue"].head(5)
            print(top[["keyword", "pearson_r", "correlation_strength", "significance"]].to_string(index=False))

        print("\n[ 5b]  Lagged correlation analysis (7d / 14d / 30d)...")
        lagged_full_df, lagged_best_df = run_lagged_analysis(trend_df, kpi_df)
        if not lagged_best_df.empty:
            print("\n  Best-lag revenue summary:")
            print(summarize_best_lags(lagged_best_df).to_string(index=False))
            print("\n  Revenue lag pivot (r at each lag):")
            print(lag_pivot(lagged_full_df, "revenue").to_string())

        print("\n[ 5c]  Forecasting (30d / 90d horizons)...")
        forecast_df, forecast_summ = run_forecasts(kpi_df)
        if not forecast_summ.empty:
            rev90 = forecast_summ[
                (forecast_summ["metric"] == "revenue") &
                (forecast_summ["horizon_days"] == 90)
            ][["service_type", "current_value", "forecast_value",
               "pct_change", "direction", "prophet_used"]]
            print("\n  Revenue 90d forecast:")
            print(rev90.to_string(index=False))

        print("\n[ 5d]  Backtesting — validating signal predictive accuracy...")
        backtest_bundle = run_all_backtests(kpi_df)
        if not backtest_bundle.summary_df.empty:
            print("\n  Backtest summary (revenue, 1-month lag):")
            cols = ["service_type", "signal_accuracy", "signal_precision",
                    "signal_recall", "signal_f1", "wf_mape",
                    "wf_directional_accuracy", "optimal_threshold_pct"]
            avail = [c for c in cols if c in backtest_bundle.summary_df.columns]
            print(backtest_bundle.summary_df[avail].to_string(index=False))
    else:
        print(f"  KPI file not found: {kpi_path}")
        print("  Run: python -m salon_intelligence.generate_sample_kpi")

    # ── Step 5g : Competitor intelligence ─────────────────────────
    if not kpi_df.empty if 'kpi_df' in dir() else False:
        print("\n[ 5g]  Competitor intelligence...")
        competitor_intel = run_competitor_intelligence(
            trend_df, kpi_df, momentum_df
        )
        sg = competitor_intel.get("strategic_gaps", pd.DataFrame())
        if not sg.empty:
            print(f"\n  {len(sg)} strategic gap findings:")
            for _, r in sg.head(4).iterrows():
                print(f"    [{r['priority']:6s}] [{r['category']:18s}] "
                      f"{r['finding'][:80]}…")

    # ── Step 5e : Profitability analysis ──────────────────────────
    if not kpi_df.empty if 'kpi_df' in dir() else False:
        print("\n[ 5e]  Profitability analysis...")
        profit_metrics, profit_ranked, profit_recs = run_profitability_analysis(
            trend_df, momentum_df, kpi_df,
            forecast_summ  = forecast_summ,
            correlation_df = correlation_df,
        )
        if not profit_ranked.empty:
            print("\n  Strategic ranking (demand × profit × volume):")
            rcols = ["keyword", "bcg_class", "strategic_score",
                     "demand_score", "profitability_score"]
            print(profit_ranked[[c for c in rcols
                                  if c in profit_ranked.columns]].to_string(index=False))

    # ── Step 5f : Opportunity scoring ─────────────────────────────
    if not kpi_df.empty if 'kpi_df' in dir() else False:
        print("\n[ 5f]  Opportunity scoring engine...")
        bt_summ = backtest_bundle.summary_df if backtest_bundle else pd.DataFrame()
        opportunity_df, actions_df = run_opportunity_engine(
            trend_df, momentum_df, confidence_df,
            correlation_df, forecast_summ, kpi_df, bt_summ,
        )
        if not opportunity_df.empty:
            print("\n  Opportunity Rankings:")
            cols = ["keyword", "opportunity_score", "strategic_priority", "urgency"]
            print(opportunity_df[cols].to_string(index=False))

    # ── Step 6 : Recommendations ──────────────────────────────────
    print("\n[ 6 / 7 ]  Generating business recommendations...")
    recommendation_df = generate_recommendations(
        trend_df, momentum_df, confidence_df, correlation_df
    )
    if not recommendation_df.empty:
        high = recommendation_df[recommendation_df["priority"] == "HIGH"]
        print(f"\n  {len(high)} HIGH-priority recommendations:")
        for _, r in high.head(6).iterrows():
            print(f"    [{r['action_type']:22}] {r['recommendation']}")

    # ── Step 7 : Export ───────────────────────────────────────────
    print("\n[ 7 / 7 ]  Exporting outputs...")
    files = export_csvs(
        trend_df, momentum_df, confidence_df,
        recommendation_df, correlation_df, scan_date,
    )

    plot_trend_scores(trend_df)
    plot_momentum(momentum_df)
    plot_source_radar(trend_df)
    plot_source_contribution_bars(trend_df)
    if not correlation_df.empty:
        plot_kpi_correlation_heatmap(correlation_df)
    if not lagged_full_df.empty:
        export_lagged_csvs(lagged_full_df, lagged_best_df)
        plot_lag_profiles(lagged_full_df)
        plot_lag_heatmap(lagged_best_df)
        plot_predictive_confidence(lagged_best_df)
    if not forecast_df.empty:
        export_forecast_csvs(forecast_df, forecast_summ)
        for metric in FORECAST_METRICS:
            plot_forecast_metric(forecast_df, metric)
        plot_forecast_growth_summary(forecast_summ)
        plot_forecast_ci_overlay(forecast_df)
    if backtest_bundle is not None:
        export_backtest_csvs(backtest_bundle)
        plot_backtest_confusion_grid(backtest_bundle.signal_df)
        plot_backtest_metrics_heatmap(backtest_bundle.signal_df)
        plot_backtest_walk_forward(backtest_bundle.walkfwd_df)
        plot_backtest_threshold_analysis(backtest_bundle.threshold_df)
    if not opportunity_df.empty:
        export_opportunity_csvs(opportunity_df, actions_df)
        plot_opportunity_rankings(opportunity_df)
        plot_opportunity_radar(opportunity_df)
        plot_opportunity_matrix(opportunity_df)
        plot_executive_dashboard(opportunity_df, actions_df)
    if not profit_metrics.empty:
        export_profitability_csvs(profit_metrics, profit_ranked, profit_recs)
        plot_profitability_overview(profit_metrics)
        plot_profitability_waterfall(profit_metrics)
        plot_profitability_matrix(profit_ranked)
        plot_profitability_ranking(profit_ranked)
    if competitor_intel:
        export_competitor_csvs(competitor_intel)
        plot_competitor_positioning_matrix(competitor_intel.get("positioning", pd.DataFrame()))
        plot_competitor_trend_comparison(competitor_intel.get("history", pd.DataFrame()))
        plot_competitor_price_gap_heatmap(competitor_intel.get("price_gaps", pd.DataFrame()))
        plot_competitor_service_coverage(
            competitor_intel.get("service_gaps", pd.DataFrame()),
            competitor_intel.get("pricing", pd.DataFrame()),
        )

    summary = generate_executive_summary(
        trend_df, momentum_df, recommendation_df,
        confidence_df, correlation_df, scan_date,
    )
    print(f"\n{summary}")

    print(f"\n{'=' * 60}")
    print(f"  All outputs saved to:  {config.OUTPUT_DIR}/")
    print(f"{'=' * 60}\n")

    return {
        "trend_df":          trend_df,
        "momentum_df":       momentum_df,
        "confidence_df":     confidence_df,
        "recommendation_df": recommendation_df,
        "correlation_df":    correlation_df,
        "lagged_full_df":    lagged_full_df,
        "lagged_best_df":    lagged_best_df,
        "forecast_df":       forecast_df,
        "forecast_summ":     forecast_summ,
        "backtest_bundle":   backtest_bundle,
        "opportunity_df":    opportunity_df,
        "actions_df":        actions_df,
        "profit_metrics":    profit_metrics,
        "profit_ranked":     profit_ranked,
        "profit_recs":       profit_recs,
        "competitor_intel":  competitor_intel,
        "files":             files,
        "scan_date":         scan_date,
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Salon Trend Intelligence Pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="Skip all live API calls; use fully simulated data.\n"
             "Useful for testing and first-run walkthroughs.",
    )
    p.add_argument(
        "--skip-google",
        action="store_true",
        help="Skip Google Trends API (uses simulated fallback).",
    )
    p.add_argument(
        "--skip-reddit",
        action="store_true",
        help="Skip Reddit API (uses simulated fallback).",
    )
    p.add_argument(
        "--kpi-path",
        metavar="PATH",
        default=None,
        help=f"Path to KPI CSV file.\nDefault: {config.KPI_DATA_PATH}",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_pipeline(
        use_google      = not (args.demo or args.skip_google),
        use_reddit      = not (args.demo or args.skip_reddit),
        use_real_social = not args.demo,
        kpi_path        = args.kpi_path,
    )
