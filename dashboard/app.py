"""
app.py — AI/Tech Market Intelligence Platform dashboard.

Layout:
  1. Header + sidebar
  2. KPI cards
  3. Emerging themes (structured insight cards)
  4. Company mention tracker
  5. Trend category charts (current scan)
  6. Trend history (time-series, momentum, persistence)
  7. Executive briefing
  8. Full intelligence feed (all articles)
  9. Article explorer (searchable table)

Run with: streamlit run dashboard/app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from storage.data_store    import load_latest, load_latest_summary
from storage.history_store import load_trend_history, compute_trend_metrics

from dashboard.components.header           import render_header
from dashboard.components.kpi_cards        import render_kpi_cards
from dashboard.components.emerging_themes  import render_emerging_themes
from dashboard.components.company_tracker  import render_company_tracker
from dashboard.components.trend_chart      import render_trend_charts
from dashboard.components.trend_timeseries import render_trend_timeseries
from dashboard.components.summary_panel    import render_summary_panel
from dashboard.components.recent_articles  import render_recent_articles
from dashboard.components.article_table    import render_article_table

st.set_page_config(
    page_title="Salon & Beauty Intelligence",
    page_icon="💇",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        [data-testid="metric-container"] label { font-size: 0.78rem; color: #6C757D; }
        [data-testid="metric-container"] [data-testid="stMetricValue"] {
            font-size: 1.6rem; font-weight: 700; color: #1B3A6B;
        }
        .block-container { padding-top: 1.25rem; }
        hr { margin: 1.75rem 0; border-color: #DEE2E6; }
        h3 { color: #1B3A6B !important; margin-top: 0.25rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    industry = render_header()

    if not industry:
        st.info("No scan data found yet.")
        st.code("python main.py", language="bash")
        st.stop()

    df      = load_latest(industry)
    summary = load_latest_summary(industry)

    if df is None or df.empty:
        st.warning(f"No data found for **{industry}**.")
        st.code(f'python main.py', language="bash")
        st.stop()

    # 1 — KPIs
    render_kpi_cards(df)
    st.markdown("---")

    # 2 — Emerging themes (structured insight cards)
    render_emerging_themes(df)
    st.markdown("---")

    # 3 — Company tracker
    render_company_tracker(df)
    st.markdown("---")

    # 4 — Category breakdown (current scan)
    render_trend_charts(df)
    st.markdown("---")

    # 5 — Historical time-series
    history = load_trend_history(industry)
    if history is not None and not history.empty:
        metrics = compute_trend_metrics(history)
        render_trend_timeseries(history, metrics)
    else:
        st.markdown("### Trend History")
        st.info("Run more scans over time to unlock trend history charts.")
    st.markdown("---")

    # 6 — Executive briefing
    render_summary_panel(summary)
    st.markdown("---")

    # 7 — Full feed + article explorer
    render_recent_articles(df)
    st.markdown("---")
    render_article_table(df)


if __name__ == "__main__":
    main()
