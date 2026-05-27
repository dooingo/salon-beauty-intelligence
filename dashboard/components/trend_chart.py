"""
trend_chart.py — Two Plotly charts side by side:
  Left  : Horizontal bar chart — category frequency
  Right : Bar chart — average importance score per category

Both charts use the consulting navy/teal palette.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

NAVY  = "#1B3A6B"
TEAL  = "#2E86AB"
LIGHT = "#A8DADC"


def render_trend_charts(df: pd.DataFrame) -> None:
    """Render the category frequency and importance charts."""
    st.markdown("### Trend Category Analysis")

    if "category" not in df.columns:
        st.warning("No category data available.")
        return

    col_left, col_right = st.columns(2)

    # ── Left: Category frequency ──────────────────────────────────
    with col_left:
        counts = (
            df["category"]
            .value_counts()
            .reset_index()
            .rename(columns={"index": "category", "count": "articles"})
        )
        # Plotly ≥0.5 renames the column automatically
        counts.columns = ["category", "articles"]

        fig_freq = px.bar(
            counts,
            x="articles",
            y="category",
            orientation="h",
            title="Articles per Category",
            color="articles",
            color_continuous_scale=[LIGHT, NAVY],
            labels={"articles": "# Articles", "category": ""},
        )
        fig_freq.update_layout(
            coloraxis_showscale=False,
            plot_bgcolor="white",
            paper_bgcolor="white",
            title_font_color=NAVY,
            margin=dict(l=0, r=10, t=40, b=10),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_freq, use_container_width=True)

    # ── Right: Avg importance per category ────────────────────────
    with col_right:
        if "importance" not in df.columns:
            st.info("Importance scores not available.")
            return

        avg_imp = (
            df.groupby("category")["importance"]
            .mean()
            .round(2)
            .reset_index()
            .sort_values("importance", ascending=False)
        )

        fig_imp = px.bar(
            avg_imp,
            x="category",
            y="importance",
            title="Avg. Importance by Category",
            color="importance",
            color_continuous_scale=[LIGHT, NAVY],
            labels={"importance": "Avg. Score (1–5)", "category": ""},
            range_y=[0, 5],
        )
        fig_imp.update_layout(
            coloraxis_showscale=False,
            plot_bgcolor="white",
            paper_bgcolor="white",
            title_font_color=NAVY,
            margin=dict(l=0, r=10, t=40, b=10),
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_imp, use_container_width=True)
