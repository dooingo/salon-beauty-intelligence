"""
trend_timeseries.py — Time-series visualizations for historical trend data.

Renders three sections:
  1. Trend line chart  — category frequency over every scan run
  2. Momentum table   — fastest growing / declining categories
  3. Persistence bars — which categories appear most consistently

All charts use Plotly so they are interactive (hover, zoom, filter by legend).
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

NAVY    = "#1B3A6B"
TEAL    = "#2E86AB"
GREEN   = "#2DC653"
RED     = "#E63946"
ORANGE  = "#F4A261"
GREY    = "#6C757D"

# Consistent color sequence for categories across all charts
CATEGORY_COLORS = px.colors.qualitative.Set2


# ── Helper: badge HTML ────────────────────────────────────────────────────────

def _direction_badge(direction: str) -> str:
    color = GREEN if "Growing" in direction else (RED if "Declining" in direction else GREY)
    return (
        f"<span style='background:{color}; color:white; padding:2px 9px; "
        f"border-radius:12px; font-size:0.8rem;'>{direction}</span>"
    )


# ── Section 1: Line chart ─────────────────────────────────────────────────────

def _render_line_chart(history: pd.DataFrame) -> None:
    st.markdown("#### Category Frequency Over Time")
    st.caption("Each point is one scan run. Hover to see exact counts.")

    # Let users narrow which categories to show
    all_cats = sorted(history["category"].unique().tolist())
    selected = st.multiselect(
        "Filter categories",
        options=all_cats,
        default=all_cats,
        key="timeseries_cat_filter",
    )

    filtered = history[history["category"].isin(selected)] if selected else history

    fig = px.line(
        filtered,
        x="scan_date",
        y="article_count",
        color="category",
        markers=True,
        labels={
            "scan_date": "Scan Date",
            "article_count": "Articles",
            "category": "Category",
        },
        color_discrete_sequence=CATEGORY_COLORS,
    )
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        title_font_color=NAVY,
        legend=dict(orientation="h", yanchor="bottom", y=-0.4),
        margin=dict(l=0, r=0, t=10, b=80),
        xaxis=dict(showgrid=True, gridcolor="#F0F0F0"),
        yaxis=dict(showgrid=True, gridcolor="#F0F0F0", rangemode="tozero"),
    )
    fig.update_traces(line_width=2, marker_size=8)
    st.plotly_chart(fig, use_container_width=True)


# ── Section 2: Importance trend ───────────────────────────────────────────────

def _render_importance_trend(history: pd.DataFrame) -> None:
    st.markdown("#### Average Importance Score Over Time")
    st.caption("Rising scores signal that journalists and analysts are treating this topic more seriously.")

    fig = px.line(
        history,
        x="scan_date",
        y="avg_importance",
        color="category",
        markers=True,
        labels={
            "scan_date": "Scan Date",
            "avg_importance": "Avg Importance (1–5)",
            "category": "Category",
        },
        color_discrete_sequence=CATEGORY_COLORS,
        range_y=[0, 5.5],
    )
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=-0.4),
        margin=dict(l=0, r=0, t=10, b=80),
        xaxis=dict(showgrid=True, gridcolor="#F0F0F0"),
        yaxis=dict(showgrid=True, gridcolor="#F0F0F0"),
    )
    fig.update_traces(line_width=2, marker_size=8)
    st.plotly_chart(fig, use_container_width=True)


# ── Section 3: Momentum table ─────────────────────────────────────────────────

def _render_momentum_table(metrics: dict) -> None:
    momentum = metrics["recent_momentum"]
    prev     = metrics.get("prev_scan", "previous scan")
    last     = metrics.get("last_scan", "latest scan")

    st.markdown("#### Recent Trend Momentum")
    st.caption(f"Change between **{prev}** and **{last}**")

    if momentum.empty:
        st.info("Need at least 2 scan runs to calculate momentum.")
        return

    col_a, col_b = st.columns([1, 1])

    # Growing
    with col_a:
        st.markdown("**Fastest Growing**")
        growing = momentum[momentum["delta"] > 0].sort_values("delta", ascending=False)
        if growing.empty:
            st.caption("No growing categories in the latest scan.")
        else:
            for _, row in growing.iterrows():
                st.markdown(
                    f"**{row['category']}** &nbsp; "
                    f"+{int(row['delta'])} articles &nbsp; "
                    f"<span style='color:{GREEN}'>▲ {row['pct_change']:+.0f}%</span>",
                    unsafe_allow_html=True,
                )

    # Declining
    with col_b:
        st.markdown("**Declining / Stable**")
        other = momentum[momentum["delta"] <= 0].sort_values("delta")
        if other.empty:
            st.caption("No declining categories.")
        else:
            for _, row in other.iterrows():
                color  = RED if row["delta"] < 0 else GREY
                symbol = "▼" if row["delta"] < 0 else "●"
                st.markdown(
                    f"**{row['category']}** &nbsp; "
                    f"{int(row['delta']):+d} articles &nbsp; "
                    f"<span style='color:{color}'>{symbol} {row['pct_change']:+.0f}%</span>",
                    unsafe_allow_html=True,
                )


# ── Section 4: Persistence bars ───────────────────────────────────────────────

def _render_persistence(metrics: dict) -> None:
    persistence = metrics["most_persistent"]
    num_scans   = metrics["num_scans"]

    st.markdown("#### Most Persistent Trends")
    st.caption(
        f"How consistently each category appears across all {num_scans} scan runs. "
        "100% = present in every scan."
    )

    fig = px.bar(
        persistence,
        x="persistence_pct",
        y="category",
        orientation="h",
        labels={"persistence_pct": "% of Scans Present", "category": ""},
        color="persistence_pct",
        color_continuous_scale=["#A8DADC", NAVY],
        range_x=[0, 100],
        text="persistence_pct",
    )
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
    fig.update_layout(
        coloraxis_showscale=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=0, r=60, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Public entry point ────────────────────────────────────────────────────────

def render_trend_timeseries(history: pd.DataFrame, metrics: dict) -> None:
    """
    Master render function — called from app.py.
    Renders all time-series sections inside a two-tab layout.
    """
    st.markdown("### Trend History")

    num_scans = metrics.get("num_scans", 0)
    if num_scans == 0:
        st.info("No history data yet. Run at least one scan to populate this section.")
        return

    if num_scans == 1:
        st.info(
            f"Only 1 scan recorded so far. Run more scans over time to see trends. "
            "Persistence and momentum charts will unlock after the 2nd scan."
        )

    tab_freq, tab_imp, tab_momentum, tab_persist = st.tabs([
        "Category Frequency",
        "Importance Trend",
        "Momentum",
        "Persistence",
    ])

    with tab_freq:
        _render_line_chart(history)

    with tab_imp:
        _render_importance_trend(history)

    with tab_momentum:
        _render_momentum_table(metrics)

    with tab_persist:
        _render_persistence(metrics)
