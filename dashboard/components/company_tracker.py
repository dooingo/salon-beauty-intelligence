"""
company_tracker.py — Tracks which companies are mentioned most across articles.

companies_mentioned is stored as a pipe-separated string per article.
This component:
  - Counts total mentions per company
  - Shows a bar chart of top companies
  - Shows a breakdown: which categories each company appears in
"""

import pandas as pd
import plotly.express as px
import streamlit as st
from collections import Counter, defaultdict

NAVY = "#1B3A6B"
TEAL = "#2E86AB"


def _parse_companies(df: pd.DataFrame) -> list[str]:
    """Flatten all pipe-separated company strings into one list."""
    all_companies = []
    for val in df["companies_mentioned"].dropna():
        for name in str(val).split("|"):
            name = name.strip()
            if name:
                all_companies.append(name)
    return all_companies


def _company_category_map(df: pd.DataFrame) -> dict[str, set]:
    """Return {company: {set of categories it appears in}}."""
    mapping: dict[str, set] = defaultdict(set)
    for _, row in df.iterrows():
        companies = [c.strip() for c in str(row.get("companies_mentioned", "")).split("|") if c.strip()]
        category  = row.get("category", "Other")
        for company in companies:
            mapping[company].add(category)
    return mapping


def render_company_tracker(df: pd.DataFrame) -> None:
    st.markdown("### Company Mention Tracker")

    if "companies_mentioned" not in df.columns:
        st.info("No company mention data available.")
        return

    all_mentions = _parse_companies(df)
    if not all_mentions:
        st.info("No company mentions detected in this scan.")
        return

    counts = Counter(all_mentions)
    top_n  = counts.most_common(15)

    col_chart, col_table = st.columns([3, 2])

    # ── Bar chart ─────────────────────────────────────────────────
    with col_chart:
        chart_df = pd.DataFrame(top_n, columns=["company", "mentions"])
        fig = px.bar(
            chart_df,
            x="mentions",
            y="company",
            orientation="h",
            color="mentions",
            color_continuous_scale=["#A8DADC", NAVY],
            labels={"mentions": "Mentions", "company": ""},
            title="Most Mentioned Companies",
        )
        fig.update_layout(
            coloraxis_showscale=False,
            plot_bgcolor="white",
            paper_bgcolor="white",
            title_font_color=NAVY,
            yaxis=dict(autorange="reversed"),
            margin=dict(l=0, r=10, t=40, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Category breakdown table ──────────────────────────────────
    with col_table:
        st.markdown("**Company → Trend Categories**")
        cat_map = _company_category_map(df)

        rows = []
        for company, count in top_n[:12]:
            cats = ", ".join(sorted(cat_map.get(company, set())))
            rows.append({"Company": company, "Mentions": count, "Categories": cats})

        table_df = pd.DataFrame(rows)
        st.dataframe(
            table_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Company":   st.column_config.TextColumn("Company",    width="small"),
                "Mentions":  st.column_config.NumberColumn("Mentions", width="small"),
                "Categories": st.column_config.TextColumn("Categories", width="large"),
            },
        )
