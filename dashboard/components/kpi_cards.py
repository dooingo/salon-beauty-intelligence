"""
kpi_cards.py — KPI summary cards for the Salon & Beauty Intelligence Platform.
"""

import pandas as pd
import streamlit as st


def render_kpi_cards(df: pd.DataFrame) -> None:
    total        = len(df)
    high_impact  = int((df["importance"] >= 4).sum()) if "importance" in df.columns else 0
    top_cat      = df["category"].value_counts().idxmax() if "category" in df.columns else "—"

    companies = set()
    if "companies_mentioned" in df.columns:
        for val in df["companies_mentioned"].dropna():
            for c in str(val).split("|"):
                if c.strip():
                    companies.add(c.strip())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Articles Analyzed",  total,
                  help="Total articles fetched and analyzed in this scan")
    with col2:
        st.metric("High-Impact Signals", high_impact,
                  help="Articles rated importance 4 or 5 — significant business developments")
    with col3:
        st.metric("Top Trend Category",  top_cat,
                  help="Most frequently appearing category across all articles")
    with col4:
        st.metric("Brands Tracked",     len(companies),
                  help="Distinct salon brands, tech platforms, and product companies mentioned")
