"""
emerging_themes.py — Top insight cards for the Salon & Beauty platform.

Shows the highest-importance articles as structured 5-part business insight cards.
Each card is designed to be immediately actionable for a salon owner.
"""

import pandas as pd
import streamlit as st

_IMP_COLOR = {5: "#E63946", 4: "#F4A261", 3: "#2E86AB", 2: "#6C757D", 1: "#ADB5BD"}
_IMP_LABEL = {5: "CRITICAL", 4: "HIGH IMPACT", 3: "MATERIAL", 2: "WATCH", 1: "MINOR"}


def _insight_card(row: pd.Series) -> str:
    imp      = int(row.get("importance", 3))
    color    = _IMP_COLOR.get(imp, "#6C757D")
    label    = _IMP_LABEL.get(imp, "")
    category = row.get("category", "")
    title    = row.get("title", "")[:90]

    def _field(heading: str, key: str, accent: bool = False) -> str:
        val = row.get(key, "")
        if not val:
            return ""
        bg = "#FFF8E1" if accent else "transparent"
        border = "border-left:3px solid #F4A261; padding-left:8px;" if accent else ""
        return (
            f"<p style='margin:0.55rem 0 0.1rem; font-size:0.71rem; font-weight:700; "
            f"color:#6C757D; text-transform:uppercase; letter-spacing:0.05em;'>{heading}</p>"
            f"<p style='margin:0; font-size:0.87rem; color:#212529; line-height:1.55; "
            f"background:{bg}; {border}'>{val}</p>"
        )

    companies = row.get("companies_mentioned", "")
    company_html = ""
    if companies:
        tags = "".join(
            f"<span style='background:#E9ECEF; color:#495057; padding:1px 7px; "
            f"border-radius:10px; font-size:0.73rem; margin-right:4px;'>{c.strip()}</span>"
            for c in str(companies).split("|") if c.strip()
        )
        company_html = f"<div style='margin-top:0.6rem;'>{tags}</div>"

    return f"""
    <div style='
        background:#FFFFFF; border:1px solid #DEE2E6;
        border-top:3px solid {color}; border-radius:6px;
        padding:1rem 1.1rem 0.9rem; height:100%; box-sizing:border-box;
    '>
        <div style='display:flex; justify-content:space-between; margin-bottom:0.5rem;'>
            <span style='background:{color}; color:white; padding:2px 8px;
                border-radius:10px; font-size:0.71rem; font-weight:700;'>{label}</span>
            <span style='background:#1B3A6B; color:white; padding:2px 9px;
                border-radius:10px; font-size:0.71rem;'>{category}</span>
        </div>
        <p style='font-size:0.88rem; font-weight:600; color:#212529;
            margin:0.3rem 0 0.7rem; line-height:1.4;'>{title}</p>
        {_field("Key Trend",         "key_trend")}
        {_field("What's Happening",  "what_is_happening")}
        {_field("Why It Matters",    "why_it_matters")}
        {_field("Business Impact",   "business_impact")}
        {_field("Action for Owners", "actionable_insight", accent=True)}
        {company_html}
    </div>
    """


def render_emerging_themes(df: pd.DataFrame, top_n: int = 6) -> None:
    st.markdown("### Top Insights for Salon Owners")
    st.caption("Highest-impact developments from this scan — each card includes a specific action step.")

    if df.empty:
        st.info("No data available.")
        return

    top = (
        df[df["importance"] >= 3]
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    ) if "importance" in df.columns else df.head(top_n)

    if top.empty:
        st.info("No high-importance articles in this scan.")
        return

    cols = st.columns(2)
    for i, (_, row) in enumerate(top.iterrows()):
        with cols[i % 2]:
            st.markdown(_insight_card(row), unsafe_allow_html=True)
            st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
