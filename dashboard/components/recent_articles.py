"""
recent_articles.py — Expandable article feed with salon-industry 5-part insights.
"""

import pandas as pd
import streamlit as st

TOP_N = 12

_IMP_COLOR = {5: "#E63946", 4: "#F4A261", 3: "#2E86AB", 2: "#6C757D", 1: "#ADB5BD"}
_IMP_LABEL = {5: "CRITICAL", 4: "HIGH IMPACT", 3: "MATERIAL", 2: "WATCH", 1: "MINOR"}
_STARS     = {5: "★★★★★", 4: "★★★★☆", 3: "★★★☆☆", 2: "★★☆☆☆", 1: "★☆☆☆☆"}


def render_recent_articles(df: pd.DataFrame) -> None:
    st.markdown("### Full Intelligence Feed")
    st.caption("All articles from this scan, sorted by importance. Expand for structured analysis.")

    if df.empty:
        st.info("No articles available.")
        return

    top = df.sort_values("importance", ascending=False).head(TOP_N).reset_index(drop=True)

    for _, row in top.iterrows():
        imp      = int(row.get("importance", 3))
        color    = _IMP_COLOR.get(imp, "#6C757D")
        label    = _IMP_LABEL.get(imp, "")
        stars    = _STARS.get(imp, "")
        title    = row.get("title", "Untitled")
        category = row.get("category", "")

        with st.expander(f"{stars}  [{label}]  {title}", expanded=False):
            st.markdown(
                f"<span style='background:{color};color:white;padding:2px 8px;"
                f"border-radius:10px;font-size:0.78rem;'>{label}</span>&nbsp;"
                f"<span style='background:#1B3A6B;color:white;padding:2px 8px;"
                f"border-radius:10px;font-size:0.78rem;'>{category}</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"{row.get('source', '')}  ·  {row.get('published_at', '')}")

            for heading, key, highlight in [
                ("Key Trend",          "key_trend",          False),
                ("What's Happening",   "what_is_happening",  False),
                ("Why It Matters",     "why_it_matters",     False),
                ("Business Impact",    "business_impact",    False),
                ("Action for Owners",  "actionable_insight", True),
            ]:
                val = row.get(key, "")
                if not val:
                    continue
                bg     = "#FFF8E1" if highlight else "transparent"
                border = "border-left:3px solid #F4A261; padding-left:10px;" if highlight else ""
                st.markdown(
                    f"<p style='margin:0.6rem 0 0.1rem; font-size:0.74rem; font-weight:700; "
                    f"color:#6C757D; text-transform:uppercase; letter-spacing:0.05em;'>{heading}</p>"
                    f"<p style='margin:0; font-size:0.91rem; color:#212529; line-height:1.6; "
                    f"background:{bg}; {border}'>{val}</p>",
                    unsafe_allow_html=True,
                )

            companies = row.get("companies_mentioned", "")
            if companies:
                tags = " ".join(
                    f"<span style='background:#E9ECEF;color:#495057;padding:2px 8px;"
                    f"border-radius:10px;font-size:0.78rem;'>{c.strip()}</span>"
                    for c in str(companies).split("|") if c.strip()
                )
                st.markdown(tags, unsafe_allow_html=True)

            url = row.get("url", "")
            if url:
                st.markdown(f"[Read source →]({url})")
