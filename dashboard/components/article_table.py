"""
article_table.py — Searchable, filterable article table.

Features:
  - Free-text search across title, insight, and source
  - Category filter (multiselect)
  - Importance filter (slider)
  - Clickable article URLs
  - Color-coded importance column
"""

import pandas as pd
import streamlit as st


def render_article_table(df: pd.DataFrame) -> None:
    """Render the full interactive article table with filters."""
    st.markdown("### Article Explorer")

    if df.empty:
        st.info("No articles to display.")
        return

    # ── Filters (in a collapsed expander to save space) ───────────
    with st.expander("Filters", expanded=True):
        col_search, col_cat, col_imp = st.columns([3, 2, 2])

        with col_search:
            search_query = st.text_input(
                "Search articles",
                placeholder="e.g. AI, pricing, regulation...",
            )

        with col_cat:
            all_categories = sorted(df["category"].dropna().unique().tolist())
            selected_cats = st.multiselect(
                "Categories",
                options=all_categories,
                default=all_categories,
            )

        with col_imp:
            min_imp = int(df["importance"].min()) if "importance" in df.columns else 1
            max_imp = int(df["importance"].max()) if "importance" in df.columns else 5
            imp_range = st.slider(
                "Importance range",
                min_value=1,
                max_value=5,
                value=(min_imp, max_imp),
            )

    # ── Apply filters ─────────────────────────────────────────────
    filtered = df.copy()

    if search_query:
        mask = (
            filtered["title"].str.contains(search_query, case=False, na=False)
            | filtered.get("insight", pd.Series(dtype=str)).str.contains(search_query, case=False, na=False)
            | filtered["source"].str.contains(search_query, case=False, na=False)
        )
        filtered = filtered[mask]

    if selected_cats:
        filtered = filtered[filtered["category"].isin(selected_cats)]

    if "importance" in filtered.columns:
        filtered = filtered[
            filtered["importance"].between(imp_range[0], imp_range[1])
        ]

    st.caption(f"Showing {len(filtered)} of {len(df)} articles")

    # ── Display table ─────────────────────────────────────────────
    display_cols = ["title", "source", "category", "importance", "published_at", "url"]
    display_cols = [c for c in display_cols if c in filtered.columns]

    st.dataframe(
        filtered[display_cols].sort_values("importance", ascending=False),
        use_container_width=True,
        hide_index=True,
        column_config={
            "title": st.column_config.TextColumn("Title", width="large"),
            "source": st.column_config.TextColumn("Source", width="small"),
            "category": st.column_config.TextColumn("Category", width="medium"),
            "importance": st.column_config.NumberColumn(
                "Importance",
                help="1 = minor, 5 = critical",
                format="%d ⭐",
                width="small",
            ),
            "published_at": st.column_config.TextColumn("Published", width="small"),
            "url": st.column_config.LinkColumn("Link", width="small"),
        },
    )
