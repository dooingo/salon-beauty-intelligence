"""
summary_panel.py — Renders the AI-generated executive summary in a styled card.

The summary text is loaded from the .txt file saved by storage/data_store.py.
The header lines (industry name, date, separator) are stripped so only the
prose content is shown.
"""

import streamlit as st


# Skip the first 3 header lines written by data_store.save_results
_HEADER_LINES = 3


def _parse_summary_body(raw: str) -> str:
    """Strip the file header and return only the prose body."""
    lines = raw.splitlines()
    body_lines = lines[_HEADER_LINES:]
    return "\n".join(body_lines).strip()


def render_summary_panel(raw_summary: str | None) -> None:
    """Render the executive summary section."""
    st.markdown("### Executive Summary")

    if not raw_summary:
        st.info("No executive summary found. Run a scan to generate one.")
        return

    body = _parse_summary_body(raw_summary)

    st.markdown(
        f"""
        <div style='
            background-color: #FFFFFF;
            border-left: 4px solid #1B3A6B;
            border-radius: 4px;
            padding: 1.25rem 1.5rem;
            line-height: 1.75;
            color: #212529;
            font-size: 0.97rem;
        '>
            {body.replace(chr(10), "<br>")}
        </div>
        """,
        unsafe_allow_html=True,
    )
