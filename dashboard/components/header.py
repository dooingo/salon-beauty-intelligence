"""
header.py — Page header and sidebar for the Salon & Beauty Intelligence Platform.
"""

import streamlit as st
from storage.data_store import list_available_industries


def render_header() -> str:
    st.markdown(
        """
        <div style='padding: 0.75rem 0 0.25rem 0;'>
            <h1 style='color:#1B3A6B; margin-bottom:0;'>
                Salon & Beauty Industry Intelligence
            </h1>
            <p style='color:#6C757D; font-size:1rem; margin-top:0.3rem;'>
                AI-powered market intelligence for salon owners and beauty industry operators
            </p>
        </div>
        <hr style='border:1px solid #DEE2E6; margin-bottom:1.5rem;'>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("## Intelligence Platform")
    st.sidebar.markdown("*Salon & Beauty Industry*")
    st.sidebar.markdown("---")

    available = list_available_industries()

    if available:
        st.sidebar.markdown("**Select a scan:**")
        selected = st.sidebar.selectbox(
            label="Industry",
            options=available,
            label_visibility="collapsed",
        )
    else:
        st.sidebar.warning("No scan data yet. Run your first scan:")
        st.sidebar.code("python main.py")
        selected = ""

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Run a scan:**\n```bash\npython main.py\n```")
    st.sidebar.markdown("**Focused scan:**\n```bash\npython main.py \"nail salons\"\n```")
    st.sidebar.markdown("---")
    st.sidebar.caption("Data updates each time you run main.py")

    return selected
