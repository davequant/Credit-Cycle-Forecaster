"""Streamlit entry point: the CreditCast results page, with today's macro credit reading refreshed.

Run locally with `make app` (or `streamlit run streamlit_app.py`). On Streamlit Community Cloud,
point the app at this file. The interactive dashboard is the second page in the top navigation
(views/dashboard.py).
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from ccast.config import load_config
from ccast.webpage import render_page

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CreditCast", page_icon="📉", layout="wide")
logging.basicConfig(level=logging.INFO)
cfg = load_config(ROOT / "configs" / "default.toml")


@st.cache_data(ttl=6 * 3600, show_spinner="Reading the latest credit spreads from FRED...")
def page_html() -> str:
    live = None
    try:
        from ccast.ledger import latest_calls

        live = latest_calls(cfg, refresh_days=0.25)
    except Exception as e:  # the saved study still renders without fresh data
        logging.warning("live refresh failed: %s", e)
    return render_page(cfg, live)


def frame_height() -> int:
    """Tall enough that only the browser's own scrollbar shows; phones get a taller frame."""
    ua = (st.context.headers.get("User-Agent") or "").lower()
    if "mobile" in ua or "iphone" in ua:
        return 17500
    if "ipad" in ua or "tablet" in ua or "android" in ua:
        return 12500
    return 10400


def results_page() -> None:
    st.markdown("<style>.block-container{padding:0.5rem 0.5rem 0 0.5rem;max-width:100%}"
                "header[data-testid='stHeader']{background:transparent}</style>", unsafe_allow_html=True)
    try:
        components.html(page_html(), height=frame_height(), scrolling=True)
    except Exception as e:
        st.error(f"The results could not be built: {e}")


st.navigation([
    st.Page(results_page, title="Results", icon="📊", default=True),
    st.Page(ROOT / "views" / "dashboard.py", url_path="dashboard", title="Dashboard", icon="🧭"),
], position="top").run()
