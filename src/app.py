"""Streamlit application  - NSL-KDD Network Intrusion Detection System.

Run from the project root:
    streamlit run src/app.py

Each page lives in src/app_pages/<page>.py and exposes a `render()` function.
The app never retrains a model: it loads the exported pipelines in models/.
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:                    # allow `from src...` imports
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="NSL-KDD Network IDS", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

PAGES = {
    "🏠 Overview": "home",
    "📊 EDA dashboard": "eda_dashboard",
    "🧪 Statistical tests": "statistics_page",
    "🏆 Model performance": "model_performance",
    "🔎 Real-time prediction": "prediction",
}


def main():
    st.sidebar.title("🛡️ Network IDS")
    st.sidebar.caption("Data Mining 2026/2027 - NSL-KDD")
    choice = st.sidebar.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.sidebar.divider()
    try:
        page = importlib.import_module(f"src.app_pages.{PAGES[choice]}")
    except ModuleNotFoundError as exc:
        st.warning(f"This page is not available yet ({exc.name}).")
        return
    try:
        page.render()
    except FileNotFoundError as exc:
        st.error(f"A required file is missing: {exc}. "
                 "Run the pipeline first (see README - Reproduce the results).")


if __name__ == "__main__":
    main()
