"""Smoke tests of the Streamlit app with streamlit.testing (headless).

Each page is opened and must render without raising. Skipped when streamlit,
the raw data or the exported models are not available.
"""
import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.constants import MODELS_DIR, PROJECT_ROOT, TRAIN_PATH  # noqa: E402

APP = str(PROJECT_ROOT / "src" / "app.py")
pytestmark = pytest.mark.skipif(
    not TRAIN_PATH.exists() or not (MODELS_DIR / "nids_binary_pipeline.joblib").exists(),
    reason="raw data or exported model missing")

PAGES = ["🏠 Overview", "📊 EDA dashboard", "🧪 Statistical tests",
         "🏆 Model performance", "🔎 Real-time prediction"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception


def test_single_prediction_flow():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("🔎 Real-time prediction").run()
    at.selectbox[0].set_value("neptune_syn_flood").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("ATTACK" in e.value for e in at.error), "SYN flood example should be flagged"
