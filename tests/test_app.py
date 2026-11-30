"""Smoke tests: pipeline pieces + every page of the Streamlit app on the synthetic demo data.

    python scripts/run_pipeline.py --demo --fast      # once
    set LANDVAL_DATA_DIR=demo_data
    pytest -q
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("LANDVAL_DATA_DIR", str(ROOT / "demo_data"))
pytestmark = pytest.mark.skipif(not (Path(os.environ["LANDVAL_DATA_DIR"]) / "models" / "registry.json").exists(),
                                reason="run `python scripts/run_pipeline.py --demo --fast` first")


def test_parse_and_clean():
    from landval.schema import clean_listings, parse_number, norm_imar
    assert parse_number("1.250.000 TL", True) == 1_250_000
    assert parse_number("0,30") == 0.30
    assert parse_number("1,250", True) == 1250
    assert np.isnan(parse_number("Serbest"))
    assert norm_imar("Ticari + Konut") == "ticari_konut"
    assert norm_imar("Bağ & Bahçe") == "bag_bahce"
    raw = pd.DataFrame({"İmar Durumu": ["Konut", "Konut"], "m²": ["500", "0"], "Fiyat": ["1.000.000", "5"],
                        "lat": ["40.75", "40.75"], "lon": ["30.02", "30.02"]})
    clean, errs = clean_listings(raw, [29.92, 40.58, 30.26, 40.82])
    assert len(clean) == 1 and clean["unit_tl_m2"].iloc[0] == 2000
    assert len(errs) == 1


def test_feature_engine():
    from landval.config import load_config
    from landval.features import FeatureEngine
    eng = FeatureEngine(load_config())
    f = eng.compute_lonlat([30.02], [40.75])
    assert len(eng.names) >= 15 and f.notna().all(axis=None)


PAGES = ["🗺️ Value map", "⚖️ Fair-price check", "🔎 Search by budget", "🧭 Filter & visualise",
         "🧪 Scenarios", "📈 Price index map", "⬆️ Upload data", "🔁 Update model", "⬇️ Download",
         "ℹ️ About & model"]


@pytest.mark.parametrize("page", PAGES)
def test_app_page(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=600)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Sohaib K. M. Abujayyab" in text and "Ali Suliman" in text
