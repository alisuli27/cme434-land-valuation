"""Interactive flows: scenario run, listing upload + retrain (runs on a COPY of demo_data)."""
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "demo_data"
pytestmark = pytest.mark.skipif(not (SRC / "models" / "registry.json").exists(),
                                reason="run `python scripts/run_pipeline.py --demo --fast` first")


@pytest.fixture(scope="module")
def data_copy(tmp_path_factory):
    dst = tmp_path_factory.mktemp("d") / "demo"
    shutil.copytree(SRC, dst)
    old = os.environ.get("LANDVAL_DATA_DIR")
    os.environ["LANDVAL_DATA_DIR"] = str(dst)
    yield dst
    if old:
        os.environ["LANDVAL_DATA_DIR"] = old


def test_scenario_facility(data_copy):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=600)
    at.session_state["scen_pts"] = [(40.75, 30.03)]
    at.run()
    at.sidebar.radio[0].set_value("🧪 Scenarios").run()
    at.radio[0].set_value("Add a new facility (station, park, school, ...)").run()
    next(b for b in at.button if "Run scenario" in b.label).click().run()
    assert not at.exception, at.exception
    assert any(m.label == "Cells affected" for m in at.metric)


def test_upload_and_retrain(data_copy):
    from landval import modeling as M
    from landval import pipeline as PL
    from landval.config import load_config
    cfg = load_config(data_dir=data_copy)
    raw = pd.read_csv(data_copy / "raw" / "listings.csv", dtype=str).head(25)
    raw["ilan_no"] = raw["ilan_no"] + "9"
    clean, errs = PL.add_uploaded_listings(cfg, raw)
    assert len(clean) == 25
    before = M.load_registry(cfg)["current"]
    res = PL.retrain(cfg, log=lambda *_: None)
    assert res["n"] == 340 + 25
    assert M.load_registry(cfg)["current"] != before
    assert "url" not in pd.read_csv(PL.accepted_uploads_path(cfg)).columns
