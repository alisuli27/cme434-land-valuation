"""Predict land value (TL/m2) and the price index (median = 100) on the regular grid.

    python scripts/05_predict_grid.py [--fast]
"""
import sys
from pathlib import Path

sys.argv = [sys.argv[0], "--steps", "grid", *sys.argv[1:]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runpy  # noqa: E402

runpy.run_path(str(Path(__file__).with_name("run_pipeline.py")), run_name="__main__")
