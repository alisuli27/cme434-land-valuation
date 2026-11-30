"""Validate the manually collected listings (data/raw/listings.csv), compute all features and write
value_points.gpkg/.shp/.geojson/.csv, regression_dataset.csv and data_dictionary.md.

    python scripts/02_build_dataset.py [--fast]
"""
import sys
from pathlib import Path

sys.argv = [sys.argv[0], "--steps", "dataset", *sys.argv[1:]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runpy  # noqa: E402

runpy.run_path(str(Path(__file__).with_name("run_pipeline.py")), run_name="__main__")
