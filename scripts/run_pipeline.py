"""Run the whole pipeline (or single steps).

    python scripts/run_pipeline.py                 # all steps on data/
    python scripts/run_pipeline.py --steps dataset moran
    python scripts/run_pipeline.py --demo --fast   # synthetic demo data (testing only)

Steps:
    dataset  - validate listings, compute >=15 features, write value_points.* / regression_dataset.csv / data_dictionary.md
    moran    - Global Moran's I and LISA map
    train    - RF / XGBoost / LightGBM tuning + spatial block CV + SHAP, save best model (registry)
    grid     - land value map (TL/m2) and price index on the 30 m grid
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STEPS = ["dataset", "moran", "train", "grid"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    ap.add_argument("--demo", action="store_true", help="generate + use synthetic demo data in demo_data/")
    ap.add_argument("--fast", action="store_true", help="small hyper-parameter grids (testing)")
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args()
    if a.demo:
        os.environ["LANDVAL_DATA_DIR"] = a.data_dir or "demo_data"
        _make_demo(os.environ["LANDVAL_DATA_DIR"])
    elif a.data_dir:
        os.environ["LANDVAL_DATA_DIR"] = a.data_dir

    from landval import pipeline as PL
    from landval.config import load_config

    cfg = load_config()
    print(f"Data folder: {cfg['_paths'].data}")
    for s in a.steps:
        t = time.time()
        print(f"\n===== {s} =====")
        if s == "dataset":
            PL.build_dataset(cfg)
        elif s == "moran":
            PL.spatial_autocorrelation(cfg)
        elif s == "train":
            PL.train_models(cfg, fast=a.fast)
        elif s == "grid":
            PL.build_grid(cfg, overwrite=True)
            PL.predict_grid(cfg)
        print(f"[{s} done in {time.time() - t:.1f} s]")


def _make_demo(out: str):
    import runpy
    mod = runpy.run_path(str(Path(__file__).with_name("00_make_demo_data.py")))
    mod["main"](out)


if __name__ == "__main__":
    main()
