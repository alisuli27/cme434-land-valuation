"""Tune and compare Random Forest, XGBoost and LightGBM with spatial block CV; SHAP; save best model.

    python scripts/04_train_models.py [--fast]
"""
import sys
from pathlib import Path

sys.argv = [sys.argv[0], "--steps", "train", *sys.argv[1:]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runpy  # noqa: E402

runpy.run_path(str(Path(__file__).with_name("run_pipeline.py")), run_name="__main__")
