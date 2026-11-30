"""Global Moran's I and LISA cluster map of land value (TL/m2).

    python scripts/03_spatial_autocorrelation.py [--fast]
"""
import sys
from pathlib import Path

sys.argv = [sys.argv[0], "--steps", "moran", *sys.argv[1:]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runpy  # noqa: E402

runpy.run_path(str(Path(__file__).with_name("run_pipeline.py")), run_name="__main__")
