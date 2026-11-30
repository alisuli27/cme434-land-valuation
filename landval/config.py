"""Configuration and path handling."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Paths:
    data: Path

    @property
    def raw(self) -> Path:          # private manual collection (never published)
        return self.data / "raw"

    @property
    def private(self) -> Path:      # private outputs (contain İlan No / URL)
        return self.data / "private"

    @property
    def public(self) -> Path:       # safe to publish on GitHub / Zenodo
        return self.data / "public"

    @property
    def rasters(self) -> Path:
        return self.data / "rasters"

    @property
    def focal(self) -> Path:
        return self.data / "rasters" / "focal"

    @property
    def vector(self) -> Path:
        return self.data / "vector"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def uploads(self) -> Path:
        return self.data / "uploads"

    @property
    def models(self) -> Path:
        return self.data / "models"

    @property
    def outputs(self) -> Path:
        return self.data / "outputs"

    @property
    def figures(self) -> Path:
        return self.data / "outputs" / "figures"

    @property
    def raw_listings(self) -> Path:
        return self.raw / "listings.csv"

    @property
    def is_demo(self) -> bool:
        return (self.data / "DEMO_DATA").exists()

    def ensure(self) -> "Paths":
        for p in (self.raw, self.private, self.public, self.rasters, self.focal, self.vector,
                  self.processed, self.uploads, self.models, self.outputs, self.figures):
            p.mkdir(parents=True, exist_ok=True)
        return self


def load_config(path: str | os.PathLike | None = None, data_dir: str | os.PathLike | None = None) -> dict:
    path = Path(path or os.environ.get("LANDVAL_CONFIG") or ROOT / "config.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = Path(data_dir or os.environ.get("LANDVAL_DATA_DIR") or cfg["paths"]["data_dir"])
    if not d.is_absolute():
        d = ROOT / d
    cfg["_paths"] = Paths(d).ensure()
    return cfg


def paths(cfg: dict) -> Paths:
    return cfg["_paths"]


def members_line(cfg: dict) -> str:
    return ", ".join(f"{m['name']} ({m['student_no']})" for m in cfg["project"]["members"])
