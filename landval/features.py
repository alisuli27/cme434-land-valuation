"""Local feature engine.

All features are computed from layers stored in the backend (data/rasters, data/vector),
so the application can compute them for ANY location without calling external services.

* Raster features: a focal (moving-window, circular) mean of each GEE raster is
  precomputed once (data/rasters/focal/*.tif); a point feature is then a lookup.
  Land-cover "share" features are focal means of a 0/1 class mask.
* Distance features: exact Euclidean distance (m, projected CRS) to the nearest
  OSM feature, using a shapely STRtree.  Scenario points (e.g. a new station)
  are handled with min(existing distance, distance to the new point).
"""
from __future__ import annotations

import warnings
from functools import cached_property
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.signal import fftconvolve
from shapely import STRtree, points as shp_points

from .config import paths


# ----------------------------------------------------------------------------- rasters
def _disk(radius_px: int) -> np.ndarray:
    y, x = np.ogrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    return (x * x + y * y <= radius_px * radius_px).astype("float32")


def build_focal_rasters(cfg: dict, overwrite: bool = False, verbose: bool = True) -> list[str]:
    """Create focal-mean rasters for every raster feature in the config."""
    P = paths(cfg)
    made = []
    for spec in cfg["features"]["raster"]:
        src = P.rasters / spec["file"]
        dst = P.focal / f"{spec['name']}.tif"
        if not src.exists():
            warnings.warn(f"Raster {src} not found - feature '{spec['name']}' will be NaN. "
                          f"Run gee/02_export_features.js and copy the GeoTIFFs to {P.rasters}")
            continue
        if dst.exists() and not overwrite and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        with rasterio.open(src) as ds:
            if ds.crs is None or ds.crs.is_geographic:
                raise ValueError(f"{src.name}: export rasters in a projected CRS ({cfg['crs']}), not lat/lon")
            band = ds.read(1, masked=True)
            prof = ds.profile.copy()
            res = abs(ds.res[0])
        raw = np.asarray(band.data, dtype="float32")
        valid = (~np.ma.getmaskarray(band)) & np.isfinite(raw)
        data = np.where(valid, raw, 0).astype("float32")
        if "class_value" in spec:
            data = (data == spec["class_value"]).astype("float32")
        data[~valid] = 0
        r = int(round(spec.get("radius_m", 0) / res))
        if r <= 0:
            out = np.where(valid, data, np.nan).astype("float32")
        else:
            k = _disk(r)
            num = fftconvolve(data, k, mode="same")
            den = fftconvolve(valid.astype("float32"), k, mode="same")
            with np.errstate(invalid="ignore", divide="ignore"):
                out = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan).astype("float32")
            if "class_value" in spec:  # FFT round-off can give tiny negatives / values just above 1
                out = np.clip(out, 0.0, 1.0)
        prof.update(dtype="float32", nodata=np.nan, count=1, compress="deflate", predictor=3)
        with rasterio.open(dst, "w", **prof) as ds:
            ds.write(out, 1)
        made.append(spec["name"])
        if verbose:
            print(f"  focal raster {spec['name']:<16} r={spec.get('radius_m', 0)} m -> {dst.name}")
    return made


class _RasterLayer:
    def __init__(self, path: Path):
        with rasterio.open(path) as ds:
            self.arr = ds.read(1).astype("float32")
            self.transform = ds.transform
            self.crs = ds.crs
            nod = ds.nodata
        if nod is not None and not np.isnan(nod):
            self.arr[self.arr == nod] = np.nan

    def sample(self, xs: np.ndarray, ys: np.ndarray, crs) -> np.ndarray:
        if self.crs and str(self.crs) != str(crs):
            t = Transformer.from_crs(crs, self.crs, always_xy=True)
            xs, ys = t.transform(xs, ys)
        a, b, c, d, e, f = (~self.transform)[:6]
        xs = np.asarray(xs, dtype="float64")
        ys = np.asarray(ys, dtype="float64")
        cols = a * xs + b * ys + c
        rows = d * xs + e * ys + f
        rows = np.floor(rows).astype(np.int64)
        cols = np.floor(cols).astype(np.int64)
        h, w = self.arr.shape
        ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        out = np.full(len(rows), np.nan, dtype="float32")
        out[ok] = self.arr[rows[ok], cols[ok]]
        return out


# ----------------------------------------------------------------------------- vectors
def load_vector_layer(cfg: dict, layer: str) -> gpd.GeoDataFrame | None:
    p = paths(cfg).vector / f"{layer}.gpkg"
    if not p.exists():
        return None
    g = gpd.read_file(p)
    if g.crs is None:
        g = g.set_crs("EPSG:4326")
    g = g.to_crs(cfg["crs"])
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    return g


def study_area(cfg: dict) -> gpd.GeoDataFrame:
    """Study-area polygon in the project CRS (OSM boundary, or the bbox as fallback)."""
    g = load_vector_layer(cfg, "study_area")
    if g is None or g.empty:
        from shapely.geometry import box
        g = gpd.GeoDataFrame(geometry=[box(*cfg["study_area"]["bbox"])], crs="EPSG:4326").to_crs(cfg["crs"])
    return g.dissolve().reset_index(drop=True)


class FeatureEngine:
    """Compute environmental + accessibility features for arbitrary locations."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.crs = cfg["crs"]
        self.raster_specs = cfg["features"]["raster"]
        self.dist_specs = cfg["features"]["distance"]
        self._to_proj = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        self._to_geo = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)

    # -- names
    @property
    def raster_names(self) -> list[str]:
        return [s["name"] for s in self.raster_specs]

    @property
    def distance_names(self) -> list[str]:
        return [s["name"] for s in self.dist_specs]

    @property
    def names(self) -> list[str]:
        return self.raster_names + self.distance_names

    def scenario_layers(self) -> dict[str, str]:
        """feature name -> label for the distance features that support 'add a facility'."""
        return {s["name"]: s.get("label", s["name"]) for s in self.dist_specs if s.get("scenario")}

    # -- lazy loading
    @cached_property
    def _rasters(self) -> dict[str, _RasterLayer]:
        P = paths(self.cfg)
        out = {}
        for s in self.raster_specs:
            p = P.focal / f"{s['name']}.tif"
            if p.exists():
                out[s["name"]] = _RasterLayer(p)
        return out

    @cached_property
    def _trees(self) -> dict[str, STRtree | None]:
        trees = {}
        for s in self.dist_specs:
            if "point" in s:
                x, y = self._to_proj.transform(*s["point"])
                trees[s["name"]] = STRtree([shp_points(x, y)])
            else:
                g = load_vector_layer(self.cfg, s["layer"])
                trees[s["name"]] = STRtree(g.geometry.values) if g is not None and len(g) else None
        return trees

    def reload(self) -> None:
        for k in ("_rasters", "_trees"):
            self.__dict__.pop(k, None)

    # -- computation
    def lonlat_to_xy(self, lon, lat):
        return self._to_proj.transform(np.asarray(lon, float), np.asarray(lat, float))

    def xy_to_lonlat(self, x, y):
        return self._to_geo.transform(np.asarray(x, float), np.asarray(y, float))

    def distance(self, name: str, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        tree = self._trees.get(name)
        out = np.full(len(xs), np.nan, dtype="float32")
        if tree is None or len(xs) == 0:
            return out
        pts = shp_points(np.asarray(xs, float), np.asarray(ys, float))
        idx, d = tree.query_nearest(pts, return_distance=True, all_matches=False)
        out[idx[0]] = d
        return out

    def compute_xy(self, xs, ys, chunk: int = 200_000) -> pd.DataFrame:
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        cols: dict[str, np.ndarray] = {}
        for s in self.raster_specs:
            lyr = self._rasters.get(s["name"])
            cols[s["name"]] = lyr.sample(xs, ys, self.crs) if lyr else np.full(len(xs), np.nan, "float32")
        for s in self.dist_specs:
            parts = [self.distance(s["name"], xs[i:i + chunk], ys[i:i + chunk]) for i in range(0, len(xs), chunk)]
            cols[s["name"]] = np.concatenate(parts) if parts else np.array([], "float32")
        return pd.DataFrame(cols)

    def compute_lonlat(self, lon, lat) -> pd.DataFrame:
        x, y = self.lonlat_to_xy(lon, lat)
        return self.compute_xy(np.atleast_1d(x), np.atleast_1d(y))

    @staticmethod
    def apply_new_points(features: pd.DataFrame, xs, ys, feature: str, new_xy: list[tuple[float, float]]) -> pd.DataFrame:
        """Scenario: add facilities (projected coords) -> distance = min(old, new)."""
        out = features.copy()
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        d_new = np.full(len(xs), np.inf)
        for nx, ny in new_xy:
            d_new = np.minimum(d_new, np.hypot(xs - nx, ys - ny))
        old = out[feature].to_numpy(dtype="float64")
        out[feature] = np.where(np.isnan(old), d_new, np.minimum(old, d_new)).astype("float32")
        return out

    def missing_layers(self) -> list[str]:
        miss = [f"raster:{s['name']}" for s in self.raster_specs if s["name"] not in self._rasters]
        miss += [f"vector:{s.get('layer', s['name'])}" for s in self.dist_specs if self._trees.get(s["name"]) is None]
        return miss
