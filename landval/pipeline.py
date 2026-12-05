"""End-to-end pipeline steps shared by the scripts, the notebook and the web app."""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from . import modeling as M
from .config import members_line, paths
from .features import FeatureEngine, build_focal_rasters, study_area
from .schema import AD_FEATURES, LISTING_COLUMNS, PRIVATE_COLUMNS, clean_listings, encode_ad_features

PUBLIC_LISTING_COLS = ["ilan_tarihi", "imar_durumu", "m2", "fiyat_tl", "kaks_emsal", "gabari",
                       "tapu_durumu", "kimden", "latitude", "longitude", "unit_tl_m2"]


def log_default(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------------- dataset
def feature_columns(engine: FeatureEngine) -> list[str]:
    return AD_FEATURES + engine.names


def add_features(clean: pd.DataFrame, engine: FeatureEngine) -> pd.DataFrame:
    """clean listings -> listings + x,y + all model features (one row per parcel)."""
    df = clean.reset_index(drop=True).copy()
    x, y = engine.lonlat_to_xy(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    df["x"], df["y"] = np.round(x, 2), np.round(y, 2)
    ad = encode_ad_features(df)
    env = engine.compute_xy(df["x"].to_numpy(), df["y"].to_numpy())
    return pd.concat([df, ad.reset_index(drop=True), env.reset_index(drop=True)], axis=1)


def _shp_safe(gdf: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Shapefile field names are limited to 10 characters: rename uniquely and keep a map."""
    ren, used = {}, set()
    for c in gdf.columns:
        if c == "geometry":
            continue
        base = c[:10]
        k, i = base, 1
        while k in used:
            suffix = str(i)
            k = base[:10 - len(suffix)] + suffix
            i += 1
        used.add(k)
        ren[c] = k
    g = gdf.rename(columns=ren)
    for c in g.columns:
        if c != "geometry" and str(g[c].dtype) in ("object", "string"):
            g[c] = g[c].astype(str)
    return g, pd.DataFrame({"column": list(ren), "shp_field": list(ren.values())})


def write_data_dictionary(cfg: dict, engine: FeatureEngine, path: Path) -> None:
    rows = [
        ("ilan_no", "-", "Listing ID on the real-estate site (PRIVATE: report appendix only)"),
        ("url", "-", "Listing URL, kept as reference (PRIVATE: report appendix only)"),
        ("ilan_tarihi", "date", "Listing date (manual collection)"),
        ("imar_durumu", "category", "Zoning status, normalised: " + ", ".join(
            ["konut", "ticari", "ticari_konut", "villa", "sanayi", "turizm", "tarla", "bag_bahce", "diger"])),
        ("m2 / area_m2", "m2", "Parcel area from the listing"),
        ("fiyat_tl", "TL", "Asking price from the listing"),
        ("kaks_emsal / emsal", "ratio", "Floor-area ratio (KAKS / Emsal) from the listing; NaN if not given"),
        ("gabari / gabari_m", "m", "Maximum building height from the listing; NaN if 'Serbest' or not given"),
        ("tapu_durumu", "category", "Title deed status: mustakil, hisseli, kat_irtifaki, diger"),
        ("kimden", "category", "Seller type: sahibinden (owner) or emlak (agency / company / bank)"),
        ("latitude, longitude", "degrees (WGS84)", "Parcel centre from TKGM Parsel Sorgu (searched by mahalle + Ada/Parsel, deed area checked)"),
        ("x, y", f"m ({cfg['crs']})", "Projected coordinates of the parcel centroid"),
        ("unit_tl_m2", "TL/m2", "LABEL: fiyat_tl / m2"),
        ("imar_<class>", "0/1", "One-hot encoding of imar_durumu"),
        ("tapu_<class>", "0/1", "One-hot encoding of tapu_durumu"),
        ("kimden_sahibinden", "0/1", "1 if the seller is the owner"),
    ]
    lines = [f"# Data dictionary - {cfg['project']['title']}", "",
             f"Study area: **{cfg['study_area']['name']}**  ",
             f"Listing collection window: {cfg['study_area']['collection_start']} to "
             f"{cfg['study_area']['collection_end']}  ",
             f"Group: {members_line(cfg)}  ",
             f"Supervisor: {cfg['project']['supervisor']}", "",
             "## Listing (ad) attributes", "", "| Column | Unit | Description / source |", "|---|---|---|"]
    lines += [f"| `{a}` | {b} | {c} |" for a, b, c in rows]
    lines += ["", "## Remote-sensing features (Google Earth Engine exports, stored locally)", "",
              "| Column | Unit | Neighbourhood | Source | Resolution |", "|---|---|---|---|---|"]
    for s in cfg["features"]["raster"]:
        nb = f"mean within {s['radius_m']} m" if s.get("radius_m") else "value at point"
        lines.append(f"| `{s['name']}` | {s['unit']} | {nb} | {s['source']} | {s['resolution']} |")
    lines += ["", "## GIS / accessibility features (OpenStreetMap, stored locally)", "",
              "| Column | Unit | Description | Source |", "|---|---|---|---|"]
    for s in cfg["features"]["distance"]:
        src = s.get("source", f"OpenStreetMap layer `{s.get('layer')}` (downloaded {_osm_date(cfg)}, (c) OSM contributors, ODbL)")
        lines.append(f"| `{s['name']}` | m | Euclidean distance to nearest {s['label']} | {src} |")
    lines += ["", f"Total model features: {len(AD_FEATURES) + len(engine.names)} "
                  f"({len(AD_FEATURES)} ad-detail columns incl. one-hot, {len(engine.raster_names)} remote-sensing, "
                  f"{len(engine.distance_names)} accessibility).", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _osm_date(cfg) -> str:
    p = paths(cfg).vector / "osm_download.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get("date", "?")
    return "see data/vector/osm_download.json"


def build_dataset(cfg: dict, raw: pd.DataFrame | None = None, log=log_default) -> pd.DataFrame:
    """Step 2: clean listings, compute >=15 features, write all dataset files."""
    P = paths(cfg)
    if raw is None:
        if not P.raw_listings.exists():
            raise FileNotFoundError(f"{P.raw_listings} not found. Fill data/templates/listings_template.csv "
                                    f"with your manually collected listings and save it there.")
        raw = pd.read_csv(P.raw_listings, dtype=str, encoding="utf-8-sig")
    log(f"Raw listings: {len(raw)}")
    clean, errors = clean_listings(raw, cfg["study_area"]["bbox"])
    errors.to_csv(P.outputs / "listing_validation_errors.csv", index=False)
    log(f"Valid listings: {len(clean)}   rejected rows: {errors['row'].nunique() if len(errors) else 0} "
        f"(see outputs/listing_validation_errors.csv)")
    if len(clean) < 300 and not P.is_demo:
        warnings.warn(f"Only {len(clean)} valid listings - the project requires at least 300.")

    log("Building focal rasters ...")
    build_focal_rasters(cfg)
    engine = FeatureEngine(cfg)
    miss = engine.missing_layers()
    if miss:
        warnings.warn("Missing feature layers (columns will be NaN): " + ", ".join(miss))
    df = add_features(clean, engine)
    df["ilan_tarihi"] = df["ilan_tarihi"].astype(str).replace({"None": "", "NaT": ""})
    fcols = feature_columns(engine)

    # ---- private (contains ilan_no and URL)
    reg_cols = ["ilan_no", "latitude", "longitude", "x", "y", "unit_tl_m2"] + fcols
    df[reg_cols].to_csv(P.private / "regression_dataset.csv", index=False)
    full = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs="EPSG:4326")
    full.to_file(P.private / "value_points_full.gpkg", layer="value_points", driver="GPKG")
    app = df[["ilan_no", "ilan_tarihi", "url"]].copy()
    app.to_csv(P.private / "report_appendix_listings.csv", index=False)

    # ---- public (no ilan_no / URL)
    pub = df[PUBLIC_LISTING_COLS + ["x", "y"] + [c for c in fcols if c not in PUBLIC_LISTING_COLS]].copy()
    pub.insert(0, "pid", np.arange(1, len(pub) + 1))
    pub.to_csv(P.public / "regression_dataset_public.csv", index=False)
    gpub = gpd.GeoDataFrame(pub, geometry=gpd.points_from_xy(pub["longitude"], pub["latitude"]), crs="EPSG:4326")
    gpub["ilan_tarihi"] = gpub["ilan_tarihi"].astype(str)
    gpub.to_file(P.public / "value_points.gpkg", layer="value_points", driver="GPKG")
    gpub.to_file(P.public / "value_points.geojson", driver="GeoJSON")
    gshp, fmap = _shp_safe(gpub)
    gshp.to_file(P.public / "value_points.shp")
    fmap.to_csv(P.public / "value_points_shp_fields.csv", index=False)
    gpub.drop(columns="geometry").to_csv(P.public / "value_points.csv", index=False)
    write_data_dictionary(cfg, engine, P.public / "data_dictionary.md")

    summary = {
        "n_raw": int(len(raw)), "n_valid": int(len(clean)),
        "date_min": str(pd.to_datetime(clean["ilan_tarihi"]).min()) if clean["ilan_tarihi"].notna().any() else None,
        "date_max": str(pd.to_datetime(clean["ilan_tarihi"]).max()) if clean["ilan_tarihi"].notna().any() else None,
        "unit_tl_m2": clean["unit_tl_m2"].describe().round(1).to_dict(),
        "imar_counts": clean["imar_durumu"].value_counts().to_dict(),
        "n_features": len(fcols), "missing_layers": miss,
    }
    (P.outputs / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Dataset written: {len(df)} rows x {len(fcols)} features")
    return df


def load_public_dataset(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(paths(cfg).public / "regression_dataset_public.csv")


# ----------------------------------------------------------------------------- spatial autocorrelation
def spatial_autocorrelation(cfg: dict, df: pd.DataFrame | None = None, k: int = 8, log=log_default) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from esda.moran import Moran, Moran_Local
    from libpysal.weights import KNN

    P = paths(cfg)
    df = load_public_dataset(cfg) if df is None else df
    coords = df[["x", "y"]].to_numpy()
    w = KNN.from_array(coords, k=k)
    w.transform = "r"
    yv = np.log(df["unit_tl_m2"].to_numpy())
    mi = Moran(yv, w, permutations=999)
    lisa = Moran_Local(yv, w, permutations=999, seed=42)
    labels = {1: "HH (high-high)", 2: "LH (low-high)", 3: "LL (low-low)", 4: "HL (high-low)"}
    sig = lisa.p_sim < 0.05
    cls = np.where(sig, pd.Series(lisa.q).map(labels).to_numpy(), "Not significant")
    res = {"variable": "log(unit_tl_m2)", "weights": f"KNN k={k}, row-standardised",
           "morans_I": float(mi.I), "expected_I": float(mi.EI), "z_sim": float(mi.z_sim),
           "p_sim": float(mi.p_sim), "permutations": 999,
           "lisa_counts": pd.Series(cls).value_counts().to_dict()}
    (P.outputs / "morans_i.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    g = gpd.GeoDataFrame(df[["pid", "unit_tl_m2", "x", "y"]].assign(lisa_I=lisa.Is, lisa_p=lisa.p_sim, lisa_class=cls),
                         geometry=gpd.points_from_xy(df["x"], df["y"]), crs=cfg["crs"])
    g.to_file(P.public / "lisa_clusters.gpkg", driver="GPKG")

    colors = {"HH (high-high)": "#d7191c", "LL (low-low)": "#2c7bb6", "LH (low-high)": "#abd9e9",
              "HL (high-low)": "#fdae61", "Not significant": "#d9d9d9"}
    fig, ax = plt.subplots(figsize=(8, 7))
    sa = study_area(cfg)
    sa.boundary.plot(ax=ax, color="black", linewidth=0.8)
    for c, col in colors.items():
        sub = g[g["lisa_class"] == c]
        if len(sub):
            sub.plot(ax=ax, color=col, markersize=18, edgecolor="k", linewidth=0.3, label=f"{c} ({len(sub)})")
    ax.set_title(f"LISA clusters of log(TL/m2) - Moran's I = {mi.I:.3f} (p = {mi.p_sim:.3f})")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(P.figures / "lisa_map.png", dpi=150)
    plt.close(fig)
    # Moran scatter
    lag = w.sparse @ ((yv - yv.mean()) / yv.std())
    z = (yv - yv.mean()) / yv.std()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(z, lag, s=10, alpha=0.6)
    b = np.polyfit(z, lag, 1)
    xx = np.linspace(z.min(), z.max(), 10)
    ax.plot(xx, np.polyval(b, xx), "r-")
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_xlabel("standardised log(TL/m2)")
    ax.set_ylabel("spatial lag")
    ax.set_title(f"Moran scatterplot, I = {mi.I:.3f}")
    fig.tight_layout()
    fig.savefig(P.figures / "moran_scatter.png", dpi=150)
    plt.close(fig)
    log(f"Global Moran's I = {mi.I:.3f}  (z = {mi.z_sim:.2f}, p = {mi.p_sim:.3f})")
    return res


# ----------------------------------------------------------------------------- training
def xy_matrix(df: pd.DataFrame, fcols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    X = df.reindex(columns=fcols).astype("float32")
    return X, df["unit_tl_m2"].to_numpy(dtype=float)


def value_class(ratio: np.ndarray, band: float) -> np.ndarray:
    return np.where(ratio < 1 - band, "underpriced", np.where(ratio > 1 + band, "overpriced", "fair"))


def reference_values(cfg: dict, df: pd.DataFrame) -> dict:
    ref = dict(cfg["reference_parcel"])
    ref["m2"] = ref.get("m2") or float(df["m2"].median())
    ref["emsal"] = ref.get("emsal") if ref.get("emsal") is not None else (
        float(df["kaks_emsal"].median()) if df["kaks_emsal"].notna().any() else np.nan)
    ref["gabari"] = ref.get("gabari") if ref.get("gabari") is not None else (
        float(df["gabari"].median()) if df["gabari"].notna().any() else np.nan)
    return ref


def train_models(cfg: dict, df: pd.DataFrame | None = None, fast: bool = False, log=log_default,
                 notes: str = "initial training") -> dict:
    """Step 4: tune + compare RF / XGBoost / LightGBM with spatial block CV, SHAP, save best."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = paths(cfg)
    mc = cfg["modeling"]
    df = load_public_dataset(cfg) if df is None else df
    engine = FeatureEngine(cfg)
    fcols = feature_columns(engine)
    X, y = xy_matrix(df, fcols)
    groups = M.spatial_blocks(df["x"], df["y"], mc["block_size_m"])
    log(f"Training on {len(df)} listings, {len(fcols)} features, {len(np.unique(groups))} spatial blocks "
        f"of {mc['block_size_m']} m, {mc['n_folds']}-fold GroupKFold")
    res = M.tune_and_compare(X, y, groups, cfg, fast=fast, log=log)
    res["tuning"].to_csv(P.outputs / "hyperparameter_tuning.csv", index=False)
    comp = res["comparison"]
    comp.to_csv(P.outputs / "model_comparison.csv", index=False)
    md = comp[["model", "r2", "rmse", "mae", "mape", "r2_log", "r2_fold_std", "best_params"]].copy()
    (P.outputs / "model_comparison.md").write_text(md.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")

    win = res["winner"]
    best = res["best"][win]
    model = M.fit_final(win, best["params"], X, y, mc["log_target"], mc["random_state"])
    bundle = {"model": model, "model_name": win, "params": best["params"], "feature_columns": fcols,
              "log_target": mc["log_target"], "metrics": best["metrics"], "n_samples": int(len(df)),
              "reference": reference_values(cfg, df)}
    version = M.save_bundle(cfg, bundle, notes=notes)
    bundle["version"] = version
    log(f"Best model: {win}  R2={best['metrics']['r2']:.3f}  RMSE={best['metrics']['rmse']:.1f} TL/m2 -> {version}")

    # listing valuations from honest out-of-fold predictions
    val = df[["pid", "latitude", "longitude", "imar_durumu", "m2", "fiyat_tl", "kaks_emsal", "unit_tl_m2"]].copy()
    val["pred_tl_m2"] = best["oof"]
    val["ratio"] = val["unit_tl_m2"] / val["pred_tl_m2"]
    val["value_class"] = value_class(val["ratio"].to_numpy(), mc["fair_band"])
    val["pred_price_tl"] = val["pred_tl_m2"] * val["m2"]
    val.to_csv(P.public / "listing_valuations.csv", index=False)

    # figures: observed vs predicted for every model
    fig, axes = plt.subplots(1, len(res["best"]), figsize=(4.5 * len(res["best"]), 4.3))
    axes = np.atleast_1d(axes)
    for ax, (name, b) in zip(axes, res["best"].items()):
        ax.scatter(y, b["oof"], s=10, alpha=0.6)
        lim = [min(y.min(), b["oof"].min()), max(y.max(), b["oof"].max())]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{name}\nR2={b['metrics']['r2']:.3f}  RMSE={b['metrics']['rmse']:.0f}")
        ax.set_xlabel("observed TL/m2")
        ax.set_ylabel("predicted TL/m2 (spatial CV)")
    fig.tight_layout()
    fig.savefig(P.figures / "observed_vs_predicted.png", dpi=150)
    plt.close(fig)
    try:
        imp = M.shap_analysis(bundle, X, P.figures)
        log("SHAP top features: " + ", ".join(imp["feature"].head(6)))
    except Exception as e:  # SHAP should never block the pipeline
        warnings.warn(f"SHAP failed: {e}")
    return {"bundle": bundle, **res}


# ----------------------------------------------------------------------------- grid / maps
def grid_cache_path(cfg) -> Path:
    return paths(cfg).processed / "grid_features.parquet"


def build_grid(cfg: dict, engine: FeatureEngine | None = None, overwrite: bool = False, log=log_default) -> pd.DataFrame:
    """Regular grid (cfg.grid.resolution_m) inside the study area with all environmental features."""
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin

    P = paths(cfg)
    cache = grid_cache_path(cfg)
    meta_p = P.processed / "grid_meta.json"
    if cache.exists() and meta_p.exists() and not overwrite:
        return pd.read_parquet(cache)
    engine = engine or FeatureEngine(cfg)
    res = float(cfg["grid"]["resolution_m"])
    sa = study_area(cfg)
    minx, miny, maxx, maxy = sa.total_bounds
    minx, miny = np.floor(minx / res) * res, np.floor(miny / res) * res
    maxx, maxy = np.ceil(maxx / res) * res, np.ceil(maxy / res) * res
    w, h = int(round((maxx - minx) / res)), int(round((maxy - miny) / res))
    transform = from_origin(minx, maxy, res, res)
    inside = geometry_mask(sa.geometry, out_shape=(h, w), transform=transform, invert=True)
    rows, cols = np.nonzero(inside)
    xs = minx + (cols + 0.5) * res
    ys = maxy - (rows + 0.5) * res
    log(f"Grid {w} x {h} at {res:.0f} m -> {len(xs):,} cells inside the study area; computing features ...")
    env = engine.compute_xy(xs, ys)
    lon, lat = engine.xy_to_lonlat(xs, ys)
    g = pd.concat([pd.DataFrame({"row": rows.astype("int32"), "col": cols.astype("int32"),
                                 "x": xs.astype("float32"), "y": ys.astype("float32"),
                                 "lon": lon.astype("float32"), "lat": lat.astype("float32")}), env], axis=1)
    g.to_parquet(cache, index=False)
    meta_p.write_text(json.dumps({"width": w, "height": h, "res": res, "minx": minx, "maxy": maxy,
                                  "crs": cfg["crs"]}), encoding="utf-8")
    return g


def grid_meta(cfg) -> dict:
    return json.loads((paths(cfg).processed / "grid_meta.json").read_text(encoding="utf-8"))


def ad_frame(n: int, ref: dict) -> pd.DataFrame:
    base = pd.DataFrame({"m2": [ref["m2"]] * n, "kaks_emsal": [ref.get("emsal")] * n,
                         "gabari": [ref.get("gabari")] * n, "imar_durumu": [ref.get("imar_durumu", "konut")] * n,
                         "tapu_durumu": [ref.get("tapu_durumu", "mustakil")] * n,
                         "kimden": [ref.get("kimden", "emlak")] * n})
    return encode_ad_features(base)


def predict_points(bundle: dict, env: pd.DataFrame, ref: dict) -> np.ndarray:
    X = pd.concat([ad_frame(len(env), ref).reset_index(drop=True), env.reset_index(drop=True)], axis=1)
    return M.predict(bundle, X.astype("float32"))


def to_grid_array(cfg: dict, grid: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    m = grid_meta(cfg)
    arr = np.full((m["height"], m["width"]), np.nan, dtype="float32")
    arr[grid["row"].to_numpy(), grid["col"].to_numpy()] = values
    return arr


def write_grid_tif(cfg: dict, arr: np.ndarray, path: Path) -> None:
    import rasterio
    from rasterio.transform import from_origin
    m = grid_meta(cfg)
    with rasterio.open(path, "w", driver="GTiff", width=m["width"], height=m["height"], count=1,
                       dtype="float32", crs=m["crs"], transform=from_origin(m["minx"], m["maxy"], m["res"], m["res"]),
                       nodata=np.nan, compress="deflate") as ds:
        ds.write(arr, 1)


def predict_grid(cfg: dict, bundle: dict | None = None, ref: dict | None = None, log=log_default,
                 write: bool = True) -> pd.DataFrame:
    """Step 5: land-value map (TL/m2) and price index (median = 100) for the whole study area."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = paths(cfg)
    bundle = bundle or M.load_bundle(cfg)
    if bundle is None:
        raise RuntimeError("No trained model - run scripts/04_train_models.py first")
    ref = ref or bundle["reference"]
    grid = build_grid(cfg, log=log)
    pred = predict_points(bundle, grid[FeatureEngine(cfg).names], ref)
    out = grid[["row", "col", "x", "y", "lon", "lat"]].copy()
    out["pred_tl_m2"] = pred.astype("float32")
    out["price_index"] = (100 * pred / np.nanmedian(pred)).astype("float32")
    if not write:
        return out
    write_grid_tif(cfg, to_grid_array(cfg, grid, out["pred_tl_m2"].to_numpy()), P.outputs / "pred_tl_m2.tif")
    write_grid_tif(cfg, to_grid_array(cfg, grid, out["price_index"].to_numpy()), P.outputs / "price_index.tif")
    out.to_parquet(P.outputs / "grid_predictions.parquet", index=False)
    meta = {"model_version": bundle["version"], "model_name": bundle["model_name"],
            "created": datetime.now().isoformat(timespec="seconds"), "reference_parcel": ref,
            "median_tl_m2": float(np.nanmedian(pred)), "resolution_m": cfg["grid"]["resolution_m"],
            "n_cells": int(len(out))}
    (P.outputs / "grid_predictions.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    mahalle_index(cfg, out)

    arr = to_grid_array(cfg, grid, out["price_index"].to_numpy())
    m = grid_meta(cfg)
    ext = [m["minx"], m["minx"] + m["width"] * m["res"], m["maxy"] - m["height"] * m["res"], m["maxy"]]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    im = axes[0].imshow(to_grid_array(cfg, grid, pred), extent=ext, cmap="YlOrRd")
    fig.colorbar(im, ax=axes[0], label="predicted TL/m2")
    axes[0].set_title(f"Predicted land value (TL/m2), {bundle['model_name']} {bundle['version']}")
    im = axes[1].imshow(arr, extent=ext, cmap="RdYlBu_r", vmin=0, vmax=max(200, float(np.nanpercentile(arr, 98))))
    fig.colorbar(im, ax=axes[1], label="price index (study-area median = 100)")
    axes[1].set_title("Land price index")
    for ax in axes:
        study_area(cfg).boundary.plot(ax=ax, color="k", linewidth=0.6)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(P.figures / "land_value_maps.png", dpi=150)
    plt.close(fig)
    log(f"Grid predicted: {len(out):,} cells, median {np.nanmedian(pred):,.0f} TL/m2 -> outputs/pred_tl_m2.tif, price_index.tif")
    return out


def mahalle_index(cfg: dict, grid_pred: pd.DataFrame) -> pd.DataFrame | None:
    from .features import load_vector_layer
    mh = load_vector_layer(cfg, "mahalle")
    if mh is None or mh.empty or "name" not in mh.columns:
        return None
    mh = mh[mh.geom_type.isin(["Polygon", "MultiPolygon"])][["name", "geometry"]]
    pts = gpd.GeoDataFrame(grid_pred[["pred_tl_m2"]], geometry=gpd.points_from_xy(grid_pred["x"], grid_pred["y"]),
                           crs=cfg["crs"])
    j = gpd.sjoin(pts, mh, predicate="within")
    agg = j.groupby("name")["pred_tl_m2"].median().rename("median_pred_tl_m2").reset_index()
    agg["price_index"] = 100 * agg["median_pred_tl_m2"] / np.nanmedian(grid_pred["pred_tl_m2"])
    out = mh.merge(agg, on="name")
    out.to_file(paths(cfg).outputs / "mahalle_price_index.gpkg", driver="GPKG")
    agg.sort_values("price_index", ascending=False).to_csv(paths(cfg).outputs / "mahalle_price_index.csv", index=False)
    return agg


# ----------------------------------------------------------------------------- retraining from the app
def accepted_uploads_path(cfg) -> Path:
    return paths(cfg).uploads / "accepted_listings.csv"


def add_uploaded_listings(cfg: dict, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate an uploaded listing file and append the valid rows to uploads/accepted_listings.csv."""
    clean, errors = clean_listings(raw, cfg["study_area"]["bbox"])
    if len(clean):
        keep = clean.drop(columns=[c for c in PRIVATE_COLUMNS if c in clean.columns])
        keep["uploaded_at"] = datetime.now().isoformat(timespec="seconds")
        p = accepted_uploads_path(cfg)
        if p.exists():
            keep = pd.concat([pd.read_csv(p), keep], ignore_index=True)
        keep.to_csv(p, index=False)
    return clean, errors


def training_frame(cfg: dict, engine: FeatureEngine) -> pd.DataFrame:
    """Base public dataset + accepted uploads, with all features recomputed from the current layers."""
    base = load_public_dataset(cfg)
    base = base[[c for c in PUBLIC_LISTING_COLS if c in base.columns]]
    up_p = accepted_uploads_path(cfg)
    if up_p.exists():
        up = pd.read_csv(up_p)
        up = up[[c for c in PUBLIC_LISTING_COLS if c in up.columns]]
        base = pd.concat([base, up], ignore_index=True)
    df = add_features(base, engine)
    df.insert(0, "pid", np.arange(1, len(df) + 1))
    return df


def retrain(cfg: dict, log=log_default) -> dict:
    """Retrain the current model type with its tuned parameters on base + uploaded data,
    evaluate with the same spatial CV, save a new version and re-predict the grid."""
    mc = cfg["modeling"]
    prev = M.load_bundle(cfg)
    engine = FeatureEngine(cfg)
    df = training_frame(cfg, engine)
    fcols = feature_columns(engine)
    X, y = xy_matrix(df, fcols)
    groups = M.spatial_blocks(df["x"], df["y"], mc["block_size_m"])
    name = prev["model_name"] if prev else "LightGBM"
    params = prev["params"] if prev else M.expand_grid(M.PARAM_GRIDS[name])[0]
    met, oof = M.spatial_cv(name, params, X, y, groups, mc["n_folds"], mc["log_target"], mc["random_state"])
    model = M.fit_final(name, params, X, y, mc["log_target"], mc["random_state"])
    bundle = {"model": model, "model_name": name, "params": params, "feature_columns": fcols,
              "log_target": mc["log_target"], "metrics": met, "n_samples": int(len(df)),
              "reference": reference_values(cfg, df)}
    version = M.save_bundle(cfg, bundle, notes=f"retrained in app with {len(df)} listings")
    bundle["version"] = version
    val = df[["pid", "latitude", "longitude", "imar_durumu", "m2", "fiyat_tl", "kaks_emsal", "unit_tl_m2"]].copy()
    val["pred_tl_m2"] = oof
    val["ratio"] = val["unit_tl_m2"] / val["pred_tl_m2"]
    val["value_class"] = value_class(val["ratio"].to_numpy(), mc["fair_band"])
    val["pred_price_tl"] = val["pred_tl_m2"] * val["m2"]
    val.to_csv(paths(cfg).public / "listing_valuations.csv", index=False)
    build_grid(cfg, engine, overwrite=True, log=log)
    grid = predict_grid(cfg, bundle, log=log)
    log(f"Retrained {name} -> {version}: R2 {met['r2']:.3f}, RMSE {met['rmse']:.1f}")
    return {"previous": prev, "new": bundle, "grid": grid, "n": len(df)}
