"""Web GIS decision-support application - CME434 Final Project (Karabük University).

Run locally:   streamlit run app/streamlit_app.py
Everything (model, data, feature layers, retraining, prediction, map generation) runs on this
backend. No Google Earth Engine / Google Maps / other external data APIs are called.
The online basemap is optional and can be switched off in the sidebar.
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import folium  # noqa: E402
import geopandas as gpd  # noqa: E402
from branca.colormap import LinearColormap, StepColormap  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from landval import modeling as M  # noqa: E402
from landval import pipeline as PL  # noqa: E402
from landval.config import load_config, members_line, paths  # noqa: E402
from landval.features import FeatureEngine, load_vector_layer, study_area  # noqa: E402
from landval.schema import (IMAR_CATEGORIES, LISTING_COLUMNS, TAPU_CATEGORIES,  # noqa: E402
                            template_frame)

st.set_page_config(page_title="Land Value DSS - CME434", page_icon="🗺️", layout="wide")

INDEX_BINS = [0, 60, 80, 100, 120, 150, 200, 1e9]
INDEX_LABELS = ["< 60", "60-80", "80-100", "100-120", "120-150", "150-200", "> 200"]
INDEX_COLORS = ["#2c7bb6", "#74add1", "#c6dbef", "#fee090", "#fdae61", "#f46d43", "#a50026"]
CLASS_COLORS = {"underpriced": "#1a9850", "fair": "#4575b4", "overpriced": "#d73027"}
IMAR_LABELS = {"konut": "Konut", "ticari": "Ticari", "ticari_konut": "Ticari + Konut", "villa": "Villa",
               "sanayi": "Sanayi / Depo", "turizm": "Turizm", "tarla": "Tarla", "bag_bahce": "Bağ & Bahçe",
               "diger": "Diğer"}
TAPU_LABELS = {"mustakil": "Müstakil parsel", "hisseli": "Hisseli tapu", "kat_irtifaki": "Kat irtifakı / mülkiyeti",
               "diger": "Diğer"}


# ============================================================================ cached resources
@st.cache_resource
def get_cfg():
    return load_config()


cfg = get_cfg()
P = paths(cfg)


@st.cache_resource
def get_engine():
    return FeatureEngine(cfg)


@st.cache_resource
def get_bundle(version: str | None):
    return M.load_bundle(cfg, version)


@st.cache_resource
def get_boundary():
    return study_area(cfg).to_crs("EPSG:4326")


@st.cache_resource(show_spinner="Building the prediction grid (first start only, ~2 min) ...")
def get_grid(_stamp: float):
    return PL.build_grid(cfg, get_engine(), log=lambda *_: None)


def grid_stamp() -> float:
    p = PL.grid_cache_path(cfg)
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data
def load_listings(_stamp: float) -> pd.DataFrame:
    df = PL.load_public_dataset(cfg)
    vp = P.public / "listing_valuations.csv"
    if vp.exists():
        v = pd.read_csv(vp)[["pid", "pred_tl_m2", "ratio", "value_class", "pred_price_tl"]]
        df = df.merge(v, on="pid", how="left")
    return df


def listings_stamp() -> float:
    ps = [P.public / "listing_valuations.csv", P.public / "regression_dataset_public.csv"]
    return sum(p.stat().st_mtime for p in ps if p.exists())


@st.cache_data(show_spinner="Predicting the land value surface ...")
def grid_prediction(version: str, ref_key: str, _grid_stamp: float) -> np.ndarray:
    ref = json.loads(ref_key)
    grid = get_grid(_grid_stamp)
    return PL.predict_points(get_bundle(version), grid[get_engine().names], ref).astype("float32")


def ref_key(ref: dict) -> str:
    return json.dumps({k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in ref.items()}, sort_keys=True)


# ============================================================================ helpers: maps
@st.cache_data(show_spinner=False)
def raster_overlay(key: str, _values: np.ndarray, _grid_stamp: float, mode: str, vmin: float, vmax: float):
    """Grid values -> reprojected RGBA image + lat/lon bounds for folium.ImageOverlay."""
    import matplotlib
    from matplotlib import colors as mcolors
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    grid = get_grid(_grid_stamp)
    meta = PL.grid_meta(cfg)
    arr = PL.to_grid_array(cfg, grid, _values)
    src_t = from_origin(meta["minx"], meta["maxy"], meta["res"], meta["res"])
    h, w = arr.shape
    left, top = meta["minx"], meta["maxy"]
    right, bottom = left + w * meta["res"], top - h * meta["res"]
    scale = max(1.0, max(w, h) / 900)
    dt, dw, dh = calculate_default_transform(meta["crs"], "EPSG:4326", w, h, left, bottom, right, top,
                                             dst_width=int(w / scale), dst_height=int(h / scale))
    dst = np.full((dh, dw), np.nan, dtype="float32")
    reproject(arr, dst, src_transform=src_t, src_crs=meta["crs"], dst_transform=dt, dst_crs="EPSG:4326",
              resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    if mode == "index":
        cmap = mcolors.ListedColormap(INDEX_COLORS)
        norm = mcolors.BoundaryNorm(INDEX_BINS, cmap.N)
    elif mode == "diff":
        cmap = matplotlib.colormaps["RdBu_r"]
        norm = mcolors.TwoSlopeNorm(vmin=min(vmin, -1e-6), vcenter=0, vmax=max(vmax, 1e-6))
    else:
        cmap = matplotlib.colormaps["YlOrRd"]
        norm = mcolors.Normalize(vmin, vmax)
    rgba = (cmap(norm(np.nan_to_num(dst, nan=vmin))) * 255).astype("uint8")
    rgba[..., 3] = np.where(np.isnan(dst), 0, 200)
    lat_top, lon_left = dt.f, dt.c
    lon_right, lat_bottom = lon_left + dw * dt.a, lat_top + dh * dt.e
    return rgba, [[lat_bottom, lon_left], [lat_top, lon_right]]


def carto_api_key() -> str | None:
    """CARTO basemap key from env var CARTO_API_KEY or .streamlit/secrets.toml (never committed)."""
    key = os.environ.get("CARTO_API_KEY")
    if not key:
        try:
            key = st.secrets.get("CARTO_API_KEY")
        except Exception:   # no secrets.toml present
            key = None
    return key or None


def base_map(height_zoom: int = 11) -> folium.Map:
    b = get_boundary()
    c = b.geometry.iloc[0].centroid
    use_basemap = st.session_state.get("basemap", True)
    m = folium.Map(location=[c.y, c.x], zoom_start=height_zoom, tiles=None, control_scale=True)
    if use_basemap:
        key = carto_api_key()
        if key:   # CARTO Positron: light basemap with Latin-script labels
            folium.TileLayer(
                tiles=f"https://{{s}}.basemaps.cartocdn.com/light_all/{{z}}/{{x}}/{{y}}{{r}}.png?key={key}",
                attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors '
                     '&copy; <a href="https://carto.com/attributions">CARTO</a>',
                name="CARTO Positron", subdomains="abcd", max_zoom=20).add_to(m)
        else:     # no key configured -> keyless OpenStreetMap tiles
            folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.GeoJson(b.__geo_interface__, name="Study area",
                   style_function=lambda _: {"color": "#222", "weight": 2, "fill": False}).add_to(m)
    return m


def add_overlay(m, values, mode, name, key, vmin=None, vmax=None, caption=""):
    v = values[np.isfinite(values)]
    if v.size == 0:
        return
    if vmin is None:
        vmin = float(np.percentile(v, 2))
    if vmax is None:
        vmax = float(np.percentile(v, 98))
    rgba, bounds = raster_overlay(key, values, grid_stamp(), mode, vmin, vmax)
    folium.raster_layers.ImageOverlay(rgba, bounds=bounds, name=name, mercator_project=True, opacity=0.75).add_to(m)
    if mode == "index":
        StepColormap(INDEX_COLORS, index=[0, 60, 80, 100, 120, 150, 200, 250], vmin=0, vmax=250,
                     caption=caption or "Land price index (study-area median = 100)").add_to(m)
    elif mode == "diff":
        LinearColormap(["#2166ac", "#f7f7f7", "#b2182b"], vmin=min(vmin, 0), vmax=max(vmax, 0),
                       caption=caption).add_to(m)
    else:
        LinearColormap(["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"], vmin=vmin, vmax=vmax,
                       caption=caption or "Predicted land value (TL/m²)").add_to(m)


def add_listings(m, df: pd.DataFrame, name="Listings", radius=5):
    fg = folium.FeatureGroup(name=name)
    for r in df.itertuples():
        cls = getattr(r, "value_class", None)
        color = CLASS_COLORS.get(cls, "#555")
        pred = getattr(r, "pred_tl_m2", np.nan)
        html = (f"<b>Listing #{r.pid}</b><br>İmar: {IMAR_LABELS.get(r.imar_durumu, r.imar_durumu)}<br>"
                f"Area: {r.m2:,.0f} m²<br>Asking: {r.fiyat_tl:,.0f} TL<br>Asking: {r.unit_tl_m2:,.0f} TL/m²<br>"
                + (f"Predicted: {pred:,.0f} TL/m²<br>Class: <b style='color:{color}'>{cls}</b><br>"
                   if pd.notna(pred) else "")
                + f"Date: {getattr(r, 'ilan_tarihi', '')}")
        folium.CircleMarker([r.latitude, r.longitude], radius=radius, color="#222", weight=0.6, fill=True,
                            fill_color=color, fill_opacity=0.9, popup=folium.Popup(html, max_width=260),
                            tooltip=f"#{r.pid}: {r.unit_tl_m2:,.0f} TL/m²").add_to(fg)
    fg.add_to(m)


def show_map(m, key, height=560):
    folium.LayerControl(collapsed=True).add_to(m)
    return st_folium(m, height=height, use_container_width=True, returned_objects=["last_clicked"], key=key)


def classify(ratio: float, band: float) -> str:
    return "underpriced" if ratio < 1 - band else ("overpriced" if ratio > 1 + band else "fair")


# ============================================================================ header / footer
def header(bundle):
    pr = cfg["project"]
    st.markdown(
        f"""<div style="padding:10px 16px;border-radius:10px;background:linear-gradient(90deg,#0b3c5d,#328cc1);color:white">
        <div style="font-size:1.35rem;font-weight:700">{pr['title']}</div>
        <div style="font-size:0.95rem">Study area: <b>{cfg['study_area']['name']}</b> &nbsp;|&nbsp; {pr['course']}</div>
        <div style="font-size:0.95rem">Group members: <b>{members_line(cfg)}</b></div>
        <div style="font-size:0.95rem">Supervisor: <b>{pr['supervisor']}</b></div>
        </div>""", unsafe_allow_html=True)
    if P.is_demo:
        st.error("DEMO DATA - the listings and layers shown are SYNTHETIC (generated for testing). "
                 "Replace them with the real collected data before submission.")
    cols = st.columns([3, 2])
    cols[0].caption("⚠️ Results are guidance only and are **not an official appraisal** by a licensed "
                    "valuation expert (SPK lisanslı değerleme uzmanı).")
    if bundle:
        cols[1].caption(f"Model: **{bundle['model_name']} {bundle['version']}** trained {bundle['created'][:16]} "
                        f"on {bundle['n_samples']} listings · spatial-CV R² {bundle['metrics']['r2']:.2f}, "
                        f"RMSE {bundle['metrics']['rmse']:,.0f} TL/m²")


def footer():
    pr = cfg["project"]
    links = " · ".join(x for x in [
        f"[GitHub]({pr['github_url']})" if pr.get("github_url") else "",
        f"DOI: [{pr['zenodo_doi']}](https://doi.org/{pr['zenodo_doi']})" if pr.get("zenodo_doi") else ""] if x)
    st.divider()
    st.caption(f"{pr['title']} — {members_line(cfg)} — Supervisor: {pr['supervisor']} — {pr['course']}. "
               f"{links}  Data: listings collected manually; OpenStreetMap © contributors (ODbL); "
               f"{'basemap © CARTO (Positron); ' if carto_api_key() else ''}Copernicus Sentinel-2, Copernicus DEM, ESA WorldCover, VIIRS, GHSL (via GEE, stored locally).")


# ============================================================================ sidebar
PAGES = ["🗺️ Value map", "⚖️ Fair-price check", "🔎 Search by budget", "🧭 Filter & visualise",
         "🧪 Scenarios", "📈 Price index map", "⬆️ Upload data", "🔁 Update model", "⬇️ Download",
         "ℹ️ About & model"]
with st.sidebar:
    st.markdown(f"### {cfg['project']['short_title']}")
    page = st.radio("Page", PAGES, label_visibility="collapsed")
    st.checkbox("Online basemap (optional)", value=True, key="basemap",
                help="The system works without it - all data and processing are local.")
    st.caption(f"{members_line(cfg)}  \nSupervisor: {cfg['project']['supervisor']}")

reg = M.load_registry(cfg)
bundle = get_bundle(reg["current"]) if reg["current"] else None
header(bundle)

if bundle is None or not (P.public / "regression_dataset_public.csv").exists():
    st.warning("No trained model / dataset yet. Run the pipeline first:\n\n"
               "```\npython scripts/run_pipeline.py\n```\n(or `--demo --fast` to try the system with synthetic data)")
    footer()
    st.stop()

engine = get_engine()
listings = load_listings(listings_stamp())
band = cfg["modeling"]["fair_band"]
REF = bundle["reference"]


def parcel_form(prefix: str, defaults: dict | None = None, with_price: bool = False) -> dict:
    d = {**REF, **(defaults or {})}
    c = st.columns(3)
    imar = c[0].selectbox("İmar durumu", IMAR_CATEGORIES, index=IMAR_CATEGORIES.index(d.get("imar_durumu", "konut")),
                          format_func=lambda k: IMAR_LABELS[k], key=f"{prefix}_imar")
    m2 = c[1].number_input("Area (m²)", min_value=10.0, value=float(d["m2"]), step=50.0, key=f"{prefix}_m2")
    em = d.get("emsal")
    emsal = c[2].number_input("Emsal (KAKS)", min_value=0.0, max_value=10.0,
                              value=float(em) if em is not None and not pd.isna(em) else 0.3, step=0.05,
                              key=f"{prefix}_emsal")
    c = st.columns(3)
    gb = d.get("gabari")
    gabari = c[0].number_input("Gabari (m)", min_value=0.0, max_value=200.0,
                               value=float(gb) if gb is not None and not pd.isna(gb) else 6.5, step=0.5,
                               key=f"{prefix}_gabari")
    tapu = c[1].selectbox("Tapu durumu", TAPU_CATEGORIES,
                          index=TAPU_CATEGORIES.index(d.get("tapu_durumu", "mustakil")),
                          format_func=lambda k: TAPU_LABELS[k], key=f"{prefix}_tapu")
    kimden = c[2].selectbox("Seller", ["emlak", "sahibinden"], index=0 if d.get("kimden", "emlak") == "emlak" else 1,
                            format_func=lambda k: "Agency / company" if k == "emlak" else "Owner (sahibinden)",
                            key=f"{prefix}_kimden")
    out = {"imar_durumu": imar, "m2": m2, "emsal": emsal, "gabari": gabari, "tapu_durumu": tapu, "kimden": kimden}
    if with_price:
        out["asking"] = st.number_input("Asking price (TL)", min_value=0.0, value=float(d.get("asking", 0.0)),
                                        step=50_000.0, key=f"{prefix}_ask")
    return out


def predict_at(lon: float, lat: float, ref: dict) -> tuple[float, pd.DataFrame]:
    env = engine.compute_lonlat([lon], [lat])
    return float(PL.predict_points(bundle, env, ref)[0]), env


def inside_study_area(lon, lat) -> bool:
    from shapely.geometry import Point
    return bool(get_boundary().geometry.iloc[0].contains(Point(lon, lat)))


grid = get_grid(grid_stamp())
base_pred = grid_prediction(bundle["version"], ref_key(REF), grid_stamp())
median_pred = float(np.nanmedian(base_pred))

# ============================================================================ pages
if page == PAGES[0]:  # ---------------------------------------------------------------- Value map
    st.subheader("Land value map - click anywhere to get a valuation")
    with st.expander("Parcel attributes used for the valuation (defaults = typical parcel)", expanded=False):
        ref = parcel_form("vm")
        map_for_custom = st.checkbox("Also recompute the map surface for these attributes", value=False)
    layer = st.radio("Map layer", ["Predicted TL/m²", "Price index"], horizontal=True)
    pred = grid_prediction(bundle["version"], ref_key(ref), grid_stamp()) if map_for_custom else base_pred
    m = base_map()
    if layer == "Price index":
        add_overlay(m, 100 * pred / median_pred, "index", "Price index", f"idx-{bundle['version']}-{map_for_custom}")
    else:
        add_overlay(m, pred, "value", "Predicted TL/m²", f"val-{bundle['version']}-{map_for_custom}-{ref_key(ref)}")
    add_listings(m, listings)
    left, right = st.columns([3, 1.3])
    with left:
        out = show_map(m, "valuemap")
    with right:
        st.markdown("**Valuation at the clicked point**")
        click = (out or {}).get("last_clicked")
        if click:
            lat, lon = click["lat"], click["lng"]
            if not inside_study_area(lon, lat):
                st.warning("This point is outside the study area - the prediction is an extrapolation.")
            v, env = predict_at(lon, lat, ref)
            st.metric("Predicted value", f"{v:,.0f} TL/m²")
            st.metric("Price index", f"{100 * v / median_pred:,.0f}", help="study-area median = 100")
            st.metric(f"Total for {ref['m2']:,.0f} m²", f"{v * ref['m2']:,.0f} TL")
            st.caption(f"lat {lat:.5f}, lon {lon:.5f}")
            with st.expander("Location features"):
                st.dataframe(env.T.rename(columns={0: "value"}).style.format("{:,.3f}"), use_container_width=True)
        else:
            st.info("Click on the map to value any location, or select a listing below.")
        pid = st.selectbox("…or select a listing", [None] + listings["pid"].tolist(),
                           format_func=lambda p: "-" if p is None else f"Listing #{p}")
        if pid:
            r = listings.set_index("pid").loc[pid]
            st.markdown(f"**Listing #{pid}** - {IMAR_LABELS.get(r.imar_durumu, r.imar_durumu)}, {r.m2:,.0f} m²")
            st.metric("Asking", f"{r.unit_tl_m2:,.0f} TL/m²", f"{(r.ratio - 1) * 100:+.0f}% vs predicted"
                      if pd.notna(r.get("ratio")) else None, delta_color="inverse")
            st.metric("Predicted (spatial CV)", f"{r.pred_tl_m2:,.0f} TL/m²")
            st.markdown(f"Class: **:{'green' if r.value_class == 'underpriced' else 'red' if r.value_class == 'overpriced' else 'blue'}[{r.value_class}]**")
            st.caption(f"Asking price {r.fiyat_tl:,.0f} TL · emsal {r.kaks_emsal} · date {r.ilan_tarihi}")

elif page == PAGES[1]:  # -------------------------------------------------------------- Fair price
    st.subheader("Fair-price check for buyers")
    band = st.slider("Fair band (±%)", 5, 30, int(band * 100), 1) / 100
    mode = st.radio("Parcel", ["Select a collected listing", "Enter a new parcel"], horizontal=True)
    if mode.startswith("Select"):
        pid = st.selectbox("Listing", listings["pid"].tolist(), format_func=lambda p: f"Listing #{p}")
        r = listings.set_index("pid").loc[pid]
        ref = {"imar_durumu": r.imar_durumu, "m2": r.m2, "emsal": r.kaks_emsal, "gabari": r.gabari,
               "tapu_durumu": r.tapu_durumu, "kimden": r.kimden}
        lat, lon, asking = r.latitude, r.longitude, r.fiyat_tl
        pred = float(r.pred_tl_m2) if pd.notna(r.get("pred_tl_m2")) else predict_at(lon, lat, ref)[0]
        st.caption("For collected listings the prediction comes from spatial cross-validation "
                   "(the model did not see this listing's price).")
    else:
        st.markdown("Click the map to set the location (or type the coordinates).")
        m = base_map(12)
        add_overlay(m, 100 * base_pred / median_pred, "index", "Price index", f"idx-{bundle['version']}")
        cl = st.session_state.get("fp_click")
        if cl:
            folium.Marker([cl[0], cl[1]], icon=folium.Icon(color="red")).add_to(m)
        out = show_map(m, "fpmap", height=420)
        if out and out.get("last_clicked"):
            new = (out["last_clicked"]["lat"], out["last_clicked"]["lng"])
            if new != cl:
                st.session_state["fp_click"] = new
                st.rerun()
        c = st.columns(2)
        lat = c[0].number_input("Latitude", value=float((cl or (np.nan, np.nan))[0]) if cl else 40.75, format="%.6f")
        lon = c[1].number_input("Longitude", value=float((cl or (np.nan, np.nan))[1]) if cl else 30.02, format="%.6f")
        ref = parcel_form("fp", {"asking": 0.0}, with_price=True)
        asking = ref.pop("asking")
        pred = predict_at(lon, lat, ref)[0]
        if not inside_study_area(lon, lat):
            st.warning("Location outside the study area - the prediction is an extrapolation.")
    if asking and asking > 0:
        unit_ask = asking / ref["m2"]
        ratio = unit_ask / pred
        cls = classify(ratio, band)
        c = st.columns(4)
        c[0].metric("Asking", f"{unit_ask:,.0f} TL/m²")
        c[1].metric("Predicted fair value", f"{pred:,.0f} TL/m²")
        c[2].metric("Predicted price", f"{pred * ref['m2']:,.0f} TL")
        c[3].metric("Asking vs predicted", f"{(ratio - 1) * 100:+.1f}%")
        color = {"underpriced": "green", "fair": "blue", "overpriced": "red"}[cls]
        st.markdown(f"### Verdict: :{color}[{cls.upper()}]")
        st.caption(f"underpriced < {-band * 100:.0f}% ≤ fair ≤ +{band * 100:.0f}% < overpriced. "
                   f"Model RMSE (spatial CV) is {bundle['metrics']['rmse']:,.0f} TL/m² - treat borderline cases with care.")
    else:
        st.metric("Predicted fair value", f"{pred:,.0f} TL/m²  ·  {pred * ref['m2']:,.0f} TL")
        st.info("Enter the asking price to get the underpriced / fair / overpriced verdict.")

elif page == PAGES[2]:  # -------------------------------------------------------------- Budget search
    st.subheader("Search listings by budget, area and imar durumu")
    c = st.columns(4)
    budget = c[0].number_input("Max budget (TL)", min_value=0.0, value=float(listings["fiyat_tl"].median() * 1.5),
                               step=100_000.0)
    amin, amax = float(listings["m2"].min()), float(listings["m2"].max())
    area = c[1].slider("Area (m²)", amin, amax, (amin, amax))
    imar = c[2].multiselect("İmar durumu", sorted(listings["imar_durumu"].unique()),
                            default=sorted(listings["imar_durumu"].unique()), format_func=lambda k: IMAR_LABELS.get(k, k))
    topn = c[3].number_input("Show best N", 1, 100, 10)
    res = listings[(listings["fiyat_tl"] <= budget) & listings["m2"].between(*area) & listings["imar_durumu"].isin(imar)]
    res = res.sort_values("ratio").head(int(topn))
    st.markdown(f"**{len(res)}** best-value listings (lowest asking / predicted ratio first)")
    m = base_map()
    add_listings(m, listings, "All listings", radius=3)
    fg = folium.FeatureGroup(name="Best value")
    for i, r in enumerate(res.itertuples(), 1):
        folium.Marker([r.latitude, r.longitude], tooltip=f"#{i}: listing {r.pid}, {(r.ratio - 1) * 100:+.0f}%",
                      icon=folium.DivIcon(html=f"<div style='background:#1a9850;color:white;border-radius:50%;"
                                               f"width:22px;height:22px;text-align:center;font-weight:700'>{i}</div>")
                      ).add_to(fg)
    fg.add_to(m)
    show_map(m, "budgetmap", 480)
    st.dataframe(res[["pid", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "pred_tl_m2", "ratio", "value_class"]]
                 .rename(columns={"ratio": "asking/predicted"}).style.format(
                     {"m2": "{:,.0f}", "fiyat_tl": "{:,.0f}", "unit_tl_m2": "{:,.0f}", "pred_tl_m2": "{:,.0f}",
                      "asking/predicted": "{:.2f}"}), use_container_width=True, hide_index=True)

elif page == PAGES[3]:  # -------------------------------------------------------------- Filter
    st.subheader("Filter and visualise listings and predictions")
    c = st.columns(2)
    imar = c[0].multiselect("İmar durumu", sorted(listings["imar_durumu"].unique()),
                            default=sorted(listings["imar_durumu"].unique()), format_func=lambda k: IMAR_LABELS.get(k, k))
    vc = c[1].multiselect("Value class", ["underpriced", "fair", "overpriced"], default=["underpriced", "fair", "overpriced"])
    sub = listings[listings["imar_durumu"].isin(imar) & listings["value_class"].isin(vc)]
    show_surface = st.checkbox("Show predicted surface", value=True)
    m = base_map()
    if show_surface:
        add_overlay(m, base_pred, "value", "Predicted TL/m²", f"val-{bundle['version']}-False-{ref_key(REF)}")
    add_listings(m, sub)
    show_map(m, "filtermap", 480)
    st.markdown(f"{len(sub)} listings · legend: :green[underpriced] · :blue[fair] · :red[overpriced]")
    c = st.columns(2)
    summ = sub.groupby("imar_durumu").agg(n=("pid", "size"), median_asking_tl_m2=("unit_tl_m2", "median"),
                                          median_pred_tl_m2=("pred_tl_m2", "median")).reset_index()
    c[0].dataframe(summ.style.format({"median_asking_tl_m2": "{:,.0f}", "median_pred_tl_m2": "{:,.0f}"}),
                   hide_index=True, use_container_width=True)
    c[1].bar_chart(sub.groupby(["imar_durumu", "value_class"]).size().unstack(fill_value=0),
                   color=[CLASS_COLORS[k] for k in sorted(sub["value_class"].dropna().unique())] or None)

elif page == PAGES[4]:  # -------------------------------------------------------------- Scenarios
    st.subheader("Scenario analysis")
    kind = st.radio("Scenario", ["Change emsal (KAKS)", "Add a new facility (station, park, school, ...)"], horizontal=True)
    xg, yg = grid["x"].to_numpy(), grid["y"].to_numpy()
    if kind.startswith("Change"):
        cur = REF.get("emsal") if REF.get("emsal") is not None and not pd.isna(REF.get("emsal")) else 0.3
        new_em = st.slider("New emsal for the typical parcel / all listings", 0.05, 3.0, float(round(cur * 2, 2)), 0.05)
        ref2 = {**REF, "emsal": new_em}
        pred2 = grid_prediction(bundle["version"], ref_key(ref2), grid_stamp())
        diff = 100 * (pred2 - base_pred) / base_pred
        Xl = listings.reindex(columns=bundle["feature_columns"]).astype("float32")
        before = M.predict(bundle, Xl)
        Xl2 = Xl.copy()
        Xl2["emsal"] = new_em
        after = M.predict(bundle, Xl2)
        c = st.columns(3)
        c[0].metric("Emsal", f"{cur:.2f} → {new_em:.2f}")
        c[1].metric("Median change (grid)", f"{np.nanmedian(diff):+.1f}%")
        c[2].metric("Median change (listings)", f"{np.median(100 * (after - before) / before):+.1f}%")
        m = base_map()
        lim = float(np.nanpercentile(np.abs(diff), 98)) or 1.0
        add_overlay(m, diff, "diff", "Change %", f"em-{bundle['version']}-{new_em}", -lim, lim,
                    caption="Change of predicted value (%)")
        show_map(m, "scen_em", 500)
    else:
        layers = engine.scenario_layers()
        feat = st.selectbox("Facility type", list(layers), format_func=lambda k: layers[k])
        pts = st.session_state.setdefault("scen_pts", [])
        st.caption("Click on the map to place new facilities (several allowed).")
        m = base_map()
        add_overlay(m, 100 * base_pred / median_pred, "index", "Price index", f"idx-{bundle['version']}")
        for la, lo in pts:
            folium.Marker([la, lo], icon=folium.Icon(color="purple", icon="star")).add_to(m)
        out = show_map(m, "scen_pick", 420)
        if out and out.get("last_clicked"):
            p_ = (round(out["last_clicked"]["lat"], 6), round(out["last_clicked"]["lng"], 6))
            if not pts or pts[-1] != p_:
                pts.append(p_)
                st.rerun()
        c = st.columns(2)
        if c[0].button("Clear points"):
            st.session_state["scen_pts"] = []
            st.rerun()
        run = c[1].button("▶ Run scenario", type="primary", disabled=not pts)
        if run and pts:
            nx, ny = engine.lonlat_to_xy([p[1] for p in pts], [p[0] for p in pts])
            new_xy = list(zip(np.atleast_1d(nx), np.atleast_1d(ny)))
            genv = grid[engine.names]
            genv2 = FeatureEngine.apply_new_points(genv[[feat]], xg, yg, feat, new_xy)
            changed = (genv2[feat].to_numpy() < genv[feat].to_numpy() - 1e-6)
            pred2 = base_pred.copy()
            if changed.any():
                e2 = genv[changed].copy()
                e2[feat] = genv2.loc[changed, feat].to_numpy()
                pred2[changed] = PL.predict_points(bundle, e2, REF)
            diff = 100 * (pred2 - base_pred) / base_pred
            lenv = listings[engine.names]
            lenv2 = FeatureEngine.apply_new_points(lenv, listings["x"], listings["y"], feat, new_xy)
            Xl = listings.reindex(columns=bundle["feature_columns"]).astype("float32")
            Xl2 = Xl.copy()
            Xl2[feat] = lenv2[feat].to_numpy()
            b, a = M.predict(bundle, Xl), M.predict(bundle, Xl2)
            ch_l = 100 * (a - b) / b
            c = st.columns(4)
            c[0].metric("Cells affected", f"{changed.sum():,}")
            c[1].metric("Mean change in affected cells", f"{np.nanmean(diff[changed]) if changed.any() else 0:+.2f}%")
            c[2].metric("Max change", f"{np.nanmax(diff) if changed.any() else 0:+.1f}%")
            c[3].metric("Listings affected (|Δ|>0.5%)", f"{(np.abs(ch_l) > 0.5).sum()}")
            m2 = base_map()
            lim = float(np.nanmax(np.abs(diff))) or 1.0
            add_overlay(m2, diff, "diff", "Change %", f"fac-{feat}-{pts}", -lim, lim,
                        caption=f"Change of predicted value (%) - new {layers[feat]}")
            for la, lo in pts:
                folium.Marker([la, lo], icon=folium.Icon(color="purple", icon="star")).add_to(m2)
            show_map(m2, "scen_res", 480)
            st.caption("Note: tree models react in steps; a facility only changes values where the new distance "
                       "crosses a split learned from the data.")

elif page == PAGES[5]:  # -------------------------------------------------------------- Price index
    st.subheader("Land price index map (study-area median = 100)")
    idx = 100 * base_pred / median_pred
    st.caption(f"Typical parcel: {IMAR_LABELS.get(REF['imar_durumu'])}, {REF['m2']:,.0f} m², emsal {REF.get('emsal')}, "
               f"{TAPU_LABELS.get(REF['tapu_durumu'])}.  Median = {median_pred:,.0f} TL/m² = index 100.  "
               f"Grid resolution {cfg['grid']['resolution_m']} m.")
    m = base_map()
    add_overlay(m, idx, "index", "Price index", f"idx-{bundle['version']}")
    mh_p = P.outputs / "mahalle_price_index.gpkg"
    if mh_p.exists():
        mh = gpd.read_file(mh_p).to_crs("EPSG:4326")
        folium.GeoJson(mh.__geo_interface__, name="Mahalle index", style_function=lambda f: {
            "color": "#333", "weight": 1, "fillOpacity": 0},
            tooltip=folium.GeoJsonTooltip(["name", "price_index", "median_pred_tl_m2"], localize=True)).add_to(m)
    show_map(m, "idxmap", 560)
    c = st.columns(2)
    counts = pd.cut(idx[np.isfinite(idx)], INDEX_BINS, labels=INDEX_LABELS).value_counts().reindex(INDEX_LABELS)
    c[0].markdown("**Share of the study area per index class**")
    c[0].bar_chart((100 * counts / counts.sum()).rename("% of area"))
    if (P.outputs / "mahalle_price_index.csv").exists():
        c[1].markdown("**Mahalle ranking**")
        c[1].dataframe(pd.read_csv(P.outputs / "mahalle_price_index.csv").style.format(
            {"median_pred_tl_m2": "{:,.0f}", "price_index": "{:.0f}"}), hide_index=True, use_container_width=True)

elif page == PAGES[6]:  # -------------------------------------------------------------- Upload
    st.subheader("Upload new data")
    t1, t2 = st.tabs(["New listings (labels)", "Feature data (vector layers)"])
    with t1:
        st.markdown("Upload **CSV** (template columns) or **GeoJSON** points (same attributes; coordinates taken "
                    "from the geometry). Required: `m2`, `fiyat_tl`, `imar_durumu`, `latitude`, `longitude`.")
        tmpl = template_frame().drop(columns=["ilan_no", "url"])
        st.download_button("Download listing template (CSV)", tmpl.to_csv(index=False).encode("utf-8-sig"),
                           "listings_upload_template.csv", "text/csv")
        f = st.file_uploader("Listings file", type=["csv", "geojson", "json"], key="up_list")
        if f is not None:
            try:
                if f.name.lower().endswith(".csv"):
                    raw = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
                else:
                    g = gpd.read_file(f)
                    if g.crs and g.crs.to_epsg() != 4326:
                        g = g.to_crs("EPSG:4326")
                    raw = pd.DataFrame(g.drop(columns="geometry"))
                    if "latitude" not in raw.columns:
                        raw["latitude"], raw["longitude"] = g.geometry.y, g.geometry.x
                from landval.schema import clean_listings
                clean, errs = clean_listings(raw, cfg["study_area"]["bbox"])
                c = st.columns(2)
                c[0].metric("Valid rows", len(clean))
                c[1].metric("Rejected rows", errs["row"].nunique() if len(errs) and errs["row"].notna().any() else len(errs))
                if len(errs):
                    st.error("Validation errors (row numbers as in the file incl. header):")
                    st.dataframe(errs, hide_index=True, use_container_width=True)
                if len(clean):
                    st.dataframe(clean.drop(columns=["url", "ilan_no"]).head(20), hide_index=True)
                    if st.button(f"Add {len(clean)} valid listings to the training data", type="primary"):
                        PL.add_uploaded_listings(cfg, raw)
                        st.success("Saved to uploads/accepted_listings.csv - go to **Update model** to retrain.")
            except Exception as e:
                st.error(f"Could not read the file: {e}")
        up = PL.accepted_uploads_path(cfg)
        if up.exists():
            st.caption(f"Uploaded listings waiting / used for training: {len(pd.read_csv(up))}")
    with t2:
        dist_layers = {s["layer"]: s["label"] for s in cfg["features"]["distance"] if "layer" in s}
        lay = st.selectbox("Layer to update", list(dist_layers), format_func=lambda k: f"{k} - {dist_layers[k]}")
        mode = st.radio("Mode", ["append", "replace"], horizontal=True)
        st.download_button("Download feature template (CSV points)",
                           "name,latitude,longitude\nNew station,40.7530,30.0300\n".encode("utf-8-sig"),
                           "feature_points_template.csv", "text/csv")
        f = st.file_uploader("GeoJSON (points / lines / polygons) or CSV (name, latitude, longitude)",
                             type=["csv", "geojson", "json"], key="up_feat")
        if f is not None:
            try:
                if f.name.lower().endswith(".csv"):
                    from landval.schema import standardise_columns, parse_number
                    d = standardise_columns(pd.read_csv(f, dtype=str, encoding="utf-8-sig"))
                    miss = [c for c in ("latitude", "longitude") if c not in d.columns]
                    if miss:
                        raise ValueError(f"missing column(s): {miss}")
                    la, lo = d["latitude"].map(parse_number), d["longitude"].map(parse_number)
                    if la.isna().any() or lo.isna().any():
                        raise ValueError(f"non-numeric coordinates in rows {list(np.where(la.isna() | lo.isna())[0] + 2)}")
                    g = gpd.GeoDataFrame({"name": d.get("name", pd.Series([""] * len(d))).astype(str)},
                                         geometry=gpd.points_from_xy(lo, la), crs="EPSG:4326")
                else:
                    g = gpd.read_file(f)
                    g = g.set_crs("EPSG:4326") if g.crs is None else g.to_crs("EPSG:4326")
                    g = g[["geometry"] + (["name"] if "name" in g.columns else [])]
                bad = g.geometry.isna() | g.geometry.is_empty | ~g.geometry.is_valid
                if bad.any():
                    raise ValueError(f"{bad.sum()} empty or invalid geometries")
                from shapely.geometry import box as _box
                x0, y0, x1, y1 = cfg["study_area"]["bbox"]
                outside = ~g.geometry.representative_point().within(_box(x0 - 0.2, y0 - 0.2, x1 + 0.2, y1 + 0.2))
                if outside.any():
                    raise ValueError(f"{outside.sum()} feature(s) are far outside the study area - check lat/lon order")
                st.success(f"{len(g)} valid features")
                st.dataframe(pd.DataFrame(g.drop(columns="geometry")).assign(wkt=g.geometry.to_wkt()).head(20))
                if st.button(f"{mode.title()} layer '{lay}'", type="primary"):
                    dst = P.vector / f"{lay}.gpkg"
                    if dst.exists():
                        old = gpd.read_file(dst)
                        old.to_file(P.vector / f"{lay}_backup_{datetime.now():%Y%m%d_%H%M%S}.gpkg", driver="GPKG")
                        if mode == "append":
                            g = pd.concat([old.to_crs("EPSG:4326"), g], ignore_index=True)
                    gpd.GeoDataFrame(g, crs="EPSG:4326").to_file(dst, driver="GPKG")
                    PL.grid_cache_path(cfg).unlink(missing_ok=True)
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.success("Layer saved. Features will be recomputed; go to **Update model** to retrain.")
            except Exception as e:
                st.error(f"Invalid feature file: {e}")

elif page == PAGES[7]:  # -------------------------------------------------------------- Update model
    st.subheader("Update (retrain) the model")
    n_up = len(pd.read_csv(PL.accepted_uploads_path(cfg))) if PL.accepted_uploads_path(cfg).exists() else 0
    c = st.columns(3)
    c[0].metric("Current model", f"{bundle['model_name']} {bundle['version']}")
    c[1].metric("Collected listings", len(PL.load_public_dataset(cfg)))
    c[2].metric("Uploaded listings", n_up)
    st.caption("Retraining uses the current model type and tuned hyper-parameters, recomputes all features from "
               "the current layers, evaluates with the same spatial block CV, saves a new version and re-predicts the map.")
    if st.button("🔁 Retrain and update predictions", type="primary"):
        old_pred = base_pred.copy()
        logs = []
        with st.status("Retraining ...", expanded=True) as s:
            res = PL.retrain(cfg, log=lambda msg: (logs.append(msg), st.write(msg)))
            s.update(label="Done", state="complete")
        st.cache_resource.clear()
        st.cache_data.clear()
        prev, new = res["previous"], res["new"]
        comp = pd.DataFrame([
            {"": "Before", "version": prev["version"], "date": prev["created"][:16], "listings": prev["n_samples"],
             "R²": prev["metrics"]["r2"], "RMSE (TL/m²)": prev["metrics"]["rmse"], "MAE (TL/m²)": prev["metrics"]["mae"],
             "median map value": float(np.nanmedian(old_pred))},
            {"": "After", "version": new["version"], "date": new["created"][:16], "listings": new["n_samples"],
             "R²": new["metrics"]["r2"], "RMSE (TL/m²)": new["metrics"]["rmse"], "MAE (TL/m²)": new["metrics"]["mae"],
             "median map value": float(np.nanmedian(res["grid"]["pred_tl_m2"]))}])
        st.dataframe(comp.style.format({"R²": "{:.3f}", "RMSE (TL/m²)": "{:,.0f}", "MAE (TL/m²)": "{:,.0f}",
                                        "median map value": "{:,.0f}"}), hide_index=True, use_container_width=True)
        import matplotlib.pyplot as plt
        g2 = get_grid(grid_stamp())
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        for a_, vals, t in [(ax[0], old_pred, f"Before ({prev['version']})"),
                            (ax[1], res["grid"]["pred_tl_m2"].to_numpy(), f"After ({new['version']})")]:
            arr = PL.to_grid_array(cfg, g2, 100 * vals / np.nanmedian(vals)) if len(vals) == len(g2) else None
            if arr is not None:
                im = a_.imshow(arr, cmap="RdYlBu_r", vmin=0, vmax=250)
            a_.set_title(f"Price index - {t}")
            a_.set_axis_off()
        fig.colorbar(im, ax=ax, shrink=0.8, label="index (median = 100)")
        st.pyplot(fig)
        st.success(f"Model updated to {new['version']} ({datetime.now():%Y-%m-%d %H:%M}). All pages now use it.")
    st.markdown("**Model history**")
    hist = pd.DataFrame([{**{k: v for k, v in e.items() if k not in ("metrics", "params", "file")},
                          "R²": e["metrics"]["r2"], "RMSE": e["metrics"]["rmse"]} for e in reg["versions"]])
    st.dataframe(hist, hide_index=True, use_container_width=True)
    c = st.columns([2, 1])
    ver = c[0].selectbox("Set active version", [e["version"] for e in reg["versions"]],
                         index=[e["version"] for e in reg["versions"]].index(reg["current"]))
    if c[1].button("Activate") and ver != reg["current"]:
        reg["current"] = ver
        (P.models / "registry.json").write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
        st.cache_data.clear()
        st.rerun()

elif page == PAGES[8]:  # -------------------------------------------------------------- Download
    st.subheader("Download the valuation results")
    st.caption(f"Model {bundle['model_name']} {bundle['version']} ({bundle['created'][:16]}). "
               "Guidance only - not an official appraisal.")
    val = listings[["pid", "latitude", "longitude", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "pred_tl_m2",
                    "ratio", "value_class"]]
    st.download_button("Listing valuations (CSV)", val.to_csv(index=False).encode("utf-8-sig"),
                       "listing_valuations.csv", "text/csv")
    gp = pd.DataFrame({"lon": grid["lon"], "lat": grid["lat"], "pred_tl_m2": base_pred.round(1),
                       "price_index": (100 * base_pred / median_pred).round(1)})
    st.download_button("Grid predictions + price index (CSV)", gp.to_csv(index=False).encode(), "grid_predictions.csv",
                       "text/csv")
    for fn, lab in [("pred_tl_m2.tif", "Land value raster (GeoTIFF, TL/m²)"), ("price_index.tif", "Price index raster (GeoTIFF)"),
                    ("mahalle_price_index.csv", "Mahalle price index (CSV)"), ("model_comparison.csv", "Model comparison (CSV)"),
                    ("hyperparameter_tuning.csv", "Hyper-parameter tuning (CSV)")]:
        p = P.outputs / fn
        if p.exists():
            st.download_button(lab, p.read_bytes(), fn)
    if (P.public / "data_dictionary.md").exists():
        st.download_button("Data dictionary (Markdown)", (P.public / "data_dictionary.md").read_bytes(), "data_dictionary.md")
    buf = io.BytesIO()
    gpd.GeoDataFrame(val, geometry=gpd.points_from_xy(val["longitude"], val["latitude"]), crs="EPSG:4326").to_file(
        buf, driver="GeoJSON")
    st.download_button("Listing valuations (GeoJSON)", buf.getvalue(), "listing_valuations.geojson")

elif page == PAGES[9]:  # -------------------------------------------------------------- About
    st.subheader("About the system and the model")
    st.markdown(f"""
**Goal.** Estimate land value (TL/m²) in **{cfg['study_area']['name']}** from {len(listings)} manually collected
*Satılık Arsa* listings ({cfg['study_area']['collection_start']} – {cfg['study_area']['collection_end']}),
ad details, remote-sensing features (Google Earth Engine exports, stored locally) and accessibility features
(OpenStreetMap). Three ML models were tuned and compared with **spatial block cross-validation**
({cfg['modeling']['block_size_m']} m blocks, {cfg['modeling']['n_folds']} folds); the best one produces the maps.

**Users:** land buyers (is the asking price fair?), appraisers, municipalities and planners (valuation, taxation,
expropriation, planning scenarios).
""")
    if (P.outputs / "model_comparison.csv").exists():
        st.markdown("**Model comparison (spatial CV, best configuration of each model)**")
        mc = pd.read_csv(P.outputs / "model_comparison.csv")
        st.dataframe(mc.style.format({"r2": "{:.3f}", "rmse": "{:,.1f}", "mae": "{:,.1f}", "mape": "{:.1f}",
                                      "r2_log": "{:.3f}", "r2_fold_std": "{:.3f}"}), hide_index=True, use_container_width=True)
    if (P.outputs / "morans_i.json").exists():
        mi = json.loads((P.outputs / "morans_i.json").read_text())
        st.markdown(f"**Spatial autocorrelation:** Global Moran's I = **{mi['morans_I']:.3f}** "
                    f"(z = {mi['z_sim']:.2f}, p = {mi['p_sim']:.3f}, {mi['weights']}).")
    figs = [("observed_vs_predicted.png", "Observed vs predicted (spatial CV)"), ("shap_summary.png", "SHAP summary"),
            ("shap_importance_bar.png", "SHAP importance"), ("lisa_map.png", "LISA clusters"),
            ("moran_scatter.png", "Moran scatterplot"), ("land_value_maps.png", "Land value maps")]
    cols = st.columns(2)
    for i, (fn, cap) in enumerate([f for f in figs if (P.figures / f[0]).exists()]):
        cols[i % 2].image(str(P.figures / fn), caption=cap, use_container_width=True)
    with st.expander("Feature sources"):
        st.dataframe(pd.DataFrame([{"feature": s["name"], "source": s["source"], "resolution": s["resolution"],
                                    "neighbourhood (m)": s.get("radius_m")} for s in cfg["features"]["raster"]]),
                     hide_index=True, use_container_width=True)
        st.dataframe(pd.DataFrame([{"feature": s["name"], "description": s["label"],
                                    "source": s.get("source", "OpenStreetMap")} for s in cfg["features"]["distance"]]),
                     hide_index=True, use_container_width=True)

footer()
