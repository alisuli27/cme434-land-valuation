# A GIS and ML-Based Land Parcel Valuation System for Decision Support

**Study area:** Kartepe (Kocaeli), Türkiye  
**Course:** CME434 Geographic Information Systems, Department of Computer Engineering, Karabük University

| Group member | Student number |
|---|---|
| Ali Suliman | 2310213505 |
| Ahmed Aldergham | 2110213580 |

**Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

🌐 **Hosted system:** <https://cme434-kartepe-land-value.streamlit.app>  
💻 **GitHub:** <https://github.com/alisuli27/cme434-land-valuation>  
📦 **Zenodo DOI:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24874706.svg)](https://doi.org/10.5281/zenodo.24874706) (all versions; v1.0.0: [10.5281/zenodo.24874707](https://doi.org/10.5281/zenodo.24874707))

> ⚠️ The results are guidance only and are **not an official appraisal** by a licensed valuation expert.

---

## What the system does

Estimates **land value (TL/m²)** and a **land price index** (study-area median = 100) for every 30 m cell of
Kartepe from manually collected *Satılık Arsa* listings, combined with

* **ad details**: imar durumu, emsal (KAKS), gabari, parcel area, tapu durumu, seller type
* **remote sensing (Google Earth Engine)**: NDVI, NDBI, MNDWI, VIIRS night lights, elevation, slope,
  built-up / tree / cropland share (ESA WorldCover), built-up change 2000→2020 (GHSL)
* **accessibility (OpenStreetMap)**: distance to the district centre, İzmit centre, main roads, rail stations,
  bus stops, schools, hospitals, parks, water (Sapanca lake / İzmit gulf), industry

Random Forest, XGBoost and LightGBM are tuned and compared with **spatial block cross-validation**
(R², RMSE in TL/m²); the best model is explained with **SHAP** and used for the maps.
Spatial autocorrelation is tested with **Global Moran's I** and a **LISA** map.

The **web GIS app** (Streamlit + Leaflet/Folium) lets buyers, appraisers, municipalities and planners:

| Page | Function |
|---|---|
| 🗺️ Value map | click anywhere / select a listing → predicted TL/m², index, total price, listing details |
| ⚖️ Fair-price check | asking price vs prediction → **underpriced / fair / overpriced** (±15 %, adjustable) |
| 🔎 Search by budget | budget, m², imar → best-value listings on the map |
| 🧭 Filter & visualise | listings and predictions by imar durumu and value class |
| 🧪 Scenarios | change emsal, or add a new station / park / school / hospital / bus stop → change map |
| 📈 Price index map | index per grid cell and per mahalle with a classed legend |
| ⬆️ Upload data | new listings (labels) and feature layers as CSV / GeoJSON with template + validation |
| 🔁 Update model | retrain, re-predict, before/after accuracy and maps, model version & date, version history |
| ⬇️ Download | valuations (CSV/GeoJSON), GeoTIFF rasters, index tables |

**Standalone backend:** the model, data, all feature layers (rasters + vectors) and all processing
(upload, retraining, prediction, map generation) run on the app's own backend. No Google Earth Engine,
Google Maps or other external API is called at runtime; the online basemap is optional (sidebar switch).

## Repository layout

```
config.yaml                 study area, members, features, model settings
landval/                    Python package (schema, features, modeling, pipeline)
gee/                        Google Earth Engine scripts (Sentinel-2 RGB, feature export)
scripts/                    01 OSM download · 02 dataset · 03 Moran/LISA · 04 models · 05 grid · run_pipeline.py
notebooks/                  walkthrough notebook
app/streamlit_app.py        web GIS decision-support system
data/templates/             listing collection template
data/public/                value_points.gpkg/.shp/.geojson/.csv, regression_dataset_public.csv, data_dictionary.md
data/rasters, data/vector   locally stored feature layers
data/models                 trained models + registry.json (versions)
data/outputs                maps, figures, tables
docs/                       data collection guide, step-by-step guide
tests/                      automated tests (pipeline + every app page)
```

> **Data policy.** Raw listings (İlan No, URL) are **not** published. They are kept in `data/raw/` and
> `data/private/` (git-ignored) and appear only in the private report appendix. The public dataset contains only
> the variables the model needs (coordinates, price, m², imar, emsal, gabari, tapu, seller type, date) and the
> derived features. Seller names and phone numbers were never recorded.

## Reproduce

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# 1. collect listings manually into data/raw/listings.csv (template: data/templates/listings_template.csv)
# 2. GEE: run gee/01_sentinel2_rgb.js and gee/02_export_features.js, copy the GeoTIFFs to data/rasters/
python scripts/01_download_osm.py          # OSM layers + boundary -> data/vector/
python scripts/run_pipeline.py             # dataset -> Moran's I/LISA -> models + SHAP -> land value grid
streamlit run app/streamlit_app.py
```

Try everything with synthetic data first (never submit it): `python scripts/run_pipeline.py --demo --fast`,
then `set LANDVAL_DATA_DIR=demo_data` and `streamlit run app/streamlit_app.py`. Tests: `pytest -q`.

## Data sources

| Data | Source | Date | Resolution |
|---|---|---|---|
| Land listings | Publicly visible *Satılık Arsa* ads, collected manually (no bots / scraping) | see report | point |
| Sentinel-2 L2A | `COPERNICUS/S2_SR_HARMONIZED` (GEE) | collection window | 10–20 m |
| Night lights | `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG` | 12 months | ~463 m |
| Elevation, slope | `COPERNICUS/DEM/GLO30` | 2011–2015 | 30 m |
| Land cover | `ESA/WorldCover/v200` | 2021 | 10 m |
| Built-up change | `JRC/GHSL/P2023A/GHS_BUILT_S` | 2000, 2020 | 100 m |
| Roads, POIs, water, boundary | OpenStreetMap © contributors (ODbL) | download date in `data/vector/osm_download.json` | vector |

Full column list: [`data/public/data_dictionary.md`](data/public/data_dictionary.md).

## Citation

See [`CITATION.cff`](CITATION.cff) and the Zenodo record. License: MIT.
