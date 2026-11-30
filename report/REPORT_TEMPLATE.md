<!-- Convert to Word/PDF when finished (e.g. paste into Word, or `pandoc REPORT.md -o report.docx`). -->

# A GIS and ML-Based Land Parcel Valuation System for Decision Support
### Case study: Kartepe (Kocaeli), Türkiye

**CME434 Geographic Information Systems — Final Project**  
Department of Computer Engineering, Karabük University

| Name | Student number |
|---|---|
| Ali Suliman | 2310213505 |
| Ahmed Aldergham | 2110213580 |

**Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

GitHub: <url> · Zenodo DOI: <doi> · Hosted system: <url>  
December 2026

---

## 1. Introduction
Problem (land value transparency for buyers, valuation, taxation, expropriation, planning), objectives, why Kartepe
(rapid growth, Sapanca lake, Kartepe ski area, TEM / D-100 corridor, proximity to İzmit).

## 2. Study area
Location map + Sentinel-2 RGB from `gee/01_sentinel2_rgb.js` (**image date: ____**). Area, population, land-use context.

## 3. Data
### 3.1 Listing collection
Sites used, manual procedure, collection dates (____ to ____), N collected / N valid
(`data/outputs/dataset_summary.json`), rejected rows and reasons (`listing_validation_errors.csv`),
privacy rules (no seller names/phones; URLs only in the private appendix).
Descriptive statistics of unit_tl_m2 and counts per imar durumu.
### 3.2 Remote-sensing data (GEE)
Table: dataset, band/index, date range, resolution (see `data/public/data_dictionary.md`).
### 3.3 GIS / accessibility data (OSM)
Layers, tags, download date (`data/vector/osm_download.json`).

## 4. Pre-processing and feature engineering
Unit price label = Fiyat / m²; text normalisation of imar/tapu; one-hot encoding; focal (buffer) means for
rasters (radius per feature); Euclidean distances in EPSG:32636. Total features: ___.
Outputs: value_points (GPKG/SHP/GeoJSON/CSV), regression_dataset.csv, data_dictionary.md.

## 5. Spatial autocorrelation
Global Moran's I = ___ (z = ___, p = ___), KNN k = 8 (`data/outputs/morans_i.json`).
Figures: `moran_scatter.png`, `lisa_map.png`. Interpretation of HH / LL clusters.

## 6. Model development and evaluation
Models: Random Forest, XGBoost, LightGBM; log-transformed target. Spatial block CV (1500 m blocks, 5-fold GroupKFold).
Hyper-parameter tuning: grid in `landval/modeling.py`, all runs in `hyperparameter_tuning.csv`.
**Table: model comparison** (paste `data/outputs/model_comparison.md`).
Figure: `observed_vs_predicted.png`.
### 6.1 Explainability (SHAP)
`shap_summary.png`, `shap_importance_bar.png`, dependence plots; discuss the top drivers.

## 7. Land value mapping
Best model on a 30 m grid with a typical parcel (imar, m², emsal); `land_value_maps.png`;
price index (median = 100); mahalle ranking (`mahalle_price_index.csv`).

## 8. Decision support system
Architecture (Streamlit + Folium, local feature store, model registry), screenshots of every page:
value map, fair-price check, budget search, filter, scenarios (emsal / new station), price index map,
upload + validation, retraining (before/after, version & date), download.
Standalone backend (no GEE / Google APIs at runtime), disclaimer, names on every page.

## 9. Findings and discussion
Main price drivers, spatial patterns, limitations (asking ≠ transaction price, listing coordinate accuracy,
sample size, temporal window), possible improvements.

## 10. Conclusion

## References
OSM, Copernicus, ESA WorldCover, GHSL, VIIRS, scikit-learn, XGBoost, LightGBM, SHAP (Lundberg & Lee 2017),
PySAL (esda), Streamlit, relevant land-valuation literature.

## Appendix A (PRIVATE — not on GitHub): listing references
Table of İlan No, İlan Tarihi, URL from `data/private/report_appendix_listings.csv`.

## Appendix B: member contributions
