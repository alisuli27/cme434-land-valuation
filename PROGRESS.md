# Project progress — CME434 Land Parcel Valuation (Kartepe, Kocaeli)

Deadline: **20 December 2026** · Last updated: 2026-12-01

## Listings: 1 / 300

`░░░░░░░░░░░░░░░░░░░░` 0.3 %

| Status | Count |
|---|---|
| Collected (complete) | 1 |
| Collected, coordinates missing | 0 |
| Rejected | 0 |
| **Total in sheet** | **1** |

The sheet is kept outside the repo (private: İlan No + URL) at
`C:\Users\ahmad\Documents\cme434_listings\listings.csv`.
Missing coordinates: none.

**Coordinate method:** listings with Ada/Parsel → parcel centre from TKGM Parsel Sorgu
(parselsorgu.tkgm.gov.tr, normal search interface, one parcel at a time, terms accepted 2026-12-01,
non-commercial use; title-deed area checked against the listing m²). Listings without Ada/Parsel →
location from the listing map. State this in the report.

| Coordinate source | Count |
|---|---|
| TKGM Parsel Sorgu (Ada/Parsel, area verified) | 1 |
| Listing map | 0 |

(Per-listing verification with İlan No / Ada / Parsel is kept privately in
`Documents\cme434_listings\coordinate_checks.csv`, never on GitHub.)

## ✅ Done

- [x] Study area chosen: Kartepe (Kocaeli); config, CRS EPSG:32636
- [x] Python package `landval/`: listing schema + validation, local feature engine, RF/XGBoost/LightGBM with spatial block CV, SHAP, model registry
- [x] Pipeline scripts 01–05 + `run_pipeline.py`, walkthrough notebook
- [x] Web GIS app (`app/streamlit_app.py`): all pages required by the brief, names + supervisor + disclaimer on every page
- [x] Automated tests: 14 passing on synthetic demo data
- [x] GEE: Sentinel-2 RGB of the study area, image date **2026-09-12** (4 tiles mosaicked), screenshot saved for the report
- [x] GEE: 8 feature rasters exported (ndvi, ndbi, mndwi, viirs, elevation, slope, landcover, ghsl_built_change), checked, stored in `data/rasters/`
- [x] OSM: official Kartepe boundary + roads, rail stations, bus stops, schools, hospitals, parks, water, industry, 59 mahalle (downloaded 2026-11-30)
- [x] README, data dictionary generator, `.zenodo.json`, `CITATION.cff`, MIT license, report template, Arabic step guide
- [x] GitHub repo created (private): `alisuli27/cme434-land-valuation`, first 6 commits pushed
- [x] Fixes: Sentinel-2 RGB covers the whole area; land-cover shares clamped to 0–1

## 🔄 In progress

- [ ] Manual listing collection: **1 / 300** (paste listing text → extracted into the sheet)

## ⏳ Left

- [ ] Reach ≥ 300 valid listings with coordinates; set real `collection_start` / `collection_end` in `config.yaml`
- [ ] Run the pipeline on real data: dataset → Moran's I / LISA → models + SHAP → land value grid
- [ ] Ahmed Aldergham: commits from his own GitHub account (contribution history is graded)
- [ ] Deploy the app on Streamlit Community Cloud, put the URL in `config.yaml` and README
- [ ] Make the repo public, create release v1.0.0, Zenodo DOI + badge in README
- [ ] Write the report (cover page, all sections, private appendix with İlan No / URL)
- [ ] Final check: no demo data, names + supervisor in report, repo and app
