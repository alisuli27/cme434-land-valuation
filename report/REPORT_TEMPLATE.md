<!--
  ███ DRAFT — FIRST VERSION FOR REVIEW ███
  Written from the real pipeline outputs of 2026-12-05 (307 listings, model v2).
  Every number below comes from files in data/outputs/ or data/public/ (file names are given in the text).
  Ali and Ahmed: review, rewrite in your own words, and resolve every [TODO] / [CHECK] before submitting.
  Convert to Word/PDF when finished (e.g. `pandoc REPORT_TEMPLATE.md -o report.docx`).
  Appendix A (İlan No / URL) must ONLY go into the submitted Word/PDF, never into this file on GitHub.
-->

> **⚠️ DRAFT — not the final report.** First version generated from our real results for us to review and
> rewrite. Remove this box before submitting.

# A GIS and ML-Based Land Parcel Valuation System for Decision Support
### Case study: Kartepe (Kocaeli), Türkiye

**CME434 Geographic Information Systems — Final Project**  
Department of Computer Engineering, Karabük University

| Name | Student number |
|---|---|
| Ali Suliman | 2310213505 |
| Ahmed Aldergham | 2110213580 |

**Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

GitHub: <https://github.com/alisuli27/cme434-land-valuation>  
Zenodo DOI: [10.5281/zenodo.24874706](https://doi.org/10.5281/zenodo.24874706) (all versions; release v1.0.0: 10.5281/zenodo.24874707)  
Hosted system: <https://cme434-kartepe-land-value.streamlit.app>  
December 2026

---

## Abstract

We built an open-source GIS and machine-learning system that estimates the unit value of land (TL/m²) in
Kartepe district (Kocaeli, Türkiye) and turns it into a land price index and an interactive decision-support
web application. 307 *Satılık Arsa* (land for sale) listings were collected manually between 1 and 5 December
2026, and every parcel was located on the official TKGM Parsel Sorgu service using its Ada/Parsel number,
with the title-deed area checked against the listing. Each parcel was described by 37 features: listing
attributes (zoning, area, floor-area ratio, deed type, seller type), ten remote-sensing variables from Google
Earth Engine (Sentinel-2, VIIRS, Copernicus DEM, ESA WorldCover, GHSL) and ten OpenStreetMap accessibility
distances. Unit prices show strong positive spatial autocorrelation (Global Moran's I = 0.662, p = 0.001).
Random Forest, XGBoost and LightGBM were tuned and compared with 5-fold spatial block cross-validation
(1,500 m blocks). LightGBM performed best (R² = 0.536, RMSE = 4,657 TL/m², MAPE = 33.9 %; R² = 0.775 on
log price). SHAP analysis shows that agricultural zoning (*tarla*), night-time lights, parcel size and
distances to schools and rail stations are the main drivers. The model was applied to a 30 m grid of
312,639 cells to map land value and a price index, and deployed as a Streamlit web GIS for fair-price
checks, budget search, scenarios and retraining.

[TODO: shorten / rewrite the abstract in our own words; check the course's word limit if there is one.]

## 1. Introduction

Land is the most valuable and least transparent asset in a fast-growing district. Buyers cannot easily judge
whether an asking price is fair, and municipalities, appraisers and planners need consistent value estimates
for taxation, expropriation and planning scenarios. Official appraisals (SPK-licensed valuation experts) are
parcel-by-parcel and expensive, while online listing prices are noisy and scattered.

Kartepe is a good test case: it combines a growing urban core along the D-100 highway, TEM motorway and the
railway between İzmit and Sapanca, lakeside settlements near Sapanca Lake, the Kartepe ski and tourism area
on the slopes of Samanlı Mountains, and large rural and agricultural areas in the east and south. Land values
therefore vary strongly over short distances.

**Objectives**

1. Collect at least 300 real land listings with reliable locations, without bots or scraping.
2. Build a reproducible GIS feature set (remote sensing + accessibility) for every parcel and for the whole district.
3. Measure spatial autocorrelation of land prices (Moran's I, LISA).
4. Train and compare machine-learning models with spatial cross-validation and explain them with SHAP.
5. Produce a land value map and a land price index.
6. Deliver a hosted web GIS decision-support system, and publish the code and data on GitHub and Zenodo.

[TODO: add 2–4 sentences on related work (hedonic pricing, ML-based mass appraisal) with references.]

## 2. Study area

Kartepe is a district of Kocaeli province in north-western Türkiye, east of İzmit and west of Sapanca Lake.
The study area is the official district boundary from OpenStreetMap (281.4 km² in EPSG:32636, UTM zone 36N,
which is used for all distances and the prediction grid). It contains 59 OSM mahalle polygons, of which
34 are covered by the price index.

[TODO: add population (TÜİK, with year) and a short land-use description.]  
[TODO: insert Figure 1 — location map of Kartepe in Kocaeli / Türkiye.]  
[TODO: insert Figure 2 — Sentinel-2 true-colour image of the study area from `gee/01_sentinel2_rgb.js`,
**image date 2026-09-12** (4 tiles mosaicked). The screenshot is not in the repository; add it from where it was saved.]

## 3. Data

### 3.1 Listing collection

- **Source:** *Satılık Arsa* listings for Kartepe on a Turkish real-estate website, read manually in the
  browser (no bots or scraping, as required by the brief). Only listing attributes were recorded; seller
  names and phone numbers were never collected.
- **Collection window:** 1–5 December 2026 (`config.yaml`). The listings' own posting dates range from
  08.12.2025 to 04.12.2026; 306 of the 307 were posted in October–December 2026 (median 20.11.2026).
- **Recorded fields:** İlan No, date, URL, zoning (*imar durumu*), area (m²), asking price (TL), KAKS/emsal,
  gabari, deed type (*tapu durumu*), seller type (*kimden*), mahalle, mevkii, Ada/Parsel.
- **Location:** for every listing the parcel centre was taken from **TKGM Parsel Sorgu**
  (parselsorgu.tkgm.gov.tr), searching by mahalle + Ada + Parsel in the normal web interface, one parcel at a
  time. The title-deed area on TKGM was compared with the listing area; listings whose area did not match the
  whole parcel were excluded. When a parcel was not found under the listed mahalle, the plain, "Ş." (former
  municipality) and neighbouring mahalle names were tried before excluding it.
- **Description fields:** when the form left KAKS/emsal empty but the description stated it
  (e.g. "%40, 2 kat" → emsal 0.80), the description value was used and logged in a private notes file.

**Result:** 419 listings reviewed → **307 valid**, 112 excluded (kept with a reason in a private sheet).

| Exclusion reason | Count |
|---|---|
| Partial share (*hisse*) of a larger parcel | 33 |
| Price includes a building, structure or building project | 33 |
| Ambiguous price basis / area mismatch / split zoning / several parcels sold together | 26 |
| Could not be located on TKGM (or no Ada/Parsel given) | 14 |
| No title deed | 3 |
| Duplicate of a parcel already in the sheet | 3 |
| **Total excluded** | **112** |

All 307 valid rows passed the automatic validation in `landval/schema.py` (0 rejected rows,
`data/outputs/listing_validation_errors.csv`).

**Privacy:** İlan No and URL are kept only in the private appendix (Appendix A) and in `data/private/`, which
is not on GitHub. The public data (`data/public/`) contain only the variables the model needs.

**Descriptive statistics** (`data/outputs/dataset_summary.json`):

| Statistic | Unit price (TL/m²) |
|---|---|
| Mean | 9,784 |
| Std. deviation | 6,846 |
| Minimum | 425 |
| 25 % | 4,577 |
| Median | 9,533 |
| 75 % | 13,581 |
| Maximum | 47,555 |

Parcel area: median 1,100 m² (100 – 28,219 m²). Asking price: median 8.5 million TL.
Seller type: 266 agencies, 41 owners. Deed type: 273 *müstakil*, 34 *hisseli* (kept only where TKGM confirmed
that the listed area is the whole parcel). KAKS/emsal is known for 217 listings.

| Zoning (*imar durumu*) | Listings | Median TL/m² |
|---|---|---|
| Sanayi (industrial) | 17 | 16,745 |
| Ticari (commercial) | 9 | 16,625 |
| Ticari + konut | 15 | 14,075 |
| Konut (residential) | 129 | 10,549 |
| Villa | 50 | 10,342 |
| Diğer (other) | 2 | 5,323 |
| Bağ & bahçe (orchard/garden) | 12 | 3,663 |
| Tarla (agricultural field) | 73 | 2,419 |
| **All** | **307** | **9,533** |

[TODO: optional histogram of unit price and a map of the 307 points (value_points.gpkg in QGIS).]

### 3.2 Remote-sensing data (Google Earth Engine)

Exported once with `gee/02_export_features.js` and stored locally in `data/rasters/`, so the running system
never calls Google services. Neighbourhood means are computed around each parcel / grid cell.

| Feature | Dataset (GEE ID) | Date range | Resolution | Neighbourhood |
|---|---|---|---|---|
| ndvi | Sentinel-2 L2A (COPERNICUS/S2_SR_HARMONIZED), cloud-masked median | 2026-05-01 – 2026-11-30 | 10 m, exported at 30 m | 250 m mean |
| ndbi | Sentinel-2 L2A (B11, B8) | 2026-05-01 – 2026-11-30 | 20 m, exported at 30 m | 250 m mean |
| mndwi | Sentinel-2 L2A (B3, B11) | 2026-05-01 – 2026-11-30 | 20 m, exported at 30 m | 250 m mean |
| night_lights | VIIRS DNB monthly (NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG), median | 12 months to 2026-11-30 | ~463 m | 500 m mean |
| elevation | Copernicus DEM GLO-30 | — | 30 m | point value |
| slope | derived from Copernicus DEM (ee.Terrain.slope) | — | 30 m | 90 m mean |
| builtup_share | ESA WorldCover v200 (2021), class 50 | 2021 | 10 m, exported at 30 m | 500 m share |
| tree_share | ESA WorldCover v200 (2021), class 10 | 2021 | 10 m, exported at 30 m | 500 m share |
| cropland_share | ESA WorldCover v200 (2021), class 40 | 2021 | 10 m, exported at 30 m | 500 m share |
| builtup_change | GHSL GHS-BUILT-S R2023A, 2020 minus 2000 | 2000, 2020 | 100 m | 500 m mean |

### 3.3 GIS / accessibility data (OpenStreetMap)

Downloaded with osmnx (`scripts/01_download_osm.py`) on 2026-11-30 (© OpenStreetMap contributors, ODbL) and
stored in `data/vector/`.

| Layer | OSM tags | Features |
|---|---|---|
| main_roads | highway = motorway, trunk, primary, secondary (+ links) | 1,604 |
| rail_stations | railway = station, halt, tram_stop; station = subway, light_rail | 50 |
| bus_stops | highway = bus_stop; amenity = bus_station | 633 |
| schools | amenity = school, kindergarten, college, university | 155 |
| hospitals | amenity = hospital, clinic | 49 |
| parks | leisure = park, garden, playground | 664 |
| water | natural = water, coastline; waterway = river | 217 |
| industry | landuse = industrial | 145 |
| mahalle | boundary = administrative, admin_level 8 / 10 | 59 |

Two fixed points complete the set: the Kartepe district centre (OSM *T.C. Kartepe Belediyesi* town hall) and
the İzmit city centre (manually digitised).

## 4. Pre-processing and feature engineering

1. **Label:** unit price `unit_tl_m2 = fiyat_tl / m2`; models are trained on its natural logarithm.
2. **Text normalisation:** zoning, deed and seller strings are mapped to fixed classes (e.g. "Ticari + Konut" →
   `ticari_konut`, "Müstakil Tapulu" → `mustakil`) and one-hot encoded; emsal and gabari are parsed as numbers
   (missing or "Serbest" → NaN, which the tree models handle).
3. **Projection:** WGS84 coordinates are projected to EPSG:32636 (metres).
4. **Raster features:** focal (buffer) means of each raster with the radius in the table above, pre-computed as
   focal rasters (`data/rasters/focal/`) and sampled at each point.
5. **Distance features:** Euclidean distance (m) to the nearest feature of each OSM layer and to the two centres.

**Total features: 37** — 17 listing columns (area, emsal, gabari and one-hot classes), 10 remote-sensing and
10 accessibility features (`data/public/data_dictionary.md`).
Outputs: `value_points` (GPKG / SHP / GeoJSON / CSV), `regression_dataset_public.csv`, `data_dictionary.md`.

## 5. Spatial autocorrelation

Global Moran's I of log unit price with 8-nearest-neighbour, row-standardised weights and 999 permutations
(`data/outputs/morans_i.json`):

| Statistic | Value |
|---|---|
| Moran's I | **0.662** |
| Expected I | −0.003 |
| z (simulation) | 25.08 |
| p (simulation) | 0.001 |

Land prices are therefore strongly clustered: nearby parcels have similar unit prices, far more than would be
expected by chance. This justifies spatial features and, importantly, spatial (not random) cross-validation.

Local Moran's I (LISA, p < 0.05): **76 high-high**, **57 low-low**, 4 low-high, 1 high-low, 169 not significant.

![Moran scatter plot](../data/outputs/figures/moran_scatter.png)
![LISA cluster map](../data/outputs/figures/lisa_map.png)

**Interpretation [CHECK against the map]:** high-high clusters lie in the north-west of the district — the
urban core around Köseköy, the district centre and the D-100 / TEM / railway corridor — with a second group in
the centre-south of the urban belt. Low-low clusters lie in the rural east (Eşme / Avluburun / Ketenciler side)
and in the mountainous south. libpysal reported that the KNN graph has two disconnected components (an isolated
group of points); this does not change the conclusion but should be mentioned.

## 6. Model development and evaluation

- **Models:** Random Forest (scikit-learn), XGBoost and LightGBM; target = log(TL/m²), predictions
  back-transformed to TL/m².
- **Validation:** 5-fold **spatial block cross-validation** — the area is divided into 1,500 m blocks
  (80 blocks contain listings) and whole blocks are held out with GroupKFold, so the model is always tested
  on locations it has not seen. Random CV would overestimate accuracy because of the autocorrelation in §5.
- **Tuning:** grid search, 16 configurations per model (48 runs, all in
  `data/outputs/hyperparameter_tuning.csv`); the best configuration per model is reported.

**Table: model comparison (spatial CV)** — `data/outputs/model_comparison.md`

| Model | R² | RMSE (TL/m²) | MAE (TL/m²) | MAPE (%) | R² (log) | R² fold std | Best parameters |
|---|---|---|---|---|---|---|---|
| **LightGBM** | **0.536** | **4,657** | 2,605 | 33.9 | 0.775 | 0.188 | 300 trees, 31 leaves, lr 0.03, min_child_samples 10, subsample 0.8, colsample 0.8 |
| Random Forest | 0.534 | 4,664 | 2,602 | 33.1 | 0.775 | 0.200 | 600 trees, no depth limit, min_samples_leaf 3, max_features 0.6 |
| XGBoost | 0.528 | 4,697 | 2,619 | 33.4 | 0.775 | 0.212 | 300 trees, depth 5, lr 0.03, min_child_weight 5, subsample 0.8, colsample 0.8 |

The three models are very close; LightGBM has the best R² and RMSE and was saved as **model v2** in the model
registry (`data/models/registry.json`). The earlier v1 (Random Forest on 118 listings, 2026-12-01) reached
R² = 0.434, so the larger dataset improved accuracy. The high R² on the log scale (0.775) versus the TL/m²
scale (0.536) shows that the model ranks parcels well but has larger absolute errors for the most expensive
parcels.

![Observed vs predicted (spatial CV)](../data/outputs/figures/observed_vs_predicted.png)

### 6.1 Explainability (SHAP)

SHAP values of the LightGBM model (`data/outputs/shap_importance.csv`, mean |SHAP| on the log scale):

| Rank | Feature | Mean \|SHAP\| | Effect |
|---|---|---|---|
| 1 | imar_tarla | 0.287 | agricultural zoning strongly lowers unit price |
| 2 | night_lights | 0.139 | brighter (more urban, more active) surroundings raise price |
| 3 | area_m2 | 0.100 | larger parcels have lower unit prices |
| 4 | dist_school | 0.078 | being far from schools lowers price |
| 5 | mndwi | 0.073 | low water index lowers price; higher values (wetter surroundings, lake side) raise it |
| 6 | dist_rail_station | 0.051 | being far from rail stations lowers price |
| 7 | dist_main_road | 0.034 | far from main roads lowers price |
| 8 | tree_share | 0.030 | forested surroundings (villa / tourism areas) raise price |
| 9 | builtup_change | 0.030 | recent built-up growth slightly raises price |
| 10 | emsal | 0.028 | higher floor-area ratio raises price |

![SHAP summary](../data/outputs/figures/shap_summary.png)
![SHAP importance](../data/outputs/figures/shap_importance_bar.png)

Dependence plots: `shap_dependence_imar_tarla.png`, `shap_dependence_night_lights.png`,
`shap_dependence_area_m2.png`, `shap_dependence_dist_school.png` (in `data/outputs/figures/`).
Owner listings (*sahibinden*) get a small positive SHAP value, i.e. owners ask slightly more than agencies.

## 7. Land value mapping

The best model was applied to a 30 m grid covering the district (769 × 713 cells, **312,639 cells** inside the
boundary). Because grid cells have no listing attributes, a typical parcel is evaluated everywhere: *konut*
zoning, *müstakil* deed, agency seller, 1,100 m², emsal 0.30, gabari 6.5 m (the medians of the training data).
The price index is the predicted value divided by the study-area median × 100.

- Predicted value: median **5,333 TL/m²**, interquartile range 3,247 – 8,682 TL/m², range 1,949 – 25,668 TL/m²
  (`data/outputs/grid_predictions.json`, `pred_tl_m2.tif`, `price_index.tif`).
- The grid median is lower than the listing median (9,533 TL/m²) because most of the district's area is rural
  and mountainous, whereas listings concentrate in and around settlements.

![Land value and price index maps](../data/outputs/figures/land_value_maps.png)

**Mahalle price index** (median predicted TL/m² per mahalle, `data/outputs/mahalle_price_index.csv`):

| Highest | TL/m² | Index | | Lowest | TL/m² | Index |
|---|---|---|---|---|---|---|
| İstasyon | 21,306 | 399 | | Pazarçayırı | 2,419 | 45 |
| Ertuğrul Gazi | 18,835 | 353 | | Sultaniye | 2,512 | 47 |
| Ataevler | 17,388 | 326 | | Eşmeahmediye | 3,053 | 57 |
| Dumlupınar | 16,440 | 308 | | Serinlik | 3,224 | 60 |
| Köseköy | 15,823 | 297 | | Havluburun | 3,366 | 63 |

The pattern matches the LISA result: the urban core along the transport corridor in the north-west is the
most valuable, villages in the east and the mountainous south the least.

## 8. Decision support system

**Hosted at <https://cme434-kartepe-land-value.streamlit.app>** (Streamlit Community Cloud, Python 3.12,
deployed from the `main` branch).

- **Architecture:** Streamlit + Folium front end; the Python package `landval/` as back end (local feature
  engine on the stored rasters and OSM layers, trained model loaded from the model registry, pre-computed
  30 m grid). No Google Earth Engine or Google API is called at runtime, so the system is standalone.
- **Every page** shows the project title, both group members with student numbers, the supervisor and a
  disclaimer that results are guidance only and not an official appraisal by a licensed valuation expert.

| Page | What it does |
|---|---|
| Value map | Predicted TL/m² or price index map; click anywhere to value a parcel with chosen attributes |
| Fair-price check | Compares an asking price with the model estimate: underpriced / fair / overpriced (±15 %) |
| Search by budget | Searches the listings by budget, area (m²) and zoning (*imar durumu*) |
| Filter & visualise | Filters the listings and model results and shows them on the map |
| Scenarios | What-if analysis, e.g. a higher emsal or a new station / school / park nearby |
| Price index map | Mahalle price index map and table |
| Upload data | Upload new listings (CSV) or feature points; validation report |
| Update model | Retrain with uploaded data; shows before/after metrics, new version and date |
| Download | Download valuations, grid predictions, price index, model comparison and tuning results |
| About & model | Method, data sources, model comparison, Moran's I, SHAP figures |

[TODO: add one screenshot per page from the hosted app (10 screenshots).]

## 9. Findings and discussion

**Main findings**

1. Zoning dominates: agricultural land (*tarla*) is worth roughly a quarter of residential land per m²
   (median 2,419 vs 10,549 TL/m²), and the model's largest SHAP effect is `imar_tarla`.
2. Urban intensity and accessibility come next: night-time lights and distances to schools, rail stations and
   main roads, which together describe the D-100 / TEM / railway corridor.
3. Larger parcels have lower unit prices (a well-known size discount).
4. Prices are strongly spatially clustered (Moran's I = 0.662): a high-value north-western urban core and
   low-value rural east and mountainous south.

**Limitations**

- Asking prices are not transaction prices; sellers' expectations may be above market value.
- The collection window was short (1–5 December 2026) and the sample (307) is modest, so the model reflects
  the market at the end of 2026 and has higher uncertainty in areas with few listings (e.g. the south).
- Exclusions (partial shares, parcels with buildings, unlocatable parcels) make the sample cleaner but may
  under-represent some market segments.
- Moderate accuracy in TL/m² (R² = 0.536, MAPE ≈ 34 %): the system is a decision-support tool, not an appraisal.
- The value map assumes one typical parcel everywhere; zoning is not mapped spatially (no zoning-plan layer).
- Some features are coarse (VIIRS ~463 m) or older (WorldCover 2021).

**Possible improvements**

- Add official zoning plans (*imar planı*) and transaction data (e.g. TKGM / municipality valuations).
- Collect listings repeatedly over time to model price trends.
- Add travel-time accessibility on the road network instead of straight-line distances.

[TODO: discuss what surprised us and how the results compare with local knowledge.]

## 10. Conclusion

We showed that a fully open, reproducible pipeline — manually collected listings located through official
cadastral data, Google Earth Engine and OpenStreetMap features, spatially validated machine learning and SHAP
— can produce a credible land value map and price index for Kartepe and deliver it through a hosted web GIS.
LightGBM explained 54 % of the variance in unit price (78 % on the log scale) under strict spatial
cross-validation, and the drivers it learned (zoning, urban intensity, accessibility, parcel size) agree with
land-economics theory. The system can support buyers, appraisers and planners as a transparent first estimate,
and it can be retrained as new listings are uploaded.

[TODO: rewrite in our own words.]

## References

[CHECK: format all references in the citation style the course requires.]

- Anselin, L. (1995). Local indicators of spatial association — LISA. *Geographical Analysis*, 27(2), 93–115.
- Boeing, G. (2017). OSMnx: New methods for acquiring, constructing, analyzing, and visualizing complex street networks. *Computers, Environment and Urban Systems*, 65, 126–139.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proc. 22nd ACM SIGKDD*, 785–794.
- Gorelick, N., et al. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, 202, 18–27.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
- Moran, P. A. P. (1950). Notes on continuous stochastic phenomena. *Biometrika*, 37(1/2), 17–23.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Rey, S. J., & Anselin, L. (2007). PySAL: A Python library of spatial analytical methods. *The Review of Regional Studies*, 37(1), 5–27.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.
- Rosen, S. (1974). Hedonic prices and implicit markets: Product differentiation in pure competition. *Journal of Political Economy*, 82(1), 34–55.
- Data: OpenStreetMap contributors (ODbL); Copernicus Sentinel-2 and Copernicus DEM GLO-30 (ESA / European Union); ESA WorldCover 10 m 2021 v200; JRC GHSL GHS-BUILT-S R2023A; NOAA VIIRS DNB monthly composites; TKGM Parsel Sorgu (parselsorgu.tkgm.gov.tr).
- Software: Streamlit, Folium, GeoPandas, rasterio, esda/libpysal, SHAP.

[TODO: add 2–3 land-valuation papers (ideally one on Türkiye) found by us.]

## Appendix A (PRIVATE — not on GitHub): listing references

**Add this appendix only in the submitted Word/PDF file, never in the repository.**  
Table of İlan No, İlan Tarihi and URL for the 307 listings, from `data/private/report_appendix_listings.csv`
(created by the pipeline on our own computer; `data/private/` is excluded from git).

## Appendix B: member contributions

[TODO: each member writes what they did — e.g. listing collection and checking, TKGM locations, GEE exports,
OSM layers, feature engineering, modelling, web app, deployment, report sections. Contributions must also
be visible in each member's own GitHub commits.]

| Member | Contributions |
|---|---|
| Ali Suliman (2310213505) | [TODO] |
| Ahmed Aldergham (2110213580) | [TODO] |
