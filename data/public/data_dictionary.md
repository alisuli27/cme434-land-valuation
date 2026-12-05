# Data dictionary - A GIS and ML-Based Land Parcel Valuation System for Decision Support

Study area: **Kartepe (Kocaeli), Türkiye**  
Listing collection window: 2026-12-01 to 2026-12-05  
Group: Ali Suliman (2310213505), Ahmed Aldergham (2110213580)  
Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

## Listing (ad) attributes

| Column | Unit | Description / source |
|---|---|---|
| `ilan_no` | - | Listing ID on the real-estate site (PRIVATE: report appendix only) |
| `url` | - | Listing URL, kept as reference (PRIVATE: report appendix only) |
| `ilan_tarihi` | date | Listing date (manual collection) |
| `imar_durumu` | category | Zoning status, normalised: konut, ticari, ticari_konut, villa, sanayi, turizm, tarla, bag_bahce, diger |
| `m2 / area_m2` | m2 | Parcel area from the listing |
| `fiyat_tl` | TL | Asking price from the listing |
| `kaks_emsal / emsal` | ratio | Floor-area ratio (KAKS / Emsal) from the listing; NaN if not given |
| `gabari / gabari_m` | m | Maximum building height from the listing; NaN if 'Serbest' or not given |
| `tapu_durumu` | category | Title deed status: mustakil, hisseli, kat_irtifaki, diger |
| `kimden` | category | Seller type: sahibinden (owner) or emlak (agency / company / bank) |
| `latitude, longitude` | degrees (WGS84) | Parcel centre from TKGM Parsel Sorgu (searched by mahalle + Ada/Parsel, deed area checked) |
| `x, y` | m (EPSG:32636) | Projected coordinates of the parcel centroid |
| `unit_tl_m2` | TL/m2 | LABEL: fiyat_tl / m2 |
| `imar_<class>` | 0/1 | One-hot encoding of imar_durumu |
| `tapu_<class>` | 0/1 | One-hot encoding of tapu_durumu |
| `kimden_sahibinden` | 0/1 | 1 if the seller is the owner |

## Remote-sensing features (Google Earth Engine exports, stored locally)

| Column | Unit | Neighbourhood | Source | Resolution |
|---|---|---|---|---|
| `ndvi` | index (-1..1) | mean within 250 m | Sentinel-2 L2A (COPERNICUS/S2_SR_HARMONIZED), cloud-masked median, collection window | 10 m native, exported at 30 m |
| `ndbi` | index (-1..1) | mean within 250 m | Sentinel-2 L2A (B11, B8), cloud-masked median, collection window | 20 m native, exported at 30 m |
| `mndwi` | index (-1..1) | mean within 250 m | Sentinel-2 L2A (B3, B11), cloud-masked median, collection window | 20 m native, exported at 30 m |
| `night_lights` | nW/cm2/sr | mean within 500 m | VIIRS DNB monthly (NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG), 12-month median | ~463 m |
| `elevation` | m | value at point | Copernicus DEM GLO-30 (COPERNICUS/DEM/GLO30) | 30 m |
| `slope` | degrees | mean within 90 m | Derived from Copernicus DEM GLO-30 (ee.Terrain.slope) | 30 m |
| `builtup_share` | share (0-1) | mean within 500 m | ESA WorldCover v200 (2021), class 50 Built-up | 10 m native, exported at 30 m (mode) |
| `tree_share` | share (0-1) | mean within 500 m | ESA WorldCover v200 (2021), class 10 Tree cover | 10 m native, exported at 30 m (mode) |
| `cropland_share` | share (0-1) | mean within 500 m | ESA WorldCover v200 (2021), class 40 Cropland | 10 m native, exported at 30 m (mode) |
| `builtup_change` | m2 built surface per 100 m cell (2020 minus 2000) | mean within 500 m | GHSL GHS-BUILT-S R2023A (JRC/GHSL/P2023A/GHS_BUILT_S), epochs 2000 and 2020 | 100 m |

## GIS / accessibility features (OpenStreetMap, stored locally)

| Column | Unit | Description | Source |
|---|---|---|---|
| `dist_district_centre` | m | Euclidean distance to nearest Kartepe district centre (municipality) | OpenStreetMap amenity=townhall 'T.C. Kartepe Belediyesi' (retrieved 2026-12-01) |
| `dist_izmit_centre` | m | Euclidean distance to nearest İzmit (Kocaeli) city centre | Manually digitised point |
| `dist_main_road` | m | Euclidean distance to nearest Main road (motorway/trunk/primary/secondary) | OpenStreetMap layer `main_roads` (downloaded 2026-11-30, (c) OSM contributors, ODbL) |
| `dist_rail_station` | m | Euclidean distance to nearest Rail / metro / tram station | OpenStreetMap layer `rail_stations` (downloaded 2026-11-30, (c) OSM contributors, ODbL) |
| `dist_bus_stop` | m | Euclidean distance to nearest Bus stop / bus station | OpenStreetMap layer `bus_stops` (downloaded 2026-11-30, (c) OSM contributors, ODbL) |
| `dist_school` | m | Euclidean distance to nearest School / kindergarten | OpenStreetMap layer `schools` (downloaded 2026-11-30, (c) OSM contributors, ODbL) |
| `dist_hospital` | m | Euclidean distance to nearest Hospital / clinic | OpenStreetMap layer `hospitals` (downloaded 2026-11-30, (c) OSM contributors, ODbL) |
| `dist_park` | m | Euclidean distance to nearest Park / garden / playground | OpenStreetMap layer `parks` (downloaded 2026-11-30, (c) OSM contributors, ODbL) |
| `dist_water` | m | Euclidean distance to nearest Water body / coastline / river (Sapanca lake, İzmit gulf) | OpenStreetMap layer `water` (downloaded 2026-11-30, (c) OSM contributors, ODbL) |
| `dist_industry` | m | Euclidean distance to nearest Industrial land use | OpenStreetMap layer `industry` (downloaded 2026-11-30, (c) OSM contributors, ODbL) |

Total model features: 37 (17 ad-detail columns incl. one-hot, 10 remote-sensing, 10 accessibility).
