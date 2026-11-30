# Listing collection guide (manual)

> “Collect the listings manually from publicly visible real-estate listings. Automated scraping tools or bots are
> not allowed. Follow the terms of use of every website you use.” — project brief

**Target:** ≥ 300 *Satılık Arsa* listings in **Kartepe (Kocaeli)**, all within the collection window
(`config.yaml → study_area.collection_start / collection_end`, e.g. 20.10.2026 – 15.12.2026).
Tip: split the mahalleler between the two members and aim for ~330 to leave room for rejected rows.

## Sheet

Copy `data/templates/listings_template.csv`, open it in Excel / Google Sheets, one row per listing, then save it as
**CSV UTF-8** to `data/raw/listings.csv` (this folder is git-ignored = private).

| Column | What to write | Example |
|---|---|---|
| `ilan_no` | İlan No | 1234567890 |
| `ilan_tarihi` | İlan Tarihi (dd.mm.yyyy) | 05.11.2026 |
| `url` | listing link (reference, private) | https://… |
| `imar_durumu` | as written in the ad | Konut / Ticari + Konut / Tarla / Villa … |
| `m2` | parcel area | 500 |
| `fiyat_tl` | price | 3.500.000 |
| `kaks_emsal` | Kaks (Emsal); empty if “Belirtilmemiş” | 0,30 |
| `gabari` | Gabari; empty or “Serbest” if not given | 6.50 |
| `tapu_durumu` | Tapu Durumu | Müstakil Parsel / Hisseli Tapu |
| `kimden` | Kimden | Sahibinden / Emlak Ofisinden |
| `latitude`, `longitude` | parcel centroid, decimal degrees (WGS84) | 40.753012, 30.025144 |

Turkish number formats (`3.500.000`, `0,30`) are accepted.

## Coordinates

1. Open the listing's **Konum / map** tab and find the marked parcel.
2. Find the same spot in Google Maps / OpenStreetMap (satellite view helps), **right-click the parcel centre** →
   the first line is `lat, lon` → copy it into the two columns.
3. If the ad only shows an approximate area, place the point at the centre of the shown area and note it.

## Rules

* **Never** record seller names or phone numbers.
* Keep the URL of every listing (private reference, report appendix only).
* Skip duplicates (same parcel posted twice) and listings outside Kartepe.
* Run `python scripts/02_build_dataset.py` regularly: invalid rows are listed in
  `data/outputs/listing_validation_errors.csv` with the row number and the reason.
