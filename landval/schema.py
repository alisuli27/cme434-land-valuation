"""Listing schema: column names, Turkish-text normalisation, parsing, validation and
encoding of the advertisement (ad) attributes into model features."""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

# Columns of the manual collection sheet (data/templates/listings_template.csv)
LISTING_COLUMNS = [
    "ilan_no", "ilan_tarihi", "url", "imar_durumu", "m2", "fiyat_tl", "kaks_emsal",
    "gabari", "tapu_durumu", "kimden", "latitude", "longitude",
]
REQUIRED_COLUMNS = ["m2", "fiyat_tl", "imar_durumu", "latitude", "longitude"]
PRIVATE_COLUMNS = ["ilan_no", "url"]           # never published (report appendix only)

# Accept the headers people usually type in Excel
ALIASES = {
    "ilan no": "ilan_no", "ilanno": "ilan_no", "ilan_numarasi": "ilan_no",
    "ilan tarihi": "ilan_tarihi", "tarih": "ilan_tarihi", "date": "ilan_tarihi",
    "link": "url", "imar durumu": "imar_durumu", "imar": "imar_durumu",
    "m²": "m2", "m^2": "m2", "metrekare": "m2", "alan": "m2", "area_m2": "m2",
    "fiyat": "fiyat_tl", "fiyat (tl)": "fiyat_tl", "price": "fiyat_tl", "price_tl": "fiyat_tl",
    "kaks": "kaks_emsal", "emsal": "kaks_emsal", "kaks (emsal)": "kaks_emsal",
    "tapu durumu": "tapu_durumu", "tapu": "tapu_durumu",
    "lat": "latitude", "enlem": "latitude", "y_lat": "latitude",
    "lon": "longitude", "lng": "longitude", "long": "longitude", "boylam": "longitude",
}

IMAR_CATEGORIES = ["konut", "ticari", "ticari_konut", "villa", "sanayi", "turizm",
                   "tarla", "bag_bahce", "diger"]
TAPU_CATEGORIES = ["mustakil", "hisseli", "kat_irtifaki", "diger"]

AD_FEATURES = (["area_m2", "emsal", "gabari_m"]
               + [f"imar_{c}" for c in IMAR_CATEGORIES]
               + [f"tapu_{c}" for c in TAPU_CATEGORIES]
               + ["kimden_sahibinden"])

_TR = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "â": "a", "î": "i", "û": "u"})


def norm_text(s) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = str(s).replace("İ", "i").replace("I", "ı").lower().translate(_TR)
    return re.sub(r"\s+", " ", s).strip()


def norm_imar(s) -> str:
    t = norm_text(s)
    if not t or "belirtil" in t:
        return "diger"
    if "ticari" in t and "konut" in t:
        return "ticari_konut"
    if "villa" in t:
        return "villa"
    if "konut" in t:
        return "konut"
    if "ticari" in t:
        return "ticari"
    if any(k in t for k in ("sanayi", "depo", "antrepo")):
        return "sanayi"
    if any(k in t for k in ("turizm", "otel")):
        return "turizm"
    if "tarla" in t:
        return "tarla"
    if any(k in t for k in ("bag", "bahce", "zeytin")):
        return "bag_bahce"
    return t if t in IMAR_CATEGORIES else "diger"


def norm_tapu(s) -> str:
    t = norm_text(s)
    if "hisse" in t:
        return "hisseli"
    if "mustakil" in t:
        return "mustakil"
    if "kat" in t:          # kat irtifakı / kat mülkiyeti
        return "kat_irtifaki"
    return t if t in TAPU_CATEGORIES else "diger"


def norm_kimden(s) -> str:
    t = norm_text(s)
    return "sahibinden" if "sahib" in t else ("emlak" if t else "emlak")


def parse_number(v, thousands_hint: bool = False) -> float:
    """Parse Turkish/English formatted numbers: '1.250.000 TL', '1,25', '0.30', 'Serbest'."""
    if v is None:
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v) if not (isinstance(v, float) and math.isnan(v)) else np.nan
    s = re.sub(r"[^0-9.,\-]", "", str(v))
    if not s or s in "-.,":
        return np.nan
    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    else:
        sep = "," if "," in s else ("." if "." in s else None)
        if sep:
            parts = s.split(sep)
            if len(parts) > 2:
                s = "".join(parts)
            elif thousands_hint and len(parts[1]) == 3:
                s = "".join(parts)
            else:
                s = parts[0] + "." + parts[1]
    try:
        return float(s)
    except ValueError:
        return np.nan


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    ren = {}
    for c in df.columns:
        k = norm_text(c).replace("_", " ").strip()
        k2 = k.replace(" ", "_")
        if k2 in LISTING_COLUMNS:
            ren[c] = k2
        elif k in ALIASES:
            ren[c] = ALIASES[k]
        elif k2 in ALIASES:
            ren[c] = ALIASES[k2]
    return df.rename(columns=ren)


def clean_listings(df: pd.DataFrame, bbox: list[float] | None = None,
                   tolerance_deg: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and normalise raw listings.

    Returns (clean_df, errors_df). Rows with errors are excluded from clean_df.
    errors_df has columns row (1-based, as in Excel incl. header -> row+2), column, message.
    """
    df = standardise_columns(df.copy())
    errors: list[dict] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append({"row": None, "column": ", ".join(missing),
                       "message": f"Missing required column(s): {', '.join(missing)}. "
                                  f"Use the template columns: {', '.join(LISTING_COLUMNS)}"})
        return pd.DataFrame(columns=LISTING_COLUMNS + ["unit_tl_m2"]), pd.DataFrame(errors)
    for c in LISTING_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan

    out = pd.DataFrame(index=df.index)
    out["ilan_no"] = df["ilan_no"].astype("string").str.strip()
    out["ilan_tarihi"] = pd.to_datetime(df["ilan_tarihi"], errors="coerce", dayfirst=True).dt.date
    out["url"] = df["url"].astype("string")
    out["imar_durumu"] = df["imar_durumu"].map(norm_imar)
    out["m2"] = df["m2"].map(lambda v: parse_number(v, thousands_hint=True))
    out["fiyat_tl"] = df["fiyat_tl"].map(lambda v: parse_number(v, thousands_hint=True))
    out["kaks_emsal"] = df["kaks_emsal"].map(parse_number)
    out["gabari"] = df["gabari"].map(parse_number)
    out["tapu_durumu"] = df["tapu_durumu"].map(norm_tapu)
    out["kimden"] = df["kimden"].map(norm_kimden)
    out["latitude"] = df["latitude"].map(parse_number)
    out["longitude"] = df["longitude"].map(parse_number)

    bad = pd.Series(False, index=df.index)

    def flag(mask, col, msg):
        nonlocal bad
        for i in df.index[mask & ~bad]:
            errors.append({"row": int(df.index.get_loc(i)) + 2, "column": col, "message": msg})
        bad = bad | mask

    flag(out["m2"].isna() | (out["m2"] <= 0), "m2", "m2 must be a positive number")
    flag(out["fiyat_tl"].isna() | (out["fiyat_tl"] <= 0), "fiyat_tl", "fiyat_tl must be a positive number")
    flag(out["latitude"].isna() | out["longitude"].isna(), "latitude/longitude", "coordinate missing or not numeric")
    flag((out["latitude"].abs() > 90) | (out["longitude"].abs() > 180), "latitude/longitude",
         "coordinate out of range (use decimal degrees, WGS84)")
    # a common mistake: lat and lon swapped (Türkiye: lat 36-42, lon 26-45)
    lat_tr = (35.8, 42.2)
    lon_tr = (25.6, 44.9)
    flag(out["longitude"].between(*lat_tr) & ~out["latitude"].between(*lat_tr)
         & out["latitude"].between(*lon_tr), "latitude/longitude",
         "latitude and longitude look swapped")
    if bbox:
        minx, miny, maxx, maxy = bbox
        t = tolerance_deg
        outside = ~(out["longitude"].between(minx - t, maxx + t) & out["latitude"].between(miny - t, maxy + t))
        flag(outside, "latitude/longitude", f"point is outside the study area bbox {bbox}")
    out["unit_tl_m2"] = out["fiyat_tl"] / out["m2"]
    flag((out["unit_tl_m2"] < 1) | (out["unit_tl_m2"] > 1_000_000), "fiyat_tl/m2",
         "unit price outside 1 - 1,000,000 TL/m2 (check the price and area)")
    has_id = out["ilan_no"].notna() & (out["ilan_no"] != "")
    dup = has_id & out["ilan_no"].duplicated(keep="first")
    flag(dup, "ilan_no", "duplicate İlan No (kept the first one)")

    clean = out[~bad].reset_index(drop=True)
    return clean, pd.DataFrame(errors, columns=["row", "column", "message"])


def encode_ad_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn cleaned listing attributes into numeric model features (fixed vocabulary)."""
    X = pd.DataFrame(index=df.index)
    X["area_m2"] = df["m2"].astype(float)
    X["emsal"] = df["kaks_emsal"].astype(float)
    X["gabari_m"] = df["gabari"].astype(float)
    imar = df["imar_durumu"].map(norm_imar)
    for c in IMAR_CATEGORIES:
        X[f"imar_{c}"] = (imar == c).astype(np.int8)
    tapu = df["tapu_durumu"].map(norm_tapu)
    for c in TAPU_CATEGORIES:
        X[f"tapu_{c}"] = (tapu == c).astype(np.int8)
    X["kimden_sahibinden"] = (df["kimden"].map(norm_kimden) == "sahibinden").astype(np.int8)
    return X[AD_FEATURES]


def template_frame() -> pd.DataFrame:
    return pd.DataFrame([{
        "ilan_no": "1234567890", "ilan_tarihi": "2026-11-05", "url": "https://...",
        "imar_durumu": "Konut", "m2": 500, "fiyat_tl": 3500000, "kaks_emsal": 0.30,
        "gabari": 6.5, "tapu_durumu": "Müstakil Parsel", "kimden": "Emlak Ofisinden",
        "latitude": 40.7530, "longitude": 30.0250,
    }], columns=LISTING_COLUMNS)
