"""Refresh the listings section of PROGRESS.md from the private collection sheets.

Only COUNTS are written (no İlan No, URL, Ada/Parsel), so PROGRESS.md stays safe to publish.

    python scripts/update_progress.py [private_dir]
    (default private_dir: ~/Documents/cme434_listings)
"""
from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from landval.config import load_config  # noqa: E402
from landval.schema import clean_listings  # noqa: E402

TARGET = 300
START, END = "<!-- listings:start -->", "<!-- listings:end -->"


def _read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, dtype=str, encoding="utf-8-sig") if p.exists() else pd.DataFrame()


def section(private: Path) -> tuple[str, int]:
    cfg = load_config()
    raw = _read(private / "listings.csv")
    excl = _read(private / "excluded.csv")
    checks = _read(private / "coordinate_checks.csv")
    if len(raw):
        has_xy = raw["latitude"].fillna("").str.strip().ne("") & raw["longitude"].fillna("").str.strip().ne("")
        clean, errs = clean_listings(raw[has_xy], cfg["study_area"]["bbox"])
        n_valid, n_err, n_noxy = len(clean), int(errs["row"].nunique()) if len(errs) else 0, int((~has_xy).sum())
        imar = clean["imar_durumu"].value_counts().to_dict()
        mah = raw.loc[has_xy, "mahalle"].nunique() if "mahalle" in raw else 0
        dates = pd.to_datetime(raw["ilan_tarihi"], dayfirst=True, errors="coerce")
    else:
        n_valid = n_err = n_noxy = mah = 0
        imar, dates = {}, pd.Series(dtype="datetime64[ns]")
    tkgm_ids = set(checks["ilan_no"].astype(str)) if len(checks) else set()
    used_ids = list(raw.loc[has_xy, "ilan_no"].astype(str)) if len(raw) else []
    n_tkgm = sum(i in tkgm_ids for i in used_ids)
    n_map = len(used_ids) - n_tkgm
    pct = 100 * n_valid / TARGET
    bar = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
    period = f"{dates.min():%d.%m.%Y} – {dates.max():%d.%m.%Y}" if dates.notna().any() else "–"
    lines = [
        START,
        f"## Listings: {n_valid} / {TARGET}",
        "",
        f"`{bar}` {pct:.1f} %",
        "",
        "| Status | Count |",
        "|---|---|",
        f"| Valid (complete, passes validation) | {n_valid} |",
        f"| Waiting for coordinates | {n_noxy} |",
        f"| Failing validation | {n_err} |",
        f"| Excluded (ambiguous / unusable, kept in `excluded.csv`) | {len(excl)} |",
        f"| **Total reviewed** | **{n_valid + n_noxy + n_err + len(excl)}** |",
        "",
        f"İmar mix: {', '.join(f'{k} {v}' for k, v in sorted(imar.items(), key=lambda kv: -kv[1])) or '–'}  ",
        f"Mahalle covered: {mah} · Listing dates: {period}",
        "",
        "| Coordinate source (listings in the sheet) | Count |",
        "|---|---|",
        f"| TKGM Parsel Sorgu (Ada/Parsel, area verified) | {n_tkgm} |",
        f"| Listing map | {n_map} |",
        END,
    ]
    return "\n".join(lines), n_valid


def main():
    private = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Documents" / "cme434_listings"
    prog = ROOT / "PROGRESS.md"
    text = prog.read_text(encoding="utf-8")
    block, n = section(private)
    if START in text:
        text = re.sub(re.escape(START) + r".*?" + re.escape(END), block, text, flags=re.S)
    else:
        raise SystemExit(f"Markers {START} / {END} not found in PROGRESS.md")
    text = re.sub(r"Last updated: \d{4}-\d{2}-\d{2}", f"Last updated: {date.today().isoformat()}", text)
    text = re.sub(r"Manual listing collection: \*\*\d+ / 300\*\*", f"Manual listing collection: **{n} / 300**", text)
    prog.write_text(text, encoding="utf-8")
    print(f"PROGRESS.md updated: {n} / {TARGET} valid listings")


if __name__ == "__main__":
    main()
