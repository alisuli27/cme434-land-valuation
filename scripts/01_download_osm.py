"""Download the study-area boundary and the OpenStreetMap layers used for the accessibility
features, and store them locally in data/vector/*.gpkg (run ONCE while preparing the data;
the web app never calls OSM / Overpass at runtime).

    python scripts/01_download_osm.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from landval.config import load_config, paths  # noqa: E402


def main():
    import osmnx as ox

    cfg = load_config()
    P = paths(cfg)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(P.data / ".osm_cache")
    ox.settings.requests_timeout = 300

    sa_cfg = cfg["study_area"]
    try:
        sa = ox.geocode_to_gdf(sa_cfg["osm_query"])
        print(f"Boundary: {sa_cfg['osm_query']} -> {sa.iloc[0].get('display_name', '')}")
    except Exception as e:  # fall back to the bbox
        print(f"Geocoding failed ({e}); using the bbox from config.yaml")
        sa = gpd.GeoDataFrame({"name": [sa_cfg["name"]]}, geometry=[box(*sa_cfg["bbox"])], crs="EPSG:4326")
    sa[["geometry"]].assign(name=sa_cfg["name"]).to_file(P.vector / "study_area.gpkg", driver="GPKG")

    search = sa.to_crs(cfg["crs"]).buffer(sa_cfg.get("osm_margin_m", 5000)).to_crs("EPSG:4326").union_all()
    log = {"date": date.today().isoformat(), "source": "OpenStreetMap via Overpass (osmnx)",
           "license": "ODbL, (c) OpenStreetMap contributors", "layers": {}}
    for name, tags in cfg["osm_layers"].items():
        poly = sa.union_all() if name == "mahalle" else search
        try:
            g = ox.features_from_polygon(poly, tags=tags)
        except Exception as e:
            print(f"  {name:<14} FAILED: {e}")
            continue
        g = g.reset_index()
        if name == "mahalle":
            g = g[g.geom_type.isin(["Polygon", "MultiPolygon"])]
        keep = [c for c in ("element", "id", "name", *tags.keys()) if c in g.columns]
        g = g[keep + ["geometry"]].copy()
        for c in keep:
            g[c] = g[c].astype(str)
        g.to_file(P.vector / f"{name}.gpkg", driver="GPKG")
        log["layers"][name] = {"tags": tags, "features": int(len(g))}
        print(f"  {name:<14} {len(g):>6} features")
    (P.vector / "osm_download.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
