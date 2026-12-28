"""Files for other programs: Google Earth (KML), GIS (GeoJSON) and spreadsheets (CSV)."""
from __future__ import annotations
import csv
import json
from html import escape
from pathlib import Path
from shapely import wkt
from shapely.geometry import mapping
from .borders import label
from .models import champion


def google_links(lon, lat, km=3.0) -> dict:
    """Opens the place in Google's own viewers, for looking by eye. No Google picture is copied or analysed."""
    return dict(earth=f"https://earth.google.com/web/@{lat:.5f},{lon:.5f},5000a,{km * 1500:.0f}d,35y,0h,0t,0r",
                maps=f"https://www.google.com/maps/@?api=1&map_action=map&center={lat:.5f}%2C{lon:.5f}&zoom=14&basemap=satellite")


def kml(db, path: Path) -> int:
    label(db)
    colour = {"growing": "ffe07d25", "shrinking": "ff3072f4", "drained": "ff3d3cdc", "retreating": "ff3072f4", "advancing": "ffe07d25"}       # KML order is aabbggrr
    sites = db.all("SELECT s.*, a.behaviour FROM sites s LEFT JOIN analyses a ON a.site_id=s.id WHERE s.status='confirmed' ORDER BY s.kind, s.area_km2 DESC")
    parts = ['<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Himal Watch</name>']
    for kind, title in (("lake", "Glacial lakes"), ("glacier", "Glaciers"), ("tongue", "Lower ends of glaciers")):
        parts.append(f"<Folder><name>{title}</name>")
        for s in (x for x in sites if x["kind"] == kind):
            c = colour.get(s["behaviour"], "ffffffff")
            g = wkt.loads(s["geom"])
            rings = "".join("<Polygon><outerBoundaryIs><LinearRing><coordinates>" + " ".join(f"{x:.6f},{y:.6f}" for x, y in p.exterior.coords)
                            + "</coordinates></LinearRing></outerBoundaryIs></Polygon>" for p in getattr(g, "geoms", [g]))
            parts.append(f"<Placemark><name>{escape(s['name'] or s['id'])}</name><description>{escape(s['country'] or '')}. {escape((s['behaviour'] or 'not studied yet').capitalize())}, "
                         f"{s['area_km2']:.3f} km2 on {s['ref_date'] or 'import'}</description><Style><LineStyle><color>{c}</color><width>2.5</width></LineStyle>"
                         f"<PolyStyle><fill>0</fill></PolyStyle></Style><MultiGeometry>{rings}</MultiGeometry></Placemark>")
        parts.append("</Folder>")
    path.write_text("".join(parts) + "</Document></kml>", encoding="utf-8")
    return len(sites)


def geojson(db, cfg, path: Path) -> int:
    """Every measured outline of every date, ready for QGIS."""
    v = champion(db, cfg)[0]
    feats = [dict(type="Feature", geometry=mapping(wkt.loads(r["wkt"])), properties={k: r[k] for k in ("site_id", "name", "kind", "date", "area_km2", "sigma_km2", "provider", "scene")})
             for r in db.all("SELECT o.wkt, m.*, s.name, s.kind, i.provider, i.scene FROM outlines o JOIN measurements m ON m.image_id=o.image_id AND m.model=o.model "
                             "JOIN sites s ON s.id=m.site_id JOIN images i ON i.id=m.image_id WHERE o.model=(CASE s.kind WHEN 'lake' THEN ? ELSE 0 END) AND m.flag IN ('ok','unusual') ORDER BY m.site_id, m.date", v)]
    path.write_text(json.dumps(dict(type="FeatureCollection", features=feats)))
    return len(feats)


def csvs(db, cfg, folder: Path) -> list[Path]:
    v = champion(db, cfg)[0]
    a, b = folder / "measurements.csv", folder / "sites.csv"
    with a.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("site_id name kind country month year date judgement area_km2 usual_for_this_time_of_year_km2 sigma_km2 clear_share provider scene model_version".split())
        for r in db.all("SELECT m.*, s.name, s.kind, s.country, i.provider, i.scene FROM measurements m JOIN sites s ON s.id=m.site_id JOIN images i ON i.id=m.image_id WHERE m.model=(CASE s.kind WHEN 'lake' THEN ? ELSE 0 END) ORDER BY m.site_id, m.date", v):
            w.writerow([r["site_id"], r["name"], r["kind"], r["country"], r["date"][5:7], r["date"][:4], r["date"], r["flag"], f"{r['area_km2']:.5f}", "" if r["usual_km2"] is None else f"{r['usual_km2']:.5f}", f"{r['sigma_km2']:.5f}", r["zone_clear"], r["provider"], r["scene"], r["model"]])
    with b.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("site_id name kind country share_in_nepal km_to_nepals_border km_to_nearest_glacier lon lat elevation_m area_km2_reference reference_date behaviour first_year last_year slope_km2_per_year slope_low slope_high p_value change_percent season_swing_percent high_month low_month outliers outliers_real part_of_glacier end_moved_m end_m_per_year end_low end_high below_the_end km2_under_rubble share_of_it_that_flows flow_m_per_year flow_error slower_or_faster".split())
        for r in db.all("SELECT s.*, a.behaviour, a.result FROM sites s LEFT JOIN analyses a ON a.site_id=s.id WHERE s.status='confirmed' ORDER BY s.kind, s.area_km2 DESC"):
            res = json.loads(r["result"]) if r["result"] else {}
            t, y = res.get("trend") or {}, res.get("years") or [None]
            w.writerow([r["id"], r["name"], r["kind"], r["country"], r["nepal_share"], r["border_km"], r["ice_km"], round(r["lon"], 5), round(r["lat"], 5), r["elevation_m"], r["area_km2"], r["ref_date"], r["behaviour"], y[0], y[-1]]
                       + [f"{t[k]:.6g}" if k in t else "" for k in ("slope", "low", "high", "p", "change_pct")]
                       + [(res.get("season") or {}).get(k, "") for k in ("swing", "high_month", "low_month")]
                       + [len(res.get("outliers", [])), sum(o["verdict"].startswith("real") for o in res.get("outliers", []))]
                       + [(res.get("front") or {}).get(k, "") for k in ("glacier", "change", "per_year", "low", "high", "foot")]
                       + [(res.get("rubble") or {}).get(k, "") for k in ("km2", "flows", "speed", "speed_error", "pace")])
    return [a, b]
