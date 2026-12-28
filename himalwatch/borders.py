"""Which country is a glacier or a lake in? Ice and water do not care, so the search crosses the border: all of Nepal, a wide strip of
Tibet, and a narrow rim of India so that nothing on the ridge is cut in half. Every find then says on which side it lies.

The border line is OpenStreetMap's. Seven well-known summits on it (Everest, Cho Oyu, Lhotse, Makalu, Gaurishankar, Gyachung Kang,
Kangchenjunga) lie within 50 m of that line. A thing whose side cannot be told at that accuracy counts as shared."""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import shapely
from pyproj import Transformer
from shapely import STRtree, wkt
from shapely.geometry import Point, Polygon, box, shape

FILE = Path(__file__).parent / "data" / "borders.geojson"
FLAT = "+proj=laea +lat_0=28.3 +lon_0=84 +datum=WGS84 +units=m"          # true areas, and distances good to 1 % around Nepal
SURE = 100.0                                                            # metres: closer to the line than this, the side is not certain
LEAST = 1000.0                                                          # square metres on a side before the thing counts as being there
NEAR_ICE = 10.0                                                         # km: published lake maps call a lake glacial up to here
# Between the Kuti river and the watershed (Limpiyadhura, Kalapani, Lipulekh). Nepal and India both claim it. A rough outline.
CLAIMED = Polygon([(80.855, 30.17), (80.76, 30.31), (80.64, 30.43), (80.50, 30.56), (80.75, 30.62), (81.06, 30.40), (81.06, 30.17)])
_to, _back = (Transformer.from_crs(a, b, always_xy=True) for a, b in ((4326, FLAT), (FLAT, 4326)))


def _with(t, g):
    return shapely.transform(g, lambda p: np.column_stack(t.transform(p[:, 0], p[:, 1])))


flat = lambda g: _with(_to, g)
degrees = lambda g: _with(_back, g)


@lru_cache(1)
def lands() -> dict:
    """Nepal, Tibet and India on flat paper, in metres."""
    return {f["properties"]["name"]: flat(shapely.make_valid(shape(f["geometry"]))).buffer(0) for f in json.loads(FILE.read_text(encoding="utf-8"))["features"]}


@lru_cache(1)
def nepal():
    """Nepal's outline in degrees."""
    return degrees(lands()["Nepal"])


def search_area(rim_km=5.0, tibet_km=100.0, only=None):
    """The ground to search, in degrees. `only`: [west, south, east, north] limits it to one window, to go region by region."""
    a = lands()
    parts = [a["Nepal"].buffer(rim_km * 1000), flat(CLAIMED).intersection(a["India"])]
    if tibet_km:
        parts.append(a["Tibet"].intersection(a["Nepal"].buffer(tibet_km * 1000)))
    area = degrees(shapely.unary_union(parts).simplify(20))
    return area.intersection(box(*only)).buffer(0) if only else area


def area_of(cfg, source=None):
    """The search area that the settings ask for."""
    r = cfg["region"]
    if source is not None and source.region() is not None:
        return source.region()
    if r["boundary"] == "builtin":
        return search_area(r["buffer_km"], r["tibet_km"], r["only"])
    from .geo import load_region
    return load_region(r["boundary"], r["buffer_km"])


def where(geom) -> dict:
    """country: Nepal, Tibet, India, or for a shared one "Nepal and Tibet". nepal_share: how much of it lies in Nepal. border_km: how
    far it is from Nepal's border line (0 if it touches it)."""
    g = flat(geom if geom.is_valid else shapely.make_valid(geom))
    x1, y1, x2, y2 = g.bounds
    view = (x1 - 3 * SURE, y1 - 3 * SURE, x2 + 3 * SURE, y2 + 3 * SURE)
    near = {k: shapely.clip_by_rect(v, *view) for k, v in lands().items()}
    near = {k: v if v.is_valid else v.buffer(0) for k, v in near.items() if not v.is_empty}
    line = shapely.unary_union([v.boundary for v in near.values()]).difference(box(*view).exterior.buffer(1))
    size = max(g.area, 1.0)
    clear = g if line.is_empty else g.difference(line.buffer(SURE))        # the part whose side is beyond doubt
    inside = {k: clear.intersection(v).area for k, v in near.items()}
    names = [k for k in ("Nepal", "Tibet", "India") if inside.get(k, 0) >= min(LEAST, .5 * size)]
    if not names:                                                          # all of it is on the line
        names = [k for k in ("Nepal", "Tibet", "India") if k in near and g.intersection(near[k]).area > 0 or k in near and g.area == 0 and near[k].distance(g) == 0]
    country = " and ".join(names) if len(names) < 3 else "Nepal, Tibet and India"
    if names == ["India"] and CLAIMED.intersects(geom):
        country = "claimed by Nepal and India"
    share = g.intersection(near["Nepal"]).area / size if "Nepal" in near else 0.0
    return dict(country=country or "another country", nepal_share=round(min(share, 1.0), 3), border_km=round(lands()["Nepal"].boundary.distance(g) / 1000, 2))


def label(db) -> int:
    """Gives every find and every site its country, and every lake its distance to the nearest accepted glacier."""
    n = 0
    for table in ("candidates", "sites"):
        for r in db.all(f"SELECT rowid AS k, geom FROM {table} WHERE country IS NULL AND geom IS NOT NULL"):
            w = where(wkt.loads(r["geom"]))
            db.run(f"UPDATE {table} SET country=?, nepal_share=?, border_km=? WHERE rowid=?", w["country"], w["nepal_share"], w["border_km"], r["k"])
            n += 1
    glaciers = db.value("SELECT count(*) || '/' || coalesce(sum(area_km2),0) FROM candidates WHERE kind IN ('glacier','rubble') AND status IN ('confirmed','outside')")
    if not n and db.meta("ice_seen") == glaciers:
        return 0
    db.meta("ice_seen", glaciers)
    ice = [flat(wkt.loads(r["geom"])) for r in db.all("SELECT geom FROM candidates WHERE kind IN ('glacier','rubble') AND status IN ('confirmed','outside')")]
    ice += [flat(wkt.loads(r["geom"])) for r in db.all("SELECT geom FROM sites WHERE kind='glacier' AND status='confirmed'")]
    if ice:
        tree = STRtree(ice)
        with db.con:
            for table in ("candidates", "sites"):
                rows = db.all(f"SELECT rowid AS k, geom FROM {table} WHERE kind='lake' AND geom IS NOT NULL")
                far = [(round(float(ice[int(tree.nearest(g))].distance(g)) / 1000, 2), r["k"]) for r in rows for g in [flat(wkt.loads(r["geom"]))]]
                db.con.executemany(f"UPDATE {table} SET ice_km=? WHERE rowid=?", far)
    return n


def counts(db) -> list[dict]:
    """How many accepted and unsure finds each country has."""
    return db.all("SELECT kind, country, status, count(*) n, sum(area_km2) km2 FROM candidates WHERE status IN ('confirmed','unsure') AND kind<>'unseen' GROUP BY 1,2,3 ORDER BY 1,2,3")
