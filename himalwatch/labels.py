"""Checked outlines: the exam papers used to train and compare models.

They come from a published inventory you import (or, in the test world, from the known truth). Places are split into
blocks of land: some blocks are for training, some for choosing between models, and some are locked away as a
final test, so a model never gets marks for memorising a valley."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from rasterio.features import rasterize
from shapely import force_2d, wkt
from shapely.geometry import shape
from .detect import ICE, Terrain, rule_probabilities
from .geo import project
from .sources.base import Chip

UNKNOWN = 255


def read_layer(path: str | Path) -> list[dict]:
    """Polygons in lon/lat from GeoJSON, Shapefile, GeoPackage or KML (the last three need `pip install pyogrio`)."""
    path = Path(path).expanduser()
    if path.suffix.lower() in (".json", ".geojson"):
        data = json.loads(path.read_text())
        feats = [(shape(f["geometry"]), f.get("properties") or {}) for f in data["features"] if f.get("geometry")]
        epsg = 4326
        name = str(((data.get("crs") or {}).get("properties") or {}).get("name", ""))
        if name.rsplit(":", 1)[-1].isdigit():
            epsg = int(name.rsplit(":", 1)[-1])
    else:
        import shapely
        from pyogrio.raw import read
        meta, _, geoms, fields = read(path)
        from pyproj import CRS
        epsg = CRS.from_user_input(meta["crs"] or 4326).to_epsg() or CRS.from_user_input(meta["crs"])
        cols = [c.tolist() for c in fields]
        feats = [(g, {k: c[i] for k, c in zip(meta["fields"], cols)}) for i, g in enumerate(shapely.from_wkb(geoms)) if g is not None]
    out = []
    for g, props in feats:
        g = force_2d(g)
        g = project(g, epsg, 4326) if epsg != 4326 else g
        if not g.is_valid:
            g = g.buffer(0)
        if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty:
            out.append(dict(geom=g, props=props))
    return out


def split_of(block: str) -> str:
    """Half the blocks train, a quarter choose, a quarter are the locked test. Fixed for ever by the block's name."""
    k = int(hashlib.md5(block.encode()).hexdigest(), 16) % 4
    return ("train", "train", "choose", "test")[k]


def add_labels(cfg, db, polygons_for, origin: str, kinds=("lake",), per_site=6, years=None) -> int:
    """Draw checked outlines onto clear, unfrozen pictures of our own sites.

    `polygons_for(date)` returns [{kind, geom}] in lon/lat that are true for that date.
    """
    n = 0
    sites = db.all("SELECT * FROM sites WHERE status='confirmed' ORDER BY kind DESC, id")
    blocks = sorted({f"{int(s['lon'] * 20)}_{int(s['lat'] * 20)}" for s in sites})
    few = len({split_of(b) for b in blocks}) < 3 or len(blocks) < 12
    order = {b: ("train", "choose", "train", "test")[i % 4] for i, b in enumerate(blocks)}      # small areas: deal them out in turn
    for s in sites:
        months = cfg["analysis"]["lake_months"] if s["kind"] == "lake" else cfg["analysis"]["glacier_months"]
        pics = [p for p in db.all("SELECT * FROM images WHERE site_id=? AND clear>=0.95 AND excluded IS NULL AND gsd<=10 ORDER BY date", s["id"])
                if int(p["month"][5:]) in months and (years is None or int(p["month"][:4]) in years)]
        if not pics:
            continue
        for p in [pics[i] for i in np.unique(np.linspace(0, len(pics) - 1, per_site).astype(int))]:
            chip = Chip.load(cfg.path(p["path"]))
            g = chip.grid
            polys = polygons_for(p["date"])
            draw = {k: [project(q["geom"], 4326, g.epsg) for q in polys if q["kind"] == k] for k in ("lake", "glacier")}
            burn = lambda ps: rasterize(ps, out_shape=g.shape, transform=g.transform).astype(bool) if ps else np.zeros(g.shape, bool)
            water, ice = burn(draw["lake"]), burn(draw["glacier"])
            if s["kind"] == "lake" and not water.any():
                continue
            dem = _dem(cfg, s["id"], p["frame"])
            guess = rule_probabilities(chip, Terrain.of(chip, dem), cfg["detect"])[ICE] > .5
            y = np.zeros(g.shape, "uint8")
            y[guess] = ICE                      # snow outside mapped glaciers is still snow: not an error
            y[ice] = ICE
            y[ice & ~guess] = UNKNOWN           # debris-covered ice looks like rock; do not teach that rock is ice
            y[water] = 1
            block = f"{int(s['lon'] * 20)}_{int(s['lat'] * 20)}"
            rel = f"labels/{s['id']}_{p['date']}_{origin}.npz"
            np.savez_compressed(cfg.path(rel), y=y)
            db.insert("labels", replace=True, site_id=s["id"], image_id=p["id"], mask=rel, origin=origin, block=block,
                      split=order[block] if few else split_of(block))
            n += 1
    return n


def _dem(cfg, site, version):
    import rasterio
    with rasterio.open(cfg.path("dem", f"{site}_v{version}.tif")) as src:
        return src.read(1)


def load_split(cfg, db, split) -> list[tuple]:
    out = []
    for r in db.all("SELECT l.*, i.path, i.frame FROM labels l JOIN images i ON i.id=l.image_id JOIN sites s ON s.id=l.site_id "
                    "WHERE l.split=? AND s.kind='lake' ORDER BY l.id", split):
        chip = Chip.load(cfg.path(r["path"]))
        out.append((chip, Terrain.of(chip, _dem(cfg, r["site_id"], r["frame"])), np.load(cfg.path(r["mask"]))["y"]))
    return out


def import_inventory(cfg, db, path, kind: str, complete=False, region=None) -> dict:
    """Bring in a published map: names what the scanner found, adds what it missed.

    With `complete`, anything the scanner found that the map does not list is set aside (for glaciers these are mostly
    permanent snowfields, which look the same as clean ice from space)."""
    from .db import now
    from .geo import utm_epsg
    layer, added, matched, listed = read_layer(path), 0, 0, set()
    for item in layer:
        g = item["geom"]
        if region is not None and not region.intersects(g):
            continue
        c = g.representative_point()
        epsg = utm_epsg(c.x)
        area = project(g, 4326, epsg).area / 1e6
        near = db.all("SELECT * FROM sites WHERE kind=? AND minlon<=? AND maxlon>=? AND minlat<=? AND maxlat>=?", kind,
                      g.bounds[2], g.bounds[0], g.bounds[3], g.bounds[1])
        # the same place in both maps
        hit = [s for s in near if wkt.loads(s["geom"]).intersection(g).area > .3 * min(wkt.loads(s["geom"]).area, g.area)]
        name = next((str(item["props"][k]) for k in ("name", "Name", "glac_name", "rgi_id", "GL_ID", "GLO_ID") if item["props"].get(k)), None)
        if hit:
            matched += 1
            if kind == "glacier":       # published glacier outlines include debris-covered ice that pictures alone cannot show
                keep = max(hit, key=lambda h: wkt.loads(h["geom"]).intersection(g).area)
                for h in hit:
                    if h["id"] != keep["id"] and h["origin"] != "inventory" and wkt.loads(h["geom"]).intersection(g).area > .5 * wkt.loads(h["geom"]).area:
                        db.run("DELETE FROM sites WHERE id=?", h["id"])
                db.run("UPDATE sites SET geom=?, area_km2=?, minlon=?, minlat=?, maxlon=?, maxlat=?, name=?, origin='inventory', status='confirmed', country=NULL WHERE id=?",
                       g.wkt, round(area, 5), *g.bounds, name, keep["id"])
                listed.add(keep["id"])
            else:
                db.run("UPDATE sites SET name=coalesce(name, ?), status='confirmed' WHERE id=?", name, hit[0]["id"])
                listed.update(h["id"] for h in hit)
            continue
        sid = f"{'L' if kind == 'lake' else 'G'}{c.x * 1000:06.0f}E{c.y * 1000:05.0f}N"
        db.insert("sites", replace=True, id=sid, kind=kind, name=name, status="confirmed", confidence=1.0, lon=c.x, lat=c.y, minlon=g.bounds[0],
                  minlat=g.bounds[1], maxlon=g.bounds[2], maxlat=g.bounds[3], epsg=epsg, geom=g.wkt, area_km2=round(area, 5),
                  origin="inventory", note={"file": Path(path).name}, created=now())
        listed.add(sid)
        added += 1
    label(db)
    aside = 0
    if complete:
        for s in db.all("SELECT id FROM sites WHERE kind=? AND status IN ('confirmed','unsure')", kind):
            if s["id"] not in listed:
                db.run("UPDATE sites SET status='unlisted' WHERE id=?", s["id"])
                aside += 1
    return dict(outlines=len(layer), already_found=matched, added=added, set_aside=aside)
