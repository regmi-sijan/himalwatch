"""How good was the search? Everything here is counted from the scan's own records, and an unfinished search is called unfinished."""
from __future__ import annotations
import csv
import json
from collections import Counter
from pathlib import Path
from shapely import STRtree, wkt
from .borders import counts, label
from .export import google_links

SIZES = ((.001, .003, "0.001 to 0.003 km²"), (.003, .01, "0.003 to 0.01 km²"), (.01, 1e9, "0.01 km² or more"))
WAITING = "('todo','failed','more')"


def state(cfg, db) -> dict:
    s = cfg["scan"]
    tiles = Counter({r["status"]: r["n"] for r in db.all("SELECT status, count(*) n FROM tiles GROUP BY 1")})
    px, days, planted = Counter(), 0, []
    for t in db.all("SELECT pixels, planted, looks FROM tiles WHERE pixels IS NOT NULL"):
        px.update(json.loads(t["pixels"]))
        days += len(json.loads(t["looks"] or "[]"))
        planted += json.loads(t["planted"] or "[]")
    must = px["searched"] + px["few_looks"] + px["never_seen"]
    test = []
    for lo, hi, name in SIZES:
        q = [m for m in planted if lo <= m["km2"] < hi]
        test.append(dict(size=name, planted=len(q), found=sum(m["found"] for m in q), sure=sum(m["sure"] for m in q)))
    goal = [m for m in planted if m["km2"] >= .003]
    share = sum(m["found"] for m in goal) / len(goal) if goal else None
    # Two halves of the days, each searched without knowing the other. How many they share says how many both may have missed.
    ev = [json.loads(r["evidence"]) for r in db.all("SELECT evidence FROM candidates WHERE kind='lake' AND status='confirmed'")]
    ev = [e for e in ev if not e.get("gone") and not e.get("in_shade")]
    a, b, both = sum(e["first"] for e in ev), sum(e["second"] for e in ev), sum(e["first"] and e["second"] for e in ev)
    total = (a + 1) * (b + 1) / (both + 1) - 1 if ev else 0
    blind = dict(first=a, second=b, both=both, lakes=len(ev), missed=max(0, round(total - len(ev), 1))) if ev else None
    left = sum(tiles[k] for k in ("todo", "failed", "more", "swept"))
    why = []
    if not tiles:
        why.append("the search has not started")
    if left:
        why.append(f"{left:,} of {sum(tiles.values()):,} map squares are still to be searched")
    if tiles["no picture"]:
        why.append(f"{tiles['no picture']} map squares have no usable picture")
    if must and px["searched"] / must < .999:
        why.append(f"{1 - px['searched'] / must:.2%} of the ground has been seen clearly on fewer than {s['need_looks']} days")
    if not left and tiles:
        if len(goal) < 40:
            why.append("too few test lakes were painted in to judge the search")
        elif share < cfg["supervisor"]["planted_goal"]:
            why.append(f"only {share:.0%} of the test lakes of 0.003 km² or more were found again")
    blank = db.value("SELECT count(*) FROM meta WHERE key LIKE 'no_pairs:%' AND value='1'") or 0
    if blank:
        why.append(f"ice under rubble could not be looked for in {blank} map squares, because no clear autumn pictures lie years apart")
    kinds = {}
    for r in db.all("SELECT kind, status, count(*) n, sum(area_km2) a FROM candidates GROUP BY 1,2"):
        kinds.setdefault(r["kind"], {})[r["status"]] = dict(n=r["n"], km2=round(r["a"], 3))
    lands = [c for c in counts(db) if c["status"] == "confirmed" and c["country"]]
    return dict(countries=lands, done=not why, why=why, tiles=dict(tiles), pixels=dict(px), must=must, covered=px["searched"] / must if must else None, square_days=days, planted=test, planted_share=share, blind=blind, candidates=kinds)


def words(st: dict) -> str:
    """The same account for the terminal."""
    n = lambda k: f"{st['pixels'].get(k, 0):>15,}"
    out = ["Every pixel, in exactly one line:"]
    for k, text in (("searched", "searched: seen in sunlight, without cloud, on enough days"), ("few_looks", "seen, but on too few days"), ("never_seen", "never seen: always cloud or mountain shade"),
                    ("too_low", "too low for a glacier or a glacial lake"), ("outside", "outside the search area")):
        out.append(f"{n(k)}  {text}")
    out.append(f"{n('total')}  in all")
    for kind, title in (("lake", "Lakes"), ("glacier", "Glaciers and ice patches"), ("rubble", "Glacier parts under rubble"), ("unseen", "Places never seen")):
        got = st["candidates"].get(kind)
        if got:
            out.append(f"{title}: " + ", ".join(f"{v['n']} {k}" for k, v in sorted(got.items())))
    if st["countries"]:
        out.append("Accepted finds by country:")
        for name in sorted({c["country"] for c in st["countries"]}, key=lambda c: (c != "Nepal", " and " not in c, c)):
            part = {c["kind"]: c for c in st["countries"] if c["country"] == name}
            out.append(f"  {name}: " + ", ".join(f"{part[k]['n']} {t}" for k, t in (("lake", "lakes"), ("glacier", "glaciers and ice patches"), ("rubble", "glacier parts under rubble")) if k in part))
    if any(t["planted"] for t in st["planted"]):
        out.append("Made-up test lakes painted into the pictures and found again: " + "; ".join(f"{t['found']} of {t['planted']} ({t['size']})" for t in st["planted"] if t["planted"]))
    if st["blind"]:
        b = st["blind"]
        out.append(f"Double check: {b['first']} lakes show on one half of the days, {b['second']} on the other half, {b['both']} on both. That points to at least {b['missed']:g} more that neither half would show.")
    out.append("The search meets its goals." if st["done"] else "NOT finished: " + "; ".join(st["why"]) + ".")
    return "\n".join(out)


def table(db, path: Path) -> int:
    """Every candidate, also the rejected ones, each with its reason and a link to look for yourself."""
    label(db)
    rows = db.all("SELECT * FROM candidates ORDER BY kind, CASE status WHEN 'unsure' THEN 0 WHEN 'unseen' THEN 1 WHEN 'confirmed' THEN 2 ELSE 3 END, area_km2 DESC")
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow("kind country status reason confidence lon lat elevation_m area_km2 share_in_nepal km_to_nepals_border km_to_nearest_glacier days_seen days_wet site_id best_day tests square look_for_yourself".split())
        for r in rows:
            e = json.loads(r["evidence"] or "{}")
            w.writerow([r["kind"], r["country"], r["status"], r["reason"], r["confidence"], round(r["lon"], 5), round(r["lat"], 5), r["elevation_m"], r["area_km2"], r["nepal_share"], r["border_km"], r["ice_km"], e.get("days_seen", ""), e.get("days_wet", ""), r["site_id"],
                        e.get("best_day", ""), " + ".join(e.get("tests", [])), r["tile"], google_links(r["lon"], r["lat"])["maps"]])
    return len(rows)


def compare(db, layer: list[dict], kind: str) -> list[dict]:
    """Which things on a published map did the pictures not show? Nothing is copied from the map: misses are only looked at again."""
    mine = db.all("SELECT geom, status, reason FROM candidates WHERE kind=? AND status IN ('confirmed','unsure','rejected')", kind)
    shapes = [wkt.loads(m["geom"]) for m in mine]
    tree, out = STRtree(shapes), []
    for x in layer:
        g = x["geom"]
        hits = [i for i in tree.query(g.buffer(.0003)) if shapes[i].intersects(g.buffer(.0003))] if shapes else []
        best = min((mine[i] for i in hits), key=lambda m: ("confirmed", "unsure", "rejected").index(m["status"]), default=None)
        c = g.representative_point()
        out.append(dict(lon=c.x, lat=c.y, geom=g, status=best["status"] if best else "not on our list", reason=best["reason"] if best else ""))
    return out


def agreement(db, shapes: list, region, status=("confirmed",)) -> dict:
    """How much glacier area a published map and the pictures share, in km². Rubble-covered parts are counted with the clean ice."""
    from shapely import make_valid
    from shapely.ops import unary_union
    from .geo import project, utm_epsg
    zone = utm_epsg(region.centroid.x)
    to = lambda g: make_valid(project(g, 4326, zone)).buffer(0)
    area = to(region)
    rows = db.all(f"SELECT geom FROM candidates WHERE kind IN ('glacier','rubble') AND status IN ({','.join('?' * len(status))})", *status)
    mine, theirs = unary_union([to(wkt.loads(r["geom"])) for r in rows]).intersection(area), unary_union([to(g) for g in shapes]).intersection(area)
    return dict(map=theirs.area / 1e6, mine=mine.area / 1e6, both=mine.intersection(theirs).area / 1e6)
