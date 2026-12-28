"""Builds the report page. index.html loads one small file per site, and shows the pictures from the month folders."""
from __future__ import annotations
import base64
import io
import json
import os
from pathlib import Path
from PIL import Image
from shapely import wkt
from .db import now
from .export import google_links
from .borders import area_of, label, nepal
from .geo import project
from .models import champion
from . import search

PAGE = Path(__file__).parent / "data" / "report.html"
KEEP = ("years", "annual", "sigma", "trend", "events", "doubted", "filled", "emptied", "outlook", "frozen_months", "flags", "pictures", "used", "caution", "season", "outliers", "odd_ice", "front", "rubble")


def _ring(g):
    p = max(getattr(g, "geoms", [g]), key=lambda x: x.area)
    return [[round(x, 4), round(y, 4)] for x, y in p.exterior.coords]


def _outline(text, f) -> list:
    """The measured outline as shares of the picture's width and height, for drawing on top of it."""
    if not text:
        return []
    g = project(wkt.loads(text), 4326, f["epsg"])
    w, h = f["width"] * f["res"], f["height"] * f["res"]
    return [[c for x, y in p.exterior.coords for c in (round((x - f["x0"]) / w, 4), round((f["y0"] - y) / h, 4))] for p in getattr(g, "geoms", [g])]


def site_detail(cfg, db, s, r, version, source_of) -> dict:
    f = db.one("SELECT * FROM frames WHERE site_id=? ORDER BY version DESC LIMIT 1", s["id"])
    d = {k: r.get(k) for k in KEEP}
    d["shape"] = [f["width"], f["height"]]
    d["pics"] = [[p["date"], p["flag"], round(p["area_km2"], 5), p["season_pct"], source_of(p["path"], p["flag"]), _outline(p["wkt"], f)] for p in db.all(
        "SELECT m.date, m.flag, m.area_km2, m.season_pct, i.path, o.wkt FROM measurements m JOIN images i ON i.id=m.image_id LEFT JOIN outlines o ON o.image_id=m.image_id "
        "AND o.model=m.model WHERE m.site_id=? AND m.model=? AND i.excluded IS NULL AND i.frame=? ORDER BY m.date", s["id"], version, f["version"])]
    return d


def newest(warnings) -> list[dict]:
    """A case is told again once a second picture confirms it. The report shows each case once, as it
    was told last, and the latest water first."""
    seen, out = set(), []
    for w in warnings:                                          # newest first. The first ten characters after "on" are the day
        case = (w["text"].split(":")[0], w["text"].split(" on ")[-1][:10] if " on " in w["text"] else w["text"], " down to " in w["text"])
        if case not in seen:
            seen.add(case)
            out.append((case[1], w))
    return [w for _, w in sorted(out, key=lambda x: x[0], reverse=True)]           # the latest water first


def build(cfg, db, source, single_file=False, side=230) -> Path:
    v = champion(db, cfg)[0]
    out = cfg.path("report")
    (out / "sites").mkdir(exist_ok=True)

    def linked(path, flag):
        return os.path.relpath(cfg.path(path).with_suffix(".jpg"), out).replace(os.sep, "/")

    def embedded(path, flag):
        if flag not in ("ok", "outlier", "unusual"):
            return ""
        im = Image.open(cfg.path(path).with_suffix(".jpg"))
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=52)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    label(db)
    rows = db.all("SELECT s.*, a.behaviour, a.result FROM sites s LEFT JOIN analyses a ON a.site_id=s.id WHERE s.status='confirmed'")
    rank = {"drained": 0, "growing": 1, "shrinking": 2, "unclear": 4, "stable": 3, "retreating": 1, "advancing": 2, "steady": 3}
    rows.sort(key=lambda s: (s["kind"] != "lake", rank.get(s["behaviour"], 5), -(s["area_km2"] or 0)))
    sites, details = [], {}
    pack = lambda x: json.dumps(x, separators=(",", ":"), default=float).replace("</", "<\\/")
    for s in rows:
        r = json.loads(s["result"]) if s["result"] else {}
        real = sum(o["verdict"].startswith("real") for o in r.get("outliers", []))
        sites.append(dict(id=s["id"], name=s["name"], kind=s["kind"], lon=round(s["lon"], 5), lat=round(s["lat"], 5), z=s["elevation_m"], b=s["behaviour"] or "not studied yet", c=s["country"] or "", share=s["nepal_share"], line=s["border_km"], ice=s["ice_km"],
                          km2=r["annual"][-1] if r.get("annual") else s["area_km2"], pct=(r.get("trend") or {}).get("change_pct"), odd=real, unusual=r.get("unusual", False),
                          folder=s["folder"], metres=(r.get("front") or {}).get("change"), glacier=json.loads(s["note"])["glacier"] if s["kind"] == "tongue" else None, links=google_links(s["lon"], s["lat"], max(2, 4 * (s["area_km2"] or 1) ** .5)), has=bool(r)))
        if r:
            d = site_detail(cfg, db, s, r, v if s["kind"] == "lake" else 0, embedded if single_file else linked)
            if single_file:
                details[s["id"]] = d
            else:
                (out / "sites" / f"{s['id']}.js").write_text(f"SITE[{json.dumps(s['id'])}]={pack(d)};", encoding="utf-8")
    region = area_of(cfg, source)
    home = nepal().intersection(region) if not source.simulated else None
    st = search.state(cfg, db)
    doubt = [dict(kind=c["kind"], c=c["country"] or "", status=c["status"], why=c["reason"], lon=round(c["lon"], 5), lat=round(c["lat"], 5), km2=c["area_km2"], site=c["site_id"], map=google_links(c["lon"], c["lat"])["maps"])
             for c in db.all("SELECT * FROM candidates WHERE status IN ('unsure','unseen') ORDER BY kind='lake' DESC, kind='unseen' DESC, area_km2 DESC LIMIT 200")]
    search.table(db, out / "candidates.csv")
    data = dict(made=now(), search=st, doubt=doubt, simulated=source.simulated, window=db.meta("reference_window"), region=_ring(region.simplify(.01)), nepal=_ring(home.simplify(.005)) if home is not None and not home.is_empty else [], sites=sites,
                pictures=db.one("SELECT count(*) n, coalesce(sum(usable),0) u FROM images"),
                models=[dict(id=m["id"], kind=m["kind"], status=m["status"]) for m in db.all("SELECT * FROM models ORDER BY id")],
                experiments=db.all("SELECT id, created, idea, score_champion, score_challenger, confidence, decision FROM experiments ORDER BY id DESC LIMIT 20"),
                proposals=db.all("SELECT id, kind, title, why, status FROM proposals WHERE status='waiting' ORDER BY id DESC LIMIT 20"),
                log=db.all("SELECT at, agent, kind, text FROM log WHERE kind NOT IN ('directive') ORDER BY id DESC LIMIT 80"),
                warnings=newest(db.all("SELECT at, text FROM log WHERE kind='warning' ORDER BY id DESC LIMIT 60"))[:12],
                papers=db.all("SELECT doi, title, year, journal FROM papers ORDER BY year DESC LIMIT 25"))
    path = out / ("himalwatch-report.html" if single_file else "index.html")
    path.write_text(PAGE.read_text(encoding="utf-8").replace("/*DATA*/null", pack(data)).replace("/*SITES*/{}", pack(details)), encoding="utf-8")
    return path
