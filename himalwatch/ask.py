"""Questions for a person. One look by somebody who knows the mountains teaches more than a hundred guesses, so the program asks
about the finds from which it can learn most: those it is least sure of, and as different from each other as possible."""
from __future__ import annotations
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from shapely import wkt
from .db import now
from .geo import Grid, project
from .knowledge import facts_of, judge_in_use, table

PAGE = Path(__file__).parent / "data" / "questions.html"
MONTH = "January February March April May June July August September October November December".split()


def choose(cfg, db, n=100) -> list[dict]:
    """Doubtful finds first, then whatever is least like those already picked."""
    got = [c for c in db.all("SELECT * FROM candidates WHERE kind='lake' AND status='unsure'") if "likeness" in (c["evidence"] or "")]
    known = np.array([(e["lon"], e["lat"]) for e in db.all("SELECT lon, lat FROM examples")]).reshape(-1, 2)
    got = [c for c in got if not len(known) or np.hypot(known[:, 0] - c["lon"], known[:, 1] - c["lat"]).min() > .0005]
    if not got:
        return []
    judge = judge_in_use(cfg)
    for c in got:
        c["e"] = json.loads(c["evidence"])
    x = table([t["formula"] for t in judge["terms"]], [facts_of(c["e"], c["area_km2"]) for c in got])
    x = np.clip((x - x.mean(0)) / np.maximum(x.std(0), 1e-9), -3, 3)
    doubt = np.array([1 - abs(c["e"]["likeness"] - .5) for c in got])      # 1: no idea at all
    pick, far = [int(doubt.argmax())], np.full(len(got), np.inf)
    while len(pick) < min(n, len(got)):
        far = np.minimum(far, np.sqrt(((x - x[pick[-1]]) ** 2).mean(1)))
        score = doubt * (.15 + far)
        score[pick] = -1
        pick.append(int(score.argmax()))
    return [got[i] for i in pick]


def best_days(c, looks) -> list[tuple[str, str]]:
    """Four different days: most like water, least snow, high summer, and another year."""
    clear = [x for x in looks if x[4] > .8]
    autumn = sorted((x for x in clear if x[1][5:7] in ("09", "10", "11", "12")), key=lambda x: x[5]) or sorted(looks, key=lambda x: x[5])
    days = [(c["e"]["best_day"], "looked most like water")] if c["e"].get("best_day") else []
    days.append((autumn[0][1], "least snow"))
    summer = sorted((x for x in looks if x[1][5:7] in ("05", "06", "07", "08") and x[4] > .6), key=lambda x: -x[4])
    days += [(x[1], "high sun") for x in summer]
    days += [(x[1], "another year") for x in autumn if x[1][:4] != autumn[0][1][:4]]
    out = []
    for d in days:
        if d[0] not in [o[0] for o in out] and not (d[1] in ("high sun", "another year") and d[1] in [o[1] for o in out]):
            out.append(d)
    return out[:4]


def strip(source, tile, c, folder: Path, name: str, size=220) -> dict | None:
    """One row of small pictures: the first day without and with the outline, then the other days."""
    epsg = tile["epsg"]
    shape = project(wkt.loads(c["geom"]), 4326, epsg)
    x1, y1, x2, y2 = shape.bounds
    half = int(round(max(600, 3 * max(x2 - x1, y2 - y1)) / 20))
    grid = Grid(epsg, round((x1 + x2) / 20) * 10 - half * 10, round((y1 + y2) / 20) * 10 + half * 10, 10.0, 2 * half, 2 * half)
    panels, notes = [], []
    for day, why in best_days(c, json.loads(tile["looks"])):
        d = date.fromisoformat(day)
        scenes = source.search(grid.lonlat_box(), d, d)
        if not scenes:
            continue
        rgb = np.stack([source.band(scenes[0], grid, b) for b in ("red", "green", "blue")], -1)
        top = max(.18, min(1.0, float(np.percentile(rgb, 90)) * 1.15))
        im = Image.fromarray((np.clip(rgb / top, 0, 1) ** .65 * 255).astype("uint8")).resize((size, size), Image.BICUBIC)
        panels.append(im)
        notes.append(f"{d.day} {MONTH[d.month - 1]} {d.year}: {why}")
        if len(panels) == 1:
            im, k = im.copy(), size / (grid.width * 10)
            for p in getattr(shape, "geoms", [shape]):
                ImageDraw.Draw(im).line([((x - grid.x0) * k, (grid.y0 - y) * k) for x, y in p.exterior.coords], fill=(255, 110, 0), width=2)
            panels.append(im)
            notes.append("the same day, with the place in question")
    if not panels:
        return None
    row = Image.new("RGB", (size * len(panels), size))
    for i, im in enumerate(panels):
        row.paste(im, (i * size, 0))
    row.save(folder / f"{name}.jpg", quality=80)
    return dict(id=name, pic=f"{folder.name}/{name}.jpg", n=len(panels), notes=notes, lon=round(c["lon"], 5), lat=round(c["lat"], 5), km2=round(c["area_km2"], 5), z=round(c["elevation_m"]), like=c["e"]["likeness"])


def page(cfg, db, source, n=100, title="Is this a lake?") -> tuple[Path, int]:
    folder = cfg.path("report", "questions")
    folder.mkdir(exist_ok=True)
    tiles = {t["id"]: t for t in db.all("SELECT * FROM tiles")}
    finds = choose(cfg, db, n)

    def one(c):
        for _ in range(3):
            try:
                return strip(source, tiles[c["tile"]], c, folder, f"q{c['id']}")
            except OSError:
                continue
        return None
    with ThreadPoolExecutor(8) as pool:
        got = [g for g in pool.map(one, finds) if g]
    path = cfg.path("report", "questions.html")
    data = json.dumps(dict(title=title, made=now(), finds=got), separators=(",", ":")).replace("</", "<\\/")
    path.write_text(PAGE.read_text(encoding="utf-8").replace("/*DATA*/null", data), encoding="utf-8")
    return path, len(got)


def take_answers(db, answers: list[dict], who="you") -> dict:
    """[{lon, lat, answer: lake | not a lake | cannot tell}]. An answer settles the find for good and becomes an example to learn from."""
    n = dict(lakes=0, others=0, skipped=0)
    for a in answers:
        what = a.get("answer")
        c = db.one("SELECT * FROM candidates WHERE kind='lake' AND abs(lon-?)<.0006 AND abs(lat-?)<.0006 ORDER BY abs(lon-?)+abs(lat-?) LIMIT 1", a["lon"], a["lat"], a["lon"], a["lat"])
        if what not in ("lake", "not a lake") or c is None:
            n["skipped"] += 1
            continue
        yes = what == "lake"
        db.run("DELETE FROM examples WHERE abs(lon-?)<.0003 AND abs(lat-?)<.0003", c["lon"], c["lat"])
        db.insert("examples", region="", lon=c["lon"], lat=c["lat"], km2=c["area_km2"], lake=int(yes), facts=json.loads(c["evidence"]), who=who, at=now())
        db.run("UPDATE candidates SET status=?, reason='you decided' WHERE id=?", "confirmed" if yes else "rejected", c["id"])
        if c["site_id"]:
            db.run("UPDATE sites SET status=? WHERE id=?", "confirmed" if yes else "rejected", c["site_id"])
        n["lakes" if yes else "others"] += 1
    return n


def judge_again(cfg, db) -> dict:
    """After the judge has learned something new: every find is judged again from its saved facts, without a new download. What you
    or somebody else decided by eye stays as it is."""
    from .models import champion
    from .sweep import verdict
    mind, numbers, moved = judge_in_use(cfg), champion(db, cfg)[2], {}
    for c in db.all("SELECT * FROM candidates WHERE kind='lake' AND status IN ('confirmed','unsure','rejected')"):
        e = json.loads(c["evidence"])
        if "checks" not in e or e.get("in_shade") or any(w in (c["reason"] or "") for w in ("you decided", "by eye", "decided earlier")):
            continue
        status, why, like = verdict(e, c["area_km2"], round(c["area_km2"] * 1e4), numbers, mind)
        if status != c["status"]:
            moved[f"{c['status']} to {status}"] = moved.get(f"{c['status']} to {status}", 0) + 1
            if c["site_id"]:
                db.run("UPDATE sites SET status=? WHERE id=?", status, c["site_id"])
            elif status != "rejected":                                     # a new site needs its reference picture: this square is listed again
                db.run("UPDATE tiles SET status='swept' WHERE id=? AND status='done'", c["tile"])
        db.run("UPDATE candidates SET status=?, reason=?, confidence=?, evidence=? WHERE id=?", status, why, like, json.dumps(e), c["id"])
    return moved
