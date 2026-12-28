"""Where things are kept.

  images/<site>/01-Jan ... 12-Dec/<date>.jpg   to look at
                                  <date>.tif   the same picture with all six colour bands, used for measuring
  images/INDEX.csv                             which folder is which site, and how many pictures each month has
  analysis/<site>/                             that site's tables, under the same folder name
  old_frames/<site>/v1/...                     pictures from an earlier, smaller frame
"""
from __future__ import annotations
import csv
import json
import os
import re
import unicodedata
from pathlib import Path

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def month_folder(m: int) -> str:
    return f"{m:02d}-{MONTHS[m - 1]}"


def site_folder(db, site_id: str) -> str:
    """The folder name is chosen once and then kept, even if the site gets a name later."""
    s = db.one("SELECT folder, name FROM sites WHERE id=?", site_id) or {}
    if s.get("folder"):
        return s["folder"]
    plain = unicodedata.normalize("NFKD", s.get("name") or "").encode("ascii", "ignore").decode()
    slug = re.sub(r"[^A-Za-z0-9]+", "-", plain).strip("-")[:40]
    folder = f"{site_id}_{slug}" if slug else site_id
    db.run("UPDATE sites SET folder=? WHERE id=?", folder, site_id)
    return folder


def picture_path(cfg, db, site_id: str, day: str, version: int | None = None) -> str:
    """Relative path of a picture; makes the twelve month folders on first use. `version` is given only for old frames."""
    base = Path("images") / site_folder(db, site_id) if version is None else Path("old_frames") / site_folder(db, site_id) / f"v{version}"
    if version is None and not cfg.path(base).exists():
        for m in range(1, 13):
            cfg.path(base, month_folder(m)).mkdir(parents=True, exist_ok=True)
    return (base / month_folder(int(day[5:7])) / f"{day}.tif").as_posix()


def move_picture(cfg, db, image: dict, new: str):
    if image["path"] == new:
        return
    old, target = cfg.path(image["path"]), cfg.path(new)
    target.parent.mkdir(parents=True, exist_ok=True)
    for a, b in ((old, target), (old.with_suffix(".jpg"), target.with_suffix(".jpg"))):
        if a.exists():
            os.replace(a, b)
    db.run("UPDATE images SET path=? WHERE id=?", new, image["id"])


def retire_frames(cfg, db, site_id: str, current: int):
    """A larger frame replaces the old one: its pictures leave the month folders, so every folder holds one frame only."""
    for im in db.all("SELECT * FROM images WHERE site_id=? AND frame<?", site_id, current):
        move_picture(cfg, db, im, picture_path(cfg, db, site_id, im["date"], im["frame"]))


def tidy(cfg, db) -> int:
    """Bring pictures saved by the first version of this program (images/<site>/v1_<date>.tif) into the month folders."""
    rows = [r for r in db.all("SELECT * FROM images WHERE path LIKE 'images/%'") if re.search(r"/v\d+_[\d-]+\.tif$", r["path"])]
    if not rows:
        return 0
    from . import viz
    from .sources.base import Chip
    newest = {r["site_id"]: r["v"] for r in db.all("SELECT site_id, max(version) v FROM frames GROUP BY site_id")}
    left = set()
    for r in rows:
        old = r["frame"] < newest.get(r["site_id"], r["frame"])
        left.add(cfg.path(r["path"]).parent)
        new = picture_path(cfg, db, r["site_id"], r["date"], r["frame"] if old else None)
        move_picture(cfg, db, r, new)
        jpg = cfg.path(new).with_suffix(".jpg")
        if cfg.path(new).exists() and not jpg.exists():
            viz.picture(Chip.load(cfg.path(new)), jpg)
    for folder in left:                                 # only folders this move has emptied
        if folder.exists() and not any(folder.iterdir()):
            folder.rmdir()
    return len(rows)


def write_index(cfg, db):
    rows = db.all("SELECT s.id, s.folder, s.name, s.kind, s.country, s.lat, s.lon, a.behaviour FROM sites s LEFT JOIN analyses a ON a.site_id=s.id WHERE s.folder IS NOT NULL ORDER BY s.kind DESC, s.folder")
    count = {(r["site_id"], int(r["m"])): r["n"] for r in db.all(
        "SELECT site_id, substr(date,6,2) m, count(*) n FROM images WHERE path LIKE 'images/%' GROUP BY 1,2")}
    with cfg.path("images", "INDEX.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["folder", "site_id", "name", "kind", "country", "latitude", "longitude", "behaviour", "pictures", *MONTHS])
        for r in rows:
            n = [count.get((r["id"], m), 0) for m in range(1, 13)]
            w.writerow([r["folder"], r["id"], r["name"], r["kind"], r["country"], round(r["lat"], 5), round(r["lon"], 5), r["behaviour"], sum(n), *n])


def write_site_tables(cfg, db, site_id: str, result: dict, pictures: list[dict]):
    """The analysis of one site as small tables that open in Excel."""
    folder = cfg.path("analysis", site_folder(db, site_id))
    folder.mkdir(parents=True, exist_ok=True)

    def table(name, head, rows):
        with (folder / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(rows)

    show = lambda v, n=5: "" if v is None else round(v, n)
    if result.get("front"):                                             # the lower end of a glacier: metres, not areas
        f = result["front"]
        first = 1e6 * result["annual"][0] / f["width"] - 1e5 if result["annual"] else 0
        place = lambda p: show(p["extra"]["reach"] - first, 0) if p["extra"].get("reach") else ""
        table("all_pictures.csv", ["month", "year", "date", "judgement", "end_moved_m_since_first_year", "share_of_the_end_seen", "satellite", "picture"],
              [[MONTHS[int(p["date"][5:7]) - 1], p["date"][:4], p["date"], p["flag"], place(p), p["zone_clear"], p["provider"], p["path"][:-4] + ".jpg"]
               for p in sorted(pictures, key=lambda p: (p["date"][5:7], p["date"]))])
        table("end_by_year.csv", ["year", "end_moved_m_since_first_year", "usual_error_m"], [[y, v, f["noise"]] for y, v in zip(result["years"], f["position"])])
        (folder / "summary.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
        return
    table("all_pictures.csv", ["month", "year", "date", "judgement", "area_km2", "usual_for_this_time_of_year_km2", "difference_percent", "error_km2", "clear_share", "satellite", "picture"],
          [[MONTHS[int(p["date"][5:7]) - 1], p["date"][:4], p["date"], p["flag"], show(p["area_km2"]), show(p.get("usual")),
            show(100 * (p["area_km2"] / p["usual"] - 1), 1) if p.get("usual") else "", show(p["sigma_km2"]), p["zone_clear"], p["provider"], p["path"][:-4] + ".jpg"]
           for p in sorted(pictures, key=lambda p: (p["date"][5:7], p["date"]))])
    years = sorted({p["date"][:4] for p in pictures})
    cell: dict[tuple, list] = {}
    for p in pictures:
        if p["flag"] in ("ok", "unusual"):
            cell.setdefault((int(p["date"][5:7]), p["date"][:4]), []).append(p["area_km2"])
    frozen = {(int(p["date"][5:7]), p["date"][:4]) for p in pictures if p["flag"] == "frozen"}
    mid = lambda v: round(sorted(v)[len(v) // 2], 5)
    table("same_month_by_year_km2.csv", ["month", *years],
          [[MONTHS[m - 1], *[mid(cell[m, y]) if (m, y) in cell else "frozen" if (m, y) in frozen else "" for y in years]] for m in range(1, 13)])
    s = result.get("season")
    if s:
        table("normal_year.csv", ["month", "usual_percent_above_or_below_year_level", "lowest_year", "highest_year", "years_used"],
              [[MONTHS[m["month"] - 1], m["typical"], m["low"], m["high"], m["years"]] for m in s["months"]])
    table("outliers.csv", ["date", "area_km2", "usual_for_this_time_of_year_km2", "difference_percent", "times_normal_spread", "other_years_compared", "verdict", "likely_cause", "second_picture"],
          [[o["date"], o["km2"], o["usual_km2"], o["off_pct"], o["times_spread"], o["other_years"], o["verdict"], o.get("cause", ""), o["second"] or ""] for o in result.get("outliers", [])])
    (folder / "summary.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
