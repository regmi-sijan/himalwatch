"""Agent 2. Takes the same picture of every confirmed site again and again: identical corners, at least one per month,
never more often than once a week."""
from __future__ import annotations
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
import numpy as np
import rasterio
from shapely import wkt
from .. import archive, viz
from ..db import now
from ..geo import Grid, project
from .base import Agent, Interrupted


def frame_grid(f: dict) -> Grid:
    return Grid(f["epsg"], f["x0"], f["y0"], f["res"], f["width"], f["height"])


def months_between(first: str, last: date):
    y, m = map(int, first.split("-"))
    while (y, m) <= (last.year, last.month):
        yield f"{y}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


class Capturer(Agent):
    name = "capturer"

    def __init__(self, *a, today: date | None = None, **k):
        super().__init__(*a, **k)
        self.today = today or date.today()

    # -- frames --------------------------------------------------------------------------------------------
    def frame(self, site: dict) -> dict:
        f = self.db.one("SELECT * FROM frames WHERE site_id=? ORDER BY version DESC LIMIT 1", site["id"])
        return f or self.new_frame(site, project(wkt.loads(site["geom"]), 4326, site["epsg"]).bounds, "first frame")

    def new_frame(self, site, bounds, reason) -> dict:
        c = self.cfg["capture"]
        if site["kind"] == "tongue":                                        # a close-up of the lower end, always in full detail
            g = Grid.around((bounds[0] - 500, bounds[1] - 500, bounds[2] + 500, bounds[3] + 500), site["epsg"], 10)
            return self.enter_frame(site, g, reason)
        side = max(bounds[2] - bounds[0], bounds[3] - bounds[1]) * c["frame_factor"]
        res = 10 if side <= c["fine_up_to_m"] else 20
        g = Grid.around(bounds, site["epsg"], res, c["frame_factor"], c["min_frame_m"], c["max_frame_m"])
        return self.enter_frame(site, g, reason)

    def enter_frame(self, site, g, reason) -> dict:
        v = (self.db.value("SELECT max(version) FROM frames WHERE site_id=?", site["id"]) or 0) + 1
        self.db.insert("frames", site_id=site["id"], version=v, epsg=g.epsg, x0=g.x0, y0=g.y0, res=g.res, width=g.width,
                       height=g.height, reason=reason, created=now())
        dem = self.source.dem(g)
        with rasterio.open(self.dem_path(site["id"], v), "w", driver="GTiff", width=g.width, height=g.height, count=1,
                           dtype="float32", crs=f"EPSG:{g.epsg}", transform=g.transform, compress="deflate") as dst:
            dst.write(dem, 1)
        return self.db.one("SELECT * FROM frames WHERE site_id=? AND version=?", site["id"], v)

    def dem_path(self, site_id, version):
        return self.cfg.path("dem", f"{site_id}_v{version}.tif")

    # -- the round -----------------------------------------------------------------------------------------
    def sites(self):
        c = self.cfg["capture"]
        return self.db.all("SELECT * FROM sites WHERE status='confirmed' AND (kind='lake' AND area_km2>=? OR kind='glacier' "
                           "AND area_km2>=? OR kind='tongue') ORDER BY kind='glacier', kind='tongue', area_km2 DESC", c["min_lake_km2"], c["min_glacier_km2"])

    def run(self, limit: int | None = None) -> int:
        self.mailbox()
        c, taken = self.cfg["capture"], 0
        limit = limit or c["images_per_cycle"]
        months = list(months_between(c["history_start"], self.today))
        for site in self.sites():
            f = self.frame(site)
            have = {r["month"]: r["n"] for r in self.db.all(
                "SELECT month, count(*) n FROM images WHERE site_id=? AND frame=? AND excluded IS NULL GROUP BY month", site["id"], f["version"])}
            gaps = {r["month"] for r in self.db.all("SELECT month FROM gaps WHERE site_id=? AND tries>=3", site["id"])}
            this = f"{self.today:%Y-%m}"
            want = 4 if c["cadence"] == "weekly" else 1
            due = defaultdict(list)
            for m in months:
                if site["kind"] == "tongue" and int(m[5:]) not in self.cfg["analysis"]["glacier_months"]:
                    continue
                if m not in gaps and (have.get(m, 0) < (want if m == this or c["cadence"] == "weekly" else 1)):
                    due[m[:4]].append(m)
            got = 0
            for year in sorted(due, reverse=True):              # newest first, then back in time
                got += self.fill(site, f, due[year], limit - taken - got)
                if taken + got >= limit:
                    break
            taken += got
            if got:
                self.checkpoint("site", site=site["id"], images=got)
            if taken >= limit:
                self.say(f"Reached this round's limit of {limit} pictures. The next round carries on from here.")
                break
        if taken:
            self.say(f"Saved {taken} pictures.")
        return taken

    def fill(self, site, f, months, limit, providers=None) -> int:
        """Find the clearest date in each month (or each week) and save it. Waiting for the network is most of the work, so several
        months are looked at side by side."""
        c, grid = self.cfg["capture"], frame_grid(f)
        scenes = {m: [s for s in v if s.day <= self.today] for m, v in self.source.by_month(grid.lonlat_box(), months, providers).items()}
        days = [date.fromisoformat(r["date"]) for r in self.db.all("SELECT date FROM images WHERE site_id=? AND frame=?", site["id"], f["version"])]
        slots = [(m, slot) for m in months for slot in ([scenes[m]] if c["cadence"] == "monthly" else [
            [s for s in scenes[m] if lo <= s.day.day <= hi] for lo, hi in ((1, 7), (8, 14), (15, 21), (22, 31))])]
        known = {r["date"] for r in self.db.all("SELECT date FROM images WHERE site_id=?", json.loads(site["note"])["glacier"])} if site["kind"] == "tongue" else set()
        far = lambda day, taken: all(abs((day - d).days) >= c["min_days_between"] for d in taken)

        def choose(slot, taken):
            """The clearest of the least cloudy passes, and what went wrong on the way. A glacier is measured in autumn, when the least
            snow lies around it: there, of all clear passes, the one with the least snow."""
            best, trouble = None, []
            passes = sorted((s for s in slot if far(s.day, taken)), key=lambda s: (s.day.isoformat() not in known, s.cloud))
            bare = site["kind"] in ("glacier", "tongue") and passes and passes[0].day.month in self.cfg["analysis"]["glacier_months"]
            for sc in passes[:c["tries_least_snow"] if bare else c["tries_per_month"]]:
                try:
                    clear = self.source.peek(sc, grid)
                except (OSError, ValueError, RuntimeError) as err:
                    trouble.append(f"{site['id']}: could not open {sc.id}: {err}")
                    continue
                rank = (min(clear, c["good_clear"]), -sc.white) if bare else (clear, 0)
                if best is None or rank > best[2]:
                    best = (clear, sc, rank)
                if clear >= c["good_clear"] and (not bare or sc.day.isoformat() in known):       # the glacier's own picture was already the least snowy
                    break
            return best and best[:2], trouble

        def read(scene):
            try:
                return self.source.read(scene, grid)
            except (OSError, ValueError, RuntimeError) as err:
                return err
        saved, workers = defaultdict(int), 1 if self.source.simulated else max(1, c["at_once"])
        with ThreadPoolExecutor(workers) as pool:
            firm = list(days)
            for part in (slots[k:k + 2 * workers] for k in range(0, len(slots), 2 * workers)):
                if sum(saved.values()) >= limit:
                    break
                self.checkpoint()                                           # "stop" is obeyed here, not only after a whole site
                if self.over_budget():
                    raise Interrupted("the disk budget is used up; raise capture.disk_budget_gb or follow fewer sites")
                picks = []
                for (m, slot), (best, trouble) in zip(part, pool.map(lambda x: choose(x[1], tuple(firm)), part)):
                    if best and not far(best[1].day, firm):                 # too close to the day just chosen for the month before
                        best, more = choose(slot, firm)
                        trouble += more
                    for t in trouble:
                        self.say(t, "problem")
                    if best and sum(saved.values()) + len(picks) < limit:
                        firm.append(best[1].day)
                        picks.append((m, best[1]))
                for (m, scene), chip in zip(picks, pool.map(lambda x: read(x[1]), picks)):
                    if self.store(site, f, scene, chip, m):
                        saved[m] += 1
        taken = sum(saved.values())
        for m in months:
            if not saved[m] and taken < limit and m < f"{self.today:%Y-%m}" and not self.db.value(
                    "SELECT count(*) FROM images WHERE site_id=? AND frame=? AND month=?", site["id"], f["version"], m):
                self.db.run("INSERT INTO gaps VALUES(?,?,?,1) ON CONFLICT DO UPDATE SET tries=tries+1", site["id"], m,
                            "no satellite pass found" if not scenes[m] else "no readable picture")
        return taken

    def store(self, site, f, scene, chip, month) -> bool:
        if isinstance(chip, Exception):
            self.say(f"{site['id']}: could not read {scene.id}: {chip}", "problem")
            return False
        clear = float(chip.clear.mean())
        rel = archive.picture_path(self.cfg, self.db, site["id"], scene.day.isoformat())
        chip.save(self.cfg.path(rel))
        viz.picture(chip, self.cfg.path(rel).with_suffix(".jpg"))
        nir = chip.band("nir")[chip.clear]
        self.db.insert("images", replace=True, site_id=site["id"], frame=f["version"], date=scene.day.isoformat(), month=month,
                       scene=scene.id, provider=scene.provider, gsd=scene.gsd, clear=round(clear, 4),
                       usable=int(clear >= self.cfg["capture"]["usable_clear"]), path=rel,
                       dark_nir=float(np.percentile(nir, 2)) if nir.size > 50 else None)
        self.db.meta("bytes", (self.db.meta("bytes") or 0) + self.cfg.path(rel).stat().st_size + self.cfg.path(rel).with_suffix(".jpg").stat().st_size)
        return True

    def over_budget(self) -> bool:
        return (self.db.meta("bytes") or 0) > self.cfg["capture"]["disk_budget_gb"] * 1e9

    # -- orders from the supervisor ------------------------------------------------------------------------
    def do_refetch(self, site: str, months: list, providers: list | None = None):
        """Try other satellites for months that had nothing usable."""
        s = self.db.one("SELECT * FROM sites WHERE id=?", site)
        f = self.frame(s)
        better = 0
        for m in months:
            old = self.db.one("SELECT max(clear) c FROM images WHERE site_id=? AND frame=? AND month=?", site, f["version"], m)
            self.fill(s, f, [m], 1, providers)
            new = self.db.one("SELECT max(clear) c FROM images WHERE site_id=? AND frame=? AND month=?", site, f["version"], m)
            better += (new["c"] or 0) > (old["c"] or 0) + .05
        return f"{better} of {len(months)} months improved for {site}"

    def do_second_picture(self, site: str, day: str):
        """An odd picture gets a second opinion from the same month, or at most 31 days away."""
        s, odd = self.db.one("SELECT * FROM sites WHERE id=?", site), date.fromisoformat(day)
        f = self.frame(s)
        grid, c = frame_grid(f), self.cfg["capture"]
        have = [date.fromisoformat(r["date"]) for r in self.db.all("SELECT date FROM images WHERE site_id=? AND frame=?", site, f["version"])]
        scenes = [x for x in self.source.search(grid.lonlat_box(), odd - timedelta(days=31), min(odd + timedelta(days=31), self.today))
                  if all(abs((x.day - h).days) >= c["min_days_between"] for h in have)]
        best = None
        for sc in sorted(scenes, key=lambda x: (x.cloud > 40, abs((x.day - odd).days)))[:4]:
            clear = self.source.peek(sc, grid)
            if best is None or clear > best[0]:
                best = (clear, sc)
            if clear >= c["good_clear"]:
                break
        if best is None or best[0] < c["usable_clear"] or not self.store(s, f, best[1], self.source.read(best[1], grid), f"{best[1].day:%Y-%m}"):
            return f"no clear second picture of {site} within a month of {day}"
        return f"second picture of {site}: {best[1].day}, to check {day}"

    def do_reframe(self, site: str, bounds: list):
        """The site outgrew its picture: make a larger frame. Old pictures stay; history is fetched again."""
        s = self.db.one("SELECT * FROM sites WHERE id=?", site)
        f = self.new_frame(s, tuple(bounds), "site outgrew its frame")
        archive.retire_frames(self.cfg, self.db, site, f["version"])
        return f"{site} now has frame version {f['version']}, {f['width'] * f['res'] / 1000:.1f} x {f['height'] * f['res'] / 1000:.1f} km"
