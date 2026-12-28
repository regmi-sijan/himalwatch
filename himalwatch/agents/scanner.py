"""Agent 1. Looks at every pixel of the country on about ten different days, keeps count for each pixel (sweep.py), lists every
candidate with the evidence for and against it, looks again where it is unsure, and then fixes the list of sites."""
from __future__ import annotations
import hashlib
import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import numpy as np
from rasterio.features import rasterize
from scipy import ndimage as ndi
from shapely import wkt
from shapely.geometry import Point, box
from shapely.prepared import prep
from .. import motion, rubble, viz
from ..db import now
from ..detect import ICE, Terrain, find_glaciers, find_lakes, ndsi
from ..borders import area_of, label, nepal
from ..geo import Grid, project, slope_deg, sun_position, tiles_over, utm_epsg
from ..knowledge import judge_in_use
from ..detect import to_polygon
from ..models import champion, eye, segment
from ..sources.base import Chip
from ..sweep import LACKING, Candidate, Ledger, Light, Planted, always_ice, ice_candidates, lake_candidates, plan_looks, see, unseen_places
from .base import Agent


class Scanner(Agent):
    name = "scanner"

    # -- planning ------------------------------------------------------------------------------------------
    def region(self):
        if not hasattr(self, "_region"):
            self._region = area_of(self.cfg, self.source)
        return self._region

    def plan(self):
        """Divide the search area into squares, those that touch Nepal first. If the area has grown, squares are added, and squares
        that now hold more ground to search are looked at again there."""
        area = self.region()
        mark = hashlib.md5(area.normalize().wkb).hexdigest()
        had = {t["id"]: t for t in self.db.all("SELECT * FROM tiles")}
        if had and (self.source.simulated or self.db.meta("searched_area") == mark):
            return
        size, home, new, more = next(iter(had.values()))["size"] if had else self.cfg["scan"]["tile_m"], prep(nepal().buffer(.05)), 0, 0
        for tid, epsg, x0, y0 in tiles_over(area, size):
            if tid not in had:
                far = 0 if self.source.simulated else int(not home.intersects(box(*Grid(epsg, x0, y0, size, 1, 1).lonlat_box())))
                self.db.insert("tiles", id=tid, epsg=epsg, x0=x0, y0=y0, size=size, far=far)
                new += 1
            elif self._grown(had[tid]):
                more += 1
        self.db.meta("searched_area", mark)
        self.say(f"Planned {new} map tiles of {size / 1000:g} km to look over." + (f" {more} earlier ones hold more ground now and are looked at again there." if more else ""))

    def _grown(self, t) -> bool:
        """Does this square hold ground now that was outside the search area when it was looked at?"""
        path = self.ledger_path(t["id"])
        if t["status"] in ("todo", "failed", "more"):
            return False
        if t["status"] == "low" or not path.exists():
            self.db.run("UPDATE tiles SET status='todo', rounds=0, looks=NULL WHERE id=?", t["id"])
            return True
        led = Ledger.load(path)
        gain = (self._must(led.grid, self.source.dem(led.grid)) == 1) & (led["must"] != 1)
        if gain.sum() < 200:
            return False
        self.db.run("UPDATE tiles SET status='more', rounds=rounds+1, note='wider' WHERE id=?", t["id"])
        return True

    def window(self) -> tuple[date, date]:
        """The reference season. Once chosen it stays the same for every tile."""
        fixed = self.db.meta("reference_window")
        if fixed:
            return date.fromisoformat(fixed[0]), date.fromisoformat(fixed[1])
        (m1, d1), (m2, d2) = [map(int, s.split("-")) for s in self.cfg["scan"]["season"]]
        year = self.cfg["scan"]["year"]
        if year == "latest":
            today = date.today()
            year = today.year if today >= date(today.year, m2, d2) else today.year - 1
        a, b = date(int(year), m1, d1), date(int(year), m2, d2)
        self.db.meta("reference_window", [a.isoformat(), b.isoformat()])
        self.say(f"Reference pictures will come from {a} to {b}: after the monsoon, before deep snow and lake ice.")
        return a, b

    # -- the scan: step 1, look at every pixel ----------------------------------------------------------------
    def run(self, max_tiles: int | None = None) -> int:
        self.plan()
        self.mailbox()
        # A square that failed is never given up: it goes to the back of the queue and is tried again.
        todo = self.db.all("SELECT * FROM tiles WHERE status IN ('todo','failed','more') ORDER BY coalesce(far,0), tries, id LIMIT ?", max_tiles or self.cfg["scan"]["tiles_per_cycle"])
        for t in todo:
            try:
                result = self.sweep_tile(t)
            except Exception as err:                                # network trouble, a damaged file, or a mistake in this program: one bad square must not stop the search
                self.db.run("UPDATE tiles SET status='failed', tries=tries+1, note=? WHERE id=?", "wider" if t["note"] == "wider" else str(err)[:300], t["id"])
                self.say(f"Tile {t['id']} failed: {err}", "problem", tile=t["id"])
                result = {"status": "failed"}
            self.checkpoint("tile", tile=t["id"], **result)
        found = self.list_candidates()
        if found:
            self.join_lakes()
        label(self.db)
        self.missing_references()
        if todo or found:
            left = self.db.value("SELECT count(*) FROM tiles WHERE status IN ('todo','failed','more')")
            self.say(f"Looked at {len(todo)} map squares, {left} left. {found} squares searched for candidates.")
        return len(todo)

    def ledger_path(self, tile, planted=False):
        return self.cfg.path("sweep", tile + ("-planted.tif" if planted else ".tif"))

    def _must(self, grid, dem):
        """1: has to be searched. 2: too low for ice or a glacial lake. 0: outside the search area."""
        area = self.region().intersection(box(*grid.lonlat_box()).buffer(.02))
        inside = rasterize([(project(area, 4326, grid.epsg), 1)], out_shape=grid.shape, transform=grid.transform, all_touched=True, dtype="uint8") if not area.is_empty else np.zeros(grid.shape, "uint8")
        return np.where((inside == 1) & (dem < self.cfg["scan"]["min_elevation_m"]), 2, inside).astype("uint8")

    def sweep_tile(self, t: dict) -> dict:
        s, a = self.cfg["scan"], self.window()
        res = s["fine_res"]
        core = Grid(t["epsg"], t["x0"], t["y0"], res, round(t["size"] / res), round(t["size"] / res))
        pad = 20
        grid = Grid(core.epsg, core.x0 - pad * res, core.y0 + pad * res, res, core.width + 2 * pad, core.height + 2 * pad)
        inner = (slice(None), slice(pad, -pad), slice(pad, -pad))
        light = Light(self.source, grid)
        must = self._must(grid, light.dem)
        done = json.loads(t["looks"] or "[]")
        path, twin = self.ledger_path(t["id"]), self.ledger_path(t["id"], planted=True)
        led = Ledger.load(path) if done and path.exists() else Ledger(grid)
        before = led["must"] == 1                                         # a copy: this is what had to be searched until now
        led["must"][:] = must
        if not (must[inner[1:]] == 1).any():
            return self._swept(t, "low", Ledger(core, led.data[inner]), done)
        _, model, numbers = eye(self.db, self.cfg, "lake")
        planted = None
        if int(hashlib.md5(t["id"].encode()).hexdigest(), 16) % max(1, s["planted_every"]) == 0:
            fake = Ledger.load(twin) if done and twin.exists() else Ledger(grid)
            painted = fake["must"].copy() if fake["must"].any() else must     # the test lakes stay where they were, also when the area grows
            planted = Planted(grid, light, painted == 1, seed=zlib.crc32(t["id"].encode()), count=round(16 * (t["size"] / 10240) ** 2))
        used = {x[0] for x in done}
        # Shares are measured over the ground that matters. A square may be half abroad, or cut by the edge of a satellite's pass.
        want = np.zeros(grid.shape, bool)
        want[inner[1:]] = must[inner[1:]] == 1
        old_seen = np.zeros(grid.shape, bool)

        def take(scene, why, old=False, late=False, part=None):
            chip = self.source.read(scene, grid) if part is None else self._read_part(scene, grid, part)
            day = see(chip, light, light.slope, numbers, model)
            led.add(day, len(done), old, late)
            if old:
                old_seen[day["seen"]] = True
            if planted:
                fake.add(see(planted.paint(chip, light), light, planted.slope, numbers, model), len(done), old, late)
            done.append([scene.id, scene.day.isoformat(), why, old, round(float(chip.clear[want].mean()), 3), round(float(day["ice"].sum() / max(day["seen"].sum(), 1)), 3)])
            used.add(scene.id)

        wider = t["note"] == "wider"
        if wider:                                                          # the old days showed the whole square: only what is missing on the new ground
            old_seen[before | (led["old_open"] > 0)] = True
        if not t["rounds"] or wider:
            for look in plan_looks(a, int(self.cfg["capture"]["history_start"][:4]), s["looks"]):
                for scene in [] if wider else self.best_days(self._gap(core, want[inner[1:]]), look.start, look.end, look.count, used):
                    take(scene, look.why, look.old)
                if look.old:                                               # a lake that is gone can only be found where the old pictures reach
                    for _ in range(s["old_extra"]):
                        hole = (want & ~old_seen)[inner[1:]]
                        if hole.sum() < .01 * want.sum():
                            break
                        gap = self._gap(core, hole)
                        for scene in self.best_days(gap, look.start, look.end, 1, used, least=.1):
                            take(scene, look.why, True, part=gap)
        self.fill_gaps(t, core, led, inner, light, used, done, take)
        if "glacier" in s["find"]:
            self.least_snow(core, led, inner, used, done, take)
        if not done:
            return self._swept(t, "no picture", Ledger(core, led.data[inner]), done)
        led.save(path)
        marks = None
        if planted:
            fake["must"][:] = painted
            fake.save(twin)
            marks = planted.mark(fake, led, planted.slope, light.dem, numbers, learned=None if self.source.simulated else judge_in_use(self.cfg))
        return self._swept(t, "swept", Ledger(core, led.data[inner]), done, marks)

    def _read_part(self, scene, grid, part, margin=20) -> Chip:
        """Fetches only the part that is needed. The rest counts as not photographed on that day."""
        a, b = max(round((grid.y0 - part.y0) / grid.res) - margin, 0), min(round((grid.y0 - part.y0) / grid.res) + part.height + margin, grid.height)
        x, y = max(round((part.x0 - grid.x0) / grid.res) - margin, 0), min(round((part.x0 - grid.x0) / grid.res) + part.width + margin, grid.width)
        if (b - a) * (y - x) > .8 * grid.width * grid.height:
            return self.source.read(scene, grid)
        c = self.source.read(scene, Grid(grid.epsg, grid.x0 + x * grid.res, grid.y0 - a * grid.res, grid.res, y - x, b - a))
        bands, valid, cloud = np.zeros((6, *grid.shape), "float32"), np.zeros(grid.shape, bool), np.zeros(grid.shape, bool)
        bands[:, a:b, x:y], valid[a:b, x:y], cloud[a:b, x:y] = c.bands, c.valid, c.cloud
        return Chip(grid, bands, valid, cloud, c.when, c.scene, c.provider, c.gsd, c.sun)

    def peeks(self, scenes, grid) -> list:
        """The clear share of several days over the same ground, asked for at the same time."""
        if self.source.simulated or len(scenes) < 2:
            return [(self.source.peek(x, grid), x) for x in scenes]
        with ThreadPoolExecutor(6) as pool:
            return list(zip(pool.map(lambda x: self.source.peek(x, grid), scenes), scenes))

    def _summer(self, core, years, start=(5, 25), end=(12, 15)):
        y = self.window()[0].year
        out = []
        for k in range(years):
            b = min(date(y - k, *end), date.today())
            if date(y - k, *start) < b:
                out += self.source.search(core.lonlat_box(), date(y - k, *start), b)
        return out

    def fill_gaps(self, t, core, led, inner, light, used, done, take):
        """Go after the pixels that were not seen often enough: choose the days on which the sun reaches them and the sky there is clear."""
        s, must = self.cfg["scan"], led["must"][inner[1:]] == 1
        left = (s["gap_looks"] if not t["rounds"] or t["note"] == "wider" else s["extra_looks"])
        pool, stuck, sunny = None, 0, {}
        while left > 0 and stuck < 2:
            short = must & (led["seen"][inner[1:]] < s["need_looks"])
            if short.sum() <= s["allow_short"] * max(must.sum(), 1) and not (t["rounds"] and pool is None):
                return
            if pool is None:
                pool = [x for x in self._summer(core, 3 + t["rounds"]) if x.id not in used]
            if not short.any():
                short = must
            gap = self._gap(core, short)
            lon, lat = (gap.lonlat_box()[0] + gap.lonlat_box()[2]) / 2, (gap.lonlat_box()[1] + gap.lonlat_box()[3]) / 2

            def sun_there(x):                                                # share of the missing pixels that the sun reaches on that day of the year
                k = x.day.timetuple().tm_yday // 10
                if k not in sunny:
                    shade, lit = light.at(sun_position(x.when, lon, lat))
                    sunny[k] = (~shade & (lit > .22))[inner[1:]]
                return float(sunny[k][short].mean())

            pool.sort(key=lambda x: -(sun_there(x) * (1.05 - x.cloud / 100)))
            views = [(clear * sun_there(x), x) for clear, x in self.peeks(pool[:2 * s["peeks"]], gap)]
            if not views or max(v[0] for v in views) < .03:
                return
            best, before = max(views, key=lambda v: v[0])[1], int(short.sum())
            take(best, "filling gaps", part=gap)
            pool = [x for x in pool if x.id not in used and x.id not in {v[1].id for v in views if v[0] < .02}]
            after = int((must & (led["seen"][inner[1:]] < s["need_looks"])).sum())
            had = (led["seen"][inner[1:]] > 0)[short].mean()
            stuck = stuck + 1 if after > .97 * before and had < .03 else 0
            left -= 1

    @staticmethod
    def _wide_days(looks) -> list:
        """The recent days that showed a good part of the square, so that their snow can be compared."""
        most = max((x[4] for x in looks if not x[3]), default=0)
        return [x for x in looks if not x[3] and x[4] > .5 * most]

    def least_snow(self, core, led, inner, used, done, take):
        """Old snow looks like a glacier until it melts. So where there may be ice, look again at the time of year that had the
        least snow here, in several years."""
        s, n = self.cfg["scan"], self.cfg["scan"]["snow_looks"]
        good = self._wide_days(done)
        if not good or not n:
            return
        best = date.fromisoformat(min(good, key=lambda x: x[5])[1])
        a, b = max(best - timedelta(days=24), date(best.year, 1, 1)), min(best + timedelta(days=24), date(best.year, 12, 31))
        pool, years = [x for x in self._summer(core, 4, (a.month, min(a.day, 28)), (b.month, min(b.day, 28))) if x.id not in used], {}
        while n > 0 and pool:
            doubt = (always_ice(led) & (led["late"] < 3))[inner[1:]]
            if doubt.sum() < 50:
                return
            gap = self._gap(core, doubt)
            pool.sort(key=lambda x: (years.get(x.day.year, 0), x.cloud))      # a different year each time: that is when old snow differs
            views = self.peeks(pool[:s["peeks"]], gap)
            clear, x = max(views, key=lambda v: v[0])
            if clear > .25:
                take(x, "least snow", late=True, part=gap)
                years[x.day.year] = years.get(x.day.year, 0) + 1
                n -= 1
            pool = [p for p in pool if p.id not in used and p.id not in {v[1].id for v in views if v[0] <= .25}]

    @staticmethod
    def _gap(core, wanted) -> Grid:
        """The smallest rectangle around the pixels that are wanted."""
        r, c = np.nonzero(wanted)
        return Grid(core.epsg, core.x0 + int(c.min()) * core.res, core.y0 - int(r.min()) * core.res, core.res, max(int(np.ptp(c)) + 1, 8), max(int(np.ptp(r)) + 1, 8))

    def best_days(self, grid, start, end, count, used, least=.3) -> list:
        """The clearest days of a period, at least a week apart, so that they do not share the same cloud, snow or haze."""
        s = self.cfg["scan"]
        scenes = sorted((x for x in self.source.search(grid.lonlat_box(), start, min(end, date.today())) if x.id not in used), key=lambda x: x.cloud)
        views, out = sorted(self.peeks(scenes[:s["peeks"] * max(count, 1)], grid), key=lambda v: -v[0]), []
        for clear, x in views:
            if len(out) < count and clear >= least and all(abs((x.day - o.day).days) >= 7 for o in out):
                out.append(x)
        return out

    def _swept(self, t, status, core, done, marks=None):
        n = core.account(self.cfg["scan"]["need_looks"])
        ref = [x for x in done if x[2] == "reference season"] or done
        self.db.run("UPDATE tiles SET status=?, looks=?, pixels=?, planted=coalesce(?, planted), clear=?, scene=?, scene_date=?, tries=tries+1, note=NULL WHERE id=?", status, json.dumps(done), json.dumps(n),
                    marks and json.dumps(marks), 1 - (n["few_looks"] + n["never_seen"]) / max(n["total"] - n["outside"] - n["too_low"], 1), ref[0][0] if ref else None, ref[0][1] if ref else None, t["id"])
        if status == "swept":                                              # squares next to it may now join up what was cut
            for o in self.neighbours(t):
                self.db.run("UPDATE tiles SET status='swept' WHERE id=? AND status='done'", o["id"])
        return dict(status=status, looks=len(done), **n)

    def neighbours(self, t, squares=1) -> list[dict]:
        d = t["size"] * squares + 1
        return self.db.all("SELECT * FROM tiles WHERE id<>? AND epsg=? AND abs(x0-?)<=? AND abs(y0-?)<=?", t["id"], t["epsg"], t["x0"], d, t["y0"], d)

    # -- step 2, turn the counts into candidates ----------------------------------------------------------------
    def list_candidates(self) -> int:
        """A square is searched for candidates once the squares around it have been looked at too, so nothing is cut at an edge."""
        n = 0
        if self.cfg["scan"]["hidden_ice"] and not self.source.simulated:    # versions before 0.8.0 passed over some squares without a word
            for t in self.db.all("SELECT * FROM tiles WHERE status='done' AND looks IS NOT NULL"):
                path = self.ground_path(t["id"])
                if path.exists() and "solid" not in np.load(path).files:    # without it, no error can be given for the speed of the ice
                    path.unlink()
                if self.db.meta(f"no_pairs:{t['id']}") is None and not path.exists():
                    self.db.run("UPDATE tiles SET status='swept' WHERE id=?", t["id"])
        for t in self.db.all("SELECT * FROM tiles WHERE status='swept' ORDER BY id"):
            if any(o["status"] in ("todo", "more") for o in self.neighbours(t)):
                continue
            try:
                self.follow_ground(t)
                self.candidates_of(t)
            except Exception as err:
                self.say(f"Square {t['id']} could not be searched for candidates yet: {type(err).__name__}: {err}", "problem", tile=t["id"])
                continue                                                    # it stays "swept" and is tried again in the next round
            n += 1
            self.checkpoint("candidates", tile=t["id"])
        return n

    # -- step 3, glacier ice that lies hidden under rubble (motion.py, rubble.py) --------------------------------
    def ground_path(self, tile):
        return self.cfg.path("sweep", f"{tile}_ground.npz")

    def follow_ground(self, t):
        """Lay pictures that are years apart over each other. Only for squares with glacier ice in or next to them."""
        path = self.ground_path(t["id"])
        if self.source.simulated or not self.cfg["scan"]["hidden_ice"] or path.exists():
            return
        res, m = self.cfg["scan"]["fine_res"], 600
        side = int((t["size"] + 2 * m) // 30 * 30)
        grid = Grid(t["epsg"], t["x0"] - m, t["y0"] + m, res, round(side / res), round(side / res))
        led = self.ledger(t["epsg"], (grid.x0, grid.y0 - side, grid.x0 + side, grid.y0))
        looks = json.loads(t["looks"] or "[]")
        if always_ice(led).sum() * res * res < 1e5:
            self.db.meta(f"no_pairs:{t['id']}", 0)                          # no glacier here, so nothing can hide
            return
        days = motion.pairs(looks)
        autumn = self.autumn_days(grid)
        if len(days) < 2:                                                   # the days of the search lie too close together, or were cloudy
            days = (days + [d for d in motion.pairs(autumn) if d not in days])[:4]
        self.db.meta(f"no_pairs:{t['id']}", 0 if days else 1)
        if not days:
            self.say(f"Square {t['id']}: no two clear autumn pictures that are four years apart. Ice under rubble could not be looked for there.", "problem")
            return
        got, dem = {}, self.source.dem(grid)

        def band(day, name):
            if (day, name) not in got:
                d = date.fromisoformat(day)
                scenes = self.source.search(grid.lonlat_box(), d, d)
                got[day, name] = self.source.band(scenes[0], grid, name) if scenes else np.zeros(grid.shape, "float32")
            return got[day, name]
        few = lambda x: motion._bin(x.astype("float32"))
        seen = np.maximum(few(led["seen"]), 1)
        ice = few(always_ice(led)) > .5
        solid = (few(led["bare"]) / seen > .5) & (few(slope_deg(dem, res)) < 35) & ~ndi.binary_dilation(ice, iterations=5)
        one = rubble.together(**{k: v for k, v in motion.measure(lambda d: band(d, "red"), days, solid).items() if k != "noise"})
        least = min((x for x in looks if x[1][5:7] in ("09", "10", "11", "12") and x[4] > .8), key=lambda x: x[5], default=looks[0])[1]
        r, n = band(least, "red"), band(least, "nir")
        plants = few(np.where(r > 0, (n - r) / np.maximum(n + r, .02), 0))
        halves = {}
        for name, some in zip(("early", "late"), motion.eras(autumn)):       # did it slow down?
            if some:
                got.clear()
                m = motion.measure(lambda d: band(d, "red"), some, solid)
                both = rubble.together(**{k: v for k, v in m.items() if k != "noise"})
                halves.update({f"{name}_{k}": np.asarray(both[k]).astype("float16") for k in ("vx", "vy", "pairs")}, **{f"{name}_days": [" ".join(d) for d in some], f"{name}_noise": np.nanmedian(m["noise"])})
        np.savez_compressed(path, solid=solid, **halves, plants=plants.astype("float16"), days=[" ".join(d) for d in days], x0=grid.x0, y0=grid.y0, **{k: np.asarray(v).astype("float16") for k, v in one.items()})

    def autumn_days(self, grid) -> list:
        """Clear days between October and the middle of December of every year, as (_, day, _, _, clear share, snow share)."""
        if self.source.simulated:
            return []
        from concurrent.futures import ThreadPoolExecutor
        some, small = [], grid.coarser(60)
        for y in range(int(self.cfg["capture"]["history_start"][:4]), date.today().year + 1):
            by: dict[int, list] = {}
            for s in self.source.search(grid.lonlat_box(), date(y, 10, 1), min(date(y, 12, 15), date.today())) if date(y, 10, 1) < date.today() else []:
                if s.cloud < 50:
                    by.setdefault(motion.path_of(s.day), []).append(s)
            for v in by.values():
                some += sorted(v, key=lambda s: s.cloud)[:4]

        def look(s):
            try:
                return [s.id, s.day.isoformat(), "", None, self.source.peek(s, small), s.white]
            except (OSError, ValueError, RuntimeError):
                return None
        with ThreadPoolExecutor(6) as pool:
            return [x for x in pool.map(look, some) if x]

    def hidden_ice(self, t, led, dem) -> tuple[list, np.ndarray | None]:
        """Glacier parts under rubble in this view, and where they lie (for the ponds on them)."""
        g, f = led.grid, 3
        h, w = (s // f for s in g.shape)
        view = Grid(g.epsg, g.x0, g.y0, g.res * f, w, h)
        layers, any_ = {}, False
        ids = [r["id"] for r in self.db.all("SELECT id FROM tiles WHERE epsg=? AND x0<? AND x0+size>? AND y0>? AND y0-size<?", g.epsg, g.x0 + g.width * g.res, g.x0, g.y0 - g.height * g.res, g.y0)]
        for i in ids:
            path = self.ground_path(i)
            if not path.exists():
                continue
            z = np.load(path)
            # Which cell of the saved layer lies under each cell of the view; the outermost cells of a layer are left to its neighbour.
            rows, cols = np.round((float(z["y0"]) - view.y0) / 30 + np.arange(h)).astype(int), np.round((view.x0 - float(z["x0"])) / 30 + np.arange(w)).astype(int)
            n, k = z["still"].shape
            a, b = np.flatnonzero((rows >= 8) & (rows < n - 8)), np.flatnonzero((cols >= 8) & (cols < k - 8))
            if not len(a) or not len(b):
                continue
            any_ = True
            for name in ("vx", "vy", "speed", "off", "pairs", "still", "plants"):
                full = layers.setdefault(name, np.full((h, w), np.nan, "float32"))
                part, old = z[name].astype("float32")[np.ix_(rows[a], cols[b])], full[np.ix_(a, b)]
                full[np.ix_(a, b)] = np.where(np.isnan(old), part, old)
        if not any_:
            return [], None
        few = lambda x: motion._bin(x.astype("float32"))
        seen, high = np.maximum(few(led["seen"]), 1), few(dem)
        bodies = rubble.rubble_bodies({k: v for k, v in layers.items() if k != "plants"}, rubble.ground(high), few(always_ice(led)) > .5, few(led["bare"]) / seen, layers["plants"], few(led["must"] == 1) > .5, high)
        out, where = [], np.zeros((h, w), bool)
        for b in bodies:
            a, m = b["at"], b["mask"]
            sub = Grid(g.epsg, view.x0 + a[1].start * 30, view.y0 - a[0].start * 30, 30.0, m.shape[1], m.shape[0])
            geom = to_polygon(m, sub)
            if b["status"] != "rejected":
                where[a] |= m
            facts = dict(b["facts"], days_seen=float(np.median(seen[a][m])))
            out.append(Candidate("rubble", m, b["confidence"], b["km2"], geom, False, facts, b["status"], b["reason"], facts, a))
        big = np.zeros(g.shape, bool)
        big[:h * f, :w * f] = np.kron(where, np.ones((f, f), bool))
        return out, big

    def ledger(self, epsg, bounds) -> Ledger:
        res = self.cfg["scan"]["fine_res"]
        grid = Grid.around(bounds, epsg, res)
        near = [t["id"] for t in self.db.all("SELECT id FROM tiles WHERE looks IS NOT NULL AND epsg=? AND x0<? AND x0+size>? AND y0>? AND y0-size<?", epsg, bounds[2], bounds[0], bounds[1], bounds[3])]
        lon = [(z - 32600 - 1) * 6 - 180 for z in (epsg, epsg + 1)]
        lo, _, hi, _ = grid.lonlat_box()
        if lo < lon[0] or hi > lon[1]:                                      # reaches into the next map zone
            other = epsg - 1 if lo < lon[0] else epsg + 1
            part = project(box(*bounds), epsg, other).bounds
            near += [t["id"] for t in self.db.all("SELECT id FROM tiles WHERE looks IS NOT NULL AND epsg=? AND x0<? AND x0+size>? AND y0>? AND y0-size<?", other, part[2], part[0], part[1], part[3])]
        return Ledger.join(grid, [self.ledger_path(i) for i in near])

    def candidates_of(self, t):
        x1, y1, x2, y2 = t["x0"], t["y0"] - t["size"], t["x0"] + t["size"], t["y0"]
        numbers, find, got, lakes, cut = champion(self.db, self.cfg)[2], self.cfg["scan"]["find"], [], [], True
        for reach in (6000, 14000):
            led = self.ledger(t["epsg"], (x1 - reach, y1 - reach, x2 + reach, y2 + reach))
            dem = self.source.dem(led.grid)
            slope = slope_deg(dem, led.grid.res)
            k = round(reach / led.grid.res)
            core = (slice(k, led.grid.height - k), slice(k, led.grid.width - k))
            if reach == 6000:
                got += self._mine(t, unseen_places(led, dem, self.cfg["scan"]["need_looks"], core=core))
            hidden, where = self.hidden_ice(t, led, dem) if "glacier" in find else ([], None)
            if reach == 6000:
                got += self._mine(t, hidden)
            if "lake" in find and cut:
                lakes = self._mine(t, lake_candidates(led, slope, dem, numbers, core=core, learned=None if self.source.simulated else judge_in_use(self.cfg), rubble=where))
                cut = any(c.touches_edge and c.status != "rejected" and c.area_km2 > 1 for c in lakes)      # a lake longer than this view
            ice = self._mine(t, ice_candidates(led, slope, dem, self.cfg["detect"], core=core)) if "glacier" in find else []
            if not cut and not any(c.touches_edge for c in ice):            # nothing runs off this view
                break
        got += lakes + ice
        self.db.run("DELETE FROM candidates WHERE tile=?", t["id"])
        looks = json.loads(t["looks"])
        ref, region = None, self.region()
        self._near = (Grid.around((x1 - 2000, y1 - 2000, x2 + 2000, y2 + 2000), t["epsg"], self.cfg["scan"]["fine_res"]), {})
        for c in got:
            geo = project(c.geom, t["epsg"], 4326)
            at = geo.representative_point()
            # Rivers, ponds and pools in the valleys: that ground is counted as too low, so nothing on it is a find.
            low = c.evidence.get("elevation") is not None and c.evidence["elevation"] < self.cfg["scan"]["min_elevation_m"]
            inside = geo.intersects(region) and not low
            if c.kind == "lake" and 0 <= c.evidence["best_look"] < len(looks):
                c.evidence["best_day"] = looks[c.evidence["best_look"]][1]
            if c.kind in ("glacier", "rubble") and self._wide_days(looks):
                c.evidence["best_day"] = min(self._wide_days(looks), key=lambda x: x[5])[1]      # the least snowy day
            site = None
            if c.status in ("confirmed", "unsure") and inside and c.kind != "rubble":         # followed as part of its glacier
                ref = self.reference_scenes(t, looks) if ref is None else ref
                site = self.enter(c.kind, c.geom, t["epsg"], c.confidence, c.area_km2, c.facts, c.status, "scan", ref)
                settled = self.db.value("SELECT status FROM sites WHERE id=?", site)
                if settled != c.status and settled in ("confirmed", "rejected"):      # by a second look, by eye, or by you
                    c.status, c.reason = settled, "" if settled == "confirmed" else "decided earlier"
            elif c.status == "rejected" and inside and c.kind != "rubble":                         # more days turned the evidence against an unsure find
                for o in self.overlapping(c.kind, geo):
                    if o["origin"] == "scan" and o["status"] == "unsure":
                        site = o["id"]
                        self.db.run("UPDATE sites SET status='rejected' WHERE id=?", site)
            self.db.insert("candidates", tile=t["id"], kind=c.kind, status=c.status if inside else "too low" if low else "outside", reason=c.reason, confidence=round(c.confidence, 3), lon=at.x, lat=at.y, area_km2=round(c.area_km2, 5),
                           elevation_m=c.evidence.get("elevation"), geom=geo.wkt, evidence=c.evidence, site_id=site, created=now())
        self._near = None
        self.db.run("UPDATE tiles SET status='done' WHERE id=?", t["id"])

    def join_lakes(self) -> int:
        """A lake longer than a square is found from several squares, each time in part. The parts become one lake."""
        rows = self.db.all("SELECT * FROM candidates WHERE kind='lake' AND status IN ('confirmed','unsure') AND area_km2>1 ORDER BY area_km2 DESC")
        shapes, gone, n = [wkt.loads(r["geom"]).buffer(0) for r in rows], set(), 0
        for i, a in enumerate(rows):
            if i in gone:
                continue
            for k in range(i + 1, len(rows)):
                if k in gone or rows[k]["tile"] == a["tile"] or shapes[i].intersection(shapes[k]).area < .05 * shapes[k].area:
                    continue
                shapes[i] = shapes[i].union(shapes[k])
                gone.add(k)
                b, epsg, p = rows[k], utm_epsg(a["lon"]), shapes[i].representative_point()
                area = round(project(shapes[i], 4326, epsg).area / 1e6, 5)
                self.db.run("UPDATE candidates SET geom=?, area_km2=?, lon=?, lat=?, country=NULL WHERE id=?", shapes[i].wkt, area, p.x, p.y, a["id"])
                if a["site_id"]:
                    self.db.run("UPDATE sites SET geom=?, area_km2=?, minlon=?, minlat=?, maxlon=?, maxlat=?, country=NULL WHERE id=?", shapes[i].wkt, area, *shapes[i].bounds, a["site_id"])
                if b["site_id"] and b["site_id"] != a["site_id"]:
                    self.db.run("DELETE FROM sites WHERE id=?", b["site_id"])
                self.db.run("DELETE FROM candidates WHERE id=?", b["id"])
                n += 1
        return n

    def _mine(self, t, found):
        """Each find belongs to the square its middle lies in. Where there is no such square (the edge of the country), to the first that saw it."""
        out = []
        for f in found:
            p = f.geom.representative_point()
            home = self.db.value("SELECT id FROM tiles WHERE epsg=? AND x0<=? AND x0+size>? AND y0>=? AND y0-size<?", t["epsg"], p.x, p.x, p.y, p.y)
            if home == t["id"]:
                out.append(f)
            elif home is None:
                geo = project(f.geom, t["epsg"], 4326)
                if not any(wkt.loads(c["geom"]).intersects(geo) for c in self.db.all("SELECT geom FROM candidates WHERE kind=? AND tile<>? AND abs(lon-?)<.2 AND abs(lat-?)<.2", f.kind, t["id"], geo.centroid.x, geo.centroid.y)):
                    out.append(f)
        return out

    def reference_scenes(self, t, looks) -> list:
        """The days of the reference season this square was looked at, clearest first."""
        a, b = self.window()
        grid = Grid(t["epsg"], t["x0"], t["y0"], 40, round(t["size"] / 40), round(t["size"] / 40))
        rank = {x[0]: x[4] for x in looks if x[2] == "reference season"}
        scenes = self.source.search(grid.lonlat_box(), a, b)
        return sorted((x for x in scenes if x.id in rank), key=lambda x: -rank[x.id]) or sorted(scenes, key=lambda x: x.cloud)

    def missing_references(self):
        """Sites that came from a published map still need their own reference picture."""
        a, b = self.window()
        for s in self.db.all("SELECT * FROM sites WHERE status='confirmed' AND ref_image IS NULL"):
            geo = wkt.loads(s["geom"])
            c = self.cfg["capture"]
            grid = Grid.around(project(geo, 4326, s["epsg"]).bounds, s["epsg"], self.cfg["scan"]["fine_res"], c["frame_factor"], c["min_frame_m"], c["max_frame_m"])
            best = self.pick(grid, a, b)
            if best is None:
                continue
            ref = self.cfg.path("references", s["id"] + ".tif")
            best[2].save(ref)
            viz.picture(best[2], ref.with_suffix(".jpg"), outline=geo)
            z = float(np.median(self.source.dem(grid.coarser(30 if grid.res < 30 else grid.res))))
            self.db.run("UPDATE sites SET ref_image=?, ref_scene=?, ref_date=?, elevation_m=coalesce(elevation_m, ?) WHERE id=?",
                        str(ref.relative_to(self.cfg.root)), best[1].id, best[1].day.isoformat(), z, s["id"])

    def pick(self, grid: Grid, start, end, skip=(), tries=None, least_snow=False):
        """The clearest picture of a place in a period or, among clear ones, the one with the least snow."""
        s = self.cfg["scan"]
        scenes = sorted((x for x in self.source.search(grid.lonlat_box(), start, end) if x.id not in skip), key=lambda x: x.cloud)
        best = None
        for sc in scenes[:tries or s["max_scene_tries"]]:
            chip = self.source.read(sc, grid)
            clear = float(chip.clear.mean())
            white = float((ndsi(chip) > .42)[chip.clear].mean()) if least_snow and clear else 0.0
            rank = (min(clear, s["good_clear"]), -white, clear)
            if best is None or rank > best[0]:
                best = (rank, clear, sc, chip)
            if clear >= s["good_clear"] and not least_snow:
                break
        return best and best[1:]

    def look(self, grid, scene, window, relax=False):
        """Find every lake and glacier in one picture."""
        _, model, numbers = eye(self.db, self.cfg, "lake")
        if relax:
            numbers = {**numbers, "ndwi_seed": numbers["ndwi_seed"] * .6}
        chip = self.source.read(scene, grid)
        ter = Terrain.of(chip, self.source.dem(grid))
        out = []
        if "lake" in self.cfg["scan"]["find"]:
            out += find_lakes(chip, ter, segment(model, chip, ter), numbers)
        if "glacier" in self.cfg["scan"]["find"]:
            _, model, numbers = eye(self.db, self.cfg, "glacier")
            prob = segment(model, chip, ter)
            if (prob[ICE] > .5).any():
                out += find_glaciers(chip, ter, prob, numbers, self._other_day_ice(grid, scene, window, model, ter))
        return [(f, chip, ter, grid) for f in out]

    def same_season(self, day: date, years=(0, 1, 2)):
        """The same time of year, within 31 days, in this and earlier years."""
        for back in years:
            mid = date(day.year - back, day.month, min(day.day, 28))
            yield mid - timedelta(days=31), min(mid + timedelta(days=31), date.today())

    def _other_day_ice(self, grid, scene, window, model, ter):
        """Ice at the same time of year on the least snowy other date, this year or in the two years before.
        Fresh snow differs from year to year; a glacier is there every time."""
        far, best, box = grid.coarser(max(40, grid.res)), None, grid.lonlat_box()
        for a, b in self.same_season(scene.day):
            scenes = [x for x in self.source.search(box, a, b) if x.id != scene.id]
            for sc in sorted(scenes, key=lambda x: x.cloud)[:3]:
                chip = self.source.read(sc, far)
                if chip.clear.sum() < .6 * max(chip.valid.sum(), 1):
                    continue
                white = float((ndsi(chip) > .42)[chip.clear].mean())
                if best is None or white < best[0]:
                    best = (white, sc)
        if best is None:
            return None
        chip = self.source.read(best[1], grid)
        p = segment(model, chip, Terrain.of(chip, ter.dem, ter.slope))
        return (p[ICE] > .5) | ~chip.clear

    # -- keeping the list ----------------------------------------------------------------------------------
    def record(self, f, chip, grid, scene, origin) -> str | None:
        """A single find, for example at a place somebody asked about."""
        numbers = champion(self.db, self.cfg)[2]
        if f.confidence < numbers["reject"]:
            return None
        status = "confirmed" if f.confidence >= numbers["confirm"] else "unsure"
        return self.enter(f.kind, f.geom, grid.epsg, f.confidence, f.area_km2, f.facts, status, origin, [scene])

    def enter(self, kind, geom, epsg, confidence, area, facts, status, origin, scenes) -> str:
        """Put a find on the list of sites with its reference picture. A site that is already there keeps its place and its pictures."""
        geo = project(geom, epsg, 4326)
        old = self.overlapping(kind, geo)
        if old:
            keep = max(old, key=lambda o: o["area_km2"])
            if status == "confirmed" and keep["status"] == "unsure":
                self.db.run("UPDATE sites SET status='confirmed', confidence=? WHERE id=?", round(confidence, 3), keep["id"])
            if keep["origin"] == "inventory" or area <= keep["area_km2"] * 1.1 or self.db.value("SELECT 1 FROM images WHERE site_id=?", keep["id"]):
                return keep["id"]
            for o in old:
                self.db.run("DELETE FROM sites WHERE id=?", o["id"])
        c = geo.representative_point()
        base = f"{'L' if kind == 'lake' else 'G'}{c.x * 1000:06.0f}E{c.y * 1000:05.0f}N"
        sid, k = base, 2
        while self.db.value("SELECT 1 FROM sites WHERE id=?", sid):          # two ponds within 100 m must not share a name
            sid, k = f"{base}-{k}", k + 1
        cap = self.cfg["capture"]
        frame = Grid.around(geom.bounds, epsg, self.cfg["scan"]["fine_res"], cap["frame_factor"], cap["min_frame_m"], cap["max_frame_m"])
        best = None
        for scene in scenes[:3]:                                            # the clearest day of the reference season, at this very place
            chip = self._reference(scene, frame)
            if best is None or chip.clear.mean() > best[1].clear.mean():
                best = (scene, chip)
            if chip.clear.mean() >= .95:
                break
        ref = None
        if best:
            ref = self.cfg.path("references", sid + ".tif")
            best[1].save(ref)
            viz.picture(best[1], ref.with_suffix(".jpg"), outline=geo)
        self.db.insert("sites", id=sid, kind=kind, status=status, confidence=round(confidence, 3), lon=c.x, lat=c.y, minlon=geo.bounds[0], minlat=geo.bounds[1],
                       maxlon=geo.bounds[2], maxlat=geo.bounds[3], epsg=utm_epsg(c.x), geom=geo.wkt, area_km2=round(area, 5), elevation_m=facts.get("elevation"),
                       ref_scene=best and best[0].id, ref_date=best and best[0].day.isoformat(), ref_image=ref and str(ref.relative_to(self.cfg.root)), origin=origin, note=facts, created=now())
        return sid

    _near = None

    def _reference(self, scene, frame) -> Chip:
        """A square can hold hundreds of sites. Its reference days are fetched once and every site's picture is cut from them."""
        if self._near is None or self._near[0].epsg != frame.epsg:
            return self.source.read(scene, frame)
        wide, kept = self._near
        r, c = (wide.y0 - frame.y0) / wide.res, (frame.x0 - wide.x0) / wide.res
        if wide.res != frame.res or r != int(r) or c != int(c) or r < 0 or c < 0 or r + frame.height > wide.height or c + frame.width > wide.width:
            return self.source.read(scene, frame)
        if scene.id not in kept:
            kept[scene.id] = self.source.read(scene, wide)
        x, at = kept[scene.id], (slice(int(r), int(r) + frame.height), slice(int(c), int(c) + frame.width))
        return Chip(frame, x.bands[(slice(None), *at)], x.valid[at], x.cloud[at], x.when, x.scene, x.provider, x.gsd, x.sun)

    def overlapping(self, kind, geo) -> list[dict]:
        a, b, c, d = geo.bounds
        near = self.db.all("SELECT * FROM sites WHERE kind=? AND minlon<=? AND maxlon>=? AND minlat<=? AND maxlat>=?", kind, c, a, d, b)
        out = []
        for s in near:
            g = wkt.loads(s["geom"])
            if g.intersection(geo).area > .5 * min(g.area, geo.area):
                out.append(s)
        return out

    # -- second looks and other orders from the supervisor -------------------------------------------------
    def do_second_look(self, site: str):
        """Check an uncertain site at the same time of year, on another day and in earlier years: snow and haze change, real sites stay."""
        s = self.db.one("SELECT * FROM sites WHERE id=?", site)
        if not s:
            return "site no longer exists"
        doubt = self.db.one("SELECT * FROM candidates WHERE site_id=? AND kind='glacier' AND status='unsure'", site)
        if doubt and not doubt["reason"].startswith(LACKING):
            # Being white on other days was known already. It does not undo a day on which the ground was bare.
            return f"{site} stays unsure: {doubt['reason']}. More days cannot settle that; somebody has to look"
        numbers = champion(self.db, self.cfg)[2]
        geo = project(wkt.loads(s["geom"]), 4326, s["epsg"])
        grid = Grid.around(geo.bounds, s["epsg"], self.cfg["scan"]["fine_res"], 2.5, 1200)
        seen, skip, facts = [s["confidence"]], {s["ref_scene"]}, []
        best_day = json.loads(s["note"] or "{}").get("best_day")                # a lake that is frozen in the reference season is checked in its open season
        for a, b in self.same_season(date.fromisoformat(best_day or s["ref_date"])):        # same time of year: this year, last year, the year before
            if len(seen) == 3:
                break
            best = self.pick(grid, a, b, skip=skip, tries=5)
            if best is None or best[0] < .6:
                continue
            skip.add(best[1].id)
            hits = [x[0] for x in self.look(grid, best[1], (a, b)) if x[0].kind == s["kind"]]
            overlap = [h for h in hits if h.geom.intersection(geo).area > .4 * min(h.geom.area, geo.area)]
            seen.append(max((h.confidence for h in overlap), default=0.0))
            facts.append(best[1].day.isoformat())
        score = float(np.mean(seen))
        # Two other days agree clearly: one weak first view should not veto them.
        ok = score >= numbers["confirm"] or (len(seen) == 3 and min(seen[1:]) >= numbers["confirm"])
        # A find that was counted over many days is not struck off by three single days. It stays on the list for somebody to look at.
        weak = len(seen) > 1 and score < numbers["confirm"] * .85
        status = "confirmed" if ok else "rejected" if weak and s["origin"] != "scan" else "unsure"
        self.db.run("UPDATE sites SET status=?, confidence=? WHERE id=?", status, round(max(score, min(seen[1:], default=0)) if ok else score, 3), site)
        if facts:
            self.db.run("UPDATE candidates SET status=?, reason=CASE WHEN ?='confirmed' THEN '' ELSE reason||' (second look did not settle it)' END WHERE site_id=? AND reason NOT LIKE '%settle it)'", status, status, site)
        return f"{site} {status} after also looking on {', '.join(facts) or 'no other clear day'}"

    def do_rescan_tile(self, tile: str, round: int = 1):
        """Look at a square on more days. The new days are added to the count; nothing starts again from zero."""
        if not self.db.value("SELECT 1 FROM tiles WHERE id=?", tile):
            return "no such square"
        self.db.run("UPDATE tiles SET status='more', rounds=rounds+1 WHERE id=? AND status NOT IN ('more','todo','low')", tile)
        return f"square {tile} will be looked at on more days"

    def do_look_here(self, lon: float, lat: float, name: str = ""):
        """Search around one point, for example a lake known from the literature."""
        epsg = utm_epsg(lon)
        p = project(Point(lon, lat), 4326, epsg)
        grid = Grid.around((p.x - 3000, p.y - 3000, p.x + 3000, p.y + 3000), epsg, self.cfg["scan"]["fine_res"])
        a, b = self.window()
        best = self.pick(grid.coarser(self.cfg["scan"]["coarse_res"]), a, b)
        if best is None:
            return "no picture of this place in the reference season"
        hits = [x for x in self.look(grid, best[1], (a, b), relax=True) if x[0].kind == "lake" and x[0].geom.distance(p) < 2000]
        if not hits:
            return f"no lake found near {name or (lat, lon)}"
        f, chip, ter, g = max(hits, key=lambda x: x[0].area_km2)
        f.confidence = max(f.confidence, champion(self.db, self.cfg)[2]["confirm"])
        sid = self.record(f, chip, g, best[1], "literature")
        geo = project(f.geom, epsg, 4326)
        sid = sid or (self.overlapping("lake", geo) or [{}])[0].get("id")
        if sid and name:
            self.db.run("UPDATE sites SET name=?, status='confirmed' WHERE id=?", name, sid)
        return f"{name}: {sid}, {f.area_km2:.3f} km2"

