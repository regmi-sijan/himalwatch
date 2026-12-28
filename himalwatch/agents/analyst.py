"""Agent 3. Measures every picture, then studies each site over the years: growing, shrinking, stable, drained,
when it freezes, and whether a change is larger than the measurement error."""
from __future__ import annotations
import json
import zlib
from datetime import date
import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize
from scipy import ndimage as ndi, stats
from shapely import wkt
from skimage.measure import label
from .. import archive, front, rubble, season
from ..db import now
from ..detect import ICE, WATER, Terrain, black_water, dirty_ice, mirror, muddy_water, to_polygon, water_under_glare
from ..geo import Grid, project, slope_deg
from ..models import champion, eye, segment
from ..plugins import load_approved, run_all
from ..sources.base import Chip
from .base import Agent


# What each spot of a lake's picture showed. LAKE is water that belongs to this lake.
UNSEEN, LAKE, WHITE, GLARE, GROUND, SHADE, POOL = range(7)
NEAR_DAYS, HIDDEN = 400, .08        # water seen within about a year; the share of it that may be covered before a picture says nothing about size
ONE_PIXEL = 3                       # a change counts if the whole shore moved by about one pixel, which is three times the usual area error
FAR_UP = 1e5                        # metres. The strip of ice on a ruler is counted from far above its top, so that its area grows by the metre and not by the share
ODD_END = 60.0                      # metres. A lower end that lies further off the line through all pictures is a bad picture
LEAST_LOSS = .004                   # km2. A smaller sudden loss is not reported
FRESH, AROUND = .05, 300            # share of the usually bare ground within 300 m of a glacier that may be white. More is fresh snow


def perimeter_sigma(mask, res) -> float:
    """One-sigma area error in km2 from shoreline pixels that are only partly water (Hanshaw & Bookhagen 2014)."""
    edge = mask & ~ndi.binary_erosion(mask)
    return float(edge.sum()) * .6872 * res ** 2 / 2 / 1e6


def year_frac(d: str) -> float:
    x = date.fromisoformat(d)
    return x.year + (x.timetuple().tm_yday - 1) / 365.25


def trend(years, values) -> dict:
    """Theil-Sen slope and Mann-Kendall test on yearly values whose season has already been taken out."""
    x, y = np.asarray(years, float), np.asarray(values, float)
    s = stats.theilslopes(y, x, .95)
    tau = stats.kendalltau(x, y)
    p = 1.0 if np.isnan(tau.pvalue) else float(tau.pvalue)
    return dict(slope=float(s[0]), low=float(s[2]), high=float(s[3]), p=p, tau=float(np.nan_to_num(tau.statistic)), n=len(x),
                base=float(np.median(y - s[0] * x)))


def fdr(pvalues: list[float], q: float) -> list[bool]:
    """Benjamini-Hochberg: with thousands of sites, some look significant by luck. This keeps that share below q."""
    p = np.asarray(pvalues)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    keep = np.zeros(len(p), bool)
    if ok.any():
        keep[order[:np.max(np.flatnonzero(ok)) + 1]] = True
    return keep.tolist()


class Analyst(Agent):
    name = "analyst"

    # -- measuring one picture -----------------------------------------------------------------------------
    def run(self) -> int:
        self.mailbox()
        mods, n = load_approved(self.cfg, self.db), 0
        sites = self.db.all("SELECT * FROM sites WHERE status='confirmed'")
        for s in sites:
            version, model, _ = eye(self.db, self.cfg, s["kind"])
            todo = self.db.all("SELECT i.* FROM images i LEFT JOIN measurements m ON m.image_id=i.id AND m.model=? LEFT JOIN views v ON v.image_id=i.id AND v.model=? "
                               "WHERE i.site_id=? AND i.excluded IS NULL AND (m.image_id IS NULL OR v.image_id IS NULL) "
                               "AND i.frame=(SELECT max(version) FROM frames WHERE site_id=?) ORDER BY i.date", version, version, s["id"], s["id"])
            if not todo:
                continue
            tongue = s["kind"] == "tongue"
            ctx = (self.tongue_context if tongue else self.context)(s, todo[0]["frame"])
            rows, shapes, self._views = [], [], []
            for im in todo:
                row, outline = self.measure_tongue(s, im, version, model, ctx) if tongue else self.measure(s, im, version, model, ctx, mods)
                rows.append(row)
                if outline:
                    shapes.append((im["id"], version, outline))
            with self.db.con:
                self.db.con.executemany("INSERT OR REPLACE INTO views VALUES(?,?,?,?,?)", self._views)
                self.db.con.executemany("INSERT OR REPLACE INTO outlines VALUES(?,?,?)", shapes)
                self.db.con.executemany("INSERT OR REPLACE INTO measurements(image_id,model,site_id,date,flag,area_km2,sigma_km2,zone_clear,extra) VALUES(?,?,?,?,?,?,?,?,?)", rows)
            n += len(rows)
            self.checkpoint("site", site=s["id"], measured=len(rows), touching=self._touching, bounds=self._bounds)
        if n:
            self.say(f"Measured {n} pictures. Lakes: model version {champion(self.db, self.cfg)[0]}. Glaciers: fixed rules.")
        self.follow_rubble()
        self.study()
        self.find_tongues()
        return n

    def tongue_context(self, s, frame) -> dict:
        """The ruler along a glacier's tongue: how far down each pixel lies, and how far to the side."""
        from .capturer import frame_grid
        g = frame_grid(self.db.one("SELECT * FROM frames WHERE site_id=? AND version=?", s["id"], frame))
        with rasterio.open(self.cfg.path("dem", f"{s['id']}_v{frame}.tif")) as src:
            dem = src.read(1)
        n = json.loads(s["note"])
        along, side = front.ruler(np.array(n["line"]), g)
        for o in self.db.all("SELECT * FROM sites WHERE kind='tongue' AND id!=? AND epsg=? AND status='confirmed' AND minlon<? AND maxlon>? AND minlat<? AND maxlat>?", s["id"], s["epsg"], s["maxlon"] + .01, s["minlon"] - .01, s["maxlat"] + .01, s["minlat"] - .01):
            m = json.loads(o["note"])                                       # every spot belongs to the nearest tongue, or its neighbour's ice would be counted
            top = np.array(m["line"])[:int((m["zero"] + 100) / front.STEP)]
            there, off = front.ruler(top, g)
            along[np.isfinite(there) & (off < side)] = np.nan
        self._touching, self._bounds = 0, None
        return dict(grid=g, dem=dem, slope=slope_deg(dem, g.res), along=along, side=side, wide=n["wide"], res=g.res)

    def measure_tongue(self, s, im, version, model, ctx):
        chip = Chip.load(self.cfg.path(im["path"]))
        ter = Terrain.of(chip, ctx["dem"], ctx["slope"])
        prob = segment(model, chip, ter)
        wet = (prob[WATER] > .5) | muddy_water(chip, ter, self.cfg["detect"])
        ice, res = (prob[ICE] > .5) | dirty_ice(chip, ter, wet), ctx["res"]
        view = np.full(ice.shape, GROUND, "uint8")
        view[ter.shade] = SHADE
        view[ice] = WHITE
        view[~chip.clear] = UNSEEN
        self._views.append((im["id"], version, *view.shape, zlib.compress(view.tobytes(), 6)))
        wide = ctx["wide"]
        got = front.reach(ice & chip.clear, chip.clear, ctx["along"], ctx["side"], wide, res)
        dark = front.reach(ice & chip.clear, ~ter.shade, ctx["along"], ctx["side"], wide, res)
        flag, extra = "cloud", dict(width=wide)
        if got:
            flag = "cloud" if got["hidden"] > .05 else "shade" if dark["hidden"] > .10 else "ok"
            foot = (ctx["side"] <= .4 * wide) & (ctx["along"] > got["reach"] + 30) & (ctx["along"] < got["reach"] + 30 + max(220, .5 * wide)) & chip.clear & ~ice
            extra.update(reach=round(got["reach"], 1), water=round(float(wet[foot].mean()), 2) if foot.any() else 0)
            rock, nir = chip.clear & ~ice & ~wet & ~ter.shade, chip.band("nir")
            if (foot & rock).sum() >= 20 and rock.sum() >= 200:             # how bright the ground below the end is, compared with the ground around
                extra["bright"] = round(float(np.median(nir[foot & rock]) / max(float(np.median(nir[rock])), .01)), 3)
        extra["first"] = flag
        outline = None
        if flag == "ok":
            if got["body"].any():
                outline = shapely.to_wkt(project(to_polygon(got["body"], ctx["grid"]), ctx["grid"].epsg, 4326), rounding_precision=6)
        return (im["id"], version, s["id"], im["date"], flag, (extra.get("reach", 0) + FAR_UP) * wide / 1e6 if got else 0.0, 10 * wide / 1e6, round(1 - got["hidden"], 4) if got else 0.0, json.dumps(extra)), outline

    def context(self, s, frame) -> dict:
        """Fixed things about a site's frame: terrain, its own outline, its neighbours' outlines."""
        f = self.db.one("SELECT * FROM frames WHERE site_id=? AND version=?", s["id"], frame)
        from .capturer import frame_grid
        g = frame_grid(f)
        with rasterio.open(self.cfg.path("dem", f"{s['id']}_v{frame}.tif")) as src:
            dem = src.read(1)
        burn = lambda geoms: (rasterize(geoms, out_shape=g.shape, transform=g.transform, all_touched=False).astype(bool)
                              if geoms else np.zeros(g.shape, bool))
        own = burn([project(wkt.loads(s["geom"]), 4326, g.epsg)])
        a, b, c, d = g.lonlat_box()
        others = burn([project(wkt.loads(o["geom"]), 4326, g.epsg) for o in self.db.all(
            "SELECT geom FROM sites WHERE kind=? AND id!=? AND status='confirmed' AND minlon<? AND maxlon>? AND minlat<? AND maxlat>?",
            s["kind"], s["id"], c, a, d, b)])
        self._touching, self._bounds = 0, None
        return dict(grid=g, dem=dem, slope=slope_deg(dem, g.res), own=own, others=others & ~own, res=g.res)

    def measure(self, s, im, version, model, ctx, mods):
        chip = Chip.load(self.cfg.path(im["path"]))
        ter = Terrain.of(chip, ctx["dem"], ctx["slope"])
        prob = segment(model, chip, ter)
        own, res = ctx["own"], ctx["res"]
        rim = ndi.binary_dilation(own, iterations=max(2, round(50 / res)))
        zone = float(chip.clear[rim].mean()) if rim.any() else 0.0
        extra = {"shade": round(float(ter.shade[own].mean()) if own.any() else 0, 3)}
        flag = "ok"
        if s["kind"] == "lake":
            near = ndi.binary_dilation(own, iterations=2)
            rules = self.cfg["detect"]
            wet = (prob[WATER] > .5) | muddy_water(chip, ter, rules) | near & (black_water(chip, ter, rules) | water_under_glare(chip, ter, rules))
            lab = label(wet & ~ctx["others"], connectivity=1)
            count = np.bincount(lab[near], minlength=lab.max() + 1)
            size = np.bincount(lab.ravel(), minlength=lab.max() + 1)
            keep = [k for k in range(1, len(count)) if count[k] >= max(3, .05 * size[k])]
            dim = np.bincount(lab.ravel(), ter.shade.ravel(), minlength=lab.max() + 1) / np.maximum(size, 1)
            lit = [k for k in keep if dim[k] < .6]
            keep = lit or keep                      # a separate patch lying in mountain shadow is shade, not a second basin
            mask = ndi.binary_fill_holes(np.isin(lab, keep)) if keep else np.zeros(own.shape, bool)
            mask &= chip.clear
            extra["ice"] = round(float((prob[ICE] > .5)[own].mean()), 3) if own.any() else 0
            if mask.sum() > 20:
                extra["dark"] = round(float(ter.shade[mask].mean()), 3)         # how much of the drawn lake lies in mountain shadow
                r, g_, b_ = (chip.band(k)[mask] for k in ("red", "green", "blue"))
                extra["milky"] = round(float(np.median(r) / max(np.median(b_), .01)), 3)
            need = self.cfg["analysis"]["zone_clear"]
            view = np.full(own.shape, GROUND, "uint8")
            view[ter.shade] = SHADE
            view[mirror(chip)] = GLARE
            view[prob[ICE] > .5] = WHITE
            view[wet] = POOL
            view[~chip.clear] = UNSEEN
            view[mask] = LAKE
            self._views.append((im["id"], version, *view.shape, zlib.compress(view.tobytes(), 6)))
        else:
            low = ctx["dem"] < np.percentile(ctx["dem"][own], 30) if own.any() else own
            room = own | (ndi.binary_dilation(own, iterations=round(300 / res)) & low & ~ctx["others"])   # where an older, longer tongue may lie
            mask = (prob[ICE] > .5) & room
            view = np.full(own.shape, GROUND, "uint8")
            view[prob[ICE] > .5] = WHITE
            view[~chip.clear] = UNSEEN
            self._views.append((im["id"], version, *view.shape, zlib.compress(view.tobytes(), 6)))
            need = self.cfg["analysis"]["zone_clear"] - .07
        if zone < need:
            flag = "cloud"
        elif s["kind"] == "lake" and extra["shade"] > .35:
            flag = "shade"
        if mask[[0, -1]].any() or mask[:, [0, -1]].any():
            if flag == "ok" and s["kind"] == "lake" and 5 <= int(im["date"][5:7]) <= 10:       # in winter it may be shade that reaches the edge
                self._touching += 1
                rows, cols = np.nonzero(mask)
                g = ctx["grid"]
                self._bounds = [g.x0 + cols.min() * res, g.y0 - (rows.max() + 1) * res, g.x0 + (cols.max() + 1) * res, g.y0 - rows.min() * res]
        extra["first"] = flag                                               # what this picture alone says; the study may add frozen, glare or outlier
        extra.update(run_all(mods, s["kind"], chip, ctx["dem"], own))
        outline = None
        if flag == "ok" and mask.any():
            outline = shapely.to_wkt(project(to_polygon(mask, ctx["grid"]), ctx["grid"].epsg, 4326), rounding_precision=6)
        return (im["id"], version, s["id"], im["date"], flag, float(mask.sum()) * res ** 2 / 1e6, perimeter_sigma(mask, res),
                round(zone, 4), json.dumps(extra)), outline

    def foot(self, s, n) -> str:
        """What lies below a glacier's lower end: bare ground, or more ice under rubble."""
        line = shapely.LineString(n["line"])
        below = project(shapely.LineString([line.interpolate(n["zero"] + d) for d in (60, 200, 350, 500)]), s["epsg"], 4326)
        a, b, c, d = below.bounds
        hidden = [wkt.loads(r["geom"]) for r in self.db.all("SELECT geom FROM candidates WHERE kind='rubble' AND status='confirmed' AND lon BETWEEN ? AND ? AND lat BETWEEN ? AND ?", a - .08, c + .08, b - .08, d + .08)]
        return "rubble" if hidden and below.intersection(shapely.union_all(hidden)).length > .4 * below.length else "ground"

    # -- studying one site over time -----------------------------------------------------------------------
    def series(self, sid, version) -> list[dict]:
        rows = self.db.all("SELECT m.*, i.provider, i.clear, i.path FROM measurements m JOIN images i ON i.id=m.image_id WHERE m.site_id=? AND "
                           "m.model=? AND i.excluded IS NULL AND i.frame=(SELECT max(version) FROM frames WHERE site_id=?) ORDER BY m.date",
                           sid, version, sid)
        for r in rows:
            r["extra"], r["t"], r["m"] = json.loads(r["extra"]), year_frac(r["date"]), int(r["date"][5:7])
            r["flag"] = r["extra"].get("first") or ("ok" if r["flag"] in ("frozen", "outlier", "unusual") else r["flag"])
        return rows

    def study_site(self, s, version) -> dict | None:
        """Everything known about one site. All comparisons between years are same month against same month (season.py)."""
        rows = self.series(s["id"], version)
        if not rows:
            return None
        a, lake = self.cfg["analysis"], s["kind"] == "lake"
        if s["kind"] == "tongue":
            return self.study_tongue(s, rows, version)
        if lake:
            self.uncover(rows, version)
        else:
            self.fresh_snow(rows, version)
        good = [r for r in rows if r["flag"] == "ok"]
        snowy = [r for r in rows if r["flag"] == "snow"]
        out = dict(id=s["id"], kind=s["kind"], years=[], annual=[], sigma=[], events=[], outliers=[], pictures=len(rows), used=0)
        if len(good) >= 4:
            out["events"], out["doubted"] = self.sudden_losses(good, a["drain_fraction"]) if lake else ([], [])
            for r in good:                                      # before and after a drained lake are two different lakes
                r["epoch"] = sum(r["date"] >= e["by"] for e in out["events"])
            out["outliers"] = season.find_outliers(good, a["outlier_limit"], explain=lambda r, rows: self.likely_cause(r, rows, lake))
            if lake:
                out["filled"], out["emptied"] = self.filled(good), self.emptied(good)
            kept = [r for r in good if r["flag"] != "outlier"]
            normal = season.NormalYear(kept + snowy)            # the normal year, without the bad pictures. Snow belongs to a glacier's season
            out["season"] = season.seasonal_pattern([r for r in kept if r["flag"] == "ok"] + snowy, normal)
            for r in good + snowy:
                r["season_pct"] = round(100 * (np.exp(normal.share(r)) - 1), 2) if normal.key(r) in normal.level else None
            judged = kept if lake else [r for r in kept if r["m"] in a["glacier_months"]]
            if judged:
                self.judge(out, judged, a["min_years"], 2 if lake else 1)     # one autumn picture without fresh snow is enough for a glacier
            if lake:
                dark = float(np.median([r["extra"]["dark"] for r in judged if "dark" in r["extra"]] or [0]))
                if dark > .08:
                    out["caution"] = (f"About {dark:.0%} of what was drawn lies in mountain shadow, which can look like water. The area may be too large. "
                                      "Compare the outline with the picture.")
                out["milky"] = round(float(np.median([r["extra"]["milky"] for r in judged if "milky" in r["extra"]] or [0])), 2)
        out["flags"] = {f: sum(r["flag"] == f for r in rows) for f in ("ok", "cloud", "frozen", "glare", "shade", "snow", "outlier", "unusual")}
        if lake:
            froz = [r["m"] for r in rows if r["flag"] == "frozen"]
            out["frozen_months"] = sorted({m for m in froz if froz.count(m) >= 2})
            out["odd_ice"] = season.odd_ice(rows)
        under = self.db.meta(f"rubble:{s['id']}") if not lake else None
        if under:
            out["rubble"] = under
        out["rows"] = rows
        return out

    def study_tongue(self, s, rows, version) -> dict:
        """Does the lower end of a glacier move up or down? Area here is the length of ice on the ruler times its width, so that all
        comparisons work as for lakes; the answers are given in metres."""
        self.fresh_snow(rows, version)
        a, n = self.cfg["analysis"], json.loads(s["note"])
        wide = rows[0]["extra"]["width"]
        out = dict(id=s["id"], kind="tongue", years=[], annual=[], sigma=[], events=[], outliers=[], pictures=len(rows), used=0)
        light = [r["extra"]["bright"] for r in rows if r["flag"] == "ok" and "bright" in r["extra"]]
        for r in rows:                                                      # much darker than usual below the end: a cloud's shadow, which hides dirty ice
            if r["flag"] == "ok" and len(light) >= 5 and r["extra"].get("bright", 9) < .65 * float(np.median(light)):
                r["flag"] = "shade"
        good = [r for r in rows if r["flag"] == "ok"]
        if len(good) >= 5:                                                  # one that lies far off the line through all others is a bad picture
            t, y = np.array([r["t"] for r in good]), np.array([r["extra"]["reach"] for r in good])
            slope, base = stats.theilslopes(y, t)[:2]
            off = np.abs(y - slope * t - base)
            limit = max(ODD_END, 4 * 1.483 * float(np.median(off)))
            for r, o in zip(good, off):
                if o > limit:
                    r["flag"] = "outlier"
            good = [r for r in good if r["flag"] == "ok"]
        if good:
            self.judge(out, good, a["min_years"], 1)
            meters = [1e6 * v / wide - FAR_UP for v in out["annual"]]
            noise = float(np.median([abs(r["extra"]["reach"] - meters[out["years"].index(int(r["date"][:4]))]) for r in good])) * 1.483 if meters else 0.0
            water = float(np.median([r["extra"].get("water", 0) for r in good]))
            f = dict(glacier=n["glacier"], width=round(wide), feeds=n["feeds"], slope=n["slope"], foot="lake" if water > .3 else self.foot(s, n),
                     position=[round(v - meters[0], 1) for v in meters], noise=round(max(noise, 8.0), 1))
            t = out.get("trend")
            if t:
                f.update(change=round(1e6 * t["change_km2"] / wide, 1), per_year=round(1e6 * t["slope"] / wide, 2), low=round(1e6 * t["low"] / wide, 2), high=round(1e6 * t["high"] / wide, 2), p=t["p"])
            out["front"] = f
        out["flags"] = {f: sum(r["flag"] == f for r in rows) for f in ("ok", "cloud", "shade", "snow", "outlier")}
        out["rows"] = rows
        return out

    def find_tongues(self) -> int:
        """Once a glacier has been photographed for some autumns, its tongues are found and become sites of their own."""
        new = 0
        a, b = min(self.cfg["analysis"]["glacier_months"]), max(self.cfg["analysis"]["glacier_months"])
        for s in self.db.all("SELECT * FROM sites WHERE status='confirmed' AND kind='glacier'"):
            if self.db.meta(f"tongues:{s['id']}") is not None:
                continue
            rows = self.db.all("SELECT i.path, i.frame FROM images i JOIN measurements m ON m.image_id=i.id AND m.model=0 WHERE i.site_id=? "
                               "AND m.flag='ok' AND cast(substr(i.date,6,2) AS int) BETWEEN ? AND ? AND i.frame=(SELECT max(version) FROM frames WHERE site_id=?) ORDER BY i.date", s["id"], a, b, s["id"])
            if len(rows) < 5:
                continue
            ctx = self.context(s, rows[0]["frame"])
            white, clear = np.zeros(ctx["own"].shape, "int16"), np.zeros(ctx["own"].shape, "int16")
            _, model, _ = eye(self.db, self.cfg, "tongue")
            for r in rows:
                chip = Chip.load(self.cfg.path(r["path"]))
                ter = Terrain.of(chip, ctx["dem"], ctx["slope"])
                prob = segment(model, chip, ter)
                wet = (prob[WATER] > .5) | muddy_water(chip, ter, self.cfg["detect"])
                white += ((prob[ICE] > .5) | dirty_ice(chip, ter, wet)) & chip.clear
                clear += chip.clear & ~ter.shade
            usual = (clear >= 3) & (white >= .35 * clear)                   # a third of the autumns, so that the ruler covers the longer tongue of the first years
            free, own = usual & ~ctx["others"], ctx["own"]
            lab = label(free | own, connectivity=1)
            mine = np.isin(lab, np.unique(lab[own])) & (free | own & (clear < 3)) & ndi.binary_dilation(own, iterations=max(1, round(1500 / ctx["res"])))
            ends = front.find_ends(mine, ctx["dem"], ctx["grid"], usual | ctx["others"])
            for e in ends:
                new += self.enter_tongue(s, e)
            self.db.meta(f"tongues:{s['id']}", len(ends))
        if new:
            self.say(f"Found {new} lower ends of glaciers. Each gets its own close-up pictures from now on.", "result")
        return new

    def follow_rubble(self) -> int:
        """The parts of a glacier that lie under rubble have no visible edge, so their size cannot be followed from picture to picture.
        But they flow. Here their speed in the first half of the years is compared with that in the second half (rubble.pace)."""
        parts = {}
        for c in self.db.all("SELECT * FROM candidates WHERE kind='rubble' AND status='confirmed'"):
            shape, x, y = wkt.loads(c["geom"]), c["lon"], c["lat"]
            epsg, best = self.db.value("SELECT epsg FROM tiles WHERE id=?", c["tile"]), None
            here = project(shape, 4326, epsg)
            a, b, e, d = shape.buffer(.004).bounds
            for s in self.db.all("SELECT id, geom FROM sites WHERE kind='glacier' AND status='confirmed' AND minlon<? AND maxlon>? AND minlat<? AND maxlat>?", e, a, d, b):
                far = here.distance(project(wkt.loads(s["geom"]), 4326, epsg))
                if far < 320 and (best is None or far < best[0]):
                    best = far, s["id"]
            if best:
                parts.setdefault(best[1], []).append((c, here, epsg))
        self.db.run("DELETE FROM meta WHERE key LIKE 'rubble:%'")
        layers = {}
        for sid, some in parts.items():
            tile = max(some, key=lambda p: p[0]["area_km2"])[0]["tile"]     # the square with the largest part speaks for all
            path = self.cfg.path("sweep", f"{tile}_ground.npz")
            if tile not in layers and path.exists():
                layers[tile] = dict(np.load(path))
            z, got = layers.get(tile), {}
            if z is not None:
                g = Grid(some[0][2], float(z["x0"]), float(z["y0"]), 30.0, z["still"].shape[1], z["still"].shape[0])
                got = rubble.pace(z, rasterize([p[1] for p in some if p[2] == g.epsg], out_shape=g.shape, transform=g.transform).astype(bool)) or {}
            self.db.meta(f"rubble:{sid}", dict(got, km2=round(sum(p[0]["area_km2"] for p in some), 3), parts=len(some)))
        return len(parts)

    def enter_tongue(self, s, e) -> int:
        epsg = self.db.value("SELECT epsg FROM frames WHERE site_id=? ORDER BY version DESC LIMIT 1", s["id"])
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(e.line, axis=0).T))]
        part = e.line[(d > e.zero - 600) & (d < e.zero + 400)]
        geo = project(shapely.LineString(part).buffer(.5 * e.wide, cap_style="flat"), epsg, 4326)
        x, y = project(shapely.Point(e.low), epsg, 4326).coords[0]
        base = f"T{x * 1000:06.0f}E{y * 1000:05.0f}N"
        sid, k = base, 2
        while self.db.value("SELECT 1 FROM sites WHERE id=?", sid):
            sid, k = f"{base}-{k}", k + 1
        note = dict(glacier=s["id"], line=np.round(e.line, 1).tolist(), zero=round(e.zero, 1), wide=round(e.wide, 1), feeds=e.feeds, slope=e.slope)
        w, so, ea, no = geo.bounds
        self.db.insert("sites", id=sid, kind="tongue", status="confirmed", confidence=1.0, lon=x, lat=y, minlon=w, minlat=so, maxlon=ea, maxlat=no, epsg=epsg, geom=geo.wkt,
                       area_km2=e.feeds, elevation_m=round(e.height), origin="tongue", note=json.dumps(note), ref_date=s["ref_date"], created=now(),
                       name=f"end of {s['name']}" if s["name"] else None)
        return 1

    @staticmethod
    def judge(out, judged, min_years, least=2):
        """Yearly areas with the season taken out, and the change measured from same-month pairs."""
        cells = season.monthly(judged)
        normal = season.NormalYear(judged)
        yearly = normal.yearly(least)
        out["used"] = len(judged)
        out["years"], out["annual"] = list(yearly), [round(v, 6) for v in yearly.values()]
        out["sigma"] = [round(float(np.median([c["sigma"] for c in cells if c["year"] == y])), 5) for y in yearly]
        if len(yearly) < min_years:
            return
        t = season.same_month_trend([c for c in cells if c["year"] in yearly])
        if not t:
            return
        years, values = out["years"], list(yearly.values())
        span = years[-1] - years[0]
        base = float(np.median(np.array(values) - t["slope"] * np.array(years)))
        first = base + t["slope"] * years[0]
        t.update(base=base, change_km2=t["slope"] * span, change_pct=100 * t["slope"] * span / max(first, .1 * float(np.median(values)), 1e-6), noise=float(np.median(out["sigma"])))
        out["trend"] = t
        if not out["events"]:
            out["outlook"] = Analyst.outlook(years, values)

    def views(self, rows, version) -> tuple[dict, float]:
        """What each spot of every picture showed, and the size of a spot in metres."""
        got = self.db.all("SELECT v.* FROM views v JOIN images i ON i.id=v.image_id WHERE i.site_id=? AND v.model=?", rows[0]["site_id"], version)
        return ({r["image_id"]: np.frombuffer(zlib.decompress(r["data"]), "uint8").reshape(r["h"], r["w"]) for r in got},
                self.db.value("SELECT res FROM frames WHERE site_id=? ORDER BY version DESC LIMIT 1", rows[0]["site_id"]) or 10)

    def fresh_snow(self, rows, version):
        """Snow and glacier ice look the same from space. After a snowfall the ground beside a glacier is white too, and the glacier
        seems to have grown. So: where is the ground beside it usually bare in these months, and how much of that is white now? If it is more
        than a little, the picture says nothing about the size of the glacier (flag snow)."""
        view, res = self.views(rows, version)
        late = [r for r in rows if r["flag"] == "ok" and r["m"] in self.cfg["analysis"]["glacier_months"] and r["image_id"] in view]
        if len(late) < 5:
            return
        clear, white = (sum((view[r["image_id"]] == k).astype("int16") for r in late) for k in (GROUND, WHITE))
        clear = clear + white
        usual = (clear >= 5) & (white >= .5 * clear)
        bare = (clear >= 5) & ~usual & ndi.binary_dilation(usual, iterations=max(1, round(AROUND / res)))
        if bare.sum() < 200:
            return
        for r in late:
            here = view[r["image_id"]][bare]
            r["extra"]["snow"] = share = round(float((here == WHITE).sum() / max((here != UNSEEN).sum(), 1)), 3)
            if share > FRESH:
                r["flag"] = "snow"

    def uncover(self, rows, version):
        """Is the lake smaller, or only covered? Where water was seen within about a year before or after and now lies ice, snow, the
        sun's glare or deep shade, nobody can tell. So a picture in which more than a little of that water is covered says nothing about
        the size (flag frozen, glare or shade), and a little covered water is counted as water. A lake has only shrunk where the
        ground has come out."""
        view, res = self.views(rows, version)
        seen = [r for r in rows if r["flag"] in ("ok", "shade") and r["image_id"] in view]
        res = res ** 2 / 1e6
        wet = {k: int((v == LAKE).sum()) for k, v in view.items()}
        for r in seen:
            near = [o for o in seen if o is not r and abs(o["t"] - r["t"]) * 365.25 <= NEAR_DAYS]
            most = max((wet[o["image_id"]] for o in near), default=0)
            near = [o for o in near if wet[o["image_id"]] >= max(.5 * most, 1)]     # pictures that show most of the lake
            before = [o for o in near if o["t"] < r["t"]]                   # what becomes water only later may still be the glacier now
            near = before if len(before) >= 3 else near
            here, count = view[r["image_id"]], np.zeros(view[r["image_id"]].shape, "int16")
            for o in near:
                count += view[o["image_id"]] == LAKE
            known = count >= max(1, len(near) / 2)                          # water in at least half of them
            r["area_km2"] = wet[r["image_id"]] * res
            if not known.any():
                if r["flag"] == "ok" and r["extra"].get("ice", 0) > .3:
                    r["flag"] = "frozen"
                continue
            glare = here == GLARE                                           # it hides a whole lake; a pale strip along the shore is dry silt
            covered = known & (here != LAKE) & (here != GROUND) & (~glare | ((glare & known).sum() > .3 * known.sum()))
            share = r["extra"]["covered"] = round(float(covered.sum() / known.sum()), 3)
            if share <= HIDDEN:
                r["area_km2"] += int(covered.sum()) * res
            elif r["flag"] == "ok":
                kinds = dict(frozen=WHITE, glare=GLARE, shade=SHADE, cloud=UNSEEN)
                r["flag"] = max(kinds, key=lambda k: int((covered & (here == kinds[k])).sum()))
        # Blue mountain shade on snow can join a lake in winter, the same way every year. No lake grows by half in the frost.
        for r in seen:
            warm = [o["area_km2"] for o in seen if o["flag"] == "ok" and 5 <= o["m"] <= 10 and abs(o["t"] - r["t"]) * 365.25 <= NEAR_DAYS]
            if r["flag"] == "ok" and r["m"] in (11, 12, 1, 2) and len(warm) >= 2 and r["area_km2"] > 1.5 * float(np.median(warm)) + .005:
                r["flag"] = "shade"

    @staticmethod
    def filled(rows, times=3, least=.02) -> list[dict]:
        """Water that gathers: several times what earlier years had at the same time of year. Told again within half a year only if it
        has doubled since. `sure`: a second picture within two months shows much water too."""
        out = []
        for r in rows:
            years: dict[int, list] = {}
            for o in rows:
                if int(o["date"][:4]) < int(r["date"][:4]) and season.season_gap(o["date"], r["date"]) <= season.WINDOW:
                    years.setdefault(int(o["date"][:4]), []).append(o["area_km2"])
            if len(years) < 3:
                continue
            usual = float(np.median([np.median(v) for v in years.values()]))
            if r["area_km2"] < max(times * usual, usual + least) or out and r["t"] - year_frac(out[-1]["date"]) < .5 and r["area_km2"] < 2 * out[-1]["km2"]:
                continue
            sure = any(0 < abs(o["t"] - r["t"]) * 365.25 <= 62 and o["area_km2"] >= max(.3 * r["area_km2"], 2 * usual) for o in rows)
            out.append(dict(date=r["date"], km2=round(r["area_km2"], 4), usual_km2=round(usual, 4), years=len(years),
                            record=bool(r["area_km2"] > max(o["area_km2"] for o in rows if o["t"] < r["t"])), sure=sure))
        return out

    @staticmethod
    def emptied(rows, days=120, least=.02) -> list[dict]:
        """Water that was gone by the next clear picture. Lakes on a glacier fill and empty within weeks; that is their nature, but a
        large one is a flood. `sure`: a second picture shows the high water too."""
        out = []
        for i in range(len(rows) - 1):
            a, b, gap = rows[i], rows[i + 1], (rows[i + 1]["t"] - rows[i]["t"]) * 365.25
            lost = a["area_km2"] - b["area_km2"]
            later = rows[i + 2]["area_km2"] if i + 2 < len(rows) and rows[i + 2]["t"] - b["t"] < .5 else None
            if later is None:                                               # only one low picture: enough, unless it does not fit the season
                later = b["area_km2"] if b["flag"] != "outlier" else np.inf
            if gap <= days and lost >= max(least, .5 * a["area_km2"], 5 * a["sigma_km2"]) and later < .7 * a["area_km2"]:
                usual = float(np.median([r["area_km2"] for r in rows]))
                sure = any(0 < abs(o["t"] - a["t"]) * 365.25 <= 60 and (o["area_km2"] > max(1.5 * usual, .3 * a["area_km2"])
                                                                               or o["t"] < a["t"] and o["area_km2"] > .7 * a["area_km2"]) for o in rows if o is not b)
                out.append(dict(after=a["date"], by=b["date"], before_km2=round(a["area_km2"], 4), after_km2=round(b["area_km2"], 4),
                                lost_pct=round(100 * lost / a["area_km2"]), days=round(gap), sure=sure))
        return out

    @staticmethod
    def likely_cause(r, rows, lake) -> tuple[str, bool]:
        """A first guess, from what differs from the same time in other years, and whether it lies outside the site itself."""
        alike = [o for o in rows if o is not r and season.season_gap(o["date"], r["date"]) <= season.WINDOW and o["date"][:4] != r["date"][:4]]
        usual = lambda k: float(np.median([o["extra"].get(k, 0) for o in alike])) if alike else 0.0
        if lake and r["off"] > 0 and r["extra"].get("dark", 0) > usual("dark") + .08:
            return "mountain shadow touching the lake", True
        if lake and r["off"] < 0 and r["extra"].get("ice", 0) > usual("ice") + .06:
            return "ice, snow or thin cloud on the lake", True
        if r["zone_clear"] < .995:
            return "cloud at the edge of the site", False
        if not lake:
            return ("more snow than usual" if r["off"] > 0 else "less snow than usual, or thin cloud"), False
        return ("more water than usual" if r["off"] > 0 else "less water than usual, or haze"), False

    @staticmethod
    def sudden_losses(used, fraction) -> tuple[list[dict], list[dict]]:
        """A drop that is large, stays, and also shows when each month is compared with the same month before the drop.

        Returns (confirmed, doubted). A lake that shrinks every dry season drops too, but not against last year's dry season."""
        v, out, doubted, i, since = np.array([r["area_km2"] for r in used]), [], [], 3, 0
        while i <= len(v) - 3:
            before, after = np.median(v[i - 3:i]), np.median(v[i:i + 3])
            noise = max(used[i]["sigma_km2"], used[i - 1]["sigma_km2"])
            if before - after <= max(fraction * before, 5 * noise):
                i += 1
                continue
            # A step was passed. Place it where it explains the pictures on both sides best.
            near = range(max(2, i - 3), min(len(v) - 2, i + 4))
            misfit = {k: np.abs(v[max(0, k - 6):k] - np.median(v[max(0, k - 6):k])).sum()
                      + np.abs(v[k:k + 6] - np.median(v[k:k + 6])).sum() for k in near}
            k = min(misfit, key=misfit.get)
            before, after = np.median(v[max(0, k - 6):k]), np.median(v[k:k + 6])
            days = (date.fromisoformat(used[k]["date"]) - date.fromisoformat(used[k - 1]["date"])).days
            if before - after > max(fraction * before, 5 * noise) and days < 330:
                # A picture halfway between the two levels may just be a bad one. Name only dates that are clearly before and after.
                last, first, quarter = k - 1, k, .25 * (before - after)
                while last > 0 and v[last] < before - quarter:
                    last -= 1
                while first < len(v) - 1 and v[first] > after + quarter:
                    first += 1
                e = dict(kind="sudden loss", after=used[last]["date"], by=used[first]["date"])
                same = season.loss_against_last_year(used, first, since)
                if same is None:
                    doubted.append({**e, "why": "no picture from the same months before the drop to compare with yet"})
                elif same["lost"] < fraction:
                    doubted.append({**e, "why": f"against the same months before, the change is only {same['lost']:.0%}: this looks like the season"})
                elif sum(r["area_km2"] >= .85 * same["before"] for r in used[first + 1:] if (r["t"] - used[first]["t"]) < 1.1) >= 2:
                    doubted.append({**e, "why": "two later pictures within a year show it full again: it fills and empties"})
                elif same["before"] - same["after"] >= LEAST_LOSS:                  # less is a remnant of a few pixels
                    out.append({**e, "before_km2": round(same["before"], 4), "after_km2": round(same["after"], 4),
                                "lost_pct": round(100 * same["lost"]), "months": same["months"]})
                    since = first
            i = max(i, k) + 4
        return out, doubted

    @staticmethod
    def outlook(years, values) -> dict:
        """Next year if the present trend simply continues, with the error this method made on past years."""
        errs = []
        for k in range(4, len(years)):
            t = trend(years[:k], values[:k])
            errs.append(values[k] - (t["base"] + t["slope"] * years[k]))
        t = trend(years, values)
        res = np.array(values) - (t["base"] + t["slope"] * np.array(years))
        wide = 2 * max(float(np.sqrt(np.mean(np.square(errs)))) if errs else 0, float(np.std(res)), 1e-5)
        nxt = years[-1] + 1
        mid = t["base"] + t["slope"] * nxt
        return dict(year=nxt, km2=round(mid, 4), low=round(max(0, mid - wide), 4), high=round(mid + wide, 4), checked_on=len(errs))

    # -- all sites together --------------------------------------------------------------------------------
    def study(self):
        versions = {k: eye(self.db, self.cfg, k)[0] for k in ("lake", "glacier", "tongue")}
        done = [(s, r) for s in self.db.all("SELECT * FROM sites WHERE status='confirmed'") if (r := self.study_site(s, versions[s["kind"]]))]
        tested = [(s, r) for s, r in done if "trend" in r]
        real = {}
        for kind in ("lake", "glacier", "tongue"):              # each kind by itself: many unclear glaciers must not hide a lake that changes
            mine = [r for s, r in tested if s["kind"] == kind]
            real.update(zip([r["id"] for r in mine], fdr([r["trend"]["p"] for r in mine], self.cfg["analysis"]["fdr"]) if mine else []))
        for s, r in done:
            r["behaviour"] = self.behaviour(r, real.get(r["id"], False), self.cfg["analysis"]["least_change_pct"])
        self.flag_unusual([r for _, r in tested if r["kind"] != "tongue"])
        self.season_changes([r for _, r in done if len(((r.get("season") or {}).get("swing_by_year")) or {}) >= 6])
        with self.db.con:                       # what the study learned about each picture goes back to the pictures
            self.db.con.executemany("UPDATE measurements SET flag=?, area_km2=?, usual_km2=?, season_pct=? WHERE image_id=? AND model=?",
                                    [(p["flag"], p["area_km2"], p.get("usual"), p.get("season_pct"), p["image_id"], versions[s["kind"]]) for s, r in done for p in r["rows"]])
        for s, r in done:
            rows = r.pop("rows")
            old = self.db.value("SELECT result FROM analyses WHERE site_id=?", s["id"])
            self.db.insert("analyses", replace=True, site_id=s["id"], model=versions[s["kind"]], behaviour=r["behaviour"], result=r, created=now())
            if old != json.dumps(r):
                archive.write_site_tables(self.cfg, self.db, s["id"], r, rows)
        archive.write_index(self.cfg, self.db)
        if done:
            count = {b: sum(r["behaviour"] == b for _, r in done) for b in sorted({r["behaviour"] for _, r in done})}
            self.say("Behaviour of the sites: " + ", ".join(f"{n} {b}" for b, n in count.items()) + ".", "result", **count)

    @staticmethod
    def behaviour(r, significant, least=5) -> str:
        if any(e["lost_pct"] >= 30 for e in r["events"]):
            return "drained"
        t = r.get("trend")
        if not t:
            return "too few years"
        if r.get("front"):
            f = r["front"]
            if significant and abs(f["change"]) > max(20.0, 2 * f["noise"]):
                return "advancing" if f["change"] > 0 else "retreating"
            span = r["years"][-1] - r["years"][0]
            return "steady" if max(abs(f["low"]), abs(f["high"])) * span < 60 else "unclear"
        if significant and abs(t["change_km2"]) > ONE_PIXEL * t["noise"] and abs(t["change_pct"]) >= least:
            return "growing" if t["slope"] > 0 else "shrinking"
        span = r["years"][-1] - r["years"][0]
        widest = max(abs(t["low"]), abs(t["high"])) * span / max(np.median(r["annual"]), 1e-6)
        return "stable" if widest < .15 else "unclear"

    def season_changes(self, results):
        """Is the yearly rise and fall itself getting larger or smaller?"""
        tests = [trend(list(r["season"]["swing_by_year"]), list(r["season"]["swing_by_year"].values())) for r in results]
        for r, t, real in zip(results, tests, fdr([t["p"] for t in tests], self.cfg["analysis"]["fdr"]) if tests else []):
            r["season"]["swing_change"] = ("larger" if t["slope"] > 0 else "smaller") if real else "steady"

    def flag_unusual(self, results):
        """Machine learning over all sites: which ones behave unlike the rest of their kind?"""
        from sklearn.ensemble import IsolationForest
        for kind in ("lake", "glacier"):
            rs = [r for r in results if r["kind"] == kind]
            if len(rs) < 12:
                continue
            X = np.array([[r["trend"]["slope"] / max(np.median(r["annual"]), 1e-6), np.std(r["annual"]) / max(np.median(r["annual"]), 1e-6),
                           r["trend"]["tau"], len(r["events"]), np.log10(max(np.median(r["annual"]), 1e-4))] for r in rs])
            X = (X - np.median(X, 0)) / (np.std(X, 0) + 1e-9)
            for r, s in zip(rs, IsolationForest(n_estimators=200, contamination=.08, random_state=0).fit(X).predict(X)):
                r["unusual"] = bool(s == -1)

    # -- orders from the supervisor ------------------------------------------------------------------------
    def do_exclude_picture(self, image: int, reason: str):
        self.db.run("UPDATE images SET excluded=? WHERE id=?", reason, image)
        return f"picture {image} left out: {reason}"

    def do_remeasure(self, site: str):
        self.db.run("DELETE FROM measurements WHERE site_id=?", site)
        return f"will measure {site} again"
