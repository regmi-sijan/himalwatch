"""An invented piece of Himalaya with known answers, for testing the agents without a network.

NOTHING HERE IS A REAL GLACIER. Terrain, ice, lakes, weather and sensor noise are made up. Because the true lake
areas are known exactly, a run on this world shows how far the agents' measurements can be trusted.
"""
from __future__ import annotations
import math
from datetime import date, datetime, timedelta
from functools import lru_cache
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import box, shape
from shapely.ops import unary_union
from ..geo import Grid, cast_shadow, project, slope_deg, sun_position
from .base import Chip, ImagerySource, Scene

EPSG, X0, Y0, RES, W, H = 32645, 440320.0, 3092480.0, 10.0, 3072, 2560   # about 30.7 x 25.6 km
SPECTRA = {                    # blue, green, red, nir, swir16, swir22
    "rock": (.13, .15, .17, .21, .24, .20), "debris": (.11, .13, .14, .17, .19, .16),
    "grass": (.05, .08, .09, .24, .23, .15), "ice": (.52, .51, .46, .37, .05, .04),
    "snow": (.88, .88, .86, .78, .09, .07), "milky": (.12, .14, .10, .05, .015, .01), "bright": (.20, .25, .225, .15, .015, .01),
    "dark": (.065, .055, .035, .018, .008, .006), "lake_ice": (.46, .47, .44, .36, .05, .04),
    "green": (.075, .10, .065, .045, .02, .012), "wet_rock": (.045, .045, .045, .05, .055, .045)}


def fractal(rng, h, w, beta, low=0.0):
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]
    f = np.hypot(fy, fx)
    f[0, 0] = 1
    amp = f ** (-beta / 2) * (f > low)
    amp[0, 0] = 0
    z = np.fft.irfft2(amp * np.exp(2j * np.pi * rng.random(amp.shape)), s=(h, w))
    return ((z - z.mean()) / z.std()).astype("float32")


def year_of(d: date) -> float:
    return d.year + (d.timetuple().tm_yday - 1) / 365.25


class SimulatedSource(ImagerySource):
    name, simulated = "simulated", True

    def __init__(self, cfg=None, seed=7):
        self.seed = seed
        rng = np.random.default_rng(seed)
        small = fractal(rng, H // 8, W // 8, 4.6, 1 / 200)
        rough = fractal(rng, H // 4, W // 4, 3.8, 0.012)
        z = 5000 + 520 * ndi.zoom(small, 8, order=3)[:H, :W] + 34 * ndi.zoom(rough, 4, order=3)[:H, :W]
        yy, xx = np.mgrid[0:H, 0:W].astype("float32")
        z += 350 * np.cos((yy - H * 0.45) / H * math.pi)
        self.z = z.astype("float32")
        self.xx, self.yy = xx, yy
        self.glaciers, self.lakes = [], []
        self.owner = np.full((H, W), -1, "int16")       # which valley a pixel belongs to
        self.along = np.zeros((H, W), "float32")        # metres down the valley from its head
        self.across = np.full((H, W), 1e9, "float32")   # metres from the valley's middle line
        self._valleys(rng)
        self._tarns(rng)
        self.texture = ndi.zoom(fractal(rng, H // 4, W // 4, 2.0), 4, order=1)[:H, :W]
        self.fine = rng.normal(0, 1, (H, W)).astype("float32")
        self.veg = ndi.gaussian_filter(self.z, 6) < 4550 + 60 * self.texture
        self.snow_noise = ndi.zoom(fractal(rng, H // 4, W // 4, 2.4), 4, order=1)[:H, :W]

    # -- the invented landscape ----------------------------------------------------------------------------
    def _valleys(self, rng):
        smooth = ndi.gaussian_filter(self.z, 60)
        order = np.argsort(-smooth[60:-60:12, 60:-60:12], axis=None)
        gh, gw = smooth[60:-60:12, 60:-60:12].shape
        gy, gx = np.gradient(smooth)
        paths = []
        for k in order:
            r, c = divmod(int(k), gw)
            y, x = 60 + r * 12.0, 60 + c * 12.0
            n = int(rng.integers(560, 820))                         # a gently bending valley, 5.6 to 8.2 km long
            head = math.atan2(-gy[int(y), int(x)], -gx[int(y), int(x)])
            t = np.arange(n) / n
            turn = head + rng.uniform(-.9, .9) * t + rng.uniform(-.5, .5) * np.sin(2 * math.pi * t)
            p = np.c_[y + np.cumsum(np.sin(turn)), x + np.cumsum(np.cos(turn))]
            if p.min() < 60 or p[:, 0].max() > H - 60 or p[:, 1].max() > W - 60:
                continue
            if smooth[int(p[-1, 0]), int(p[-1, 1])] > smooth[int(y), int(x)] - 250:
                continue
            if any(np.min(np.hypot(q[::10, None, 0] - p[::10, 0], q[::10, None, 1] - p[::10, 1])) < 150 for q in paths):
                continue
            paths.append(p)
            if len(paths) == 9:
                break
        seed = np.ones((H, W), bool)
        idmap, smap = np.full((H, W), -1, "int16"), np.zeros((H, W), "float32")
        for i, p in enumerate(paths):
            r, c = p[:, 0].astype(int), p[:, 1].astype(int)
            seed[r, c], idmap[r, c], smap[r, c] = False, i, np.arange(len(p)) * RES
        dist, (ir, ic) = ndi.distance_transform_edt(seed, return_indices=True)
        self.across, self.owner, self.along = (dist * RES).astype("float32"), idmap[ir, ic], smap[ir, ic]
        plans = [("growing", 0.055), ("growing", 0.030), ("stable", 0.0), ("drains", 0.012), ("growing", 0.018)]
        for i, p in enumerate(paths):
            length, half = len(p) * RES, float(rng.uniform(190, 330))
            tip = float(rng.uniform(.50, .62) * length)             # glacier length at the start of 2017
            self.glaciers.append(dict(id=f"G{i + 1}", valley=i, tip=tip, half=half, retreat=float(rng.uniform(5, 14)),
                                      debris=float(rng.uniform(.0, .30)) if i % 2 else 0.0))
            if i < len(plans):
                fate, km2_yr = plans[i]
                g, lake_half = self.glaciers[-1], half * .82
                g["retreat"] = km2_yr * 1e6 / (2 * lake_half)       # the lake grows where the ice retreats
                self.lakes.append(dict(id=f"L{i + 1}", type="valley", valley=i, half=lake_half, fate=fate,
                                       dam=min(tip + float(rng.uniform(450, 1100)), length - 250), look="bright" if i == 1 else "milky"))      # real Imja water is this bright
        # Carve smooth valley floors, and level the ground under each lake.
        n = len(paths)
        for i, p in enumerate(paths):
            bed = np.minimum.accumulate(ndi.gaussian_filter1d(smooth[p[:, 0].astype(int), p[:, 1].astype(int)], 15))
            for lake in self.lakes:
                if lake["valley"] == i:
                    a, b = int((self._tip(self.glaciers[i], 2030.0)) / RES) - 10, int(lake["dam"] / RES) + 8
                    bed[max(a, 0):b] = bed[min(b, len(bed) - 1)] + 6
                    bed = np.minimum.accumulate(bed)
            here = self.owner == i
            floor = bed[np.clip((self.along[here] / RES).astype(int), 0, len(bed) - 1)]
            wall = np.clip((self.across[here] - self.glaciers[i]["half"] * 1.05) / 650, 0, 1)
            self.z[here] = floor * (1 - wall) + self.z[here] * wall + 25 * np.sqrt(wall)
        flat = self.across < 330
        self.z = np.where(flat, ndi.gaussian_filter(self.z, 2), self.z).astype("float32")

    def _tarns(self, rng):
        """Small lakes away from the ice."""
        slope = slope_deg(ndi.gaussian_filter(self.z, 6), RES)
        ok = (slope < 9) & (self.across > 700) & (self.z > 4300) & (self.z < 5150)
        ok[:80], ok[-80:], ok[:, :80], ok[:, -80:] = 0, 0, 0, 0
        spots = np.argwhere(ok)
        fates = [("stable", 0), ("stable", 0), ("shrinking", -.045), ("stable", 0), ("stable", 0)]
        for fate, rate in fates:
            for _ in range(500):
                r, c = spots[rng.integers(len(spots))]
                if all(l["type"] != "tarn" or math.hypot(l["r"] - r, l["c"] - c) > 250 for l in self.lakes):
                    break
            size = float(rng.uniform(75, 240))
            self.lakes.append(dict(id=f"L{len(self.lakes) + 1}", type="tarn", r=int(r), c=int(c), size=size,
                                   asp=float(rng.uniform(.55, .9)), turn=float(rng.uniform(0, math.pi)),
                                   ph=rng.uniform(0, 6.28, 3).tolist(), fate=fate, rate=rate,
                                   look="dark" if rng.random() < .7 else "milky"))
            rad = self._tarn_radius(self.lakes[-1])
            near = rad < 1.35
            level = float(np.percentile(self.z[near], 15))
            blend = np.clip((rad - 1.1) / .6, 0, 1)
            self.z = np.where(rad < 1.7, level * (1 - blend) + self.z * blend, self.z).astype("float32")

    def _tarn_radius(self, lake, ix=...):
        """1.0 on the 2017 shoreline."""
        dy, dx = (self.yy[ix] - lake["r"]) * RES, (self.xx[ix] - lake["c"]) * RES
        u = dx * math.cos(lake["turn"]) + dy * math.sin(lake["turn"])
        v = (-dx * math.sin(lake["turn"]) + dy * math.cos(lake["turn"])) / lake["asp"]
        a = np.arctan2(v, u)
        wob = 1 + .10 * np.sin(2 * a + lake["ph"][0]) + .07 * np.sin(3 * a + lake["ph"][1]) + .04 * np.sin(5 * a + lake["ph"][2])
        return np.hypot(u, v) / (lake["size"] * wob)

    @staticmethod
    def _tip(g, year):
        return g["tip"] - g["retreat"] * (year - 2017)

    def season(self, lake, d: date) -> float:
        """High water at the end of the monsoon, low water in spring. One small lake also has one truly odd month."""
        swing = .05 if lake["type"] == "valley" else .09
        odd = .72 if lake["id"] == "L6" and date(2022, 9, 26) <= d <= date(2022, 11, 14) else 1.0
        return (1 + swing * math.sin(2 * math.pi * (year_of(d) % 1 - .43))) * odd

    def lake_mask(self, lake, d: date, ix=..., settled=False) -> np.ndarray:
        """`settled`: the lake as it would be without its season."""
        year = year_of(d)
        season = 1.0 if settled else self.season(lake, d)
        if lake["type"] == "tarn":
            scale = math.sqrt(max(.05, 1 + lake["rate"] * (year - 2017)) * season)
            return self._tarn_radius(lake, ix) < scale
        g = self.glaciers[lake["valley"]]
        head = self._tip(g, year)
        dam = lake["dam"]
        if lake["fate"] == "drains" and d >= date(2021, 8, 9):
            head = dam - .38 * (dam - head)
        length = (dam - head) * season
        s, half = self.along[ix], lake["half"]
        body = (self.owner[ix] == lake["valley"]) & (s > dam - length) & (s < dam)
        taper = half * np.clip(np.minimum((s - (dam - length)) / 60 + .75, (dam - s) / 160 + .35), 0, 1)
        return body & (self.across[ix] < taper)

    def glacier_mask(self, g, d: date, ix=...) -> np.ndarray:
        tip = self._tip(g, year_of(d))
        s = self.along[ix]
        return (self.owner[ix] == g["valley"]) & (s < tip) & (self.across[ix] < g["half"] * np.clip((tip - s) / 220 + .45, 0, 1))

    @lru_cache(maxsize=32)
    def _box(self, valley, r=0, c=0):
        """The part of the map that can contain a valley, or a tarn."""
        if valley < 0:
            return slice(max(r - 60, 0), r + 60), slice(max(c - 60, 0), c + 60)
        rows, cols = np.nonzero((self.owner == valley) & (self.across < 700))
        return slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1)

    def lake_area(self, lake, d: date, settled=False) -> float:
        ix = self._box(lake.get("valley", -1), lake.get("r", 0), lake.get("c", 0))
        return float(self.lake_mask(lake, d, ix, settled).sum()) * RES ** 2 / 1e6

    @lru_cache(maxsize=64)
    def truth(self, d: date) -> list[dict]:
        """The right answers for a day: outline (lon/lat) and area of every invented lake and glacier."""
        from rasterio import features
        out = []
        for kind, things in (("lake", self.lakes), ("glacier", self.glaciers)):
            for t in things:
                ix = self._box(t.get("valley", -1), t.get("r", 0), t.get("c", 0))
                m = (self.lake_mask if kind == "lake" else self.glacier_mask)(t, d, ix)
                if kind == "glacier":
                    for l in self.lakes:
                        if l.get("valley") == t["valley"]:
                            m &= ~self.lake_mask(l, d, ix)
                g = Grid(EPSG, X0 + ix[1].start * RES, Y0 - ix[0].start * RES, RES, m.shape[1], m.shape[0])
                polys = [shape(s) for s, v in features.shapes(m.astype("uint8"), m, transform=g.transform) if v]
                out.append(dict(id=t["id"], kind=kind, fate=t.get("fate", "retreating"), area_km2=float(m.sum()) * 1e-4,
                                geom=project(unary_union(polys), EPSG, 4326)))
        return out

    def region(self):
        g = Grid(EPSG, X0, Y0, RES, W, H)
        x1, y1, x2, y2 = g.bounds
        return project(box(x1 + 600, y1 + 600, x2 - 600, y2 - 600), EPSG, 4326)

    # -- the invented satellite ----------------------------------------------------------------------------
    def search(self, box_, start, end, providers=None):
        x, out = date(2017, 1, 3), []
        x += timedelta(days=max(0, math.ceil((start - x).days / 5)) * 5)
        while x <= end:
            out.append(Scene(f"SIM_{x:%Y%m%d}", datetime(x.year, x.month, x.day, 4, 55), self._cloudiness(x) * 100, "simulated"))
            x += timedelta(days=5)
        return out

    def _cloudiness(self, d):
        r = np.random.default_rng([self.seed, d.toordinal(), 1])
        a, b = {6: (4, 1.2), 7: (6, .8), 8: (6, .9), 9: (3, 1.6), 5: (2, 2), 4: (1.6, 2.4)}.get(d.month, (.7, 2.6))
        return float(r.beta(a, b))

    @lru_cache(maxsize=24)
    def _sky(self, d):
        """Cloud thickness over the whole area on one day, at 80 m."""
        r = np.random.default_rng([self.seed, d.toordinal(), 2])
        f = fractal(r, H // 8, W // 8, 3.0)
        cut = np.quantile(f, 1 - min(.999, self._cloudiness(d)))
        return np.clip((f - cut) / .55, 0, 1).astype("float32")

    @lru_cache(maxsize=40)
    def _shade(self, decade_day):
        az, el = sun_position(datetime(2021, 1, 1, 4, 55) + timedelta(days=decade_day), 86.5, 27.8)
        s = cast_shadow(self.z[::4, ::4], RES * 4, az, el)
        gy, gx = np.gradient(ndi.gaussian_filter(self.z[::4, ::4], 1), RES * 4)
        n = 1 / np.sqrt(1 + gx ** 2 + gy ** 2)
        a, e = math.radians(az), math.radians(el)
        lit = n * (math.sin(e) + math.cos(e) * (-gx * math.sin(a) + gy * math.cos(a)))
        return np.where(s, 0, np.clip(lit / math.sin(e), 0, 1.6)).astype("float32")

    def _window(self, grid):
        c, r = round((grid.x0 - X0) / RES), round((Y0 - grid.y0) / RES)
        f = max(1, round(grid.res / RES))
        rows, cols = r + np.arange(grid.height) * f + f // 2, c + np.arange(grid.width) * f + f // 2
        inside = ((rows >= 0) & (rows < H))[:, None] & ((cols >= 0) & (cols < W))[None]
        return np.clip(rows, 0, H - 1), np.clip(cols, 0, W - 1), inside

    def dem(self, grid):
        r, c, _ = self._window(grid)
        noise = np.random.default_rng(3).normal(0, 1.2, (len(r), len(c)))
        return (self.z[np.ix_(r, c)] + ndi.gaussian_filter(noise, 1)).astype("float32")

    def _ground(self, d, r, c, ix):
        """What covers each pixel on a day. 0 rock 1 grass 2 debris 3 ice 4 milky lake 5 dark lake 6 snow 7 lake ice"""
        g = np.where(self.veg[ix], 1, 0).astype("uint8")
        here = set(np.unique(self.owner[ix]))
        for gl in self.glaciers:
            if gl["valley"] in here:
                m = self.glacier_mask(gl, d, ix)
                g[m] = 3
                if gl["debris"]:
                    g[m & (self.along[ix] > self._tip(gl, year_of(d)) * (1 - gl["debris"]))] = 2
        rnd = np.random.default_rng([self.seed, d.toordinal(), 3])
        doy = d.timetuple().tm_yday
        winter = .5 + .5 * math.cos(2 * math.pi * (doy - 35) / 365.25)      # 1 in early February
        line = 6300 - 1500 * winter ** 1.5 - (rnd.exponential(120) if rnd.random() < .35 else 0) + rnd.normal(0, 40)
        patchy = self.snow_noise[ix]
        g[self.z[ix] + 170 * patchy > line] = 6
        frozen = doy < 105 or doy > 350
        for l in self.lakes:
            if l["type"] == "valley" and l["valley"] not in here:
                continue
            if l["type"] == "tarn" and not (r[0] - 60 < l["r"] < r[-1] + 60 and c[0] - 60 < l["c"] < c[-1] + 60):
                continue
            part, at = ..., ix
            if l["type"] == "tarn":
                rr, cc = np.flatnonzero(abs(r - l["r"]) < 60), np.flatnonzero(abs(c - l["c"]) < 60)
                if not len(rr) or not len(cc):
                    continue
                part, at = np.ix_(rr, cc), np.ix_(r[rr], c[cc])
            m = self.lake_mask(l, d, at)
            if frozen or self._frozen(l, doy):
                g[part] = np.where(m, np.where(self.snow_noise[at] > .3, 6, 7), g[part])
            else:
                g[part] = np.where(m, {"milky": 4, "bright": 8, "green": 9}.get(l["look"], 5), g[part])
        return g

    def _frozen(self, lake, doy) -> bool:
        return False

    def _mask_errors(self, d, r, c, cover, cloud):
        return cloud

    @staticmethod
    def _sample(coarse, r, c, f):
        rr, cc = np.meshgrid((r + .5) / f - .5, (c + .5) / f - .5, indexing="ij")
        return ndi.map_coordinates(coarse, [rr, cc], order=1, mode="nearest")

    def peek(self, scene, grid):
        r, c, inside = self._window(grid)
        return float(((self._sample(self._sky(scene.day), r[::4], c[::4], 8) <= .22) & inside[::4, ::4]).mean())

    def read(self, scene, grid):
        d = scene.day
        r, c, inside = self._window(grid)
        ix = np.ix_(r, c)
        cover = self._ground(d, r, c, ix)
        names = ("rock", "grass", "debris", "ice", "milky", "dark", "snow", "lake_ice", "bright", "green", "wet_rock")
        lut = np.array([SPECTRA[n] for n in names], "float32")
        img = lut[cover].transpose(2, 0, 1).copy()
        rng = np.random.default_rng([self.seed, d.toordinal(), int(grid.x0) % 99991, int(grid.y0) % 99991])
        water = np.isin(cover, (4, 5, 8, 9))
        tone = 1 + np.where(water, .05, .13) * self.texture[ix] + np.where(water, .02, .06) * self.fine[ix]
        img *= np.clip(tone, .4, 1.8)
        lit = self._sample(self._shade((d.timetuple().tm_yday // 10) * 10), r, c, 4)
        sky = np.array([.30, .24, .19, .15, .10, .08], "float32")[:, None, None]    # blue skylight fills the shade
        img *= np.where(water & (lit > 0), 1.0, lit)[None] * (1 - sky) + sky
        if grid.res <= 10:
            img = ndi.gaussian_filter(img, (0, .55, .55))                           # sensor blur: mixed shore pixels
        thick = self._sample(self._sky(d), r, c, 8)
        veil = np.array([.85, .84, .84, .85, .55, .45], "float32")[:, None, None]
        img = img * (1 - thick) + veil * thick
        img += rng.normal(0, .004, img.shape)
        cloud = thick > .22                                                         # thin edges slip through
        cloud = self._mask_errors(d, r, c, cover, cloud)
        return Chip(grid, img.astype("float32"), inside, cloud & inside, scene.when, scene.id, "simulated", 10.0,
                    sun_position(scene.when, 86.5, 27.8))


class HardSource(SimulatedSource):
    """The same invented world made hard to search, to measure what a scan misses. Still nothing real.

    Many small lakes: in winter shade, frozen in the reference season, on rubble-covered ice, wrongly flagged as cloud by
    the picture's own mask, or gone since 2021. Small ice patches. And decoys that are not lakes or glaciers at all."""
    name = "simulated-hard"

    def __init__(self, cfg=None, seed=21, lakes=80, patches=10, decoys=14):
        super().__init__(cfg, seed)
        rng = np.random.default_rng([seed, 77])
        self.snowbeds, self.wet_rocks = [], []
        low_sun = cast_shadow(self.z, RES, *sun_position(datetime(2025, 11, 15, 4, 55), 86.5, 27.8))
        slope = slope_deg(self.z, RES)
        edge = np.zeros((H, W), bool)
        edge[90:-90, 90:-90] = True
        for t in self.lakes:
            t["why"] = "ordinary"
        taken = np.zeros((H, W), bool)
        for l in self.lakes:
            taken |= self.lake_mask(l, date(2017, 10, 1)) | self.lake_mask(l, date(2026, 10, 1))
        ice = np.zeros((H, W), bool)
        for g in self.glaciers:
            ice |= self.glacier_mask(g, date(2017, 1, 1))
        busy = ndi.binary_dilation(taken | ice, iterations=12)
        for k in range(lakes):
            why = ("ordinary", "ordinary", "shade", "shade", "frozen", "frozen", "masked", "gone", "on rubble", "ordinary")[k % 10]
            ok = (slope < 13) & ~busy & edge & (low_sun if why == "shade" else ~low_sun)
            if why == "on rubble":
                g = next((g for g in self.glaciers[k % 9:] + self.glaciers if g["debris"] > .05), None)
                tip = self._tip(g, 2027) if g else 0
                ok = (slope < 13) & (self.owner == g["valley"]) & (self.across < g["half"] * .55) & (self.along < tip - 80) & (self.along > tip * (1 - g["debris"]) + 100) & ~ndi.binary_dilation(taken, iterations=8) if g else ok & False
            spots = np.argwhere(ok)
            if not len(spots):
                why, spots = "ordinary", np.argwhere((slope < 13) & ~busy & edge)
            r, c = spots[rng.integers(len(spots))]
            area = float(np.exp(rng.uniform(math.log(1000), math.log(6000 if why == "on rubble" else 50000))))      # 0.001 to 0.05 km2
            asp = float(rng.uniform(.5, .95))
            look = str(rng.choice(["dark", "milky", "green", "bright"], p=[.4, .25, .2, .15]))
            opens, closes = (165, 292) if why == "frozen" else (int(rng.integers(110, 150)), int(rng.integers(330, 352)))
            l = dict(id=f"S{k + 1}", type="tarn", r=int(r), c=int(c), size=math.sqrt(area / math.pi / asp), asp=asp, turn=float(rng.uniform(0, math.pi)),
                     ph=rng.uniform(0, 6.28, 3).tolist(), fate="gone" if why == "gone" else "stable", rate=0.0, look="bright" if why == "masked" else look,
                     why=why, opens=opens, closes=closes)
            self.lakes.append(l)
            ix = self._box(-1, l["r"], l["c"])
            rad, z = self._tarn_radius(l, ix), self.z[ix]
            level, blend = float(np.median(z[rad < 1.2])), np.clip((rad - 1.1) / .6, 0, 1)
            self.z[ix] = np.where(rad < 1.7, level * (1 - blend) + z * blend, z)
            taken[ix] |= rad < 1.2
            busy[ix] |= rad < 1.2 + 120 / l["size"]
        # Small ice patches high up, away from the main glaciers. They are there in every picture.
        spots = np.argwhere((self.z > np.quantile(self.z, .72)) & (slope > 14) & (slope < 38) & ~busy & edge)
        self.patches = [self._blob(rng, spots, .02, .15) for _ in range(patches)]
        # Decoys: snow beds that melt out in some autumns, and dark wet rock.
        spots = np.argwhere((slope < 30) & ~busy & edge)
        self.snowbeds = [self._blob(rng, spots, .003, .04) for _ in range(decoys)]
        self.wet_rocks = [self._blob(rng, spots, .001, .01) for _ in range(decoys)]
        self._box.cache_clear()
        self._shade.cache_clear()

    def dem(self, grid):
        """The real elevation model has 30 m pixels, so small hollows and sharp edges are blurred."""
        if not hasattr(self, "_blur"):
            noise = ndi.zoom(np.random.default_rng([self.seed, 5]).normal(0, 2.0, (H // 8, W // 8)), 8, order=1)
            self._blur = (ndi.gaussian_filter(self.z, 1.6) + noise).astype("float32")
        r, c, _ = self._window(grid)
        return self._blur[np.ix_(r, c)]

    def _blob(self, rng, spots, low, high):
        r, c = spots[rng.integers(len(spots))]
        asp = float(rng.uniform(.45, .9))
        area = float(np.exp(rng.uniform(math.log(low), math.log(high)))) * 1e6
        return dict(r=int(r), c=int(c), size=math.sqrt(area / math.pi / asp), asp=asp, turn=float(rng.uniform(0, math.pi)), ph=rng.uniform(0, 6.28, 3).tolist())

    def lake_mask(self, lake, d, ix=..., settled=False):
        m = super().lake_mask(lake, d, ix, settled)
        return m & False if lake["fate"] == "gone" and d >= date(2021, 8, 1) else m

    def _frozen(self, lake, doy):
        return "opens" in lake and not lake["opens"] <= doy <= lake["closes"]

    def _ground(self, d, r, c, ix):
        g = super()._ground(d, r, c, ix)
        melt = np.random.default_rng([self.seed, d.year, 9]).random(len(self.snowbeds) + 1)
        for things, code in ((self.wet_rocks, 10), (self.snowbeds, 6), (self.patches if hasattr(self, "patches") else [], 3)):
            for k, b in enumerate(things):
                if code == 6 and 170 <= d.timetuple().tm_yday <= 335 and melt[k] < .7:
                    continue                                            # this snow bed melted out this year
                rr, cc = np.flatnonzero(abs(r - b["r"]) < 60), np.flatnonzero(abs(c - b["c"]) < 60)
                if len(rr) and len(cc):
                    part, at = np.ix_(rr, cc), np.ix_(r[rr], c[cc])
                    old = g[part]
                    g[part] = np.where((self._tarn_radius(b, at) < 1) & ~np.isin(old, (4, 5, 7, 8, 9)) & ((old != 6) | (code == 6)), code, old)
        return g

    def _mask_errors(self, d, r, c, cover, cloud):
        """Real cloud masks often call a bright lake a cloud."""
        if np.random.default_rng([self.seed, d.toordinal(), 4]).random() < .75:
            return cloud | (ndi.uniform_filter((cover == 8).astype("float32"), 5) > .3)
        return cloud

    def truth(self, d):
        out = super().truth(d)
        for t in out:
            if t["kind"] == "lake":
                t["why"] = next(l["why"] for l in self.lakes if l["id"] == t["id"])
                if t["why"] == "gone":          # still counts: it was there until 2021
                    l = next(l for l in self.lakes if l["id"] == t["id"])
                    ix = self._box(-1, l["r"], l["c"])
                    t["geom"], t["area_km2"] = self._shape(super().lake_mask(l, date(2019, 10, 15), ix), ix)
            else:
                t["why"] = "glacier"
        for k, b in enumerate(self.patches):
            ix = self._box(-1, b["r"], b["c"])
            geom, area = self._shape(self._tarn_radius(b, ix) < 1, ix)
            out.append(dict(id=f"P{k + 1}", kind="glacier", fate="stable", area_km2=area, geom=geom, why="small ice patch"))
        return out

    def _shape(self, m, ix):
        from rasterio import features
        g = Grid(EPSG, X0 + ix[1].start * RES, Y0 - ix[0].start * RES, RES, m.shape[1], m.shape[0])
        polys = [shape(s) for s, v in features.shapes(m.astype("uint8"), m, transform=g.transform) if v]
        return project(unary_union(polys), EPSG, 4326), float(m.sum()) * 1e-4
