"""The search itself: every pixel, many days, several independent tests, and nothing thrown away unseen.

One picture cannot find every lake. On any single day some lakes are frozen, in mountain shade, under cloud, or wrongly
called cloud by the picture's own mask. So each map square is looked at on about ten days, chosen for different reasons,
and every pixel keeps count of what was seen there. That count is the ledger. It answers two questions:

  * was this pixel really looked at?  (in sunlight, without cloud, at least three times)
  * how often did it look like open water, or like ice?

Candidates come from the counts. Weak ones are kept with the reason why they are weak.
"""
from __future__ import annotations
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from .detect import ICE, WATER, Found, Terrain, ndsi, ndwi, ratio, rule_probabilities, soft, split_ice, to_polygon
from .geo import Grid, cast_shadow, slope_deg
from .sources.base import Chip

# What is counted for each pixel. `seen`: sunlit and cloud-free. `open`: seen, and not under snow or ice. `bare`: plain rock or soil.
# `late`: seen on one of the extra days at the time of least snow. `dim`: cloud-free, but only ever in mountain shade.
LAYERS = ("must", "seen", "open", "wet", "strong", "ice", "bare", "late", "dim", "dim_wet", "old_open", "old_wet", "open_a", "wet_a", "how", "when", "blue", "green", "red", "nir")
TINT = 400.0                                                             # the last four: average colour on the days it looked like water
HOW = {1: "water colour", 2: "short-wave infrared", 4: "dark and flat", 8: "learned model"}


@dataclass
class Look:
    """One planned day: which part of the year, and whether it belongs to the old pictures that show lost lakes."""
    start: date
    end: date
    count: int
    why: str
    old: bool = False


def plan_looks(ref: tuple[date, date], first_year: int, n: dict) -> list[Look]:
    """Different days fail in different ways, so they are chosen to cover for each other."""
    y = ref[0].year
    out = [Look(ref[0], ref[1], n["reference"], "reference season"),
           Look(date(y, 9, 10), date(y, 10, 14), n["early_autumn"], "least snow, lakes still open"),
           Look(date(y, 5, 25), date(y, 7, 10), n["high_sun"], "sun high, so little mountain shade, and lakes have thawed"),
           Look(date(y - 1, 9, 10), date(y - 1, 11, 30), n["last_year"], "another year"),
           Look(date(y - 2, 9, 10), date(y - 2, 11, 30), n["year_before"], "another year, in case the last autumns were snowy")]
    if first_year < y - 2:
        out.append(Look(date(first_year, 9, 10), date(first_year, 11, 30), n["first_year"], "lakes that have since gone", old=True))
    return out


# -- one day -----------------------------------------------------------------------------------------------------
class Light:
    """Where the sun reaches the ground. Mountains outside the square cast shadows into it, so the terrain reaches further out."""

    def __init__(self, source, grid: Grid, reach=6000.0):
        self.grid, self.dem = grid, source.dem(grid)
        self.slope = slope_deg(self.dem, grid.res)
        pad = math.ceil(reach / 40) * 40
        self.wide = Grid(grid.epsg, grid.x0 - pad, grid.y0 + pad, 40.0, math.ceil((grid.width * grid.res + 2 * pad) / 40), math.ceil((grid.height * grid.res + 2 * pad) / 40))
        self.far, self.off = source.dem(self.wide), pad // 40
        gy, gx = np.gradient(ndi.gaussian_filter(self.dem, max(1.0, 15.0 / grid.res)), grid.res)
        self.n = 1 / np.sqrt(1 + gx ** 2 + gy ** 2)
        self.gx, self.gy = gx, gy

    def at(self, sun) -> tuple[np.ndarray, np.ndarray]:
        """(shade, brightness): brightness is 1.0 on level ground in the sun."""
        az, el = sun or (150.0, 40.0)
        s = cast_shadow(self.far, 40.0, az, el)
        f, (h, w) = 40 / self.grid.res, self.grid.shape
        rows, cols = self.off + (np.arange(h) / f).astype(int), self.off + (np.arange(w) / f).astype(int)
        a, e = math.radians(az), math.radians(max(el, 3))
        lit = self.n * (math.sin(e) + math.cos(e) * (-self.gx * math.sin(a) + self.gy * math.cos(a))) / math.sin(e)
        return s[np.ix_(np.minimum(rows, s.shape[0] - 1), np.minimum(cols, s.shape[1] - 1))], lit.astype("float32")


# Within about 25 degrees of overhead, water can mirror the sun into the camera and look like bare rock (May to early August).
# Such a day can speak for a lake, but never against it.
GLINT_SUN = 62.0


def see(chip: Chip, light: Light, slope, p: dict, model=None) -> dict[str, np.ndarray]:
    """What one day shows. Four tests for water; any one of them is enough for a vote."""
    shade, lit = light.at(chip.sun)
    blue, green, red, nir, swir, _ = chip.bands
    wet, white = ndwi(chip), ndsi(chip)
    # Cloud masks often call bright lakes and ice "cloud". Real cloud is bright in short-wave infrared; water and ice are dark there.
    clear = chip.valid & (~chip.cloud | (swir < .10))
    level = np.clip(lit, .35, 1.3)                                     # so that ice in half shade is not taken for water
    n = nir / level
    # The edge of a shadow is only known to a few pixels, and rock in shade looks like water. So the edge does not count as seen.
    seen = clear & ~ndi.binary_dilation(shade, iterations=3) & (lit > .22)
    snow = (white > .35) & (n > .20) & (wet < .10 + 1.5 * np.maximum(n - .10, 0)) & (green / level > .15)
    ground = slope < 25
    glint = (chip.sun or (0, 40))[1] > GLINT_SUN
    how = (((wet > .05 + 1.5 * np.maximum(n - .10, 0)) & (n < .30) & (swir < .10) & ground) * 1
           + ((white > .35) & (n < .20) & (nir < .8 * green) & ground) * 2
           + ((nir < .05) & (swir < .035) & (lit > .5) & (slope < 12)) * 4).astype("uint8")
    ter = Terrain(light.dem, slope, shade)
    if model is not None and model.kind != "rules":
        how |= ((model.predict(chip, ter)[WATER] > .3) & ground).astype("uint8") * 8
    dark = (nir < .035) & (swir < .02) & (lit > .5) & (slope < 12)         # clear deep lakes: too dark for any colour rule
    strong = (rule_probabilities(chip, ter, p)[WATER] > .5) | dark
    # In the shade only the blue light of the sky is left. Rock then still reflects a little infrared; water hardly any.
    dim = clear & ~seen
    dim_wet = dim & (slope < 15) & (wet > .28) & (nir < .035) & (swir < .015)
    return dict(dim=dim, dim_wet=dim_wet, seen=seen, open=seen & ~snow & ((how > 0) if glint else True), wet=seen & ~snow & (how > 0), tint=chip.bands[:4], strong=seen & ~snow & strong, ice=seen & snow, bare=seen & (white < 0) & (swir > .10), how=how)


# -- the ledger --------------------------------------------------------------------------------------------------
class Ledger:
    """Counts for every pixel of one square, kept on disk."""

    def __init__(self, grid: Grid, data=None):
        self.grid = grid
        self.data = np.zeros((len(LAYERS), *grid.shape), "uint8") if data is None else data
        self.tint = None

    def __getitem__(self, name):
        return self.data[LAYERS.index(name)]

    def add(self, day: dict, number: int, old=False, late=False):
        if "tint" in day:
            if self.tint is None:
                self.tint = self.data[LAYERS.index("blue"):].astype("float32") / TINT
            w, n = day["wet"], (self["wet"].astype("int16") + self["old_wet"])[day["wet"]]
            for k in range(4):
                self.tint[k][w] += (np.clip(day["tint"][k][w], 0, .63) - self.tint[k][w]) / (n + 1)
        if old:
            self["old_open"][day["open"]] += 1
            self["old_wet"][day["wet"]] += 1
            self["bare"][day["bare"]] += 1                                 # bare ground years ago: ice does not come back here
        else:
            for k in ("seen", "open", "wet", "strong", "ice", "bare", "dim", "dim_wet"):
                self[k][day[k]] += 1
            if late:
                self["late"][day["seen"]] += 1
            if number % 2:                                              # every second day also counts for the blind double check
                self["open_a"][day["open"]] += 1
                self["wet_a"][day["wet"]] += 1
        self["how"][day["wet"]] |= day["how"][day["wet"]]
        fresh = day["strong"] & ((self["when"] == 0) if old else True)
        self["when"][fresh] = min(number + 1, 255)                       # the day on which it was seen best

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        g = self.grid
        if self.tint is not None:
            self.data[LAYERS.index("blue"):] = np.clip(np.round(self.tint * TINT), 0, 255)
        with rasterio.open(path, "w", driver="GTiff", width=g.width, height=g.height, count=len(LAYERS), dtype="uint8", crs=f"EPSG:{g.epsg}",
                           transform=g.transform, compress="deflate", tiled=True, blockxsize=256, blockysize=256, interleave="band") as f:
            f.write(self.data)
            f.descriptions = LAYERS

    @staticmethod
    def load(path) -> "Ledger":
        with rasterio.open(path) as f:
            t = f.transform
            return Ledger(Grid(f.crs.to_epsg(), t.c, t.f, t.a, f.width, f.height), f.read())

    @staticmethod
    def join(grid: Grid, paths) -> "Ledger":
        """The ledger of any rectangle, put together from the squares it touches, so nothing is cut at a square's edge."""
        out = Ledger(grid)
        for path in paths:
            if not path.exists():
                continue
            with rasterio.open(path) as f:
                if f.crs.to_epsg() == grid.epsg:
                    c, r = round((f.transform.c - grid.x0) / grid.res), round((grid.y0 - f.transform.f) / grid.res)
                    a, b = max(r, 0), min(r + f.height, grid.height)
                    x, y = max(c, 0), min(c + f.width, grid.width)
                    if a < b and x < y:
                        part = f.read(window=((a - r, b - r), (x - c, y - c)))
                        out.data[:, a:b, x:y] = np.where(out.data[:, a:b, x:y] == 0, part, out.data[:, a:b, x:y])
                else:                                                    # the neighbour lies in the other map zone
                    part = np.zeros_like(out.data)
                    reproject(f.read(), part, src_transform=f.transform, src_crs=f.crs, dst_transform=grid.transform, dst_crs=f"EPSG:{grid.epsg}", resampling=Resampling.nearest)
                    out.data = np.where(out.data[1:2] == 0, part, out.data)
        return out

    def account(self, need: int) -> dict:
        """Every pixel falls into exactly one line of this account."""
        must, seen = self["must"] == 1, self["seen"]
        return dict(total=int(must.size), outside=int((self["must"] == 0).sum()), too_low=int((self["must"] == 2).sum()), searched=int((must & (seen >= need)).sum()),
                    few_looks=int((must & (seen > 0) & (seen < need)).sum()), never_seen=int((must & (seen == 0)).sum()))


# -- from counts to candidates -----------------------------------------------------------------------------------
@dataclass
class Candidate(Found):
    status: str = "unsure"
    reason: str = ""
    evidence: dict = field(default_factory=dict)
    at: tuple = (slice(None), slice(None))                                # `mask` is only a cut-out; this is where it lies

    def share_of(self, at, m) -> float:
        """How much of another shape (a cut-out m, lying at `at`) this one covers."""
        a, b = max(self.at[0].start, at[0].start), min(self.at[0].start + self.mask.shape[0], at[0].start + m.shape[0])
        x, y = max(self.at[1].start, at[1].start), min(self.at[1].start + self.mask.shape[1], at[1].start + m.shape[1])
        if a >= b or x >= y:
            return 0.0
        mine = self.mask[a - self.at[0].start:b - self.at[0].start, x - self.at[1].start:y - self.at[1].start]
        other = m[a - at[0].start:b - at[0].start, x - at[1].start:y - at[1].start]
        return float((mine & other).sum() / max(m.sum(), 1))


def _outline(cut, at, grid):
    """(polygon, runs off the view). Works on the cut-out only: a real square holds a thousand candidates."""
    r0, c0 = at[0].start, at[1].start
    sub = Grid(grid.epsg, grid.x0 + c0 * grid.res, grid.y0 - r0 * grid.res, grid.res, cut.shape[1], cut.shape[0])
    r, c = np.nonzero(cut)
    off = r0 + r.min() == 0 or c0 + c.min() == 0 or r0 + r.max() == grid.height - 1 or c0 + c.max() == grid.width - 1
    return (to_polygon(cut, sub) if len(r) >= 25 else _blocky(cut, sub)), bool(off)


LACKING = ("only a few pixels", "seen on too few days", "not checked often enough at the time of least snow", "only ever seen in mountain shade")


def judge(factors: dict[str, float], numbers: dict) -> tuple[float, str, str]:
    """One confidence from several separate checks, and the check that weighs most against the find.

    Too few looks can keep a find from being believed, but can never strike it off: only evidence against it can."""
    conf = float(np.prod(list(factors.values())))
    against = float(np.prod([v for k, v in factors.items() if k not in LACKING]))
    status = "confirmed" if conf >= numbers["confirm"] else "rejected" if against < numbers["reject"] else "unsure"
    return conf, status, "" if status == "confirmed" else min(factors, key=factors.get)


def _off(r, core) -> bool:
    """Lies wholly outside the square that is being searched; its own square will list it."""
    if core is None:
        return False
    a, b, c, d = r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]
    return c <= (core[0].start or 0) or d <= (core[1].start or 0) or a >= _end(core[0]) or b >= _end(core[1])


def _end(s):
    return s.stop if s.stop is not None and s.stop > 0 else 1 << 30


def verdict(facts: dict, km2: float, px: float, p: dict, mind: dict) -> tuple[str, str, float]:
    """The last word on a find in real pictures: the judge that learned from examples (knowledge.py). The rules can still hold a
    find back as "unsure", but never strike it off against the examples."""
    from .knowledge import facts_of, likeness
    checks = facts["checks"]
    _, status, why = judge(checks, p)
    like = facts["likeness"] = round(likeness(mind, facts_of(facts, km2)), 3)
    if facts.get("on_course") == "river":
        return "rejected", "part of a river", like
    if facts.get("on_course") == "wide":
        return "unsure", "lies in the course of a river", like
    if like < .10:
        return "rejected", "looks like shade on snow, ice or rock", like
    if like >= (.8 if status == "rejected" or km2 >= .02 else mind["accept"]) and px >= 8:                # a large mistake costs more
        if facts["elevation"] < 3800 and km2 < .01:                       # in Tibet's gorges all six such finds were river bends
            return "unsure", "in a low valley: could be a river bend", like
        return "confirmed", "", like
    return "unsure", why if status == "rejected" and why else "only a few pixels" if px < 8 else "may be shade on snow, ice or rock", like


RIVER_KM, RIVER_THIN, RIVER_SIDE = 3.0, .045, 20                       # a river's water covers 2 % of its length squared, a long glacial lake 6 % or more


def surroundings(led: Ledger, slope) -> dict:
    """What lies around each pixel: a river's course, how far the nearest ice is (km, as far as this view reaches), and how steep
    the ground is within 600 m. Marshes and river pools lie on wide plains, glacial lakes between slopes."""
    grid, side = led.grid, 4
    ever = ndi.binary_closing(np.pad((led["wet"] >= 1) | (led["old_wet"] >= 1), side), iterations=3)[side:-side, side:-side]
    course, broad = np.zeros(grid.shape, bool), np.zeros(grid.shape, "float32")
    for r in regionprops(label(ever, connectivity=2)):
        far = float(np.hypot(r.bbox[2] - r.bbox[0], r.bbox[3] - r.bbox[1]))
        if far * grid.res < RIVER_KM * 1000 or r.area / far ** 2 > RIVER_THIN or float(np.median(slope[r.slice][r.image])) > 6:
            continue
        at = tuple(slice(max(s.start - RIVER_SIDE, 0), s.stop + RIVER_SIDE) for s in r.slice)
        m = np.zeros([len(range(*s.indices(n))) for s, n in zip(at, grid.shape)], bool)
        m[r.slice[0].start - at[0].start:, r.slice[1].start - at[1].start:][:r.image.shape[0], :r.image.shape[1]] = r.image
        near = ndi.distance_transform_edt(~m) <= RIVER_SIDE                 # its bed: also the pools beside today's channels
        course[at] |= near
        broad[at] = np.where(near, np.maximum(broad[at], 2 * ndi.distance_transform_edt(np.pad(r.image, 1)).max()), broad[at])
    ice = ndi.binary_opening(always_ice(led), iterations=3)
    far = np.minimum(ndi.distance_transform_edt(~ice) * grid.res / 1000, 6.0) if ice.any() else np.full(grid.shape, 6.0)
    return dict(course=course, broad=broad, to_ice=far.astype("float32"), plain=ndi.uniform_filter(np.asarray(slope, "float32"), 2 * round(600 / grid.res) + 1, mode="nearest"))


def around(find: "Candidate", view: dict):
    """Adds to a find what surroundings() says about its place."""
    a, m, e = find.at, find.mask, find.evidence
    e.update(river=round(float(view["course"][a][m].mean()), 2), to_ice=round(float(np.median(view["to_ice"][a][m])), 2), plain=round(float(np.median(view["plain"][a][m])), 1))
    if e["river"] >= .5:
        r, c = np.nonzero(m)
        thin = m.sum() / max(np.ptp(r) + 1, np.ptp(c) + 1) ** 2
        # A lake that a river runs through is round, and the widest thing on that river.
        e["on_course"] = "lake" if thin > .12 and e["width"] * np.sqrt(m.sum()) >= .8 * float(view["broad"][a][m].max()) else "wide" if thin > .12 and find.area_km2 >= .05 else "river"


def lake_candidates(led: Ledger, slope, dem, p: dict, min_px=4, core=None, learned: dict | None = None, rubble=None) -> list[Candidate]:
    """Anything that looked like water twice, or once where there was hardly a second look, or only in the old pictures."""
    grid, opened, wet = led.grid, led["open"].astype("int16"), led["wet"].astype("int16")
    now = ((wet >= 2) & (wet >= .34 * opened)) | ((wet >= 1) & (opened <= 2))
    old = (led["old_wet"] >= 2) | ((led["old_wet"] >= 1) & (led["old_open"] <= 1))
    # Places the sun never reached on any of the days: judged by what the shade shows, and never more than "unsure".
    dark = (led["seen"] < 2) & (led["dim_wet"] >= 2) & (led["dim_wet"] >= .5 * led["dim"])
    lab = label(now | old | dark, connectivity=1)
    pix, out, view = grid.res ** 2 / 1e6, [], surroundings(led, slope)
    for r in regionprops(lab):
        if r.area < min_px or _off(r, core):
            continue
        pad = tuple(slice(max(s.start - 6, 0), s.stop + 6) for s in r.slice)
        m = lab[pad] == r.label
        o, w = opened[pad], wet[pad]
        share = np.where(o > 0, w / np.maximum(o, 1), 0)
        old_share = led["old_wet"][pad] / np.maximum(led["old_open"][pad], 1)
        gone = share[m].mean() < .25 and old_share[m].mean() > .5
        if gone:
            share = old_share
        hidden = not gone and dark[pad][m].mean() > .5
        if hidden:
            share, o, w = led["dim_wet"][pad] / np.maximum(led["dim"][pad], 1), led["dim"][pad].astype("int16"), led["dim_wet"][pad].astype("int16")
        # Loose pixels can join several lakes. Each part that is water on at least half of the days is a lake of its own.
        parts = label(m & (share >= .5), connectivity=1)
        sizes = np.bincount(parts.ravel())
        whole = sizes[1:].sum() < max(min(8, r.area), .3 * r.area)
        for part in [0] if whole else [k for k in range(1, len(sizes)) if sizes[k] >= min_px]:
            found = _lake(led, grid, p, pad, m, m if part == 0 else ndi.binary_fill_holes(parts == part), share, o, w, gone, hidden, slope, dem)
            if rubble is not None:                                       # ponds on hidden glacier ice are common; shade there is not
                found.evidence["on_rubble"] = round(float(rubble[pad][~found.mask].mean()), 2) if (~found.mask).any() else 0.0
            around(found, view)
            out.append(found)
    likely = [f for f in out if min(f.evidence["checks"].get("ground is too steep", 1), f.evidence["checks"].get("seldom looks like water", 1)) >= .5]
    spots = np.array([f.geom.centroid.coords[0] for f in likely]).reshape(-1, 2)
    counted = {id(f) for f in likely}
    for f in out:
        c = f.geom.centroid
        f.evidence["neighbours"] = int((np.hypot(spots[:, 0] - c.x, spots[:, 1] - c.y) < 500).sum()) - (id(f) in counted)
        if learned and not f.evidence["in_shade"]:                          # also lakes seen only in the old pictures: bare ice of a dry autumn looks like one
            f.status, f.reason, f.confidence = verdict(f.evidence, f.area_km2, f.mask.sum(), p, learned)
    return out


def _lake(led, grid, p, pad, m, body, share, o, w, gone, hidden, slope, dem) -> Candidate:
    pix = grid.res ** 2 / 1e6
    ring = ndi.binary_dilation(body, iterations=4) & ~ndi.binary_dilation(body, iterations=1) & ~(m & (share >= .5))
    inner = ndi.binary_erosion(body) if body.sum() > 25 else body
    inner = inner if inner.any() else body
    days = float(np.median((led["old_wet"][pad] if gone else w)[inner]))
    strong = (led["dim_wet"] if hidden else led["strong"])[pad][inner] / np.maximum(o[inner], 1)
    size, tilt = float(body.sum()), float(np.median(slope[pad][inner]))
    fat = 2 * float(ndi.distance_transform_edt(np.pad(body, 1)).max()) / np.sqrt(size)
    around = float(share[ring].mean()) if ring.any() else 0.0
    checks = {
        "seldom looks like water": float(soft(share[inner].mean() - .45, .07)),
        "colour is not typical of water": 1.0 if gone else float(.45 + .55 * soft(strong.mean() - .30, .08)),
        "seen on too few days": min(1.0, .35 + .25 * days) if not gone else min(1.0, .2 + .3 * days),
        "ground is too steep": float(soft(p["water_slope_max"] - tilt, 2.0)),
        "long and thin like a river": float(soft(fat - .22, .04)),
        "no clear shore": float(soft(share[inner].mean() - around - .25, .06)),
    }
    if size < 8:
        checks["only a few pixels"] = .5
    white = float(np.median(led["ice"][pad][inner]))
    if not gone and days <= 2 and white >= 5 * days:
        checks["ice or snow on nearly all other days, and not level"] = float(soft(6.0 - tilt, 1.5))
    if hidden:
        checks["only ever seen in mountain shade"] = .5
    conf, status, why = judge(checks, p)
    wa, oa = led["wet_a"][pad][inner].astype("int16"), led["open_a"][pad][inner].astype("int16")
    wb, ob = w[inner] - wa, o[inner] - oa
    blind = [bool((x >= np.maximum(1, .5 * y)).mean() > .5) for x, y in ((wa, oa), (wb, ob))]
    bits = int(np.bitwise_or.reduce(led["how"][pad][body]))
    when = np.bincount(led["when"][pad][body].ravel(), minlength=2)
    facts = dict(days_wet=days, days_open=float(np.median((led["old_open"][pad] if gone else o)[inner])), days_seen=float(np.median(led["seen"][pad][inner])),
                 slope=round(tilt, 1), width=round(fat, 2), elevation=round(float(np.median(dem[pad][body]))), in_shade=bool(hidden), gone=bool(gone), first=blind[0], second=blind[1],
                 tests=[name for bit, name in HOW.items() if bits & bit], best_look=int(np.argmax(when[1:])), touches_ice=bool((led["ice"][pad][ring] >= 2).any()), white=white, ice_around=round(float((led["ice"][pad][ring] / np.maximum(led["seen"][pad][ring], 1)).mean()), 2) if ring.any() else 0.0,
                 colour=[round(float(led[k][pad][inner].mean()) / TINT, 3) for k in ("blue", "green", "red", "nir")],
                 checks={k: round(v, 2) for k, v in checks.items()})
    facts.update(shape_facts(led, dem, pad, body, ring, inner, share))
    geom, off = _outline(body, pad, grid)
    return Candidate("lake", body, conf, size * pix, geom, off, facts, status, why, facts, pad)


def shape_facts(led, dem, pad, body, ring, inner, share) -> dict:
    """More that can be said about a find. The theorist tries out which of these help to tell lakes from shade."""
    z, seen, dim = dem[pad], led["seen"][pad][inner].astype(float), led["dim"][pad][inner].astype(float)
    edge = body & ~ndi.binary_erosion(body)
    opened, wet = led["old_open"][pad][inner].astype(float), led["old_wet"][pad][inner].astype(float)
    r, c = pad[0].stop, pad[1]                                           # the ground to the south, from where the sun comes
    south, res = dem[r:r + 30, c], led.grid.res
    wall = float(np.max((np.percentile(south, 90, axis=1) - np.median(z[body])) / ((np.arange(len(south)) + 7) * res))) if len(south) else 0.0
    return dict(relief=round(float(np.percentile(z[body], 90) - np.percentile(z[body], 10)), 1),          # a lake is level
                bowl=round(float(np.median(z[ring]) - np.median(z[body])), 1) if ring.any() else 0.0,      # and lies lower than its shore
                compact=round(float(4 * np.pi * body.sum() / max(edge.sum(), 1) ** 2), 2), shade=round(float((dim / np.maximum(seen + dim, 1)).mean()), 2),
                kept=round(float((wet / np.maximum(opened, 1)).mean()), 2) if opened.mean() >= 1 else .5,  # water there years ago too
                wall=round(math.degrees(math.atan(wall)), 1), uneven=round(float(share[inner].std()), 2))


def _blocky(mask, grid):
    """The exact pixels: smoothing would shrink a lake of ten pixels."""
    from rasterio import features
    from shapely.geometry import shape
    from shapely.ops import unary_union
    r, c = np.nonzero(mask)
    a, b, x, y = r.min(), r.max() + 1, c.min(), c.max() + 1
    part = mask[a:b, x:y]
    t = Grid(grid.epsg, grid.x0 + x * grid.res, grid.y0 - a * grid.res, grid.res, y - x, b - a).transform
    return unary_union([shape(s) for s, v in features.shapes(part.astype("uint8"), part, transform=t, connectivity=8) if v]).buffer(0)


def always_ice(led: Ledger):
    seen, ice = led["seen"].astype("int16"), led["ice"].astype("int16")
    return (ice >= np.maximum(2, .75 * seen)) & (seen >= 2) & (led["bare"] < 2)


def unseen_places(led: Ledger, dem, need: int, core=None, min_px=8) -> list[Candidate]:
    """Ground that has to be searched but was hardly ever seen. It goes on the list too: a lake could be there."""
    grid, out = led.grid, []
    lab = label((led["must"] == 1) & (led["seen"] < 1), connectivity=2)
    for r in regionprops(lab):
        if r.area < min_px or _off(r, core):
            continue
        at, m = r.slice, r.image
        dim = float(np.median(led["dim"][at][m]))
        facts = dict(elevation=round(float(np.median(dem[at][m]))), days_in_shade=dim)
        why = "always in mountain shade" if dim >= 2 else "always under cloud or outside the pictures"
        out.append(Candidate("unseen", m, 0.0, r.area * grid.res ** 2 / 1e6, _outline(m, at, grid)[0], False, facts, "unseen", why, facts, at))
    return out


def ice_candidates(led: Ledger, slope, dem, p: dict, core=None) -> list[Candidate]:
    """Ice that is there on nearly every day. Snow is not: on at least one of the days the ground was bare."""
    grid, seen, ice = led.grid, led["seen"].astype("int16"), led["ice"].astype("int16")
    always = always_ice(led)
    always = ndi.binary_closing(always, iterations=1)
    ice_body = ndi.binary_opening(always & (slope <= p["ice_slope_max"]), iterations=1)
    pix, out = grid.res ** 2 / 1e6, []
    small = .5 * p["min_glacier_km2"]                                   # half the size is still listed, but not believed at once
    lab = split_ice(ice_body, dem, grid.res, small, links=always)
    for r in regionprops(lab):
        area = r.area * pix
        if area < small or _off(r, core):
            continue
        pad, m = r.slice, r.image
        z, days = dem[pad][m], seen[pad][m]
        wide = 2 * float(ndi.distance_transform_edt(np.pad(m, 1)).max())
        fat = wide / np.sqrt(r.area)
        tilt = float(np.median(slope[pad][m]))
        bare = float((led["bare"][pad][m] > 0).mean())
        checks = {"not ice on every day": float(soft((ice[pad][m] / np.maximum(days, 1)).mean() - .84, .03)), "bare ground on one day, so perhaps old snow": float(1 - .5 * min(1, bare / .35)),
                  "seen on too few days": float(min(1.0, .2 + .16 * np.median(days))), "not checked often enough at the time of least snow": float(min(1.0, .55 + .15 * np.median(led["late"][pad][m]))),
                  "too small to be sure it is not old snow": float(soft(area - .5 * p["min_glacier_km2"], .25 * p["min_glacier_km2"])),
                  "a thin strip": max(float(soft(fat - .20, .05)), float(soft(wide * grid.res - 150, 25))), "a steep face": max(float(soft(p["ice_slope_max"] - 6 - tilt, 2.0)), .55 if area >= .1 else 0.0)}      # steepness alone never strikes off a large body
        conf, status, why = judge(checks, p)
        facts = dict(days_seen=float(np.median(days)), low=round(float(np.percentile(z, 1))), elevation=round(float(np.median(z))), high=round(float(np.percentile(z, 99))),
                     slope=round(tilt, 1), snow_checked=True, checks={k: round(v, 2) for k, v in checks.items()})
        geom, off = _outline(m, pad, grid)
        out.append(Candidate("glacier", m, conf, area, geom, off, facts, status, why, facts, pad))
    # Ice on faces too steep for a glacier is listed too, so that somebody can disagree.
    left = ndi.binary_opening(always & (lab == 0), iterations=2)
    for r in regionprops(label(left, connectivity=1)):
        if r.area * pix < p["min_glacier_km2"] or _off(r, core):
            continue
        at, m = r.slice, r.image
        facts = dict(days_seen=float(np.median(seen[at][m])), elevation=round(float(np.median(dem[at][m]))), slope=round(float(np.median(slope[at][m])), 1))
        out.append(Candidate("glacier", m, .1, r.area * pix, _outline(m, at, grid)[0], False, facts, "rejected", "a steep face", facts, at))
    return out


# -- a test with known answers, in the real pictures ------------------------------------------------------------
COLOURS = {"dark": (.065, .055, .035, .018, .008, .006), "green": (.075, .10, .065, .045, .02, .012), "milky": (.12, .14, .10, .05, .015, .01),
           "bright": (.20, .25, .225, .15, .015, .01), "frozen": (.46, .47, .44, .36, .05, .04)}
SKY = np.array([.30, .24, .19, .15, .10, .08], "float32")               # what is left of the light in the shade


class Planted:
    """Made-up lakes painted into a copy of the pictures, then searched for with the same rules. The share found again says
    how much a search of these pictures misses, square by square. The copy is never used for anything else."""

    def __init__(self, grid: Grid, light: Light, must, seed, count=16):
        rng = np.random.default_rng(seed)
        self.grid, self.lakes, self.slope = grid, [], light.slope.copy()
        ok = (light.slope < 10) & must
        ok[:30], ok[-30:], ok[:, :30], ok[:, -30:] = 0, 0, 0, 0
        spots, used = np.argwhere(ok), np.zeros(grid.shape, bool)
        yy, xx = np.mgrid[-30:31, -30:31]
        for k in range(count * 6):
            if len(self.lakes) == count or not len(spots):
                break
            r, c = spots[rng.integers(len(spots))]
            area, asp, turn = float(np.exp(rng.uniform(math.log(1000), math.log(50000)))), rng.uniform(.5, .95), rng.uniform(0, math.pi)
            u, v = xx * math.cos(turn) + yy * math.sin(turn), (yy * math.cos(turn) - xx * math.sin(turn)) / asp
            m = np.hypot(u, v) * grid.res < math.sqrt(area / math.pi / asp)
            at = (slice(r - 30, r + 31), slice(c - 30, c + 31))
            if used[at].any() or m.sum() < 8:
                continue
            used[at] = True
            high = light.dem[r, c] > 4800
            self.lakes.append(dict(at=at, m=m, soft=ndi.gaussian_filter(m.astype("float32"), .55), colour=str(rng.choice(["dark", "green", "milky", "bright"])),
                                   tone=float(rng.normal(1, .08)), opens=int(rng.integers(120, 165 if high else 135)), closes=int(rng.integers(300 if high else 330, 350)), km2=float(m.sum()) * grid.res ** 2 / 1e6))
            self.slope[at] = np.where(ndi.binary_dilation(m, iterations=1), np.minimum(self.slope[at], 3), self.slope[at])

    def paint(self, chip: Chip, light: Light) -> Chip:
        shade, _ = light.at(chip.sun)
        bands, doy = chip.bands.copy(), chip.when.timetuple().tm_yday
        rng = np.random.default_rng(doy)
        for l in self.lakes:
            colour = np.array(COLOURS[l["colour"] if l["opens"] <= doy <= l["closes"] else "frozen"], "float32")[:, None, None] * l["tone"]
            lit = np.where(shade[l["at"]], SKY[:, None, None], 1.0)
            a = l["soft"] * ~chip.cloud[l["at"]]
            part = bands[(slice(None), *l["at"])]
            bands[(slice(None), *l["at"])] = part * (1 - a) + (colour * lit + rng.normal(0, .004, part.shape)) * a
        return Chip(chip.grid, bands.astype("float32"), chip.valid, chip.cloud, chip.when, chip.scene, chip.provider, chip.gsd, chip.sun)

    def mark(self, led: Ledger, real: Ledger, slope, dem, p, learned: dict | None = None) -> list[dict]:
        """Which planted lakes became candidates, and which were also accepted."""
        found, out = lake_candidates(led, slope, dem, p, learned=learned), []
        for l in self.lakes:
            if (real["wet"][l["at"]][l["m"]] >= 2).mean() > .2:          # there is a real lake here already
                continue
            hits = [f for f in found if f.share_of(l["at"], l["m"]) > .3]
            out.append(dict(km2=round(l["km2"], 5), colour=l["colour"], found=bool(hits), sure=any(h.status == "confirmed" for h in hits),
                            seen=float(np.median(real["seen"][l["at"]][l["m"]]))))
        return out
