"""Seeing: turn a picture plus terrain into water, ice and separate objects."""
from __future__ import annotations
from dataclasses import dataclass
import heapq
import math
import numpy as np
from rasterio import features as rfeat
from scipy import ndimage as ndi
from shapely.geometry import shape
from shapely.ops import unary_union
from skimage.measure import label, regionprops
from skimage.morphology import h_minima
from .geo import cast_shadow, slope_deg
from .sources.base import Chip

OTHER, WATER, ICE = 0, 1, 2


def ratio(a, b):
    return ((a - b) / np.maximum(np.abs(a + b), 1e-3)).clip(-1, 1).astype("float32")


def ndwi(c: Chip):
    return ratio(c.band("green"), c.band("nir"))


def ndsi(c: Chip):
    return ratio(c.band("green"), c.band("swir16"))


@dataclass
class Terrain:
    dem: np.ndarray
    slope: np.ndarray
    shade: np.ndarray       # True where a mountain blocks the sun at the moment of the picture

    @staticmethod
    def of(chip: Chip, dem: np.ndarray, slope=None) -> "Terrain":
        sun = chip.sun or (150.0, 40.0)
        return Terrain(dem, slope_deg(dem, chip.grid.res) if slope is None else slope,
                       cast_shadow(dem, chip.grid.res, *sun))


def soft(x, width):
    return 1 / (1 + np.exp(-np.clip(x / width, -30, 30)))


def rule_probabilities(chip: Chip, ter: Terrain, p: dict) -> np.ndarray:
    """The transparent baseline: published band-ratio rules with soft edges. Returns (3, H, W)."""
    wet, snowy, nir, swir = ndwi(chip), ndsi(chip), chip.band("nir"), chip.band("swir16")
    # Milky lakes such as Imja are bright, but so is ice in half shade. The brighter a pixel, the more water-like its colour must be.
    need = p["ndwi_min"] + 1.5 * np.maximum(nir - .10, 0)
    water = (soft(wet - need, .035) * soft(p["water_nir_max"] - nir, .02)
             * soft(p["water_swir_max"] - swir, .010) * soft(2 * p["water_slope_max"] - ter.slope, 3))
    ice = (soft(snowy - p["ndsi_min"], .05) * soft(nir - p["ice_nir_min"], .02)
           * soft(p["ice_slope_max"] - ter.slope, 2.5))         # steep faces hold snow, not glaciers
    ice = np.minimum(ice, 1 - water)
    return np.stack([1 - np.maximum(water, ice), water, ice]).astype("float32")


def black_water(chip: Chip, ter: Terrain, p: dict) -> np.ndarray:
    """A deep clear lake between fields of snow can be black: every colour near zero, and then a ratio of two colours says nothing.
    Ground is never that dark in sunlight, but it is under a cloud's shadow, so this only counts where a lake is already known."""
    return (chip.bands[:4].max(0) < .045) & (chip.band("swir16") < .045) & (ter.slope < p["water_slope_max"]) & ~ter.shade


def muddy_water(chip: Chip, ter: Terrain, p: dict) -> np.ndarray:
    """Meltwater full of silt is brown and bright, so the water index misses it and the snow index calls it ice. But ice and snow are
    never clearly redder than blue, and wet or dry ground is bright in short-wave infrared, where even muddy water stays black."""
    b, g, r, n, s, _ = chip.bands
    return (r > 1.15 * b) & (r > .95 * g) & (r < .40) & (n < .9 * r) & (s < .06) & (ndsi(chip) > .3) & (ter.slope < p["water_slope_max"]) & ~ter.shade


def mirror(chip: Chip) -> np.ndarray:
    """Water that mirrors a high sun: equally bright in every colour, also in short-wave infrared, where water is otherwise black, ice
    is dark and rock is brightest. Thin cloud looks the same; in both cases the lake itself cannot be seen."""
    b, n, s = chip.band("blue"), chip.band("nir"), chip.band("swir16")
    return (b > .08) & (b > .95 * n) & (s > .45 * b) & (s < 1.25 * b) & (ndsi(chip) < .3)


def water_under_glare(chip: Chip, ter: Terrain, p: dict) -> np.ndarray:
    """From May to August a lake can mirror part of the sun, which adds the same brightness to every colour. Water itself is black in
    short-wave infrared, so what is seen there is the glare; without it the lake's own colour appears. Rock is brightest there, so
    nothing of it is left. Bare ice between stones can pass, so this too only counts where a lake is already known."""
    if (chip.sun or (0, 0))[1] < 55:
        return np.zeros(chip.grid.shape, bool)
    s = chip.band("swir16")
    g, n = chip.band("green") - s, chip.band("nir") - s
    return (s > .04) & (g > .04) & (chip.band("blue") > s) & (g - n > .2 * np.maximum(g + n, .02)) & (ter.slope < p["water_slope_max"]) & ~ter.shade


def dirty_ice(chip: Chip, ter: Terrain, wet: np.ndarray) -> np.ndarray:
    """The lowest ice of a glacier is dark and dirty in late summer, and the rules for clean ice miss it. Ice still swallows short-wave
    infrared light, rubble and rock do not: at the ends of four glaciers red was 1.3 to 2.5 times the short-wave infrared on dirty ice, and
    below 1.1 on 95 of 100 spots of bare ground."""
    red, swir = chip.band("red"), np.maximum(chip.band("swir16"), .003)
    return (red > 1.4 * swir) & (swir < .17) & (red > .04) & ~wet & (ter.slope < 40)


def feature_stack(chip: Chip, ter: Terrain) -> np.ndarray:
    """Inputs of the learning models, (H, W, 14)."""
    w, s = ndwi(chip), ndsi(chip)
    nir = chip.band("nir")
    m = ndi.uniform_filter(nir, 5)
    sd = np.sqrt(np.maximum(ndi.uniform_filter(nir * nir, 5) - m * m, 0))
    return np.stack([*chip.bands, w, s, ratio(nir, chip.band("red")), ndi.uniform_filter(w, 5), sd,
                     chip.bands[:4].mean(0), ter.slope / 45, ter.shade], -1).astype("float32")


# -- objects ---------------------------------------------------------------------------------------------------
@dataclass
class Found:
    kind: str
    mask: np.ndarray
    confidence: float
    area_km2: float
    geom: object                 # shapely polygon in the grid's own map projection
    touches_edge: bool
    facts: dict


def to_polygon(mask, grid):
    polys = [shape(s) for s, v in rfeat.shapes(mask.astype("uint8"), mask, transform=grid.transform) if v]
    return unary_union(polys).simplify(grid.res * .7).buffer(0)


def find_lakes(chip: Chip, ter: Terrain, prob: np.ndarray, p: dict) -> list[Found]:
    grid, clear = chip.grid, chip.clear
    core = (prob[WATER] > .5) & clear
    lab = label(ndi.binary_fill_holes(core), connectivity=1)
    wet, pix, out = ndwi(chip), grid.res ** 2 / 1e6, []
    ice = (prob[ICE] > .5)
    for r in regionprops(lab):
        area = r.area * pix
        if area < p["min_lake_km2"]:
            continue
        pad = tuple(slice(max(s.start - 6, 0), s.stop + 6) for s in r.slice)
        m = lab[pad] == r.label
        if np.percentile(wet[pad][m], 80) < p["ndwi_seed"]:
            continue
        ring = ndi.binary_dilation(m, iterations=4) & ~ndi.binary_dilation(m, iterations=1)
        contrast = float(np.median(wet[pad][m]) - np.median(wet[pad][ring])) if ring.any() else 0.0
        shade, slope = float(ter.shade[pad][m].mean()), float(np.median(ter.slope[pad][m]))
        fat = 2 * float(ndi.distance_transform_edt(np.pad(m, 1)).max()) / np.sqrt(r.area)   # rivers are thin
        conf = (float(prob[WATER][pad][m].mean()) * (1 - .65 * shade) * soft(p["water_slope_max"] - slope, 2.0)
                * soft(contrast - .10, .05) * soft(fat - .22, .04) * (.72 + .28 * min(1, area / .01)))
        full = np.zeros(grid.shape, bool)
        full[pad] = m
        out.append(Found("lake", full, float(conf), area, to_polygon(full, grid), _edge(full, clear), dict(
            shade=round(shade, 3), slope=round(slope, 1), contrast=round(contrast, 3), width=round(fat, 2),
            touches_ice=bool((ndi.binary_dilation(m, iterations=6) & ice[pad]).any()),
            elevation=round(float(np.median(ter.dem[pad][m]))))))
    return out


def split_ice(mask: np.ndarray, dem: np.ndarray, res: float, min_km2: float, links: np.ndarray | None = None) -> np.ndarray:
    """Divide joined-up ice into separate glaciers along the ridges between them.

    `links`: steep ice that is not part of a glacier's outline but over which it flows, such as an icefall. Without it, the
    ice above every icefall would count as a glacier of its own."""
    f = max(1, round(30 / res))
    d = ndi.gaussian_filter(dem, 90 / res)[::f, ::f]
    h, w = d.shape

    def coarse(x):                                                       # a block counts if any of its pixels does
        return np.pad(x, ((0, h * f - x.shape[0]), (0, w * f - x.shape[1]))).reshape(h, f, w, f).any((1, 3))
    m = coarse(mask)
    if not m.any():
        return np.zeros(mask.shape, int)
    full = m | coarse(links) if links is not None else m
    holes = label(~full, connectivity=1)                                 # rock islands: the ice flows around them
    full |= (np.bincount(holes.ravel()) * (res * f) ** 2 < .1e6)[holes]
    walled = np.where(full, d, d.max() + 500).astype("float64")
    # The low point of each ice tongue starts one glacier; dips shallower than 40 m do not count.
    lab = _downhill(walled, label(h_minima(walled, 40.0) & full), full)
    lab = _keep_ridges(lab, d, res * f)
    # A basin smaller than 0.1 km2 is a dent in a larger glacier, unless the ice there stands alone.
    need = max(.1e6, min_km2 * 1e6) / (res * f) ** 2
    small = (np.bincount(lab[m], minlength=lab.max() + 1)[lab] < need) | (lab == 0)      # 0: ice whose low point lies outside it
    piece = label(full, connectivity=1)
    alone = full & (np.bincount(piece[full & ~small], minlength=piece.max() + 1) == 0)[piece]
    lab[small] = 0
    lab[alone] = piece[alone] + lab.max() + 1
    lab = _downhill(walled, lab, full)
    big = np.kron(lab, np.ones((f, f), lab.dtype))[:mask.shape[0], :mask.shape[1]]
    return big * mask


def _downhill(z, marks, mask):
    """Every spot belongs to the mark that the steepest way down leads to; a dip is left over its lowest rim.

    An ordinary flood fill is not enough: where a glacier ends in two lobes, it cuts the whole glacier in two along the
    rows or columns of the grid."""
    h, w = z.shape
    p = w + 2
    pad = np.full((h + 2, p), np.inf)
    pad[1:-1, 1:-1] = np.where(mask, z, np.inf)
    lab = np.zeros((h + 2, p), int)
    lab[1:-1, 1:-1] = np.where(mask, marks, 0)
    z, lab = pad.ravel().tolist(), lab.ravel().tolist()
    near = ((-1, 1.0), (1, 1.0), (-p, 1.0), (p, 1.0), (-p - 1, 1.414), (-p + 1, 1.414), (p - 1, 1.414), (p + 1, 1.414))
    level, done, heap = [math.inf] * len(z), bytearray(len(z)), []
    for k, v in enumerate(lab):
        if v:
            level[k] = z[k]
            heap.append((z[k], k))
    heapq.heapify(heap)
    while heap:
        v, k = heapq.heappop(heap)
        if done[k]:
            continue
        if not lab[k]:
            best, down = -1.0, k
            for o, far in near:
                if done[k + o] and (v - level[k + o]) / far > best:
                    best, down = (v - level[k + o]) / far, k + o
            lab[k] = lab[down]
        done[k] = 1
        for o, _ in near:
            n = k + o
            if not done[n] and z[n] < math.inf and max(z[n], v) < level[n]:
                level[n] = max(z[n], v)
                heapq.heappush(heap, (level[n], n))
    return np.array(lab).reshape(h + 2, p)[1:-1, 1:-1]


def _keep_ridges(lab, d, res, apart=0.8):
    """Join neighbours again where the line between them does not run along a ridge. On a ridge the ground falls away to both
    sides; where a line runs down the middle of a glacier, both sides slope the same way.

    `apart`: how far the two downhill directions, 150 m to each side, have to point away from each other (2 is the most)."""
    gy, gx = np.gradient(d)
    steep = np.hypot(gx, gy) + 1e-6
    k5 = max(1, round(150 / res))
    fall_x, fall_y = np.zeros(d.shape), np.zeros(d.shape)
    if min(d.shape) > 2 * k5 + 1:
        fall_x[:, k5:-k5 - 1] = (-gx / steep)[:, 2 * k5 + 1:] - (-gx / steep)[:, :-2 * k5 - 1]
        fall_y[k5:-k5 - 1] = (-gy / steep)[2 * k5 + 1:] - (-gy / steep)[:-2 * k5 - 1]
    pairs: dict[tuple[int, int], list[float]] = {}
    for a, b, fall in ((lab[:, :-1], lab[:, 1:], fall_x[:, :-1]), (lab[:-1], lab[1:], fall_y[:-1])):
        k = (a != b) & (a > 0) & (b > 0)
        lo, hi, z = np.minimum(a[k], b[k]), np.maximum(a[k], b[k]), fall[k]
        key, where = np.unique(np.stack([lo, hi], 1), axis=0, return_inverse=True) if k.any() else (np.zeros((0, 2), int), np.zeros(0, int))
        total, count = np.bincount(where.ravel(), z, len(key)), np.bincount(where.ravel(), minlength=len(key))
        for (i, j), t, n in zip(key.tolist(), total, count):
            got = pairs.setdefault((i, j), [0.0, 0])
            got[0], got[1] = got[0] + t, got[1] + n
    home, near = list(range(lab.max() + 1)), {}
    for (i, j), v in pairs.items():
        near.setdefault(i, {})[j] = near.setdefault(j, {})[i] = v
    heap = [(v[0] / v[1], i, j, v[1]) for (i, j), v in pairs.items()]
    heapq.heapify(heap)
    while heap:
        mean, i, j, n = heapq.heappop(heap)
        if mean >= apart:
            break
        v = near.get(i, {}).get(j)
        if v is None or v[1] != n or abs(v[0] / v[1] - mean) > 1e-9:       # an older state of this pair
            continue
        home[j] = i                                                      # j joins i, and its borders become i's borders
        for k, u in near.pop(j).items():
            near[k].pop(j, None)
            if k == i:
                continue
            old = near[i].get(k)
            new = [u[0] + old[0], u[1] + old[1]] if old else u
            near[i][k] = near[k][i] = new
            heapq.heappush(heap, (new[0] / new[1], min(i, k), max(i, k), new[1]))

    def root(x):
        while home[x] != x:
            x = home[x]
        return x
    return np.array([root(x) for x in range(len(home))])[lab]


def find_glaciers(chip: Chip, ter: Terrain, prob: np.ndarray, p: dict, also: np.ndarray | None = None) -> list[Found]:
    """`also`: ice seen on a second date. Snow that came and went between the two dates is dropped."""
    grid = chip.grid
    core = (prob[ICE] > .5) & chip.clear
    if also is not None:
        core &= also
    core = ndi.binary_opening(ndi.binary_closing(core, iterations=1), iterations=2)
    pix, out = grid.res ** 2 / 1e6, []
    lab = split_ice(core, ter.dem, grid.res, p["min_glacier_km2"])
    for r in regionprops(lab):
        area = r.area * pix
        if area < p["min_glacier_km2"]:
            continue
        full = np.zeros(grid.shape, bool)
        full[r.slice] = r.image
        z = ter.dem[full]
        fat = 2 * float(ndi.distance_transform_edt(np.pad(r.image, 1)).max()) / np.sqrt(r.area)
        conf = float(prob[ICE][full].mean()) * soft(area - .5 * p["min_glacier_km2"], .02) * soft(fat - .22, .05)
        conf *= soft(p["ice_slope_max"] - 6 - float(np.median(ter.slope[full])), 2)
        if also is None:
            conf *= .75
        out.append(Found("glacier", full, float(conf), area, to_polygon(full, grid), _edge(full, chip.valid), dict(
            low=round(float(np.percentile(z, 1))), elevation=round(float(np.median(z))),
            high=round(float(np.percentile(z, 99))), slope=round(float(np.median(ter.slope[full])), 1),
            snow_checked=also is not None)))
    return out


def _edge(mask, seen) -> bool:
    """Does the object run off the picture, or into cloud for a good part of its outline?"""
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return True
    rim = ndi.binary_dilation(mask) & ~mask
    return bool((rim & ~seen).sum() > .25 * rim.sum())
