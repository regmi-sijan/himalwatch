"""Where does a glacier end, and does that end move?

The area of a whole glacier wobbles with every snowfall high up. Its lower end is where melting shows first, and there a change can
be measured in metres. For every tongue of a glacier:

  * the lowest point of the ice is found, and a line is laid along the middle of the tongue, down through that point and on below it,
  * this line is the ruler. Every pixel of ice gets a number: how many metres down the line it lies,
  * in every picture, the end is the spot below which only a small tip of ice is left. Loose pixels do not change it, and a tongue that
    only gets narrower does not count as shorter.

What lies below the end decides what the number means. On bare ground or in a lake it is the end of the glacier itself. Where the
ice goes on under rubble it is only the end of the clean ice.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import label
from skimage.morphology import h_minima

STEP = 30.0                 # metres between the points of a line
UP, DOWN = 900.0, 700.0     # how far the ruler reaches above and below the lowest ice


@dataclass
class End:
    low: tuple                  # x, y of the lowest ice, map metres
    line: np.ndarray            # points along the middle of the tongue, from above to below
    zero: float                 # metres along the line where the lowest ice lies
    wide: float                 # how wide the tongue is there
    feeds: float                # km2 of ice that flows towards this end
    slope: float                # of the last 500 m
    height: float


def _smooth(points: np.ndarray, times=3) -> np.ndarray:
    p = points.astype(float).copy()
    for _ in range(times):
        q = p.copy()
        q[1:-1] = .25 * p[:-2] + .5 * p[1:-1] + .25 * p[2:]
        p = q
    return p


def _even(points: np.ndarray, step=STEP) -> np.ndarray:
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    keep = np.r_[True, np.diff(d) > 1e-6]
    n = max(2, int(d[-1] / step) + 1)
    at = np.linspace(0, d[-1], n)
    return np.stack([np.interp(at, d[keep], points[keep, k]) for k in (0, 1)], 1)


def _reach(mask: np.ndarray, start: tuple, res: float, most: float) -> np.ndarray:
    """How far every spot of the ice is from the start, walking over ice only."""
    import heapq
    h, w = mask.shape
    far = np.full(mask.shape, np.inf)
    far[start] = 0
    heap = [(0.0, *start)]
    near = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    while heap:
        v, i, j = heapq.heappop(heap)
        if v > far[i, j] or v > most:
            continue
        for a, b, d in near:
            y, x = i + a, j + b
            if 0 <= y < h and 0 <= x < w and mask[y, x] and v + d * res < far[y, x]:
                far[y, x] = v + d * res
                heapq.heappush(heap, (far[y, x], y, x))
    return far


def _middle(points: np.ndarray, mask: np.ndarray, res: float, most=600.0) -> tuple[np.ndarray, np.ndarray]:
    """Moves every point to the middle of the ice, straight across the line. Also returns how wide the ice is there, in metres."""
    p, n = points.copy(), int(most / res)
    d = np.gradient(_smooth(p, 4), axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    wide = np.full(len(p), np.nan)
    on = lambda q: 0 <= q[0] < mask.shape[0] - .5 and 0 <= q[1] < mask.shape[1] - .5 and mask[int(round(q[0])), int(round(q[1]))]
    for k in range(len(p)):
        if not on(p[k]):
            continue
        across, arm = np.array([-d[k, 1], d[k, 0]]), []
        for side in (1, -1):
            m = 0
            while m < n and on(p[k] + side * (m + 1) * across):
                m += 1
            arm.append(m)
        wide[k] = (sum(arm) + 1) * res
        if max(arm) < n:                                                    # on both sides there is an edge
            p[k] += (arm[0] - arm[1]) / 2 * across
    return p, wide


def find_ends(ice: np.ndarray, dem: np.ndarray, grid, any_ice: np.ndarray | None = None, least_km2=.15, most=4) -> list[End]:
    """`ice`: ice of this glacier that is there in most autumns. `any_ice`: that of its neighbours too. Where a glacier only touches
    another one, it does not end."""
    from .detect import _downhill
    res = grid.res
    f = max(1, round(20 / res))
    m = ice[::f, ::f] if f > 1 else ice.copy()
    m = ndi.binary_opening(ndi.binary_closing(np.pad(m, 3), iterations=2)[3:-3, 3:-3], iterations=1)
    z = ndi.gaussian_filter(dem, 45 / res)[::f, ::f]
    r = res * f
    if not m.any():
        return []
    walled = np.where(m, z, z.max() + 500).astype("float64")
    total = m.sum() * r * r / 1e6
    gy, gx = np.gradient(ndi.gaussian_filter(dem, 60 / res)[::f, ::f], r)
    out = []
    lab = _downhill(walled, label(h_minima(walled, 40.0) & m), m)
    # Whether ice goes on below an end. Strips under 100 m wide are snow in gullies and wet gravel, not a glacier.
    on = ndi.binary_opening(ice if any_ice is None else any_ice, np.ones((max(1, int(round(100 / res))),) * 2, bool))
    for k in range(1, lab.max() + 1):
        mine = lab == k
        feeds = mine.sum() * r * r / 1e6
        if feeds < max(least_km2, .04 * total):
            continue
        low = np.unravel_index(np.argmin(np.where(mine, z, np.inf)), z.shape)
        far = _reach(mine, low, r, UP + 200)
        near = np.isfinite(far)
        band = (far[near] / 60).astype(int)
        yy, xx = np.nonzero(near)
        n = np.bincount(band)
        cy, cx = np.bincount(band, yy) / np.maximum(n, 1), np.bincount(band, xx) / np.maximum(n, 1)
        good = [b for b in range(2, len(n)) if n[b] >= 2 and b * 60 <= UP]
        if len(good) < 5:                                                   # a tongue shorter than 400 m has no direction of its own
            continue
        slope = float(np.degrees(np.arctan(np.median(np.hypot(gx, gy)[near & (far < 500)]))))
        up = np.array([(cy[b], cx[b]) for b in reversed(good)])
        for _ in range(3):
            up, across = _middle(_smooth(up, 2), mine, r)
        up = _smooth(up, 4)
        wide = float(np.nanmedian(across[-9:-1])) if np.isfinite(across[-9:-1]).any() else 0.0
        if wide < 150 or slope > 32:                                        # narrower strips are two or three pixels of ice between rubble
            continue
        # On downwards: mostly where the tongue points, turned gently by the slope of the ground.
        head = up[-1] - up[max(0, len(up) - 5)]
        head = head / max(np.hypot(*head), 1e-6)
        ahead = head.copy()
        p, below = up[-1].copy(), []
        for _ in range(int((DOWN + 150) / STEP)):
            i, j = int(np.clip(round(p[0]), 0, z.shape[0] - 1)), int(np.clip(round(p[1]), 0, z.shape[1] - 1))
            g = np.array([-gy[i, j], -gx[i, j]])
            steep = np.hypot(*g)
            if steep > .03:
                turn = head + .35 * min(steep / .2, 1) * g / steep
                turn = turn / np.hypot(*turn)
                if turn @ ahead > .4:                                       # never back on itself: at most 66 degrees off the tongue's own direction
                    head = turn
            p = p + head * STEP / r
            below.append(p.copy())
        path = np.r_[up, np.array(below)]
        x, y = grid.x0 + (path[:, 1] * f + .5 * f) * res, grid.y0 - (path[:, 0] * f + .5 * f) * res
        line = _even(np.stack([x, y], 1))
        soft = max(1.0, .25 * min(wide, 800) / STEP)                        # a wide tongue needs a calm line, or the ruler folds in a bend
        line = _even(np.stack([ndi.gaussian_filter1d(line[:, k], soft, mode="nearest") for k in (0, 1)], 1))
        lx, ly = grid.x0 + (low[1] * f + .5 * f) * res, grid.y0 - (low[0] * f + .5 * f) * res
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        zero = float(s[np.argmin(np.hypot(line[:, 0] - lx, line[:, 1] - ly))])
        rows, cols = ((grid.y0 - line[:, 1]) / res).astype(int), ((line[:, 0] - grid.x0) / res).astype(int)
        inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
        if inside.mean() < .95 or _folds(line, s, zero):
            continue
        below = inside & (s > zero + 90) & (s < zero + 500)
        if on[rows[below], cols[below]].mean() > .25:
            continue
        out.append(End((lx, ly), line, zero, float(min(wide, 800)), round(feeds, 3), round(slope, 1), float(z[low])))
    out.sort(key=lambda e: -e.feeds)
    kept = []
    for e in out:                                                           # two rulers over the same ice: the one of the bigger stream stays
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(e.line, axis=0).T))]
        top = e.line[(s > e.zero - 600) & (s <= e.zero)]
        if not any((cKDTree(o.line).query(top)[0] < .5 * max(o.wide, e.wide)).mean() > .5 for o in kept):
            kept.append(e)
    return kept[:most]


def _folds(line, s, zero, over=400.0) -> bool:
    """Whether the line turns by more than a right angle within 400 m near the end. A ruler cannot be laid through that."""
    n = int(round(over / STEP))
    here = (s[:-n] > zero - 500) & (s[:-n] < zero + 200)
    chord = np.hypot(*(line[n:] - line[:-n]).T) / (n * STEP)
    return bool(here.any() and chord[here].min() < .88)


def ruler(line: np.ndarray, grid) -> tuple[np.ndarray, np.ndarray]:
    """For every pixel: metres along the line, and metres to its side."""
    fine = _even(np.asarray(line, float), 5.0)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(fine, axis=0).T))]
    x = grid.x0 + (np.arange(grid.width) + .5) * grid.res
    y = grid.y0 - (np.arange(grid.height) + .5) * grid.res
    xx, yy = np.meshgrid(x, y)
    d, i = cKDTree(fine).query(np.stack([xx.ravel(), yy.ravel()], 1), distance_upper_bound=600)
    far = ~np.isfinite(d)
    i = np.where(far, 0, i)
    along = np.where(far | (i == 0) | (i == len(s) - 1), np.nan, s[i])
    return along.reshape(xx.shape).astype("float32"), np.where(far, np.inf, d).reshape(xx.shape).astype("float32")


def reach(ice: np.ndarray, seen: np.ndarray, along: np.ndarray, side: np.ndarray, wide: float, res: float) -> dict | None:
    """How far down the line the ice reaches, in metres from the top of the ruler: the spot below which only a tip of ice is left, a tenth
    of the tongue's width squared. A tongue that only gets narrower, a few loose pixels,
    or a frozen stream below the glacier hardly change it. `hidden`: share of the
    ground around the end that cannot be seen."""
    near = np.isfinite(along) & (side <= .75 * wide)
    if near.sum() < 50:
        return None
    thin = max(3, int(round(50 / res)))                                     # a frozen stream below the end is white too, but narrow and long
    broad = ndi.binary_opening(np.pad(ice, thin, mode="edge"), np.ones((thin, thin), bool))[thin:-thin, thin:-thin]
    ice = ice & ndi.binary_dilation(broad, iterations=thin)                 # the ragged edge of the glacier itself stays
    lab = label(ice & near, connectivity=2)
    top = near & (along < np.nanmin(along[near]) + 200)
    keep = np.unique(lab[top & (lab > 0)])
    if not len(keep):
        return None
    body = np.isin(lab, keep)
    down = np.sort(along[body])[::-1]
    tip = int(max(12, .1 * wide ** 2 / res ** 2))
    if len(down) <= 2 * tip:
        return None
    end = float(down[tip - 2:tip + 3].mean())
    zone = near & (side <= .6 * wide) & (abs(along - end) < 200)
    return dict(reach=end, hidden=float((~seen[zone]).mean()) if zone.any() else 1.0, body=body)
