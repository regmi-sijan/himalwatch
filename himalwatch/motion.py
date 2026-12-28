"""Does the ground move? A glacier hidden under rubble looks like rock, but it flows, and its surface is never the same twice.

Two pictures of the same autumn week, taken from the same satellite path but years apart, are laid over each other. Around every
spot, the pattern of the ground in one picture is searched for in the other:

  * found again in the same place: solid ground.
  * found again a little further on: it moved. That gives a speed and a direction.
  * not found again at all: the surface was made anew, by melting, sliding or flooding.

Only pictures from the same path are compared: from another path, steep ground alone shifts by tens of metres
(Chudley et al. 2022, doi:10.5194/tc-16-2629-2022).
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
import numpy as np
from scipy import ndimage as ndi

STEP = 3                                                               # one answer for every 3 x 3 pixels, so every 30 m


def _bin(x):
    h, w = (s // STEP * STEP for s in x.shape)
    return x[:h, :w].reshape(h // STEP, STEP, w // STEP, STEP).mean((1, 3))


@dataclass
class Shift:
    """dx to the east and dy to the north in pixels, how well the pattern was found again there (r), and in the old place (still)."""
    dx: np.ndarray
    dy: np.ndarray
    r: np.ndarray
    still: np.ndarray


def track(a: np.ndarray, b: np.ndarray, reach=6, window=8, detail=None) -> Shift:
    """Where did each spot of picture `a` go in picture `b`? `window` counts steps of 30 m, so 8 looks at 240 x 240 m."""
    def flat(x):                                                       # only the pattern counts, not broad light and shade
        x = np.nan_to_num(np.sqrt(np.clip(x, 0, 1.2)).astype("float32"))
        return x - ndi.uniform_filter(x, 21)
    a, b = flat(a), flat(b)
    mean = lambda x: ndi.uniform_filter(_bin(x), window, mode="nearest")
    ma, va = mean(a), mean(a * a)
    va = np.maximum(va - ma ** 2, 1e-9)
    mb_, vb_ = b, b * b
    n = 2 * reach + 1
    r = np.empty((n, n, *ma.shape), "float32")
    for i in range(n):
        for j in range(n):
            s = (i - reach, j - reach)
            bs = np.roll(b, (-s[0], -s[1]), (0, 1))
            mb, vb = mean(bs), mean(np.roll(vb_, (-s[0], -s[1]), (0, 1)))
            r[i, j] = (mean(a * bs) - ma * mb) / np.sqrt(va * np.maximum(vb - mb ** 2, 1e-9))
    best = r.reshape(n * n, -1).argmax(0)
    i, j = best // n, best % n
    k = np.arange(best.size)
    flat_r = r.reshape(n, n, -1)
    top = flat_r[i, j, k]

    def fine(lo, hi):                                                  # the peak between the pixels, from a parabola
        c = lo - 2 * top + hi
        return np.where(c < -1e-6, np.clip(.5 * (lo - hi) / np.where(c < -1e-6, c, -1), -.5, .5), 0)
    di = np.where((i > 0) & (i < n - 1), fine(flat_r[np.maximum(i - 1, 0), j, k], flat_r[np.minimum(i + 1, n - 1), j, k]), 0)
    dj = np.where((j > 0) & (j < n - 1), fine(flat_r[i, np.maximum(j - 1, 0), k], flat_r[i, np.minimum(j + 1, n - 1), k]), 0)
    shape = ma.shape
    out = Shift((j - reach + dj).reshape(shape).astype("float32"), -(i - reach + di).reshape(shape).astype("float32"),
                top.reshape(shape).astype("float32"), flat_r[reach, reach].reshape(shape).astype("float32"))
    weak = va < 2e-5                                                   # nothing to hold on to: smooth snow, water
    for x in (out.dx, out.dy, out.r, out.still):
        x[weak] = np.nan
    return out


def settle(s: Shift, solid: np.ndarray) -> tuple[Shift, float]:
    """Take out what the whole picture is shifted by, measured on solid ground. Also returns the noise that is left there, in pixels."""
    use = solid & (s.r > .8) & np.isfinite(s.dx)
    if use.sum() < 500:
        return s, float("nan")
    y, x = np.nonzero(use)
    h, w = s.dx.shape
    base = lambda y, x: np.stack([np.ones(len(x)), x / w, y / h, x * y / (w * h), (x / w) ** 2, (y / h) ** 2], 1)
    out = []
    for d in (s.dx, s.dy):
        v, keep = d[use], np.ones(len(y), bool)
        for _ in range(4):                                              # moving ground that slipped in is thrown out again
            c, *_ = np.linalg.lstsq(base(y[keep], x[keep]), v[keep], rcond=None)
            left = v - base(y, x) @ c
            keep = abs(left) < 3 * max(1.483 * np.median(abs(left)), .03)
        yy, xx = np.mgrid[0:h, 0:w]
        out.append(d - (base(yy.ravel(), xx.ravel()) @ c).reshape(h, w).astype("float32"))
    rest = np.hypot(out[0][use], out[1][use])
    return Shift(out[0], out[1], s.r, s.still), float(np.median(rest))


def path_of(day: date) -> int:
    """Sentinel-2 comes back on the same path every five days, so the path is the day number divided by five, remainder."""
    return day.toordinal() % 5


def pairs(looks: list, most=4) -> list[tuple[str, str]]:
    """Which days to compare: same path, same time of year (31 days at most), four years or more apart, least snow first."""
    days = [(date.fromisoformat(x[1]), x[5]) for x in looks if x[1][5:7] in ("10", "11", "12") and x[4] >= .97]
    out = []
    for path in range(5):
        here = sorted((d for d in set(days) if path_of(d[0]) == path), key=lambda d: d[1])
        if not here:
            continue
        first = min(d.year for d, _ in here)
        early, late = [d for d in here if d[0].year <= first + 2][:3], [d for d in here if d[0].year >= first + 4][:3]
        options = sorted((a[1] + b[1], a[0], b[0]) for a in early for b in late if b[0].year - a[0].year >= 4 and abs((a[0].replace(year=2000) - b[0].replace(year=2000)).days) <= 31)
        used, n = {}, 0
        for _, a, b in options:
            if used.get(a, 0) < 2 and used.get(b, 0) < 2 and n < most:
                out.append((a.isoformat(), b.isoformat()))
                used[a], used[b], n = used.get(a, 0) + 1, used.get(b, 0) + 1, n + 1
    return out


def eras(looks: list, most=3) -> tuple[list, list]:
    """Pairs for the first and for the second half of the years, three or more years apart, to see whether the ice became slower."""
    days = sorted({(date.fromisoformat(x[1]), x[5]) for x in looks if x[1][5:7] in ("10", "11", "12") and x[4] >= .97})
    if not days:
        return [], []
    middle = (days[0][0].year + days[-1][0].year) / 2
    out = []
    for early in (True, False):
        options = []
        for a, sa in days:
            for b, sb in days:
                if (b.year - a.year >= 3 and path_of(a) == path_of(b) and abs((a.replace(year=2000) - b.replace(year=2000)).days) <= 31
                        and (b.year <= middle + .5 if early else a.year >= middle)):
                    options.append((sa + sb, a, b))
        used, got = {}, []
        for _, a, b in sorted(options):
            if used.get(a, 0) < 2 and used.get(b, 0) < 2 and len(got) < most:
                got.append((a.isoformat(), b.isoformat()))
                used[a], used[b] = used.get(a, 0) + 1, used.get(b, 0) + 1
        out.append(got)
    return out[0], out[1]


def measure(red, days: list[tuple[str, str]], solid: np.ndarray, workers=2) -> dict:
    """`red(day)` gives the red band of a day. Returns speeds in metres a year and the pattern match, one layer for each pair."""
    from concurrent.futures import ThreadPoolExecutor
    pics = {d: red(d) for d in {d for p in days for d in p}}
    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(lambda p: track(pics[p[0]], pics[p[1]]), days))
    out = dict(vx=[], vy=[], r=[], still=[], noise=[])
    for (a, b), s in zip(days, got):
        s, noise = settle(s, solid)
        per_year = 10 / ((date.fromisoformat(b) - date.fromisoformat(a)).days / 365.25)
        for k, v in (("vx", s.dx * per_year), ("vy", s.dy * per_year), ("r", s.r), ("still", s.still)):
            out[k].append(v)
        out["noise"].append(noise * per_year)
    return {k: np.stack(v) if k != "noise" else np.array(v) for k, v in out.items()}
