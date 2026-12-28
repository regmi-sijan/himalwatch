"""Glacier ice hidden under rubble.

In a single picture it cannot be told from a gravel slope. Over years it can: melting and flowing remake its surface, while
moraines, meadows and valley floors stay the same to the pixel. So a hidden glacier part is ground that

  * was made anew within a few years (motion.py),
  * is gentle, less than 24 degrees (Smith et al. 2015, doi:10.5194/tc-9-1747-2015),
  * lies much lower than the ground around it, as valley glaciers do (on open slopes old snow patches change the surface too),
  * carries no plants, and
  * hangs on to clean ice further up.

Smith et al. also ask for 5 m of movement a year. Most of Nepal's glaciers are slower than that, so here movement counts in favour
of a find, but a find does not need it. All arrays have pixels of 30 m.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from .geo import slope_deg

RULE = dict(still=.60, still_edge=.72, slope=24.0, slope_edge=26.0, plants=.13, plants_edge=.15, valley=-30.0, near_ice=300.0, min_km2=.03)
PX = 30.0


def together(vx, vy, r, still) -> dict:
    """One answer from several picture pairs. Fresh snow or haze can hide the pattern in one pair, so solid ground only has to
    be found again once. Movement has to agree between the pairs."""
    ok = (r > .55) & np.isfinite(vx)
    x, y = np.where(ok, vx, np.nan), np.where(ok, vy, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mx, my = np.nanmedian(x, 0), np.nanmedian(y, 0)
            off = np.nanmedian(np.hypot(x - mx, y - my), 0)
            s = np.nanmax(np.where(np.isfinite(still), still, np.nan), 0)
    return dict(vx=mx, vy=my, speed=np.hypot(mx, my), off=off, pairs=ok.sum(0), still=s)


def ground(dem30) -> dict:
    """Slope over 90 m, how high a spot lies above the ground 1.2 km around it, and the direction down."""
    soft = ndi.gaussian_filter(dem30, 3)
    gy, gx = np.gradient(ndi.gaussian_filter(dem30, 4), PX)
    n = np.hypot(gx, gy) + 1e-6
    return dict(slope=slope_deg(soft, PX), above=dem30 - ndi.uniform_filter(dem30, 81), down_x=-gx / n, down_y=gy / n)


def flowing(m: dict, g: dict) -> np.ndarray:
    """Moves downhill, faster than 1.2 m a year, and the pairs agree on it."""
    down = m["vx"] * g["down_x"] + m["vy"] * g["down_y"]
    with np.errstate(invalid="ignore"):
        return (m["pairs"] >= 2) & (m["off"] < .6 * m["speed"] + .3) & (m["speed"] > 1.2) & (down > .5 * m["speed"])


def decide(f: dict, km2: float, rule: dict = RULE) -> tuple[str, str]:
    """Valley position, bare rubble and a gentle slope count together, so that no single number decides. Set by eye on the Langtang region."""
    valley = f["below"] / 160 + .5 * (1 - f["plants"] / .05) + .5 * (1 - f["slope"] / 15)
    if f["to_ice"] > 4 * rule["near_ice"] or f["below"] < 60:
        return "rejected", "far from any clean ice" if f["below"] >= 60 else "on an open slope: probably old snow patches"
    why = ("far from any clean ice" if f["to_ice"] > rule["near_ice"] else "small" if km2 < .1 else "narrow" if f["wide"] < 150
           else "not clearly in a valley: perhaps old snow patches" if valley < 1.3 and not (f["flowing"] >= .2 and f["below"] >= 100)
           else "only part of its surface changed" if f["remade"] < .55 and f["flowing"] < .2 else "")
    return "unsure" if why else "confirmed", why


def rubble_bodies(m: dict, g: dict, ice, bare, plants, must, dem30, rule: dict = RULE) -> list[dict]:
    """`ice`: there on every day. `bare`: share of the days on which rock was seen. Returns masks with what speaks for each."""
    still = ndi.median_filter(np.nan_to_num(m["still"], nan=1.0), 3)                  # nothing to compare: counts as solid
    flow = flowing(m, g)
    plants = np.nan_to_num(plants, nan=1.0)
    free = ~ice & must & (g["slope"] < rule["slope_edge"]) & (g["above"] < .7 * rule["valley"]) & (plants < rule["plants_edge"]) & (bare > .15)
    seed = free & (g["slope"] < rule["slope"]) & (g["above"] < rule["valley"]) & (plants < rule["plants"]) & ((still < rule["still"]) | (flow & (still < rule["still_edge"])))
    seed = ndi.binary_opening(seed, iterations=1)
    # From the seeds outwards over ground that is a little less certain, but never across solid ground.
    body = ndi.binary_propagation(seed, mask=free & ndi.binary_dilation(seed, iterations=3) & ((still < rule["still_edge"]) | flow))
    body = ndi.binary_opening(ndi.binary_closing(np.pad(body, 4), iterations=2)[4:-4, 4:-4] & ~ice, iterations=1)
    lab = label(body, connectivity=1)
    far, at = ndi.distance_transform_edt(~ice, return_indices=True) if ice.any() else (np.full(ice.shape, 1e9), None)
    out = []
    for r in regionprops(lab):
        km2 = r.area * PX * PX / 1e6
        if km2 < rule["min_km2"]:
            continue
        a, mask = r.slice, r.image
        near = float(far[a][mask].min()) * PX
        share = float((still[a][mask] < rule["still"]).mean())
        wide = 2 * float(ndi.distance_transform_edt(np.pad(mask, 1)).max()) * PX
        facts = dict(remade=round(share, 2), same=round(float(np.median(still[a][mask])), 2), flowing=round(float(flow[a][mask].mean()), 2),
                     speed=round(float(np.nanmedian(np.where(flow[a] & mask, m["speed"][a], np.nan))), 1) if (flow[a] & mask).any() else None,
                     to_ice=round(near), wide=round(wide), below=round(-float(np.median(g["above"][a][mask]))), plants=round(float(plants[a][mask].mean()), 3), slope=round(float(np.median(g["slope"][a][mask])), 1), elevation=round(float(np.median(dem30[a][mask]))),
                     low=round(float(np.percentile(dem30[a][mask], 1))), high=round(float(np.percentile(dem30[a][mask], 99))), days_bare=round(float(bare[a][mask].mean()), 2))
        status, why = decide(facts, km2, rule)
        share = facts["remade"]
        out.append(dict(at=a, mask=ndi.binary_fill_holes(mask), km2=km2, status=status, reason=why, facts=facts, confidence=round(min(1.0, share * min(1, km2 / .1 + .3) * (1 if near <= rule["near_ice"] else .4)), 2)))
    return out


def _patches(v, solid, size: int) -> float:
    """How wrong the median speed of a patch of this many cells can be: on solid ground it should be nought."""
    n = max(3, int(round(size ** .5)))
    h, w = (s // n * n for s in v.shape)
    cut = lambda a: a[:h, :w].reshape(h // n, n, w // n, n).swapaxes(1, 2).reshape(-1, n * n)
    ok = cut(solid & np.isfinite(v))
    use = ok.mean(1) > .5
    if use.sum() < 8:
        return float("nan")
    m = np.nanmedian(np.where(ok[use], cut(v)[use], np.nan), 1)
    return float(np.sqrt(np.mean(np.clip(m, *np.percentile(m, (2, 98))) ** 2)))


def pace(z, mask) -> dict | None:
    """How fast the ice under this rubble flows, in metres a year, how much of it flows at all, and whether it got slower.

    Speed is measured along the way a spot flows, so that noise, which points anywhere, does not add up. The error is what the same
    measurement gives on solid ground, on patches of the same size. For "slower" or "faster" the first half of the years is compared
    with the second. With pictures of 10 m and only three years in each half the error is 2 to 6 m a year, as large as the speed itself,
    so the answer is mostly "unclear" for now. It gets sharper with every year. Three errors are asked for, because there are many glaciers."""
    if "solid" not in z:
        return None
    f = lambda k: np.asarray(z[k], "float32")
    vx, vy, solid = f("vx"), f("vy"), np.asarray(z["solid"], bool)
    speed = np.hypot(vx, vy)
    with np.errstate(invalid="ignore"):
        seen = mask & np.isfinite(speed) & (f("pairs") >= 2)
        move = seen & (speed > 1.2) & (f("off") < .6 * speed + .3)
    cells = int(move.sum())
    if seen.sum() < 12:
        return None
    out = dict(flows=float(cells / seen.sum()), seen=float(seen.sum() / mask.sum()))
    error = lambda k, n: float(np.hypot(_patches(f(k + "vx"), solid, n), _patches(f(k + "vy"), solid, n)) / 2 ** .5)
    if cells >= 12:
        out.update(speed=float(np.median(speed[move])), speed_error=2 * error("", cells))
    if cells >= 12 and "early_vx" in z and "late_vx" in z:
        with np.errstate(invalid="ignore"):
            use = move & np.isfinite(f("early_vx")) & np.isfinite(f("late_vx")) & (f("early_pairs") >= 2) & (f("late_pairs") >= 2)
        n = int(use.sum())
        if n >= 12:
            ux, uy = vx / np.maximum(speed, .1), vy / np.maximum(speed, .1)
            for k in ("early", "late"):
                out[k] = float(np.median((f(k + "_vx") * ux + f(k + "_vy") * uy)[use]))
                out[k + "_days"] = [str(d) for d in z[k + "_days"]]
            a, b = error("early_", n), error("late_", n)
            change, limit = out["late"] - out["early"], 3 * float(np.hypot(a, b))
            sure = np.isfinite(limit) and abs(change) > max(limit, .15 * out["early"]) and out["early"] > 2 * a and out["late"] > -b
            out.update(change=change, error=limit, pace=("slower" if change < 0 else "faster") if sure else "about the same" if limit < .3 * out["early"] else "unclear")
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in out.items() if v == v}
