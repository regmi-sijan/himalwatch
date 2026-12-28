"""Map grids, sun position, terrain and picture frames."""
from __future__ import annotations
import json
import math
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import numpy as np
import shapely
from affine import Affine
from pyproj import Transformer
from scipy import ndimage as ndi
from shapely.geometry import shape, box


@lru_cache(maxsize=32)
def _tf(a: int, b: int) -> Transformer:
    return Transformer.from_crs(a, b, always_xy=True)


def project(geom, a: int, b: int):
    if a == b:
        return geom
    return shapely.transform(geom, lambda xy: np.column_stack(_tf(a, b).transform(xy[:, 0], xy[:, 1])))


def utm_epsg(lon: float) -> int:
    return 32600 + int((lon + 180) // 6) + 1


@dataclass(frozen=True)
class Grid:
    """A fixed rectangle of pixels on the ground. The same Grid always gives the same picture area."""
    epsg: int
    x0: float   # left edge
    y0: float   # top edge
    res: float
    width: int
    height: int

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0, self.x0, 0, -self.res, self.y0)

    @property
    def shape(self):
        return self.height, self.width

    @property
    def bounds(self):
        return self.x0, self.y0 - self.height * self.res, self.x0 + self.width * self.res, self.y0

    def lonlat_box(self):
        x = np.linspace(self.bounds[0], self.bounds[2], 9)
        y = np.linspace(self.bounds[1], self.bounds[3], 9)
        xs = np.r_[x, x, np.full(9, x[0]), np.full(9, x[-1])]
        ys = np.r_[np.full(9, y[0]), np.full(9, y[-1]), y, y]
        lon, lat = _tf(self.epsg, 4326).transform(xs, ys)
        return float(min(lon)), float(min(lat)), float(max(lon)), float(max(lat))

    def coarser(self, res: float) -> "Grid":
        f = res / self.res
        return Grid(self.epsg, self.x0, self.y0, res, math.ceil(self.width / f), math.ceil(self.height / f))

    @staticmethod
    def around(bounds, epsg: int, res: float, factor=1.0, min_side=0.0, max_side=float("inf")) -> "Grid":
        """A grid centred on `bounds`, `factor` times as wide and as tall, snapped to whole pixels."""
        x1, y1, x2, y2 = bounds
        w = min(max((x2 - x1) * factor, min_side), max(max_side, x2 - x1))
        h = min(max((y2 - y1) * factor, min_side), max(max_side, y2 - y1))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        left, right = math.floor((cx - w / 2) / res) * res, math.ceil((cx + w / 2) / res) * res
        bottom, top = math.floor((cy - h / 2) / res) * res, math.ceil((cy + h / 2) / res) * res
        return Grid(epsg, left, top, res, round((right - left) / res), round((top - bottom) / res))


def load_region(boundary: str, buffer_km: float = 0.0):
    if boundary == "builtin":
        from .borders import nepal
        geom = nepal()
    else:
        data = json.loads(Path(boundary).expanduser().read_text())
        feats = data["features"] if data["type"] == "FeatureCollection" else [data]
        from shapely.ops import unary_union
        geom = unary_union([shape(f["geometry"]) for f in feats])
    return project(project(geom, 4326, 32645).buffer(buffer_km * 1000), 32645, 4326) if buffer_km else geom


def tiles_over(region, size: float):
    """Square map tiles that together cover `region` (lon/lat), each in its own UTM zone."""
    from shapely.prepared import prep
    minlon, _, maxlon, _ = region.bounds
    for zone_epsg in range(utm_epsg(minlon), utm_epsg(maxlon - 1e-9) + 1):
        west = (zone_epsg - 32600 - 1) * 6 - 180
        part = region.intersection(box(west, -80, west + 6, 84))
        if part.is_empty:
            continue
        part = project(part, 4326, zone_epsg)
        inside, (x1, y1, x2, y2) = prep(part), part.bounds
        for ix in range(math.floor(x1 / size), math.ceil(x2 / size)):
            for iy in range(math.floor(y1 / size), math.ceil(y2 / size)):
                if inside.intersects(box(ix * size, iy * size, (ix + 1) * size, (iy + 1) * size)):
                    yield f"T{zone_epsg - 32600}-{ix}-{iy}", zone_epsg, ix * size, (iy + 1) * size


def sun_position(when: datetime, lon: float, lat: float):
    """Sun azimuth and elevation in degrees (good to a fraction of a degree)."""
    n = when.timetuple().tm_yday + (when.hour + when.minute / 60) / 24
    g = 2 * math.pi * (n - 1) / 365.0
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g))
    eot = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    ha = math.radians((when.hour * 60 + when.minute + eot + 4 * lon) / 4 - 180)
    phi = math.radians(lat)
    sin_el = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(ha)
    el = math.asin(sin_el)
    az = math.atan2(-math.sin(ha), math.tan(decl) * math.cos(phi) - math.sin(phi) * math.cos(ha))
    return math.degrees(az) % 360, math.degrees(el)


def slope_deg(dem: np.ndarray, res: float) -> np.ndarray:
    smooth = ndi.gaussian_filter(dem, max(1.0, 15.0 / res))
    gy, gx = np.gradient(smooth, res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")


def cast_shadow(dem: np.ndarray, res: float, az: float, el: float, reach=6000.0) -> np.ndarray:
    """True where terrain blocks the sun. Works on a 40 m copy for speed."""
    f = max(1, round(40 / res))
    d = ndi.zoom(dem, 1 / f, order=1) if f > 1 else dem
    step, r = res * f, np.zeros(d.shape, bool)
    dx, dy = math.sin(math.radians(az)), -math.cos(math.radians(az))   # towards the sun, in pixels
    rise, top = math.tan(math.radians(max(el, 3.0))) * step, float(d.max())
    low = float(d.min())
    for k in range(1, int(reach / step)):
        if low + k * rise > top:
            break
        seen = ndi.shift(d, (-dy * k, -dx * k), order=0, mode="nearest")
        r |= seen > d + k * rise
    if f == 1:
        return r
    big = ndi.zoom(r.astype("float32"), (dem.shape[0] / r.shape[0], dem.shape[1] / r.shape[1]), order=1)
    return big[:dem.shape[0], :dem.shape[1]] > 0.5
