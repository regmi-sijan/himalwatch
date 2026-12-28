"""What every image source must offer, and the picture object the agents pass around."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np
import rasterio
from ..geo import Grid

BANDS = ("blue", "green", "red", "nir", "swir16", "swir22")


@dataclass
class Scene:
    id: str
    when: datetime
    cloud: float                 # percent, over the whole satellite scene
    provider: str
    gsd: float = 10.0
    items: list = field(default_factory=list, repr=False)
    white: float = 0.0           # share of the clear ground under snow or ice, known after a peek

    @property
    def day(self) -> date:
        return self.when.date()


@dataclass
class Chip:
    """One picture: six bands of surface reflectance (0 to about 1) on a Grid, plus what is usable."""
    grid: Grid
    bands: np.ndarray            # (6, H, W) float32
    valid: np.ndarray            # inside the satellite's swath
    cloud: np.ndarray            # flagged as cloud
    when: datetime
    scene: str
    provider: str
    gsd: float = 10.0
    sun: tuple | None = None

    @property
    def clear(self) -> np.ndarray:
        return self.valid & ~self.cloud

    def band(self, name: str) -> np.ndarray:
        return self.bands[BANDS.index(name)]

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        g = self.grid
        data = np.clip(np.nan_to_num(self.bands) * 10000, -2000, 20000).astype("int16")
        mask = (self.valid.astype("int16") + 2 * self.cloud.astype("int16"))[None]
        with rasterio.open(path, "w", driver="GTiff", width=g.width, height=g.height, count=7, dtype="int16",
                           crs=f"EPSG:{g.epsg}", transform=g.transform, compress="deflate", predictor=2,
                           tiled=g.width >= 256 and g.height >= 256) as dst:
            dst.write(np.concatenate([data, mask]))
            dst.descriptions = BANDS + ("mask: 1 inside swath, +2 cloud",)
            dst.update_tags(scene=self.scene, provider=self.provider, when=self.when.isoformat(), gsd=self.gsd,
                            sun="" if self.sun is None else f"{self.sun[0]:.2f},{self.sun[1]:.2f}")

    @staticmethod
    def load(path: str | Path) -> "Chip":
        with rasterio.open(path) as src:
            raw, tags, t = src.read(), src.tags(), src.transform
            grid = Grid(src.crs.to_epsg(), t.c, t.f, t.a, src.width, src.height)
        sun = tuple(float(v) for v in tags["sun"].split(",")) if tags.get("sun") else None
        return Chip(grid, raw[:6].astype("float32") / 10000, (raw[6] & 1) > 0, (raw[6] & 2) > 0,
                    datetime.fromisoformat(tags["when"]), tags["scene"], tags["provider"], float(tags["gsd"]), sun)


class ImagerySource:
    name = "base"
    simulated = False

    def region(self):
        """Area to scan (lon/lat polygon), or None for the configured country."""
        return None

    def search(self, box, start: date, end: date, providers=None) -> list[Scene]:
        raise NotImplementedError

    def by_month(self, box, months: list[str], providers=None) -> dict[str, list[Scene]]:
        """All overpasses for each month, for example "2022-06"."""
        out: dict[str, list[Scene]] = {m: [] for m in months}
        y, m = map(int, max(months).split("-"))
        for s in self.search(box, date.fromisoformat(min(months) + "-01"), date(y + m // 12, m % 12 + 1, 1) - timedelta(days=1), providers):
            if f"{s.day:%Y-%m}" in out:
                out[f"{s.day:%Y-%m}"].append(s)
        return out

    def read(self, scene: Scene, grid: Grid) -> Chip:
        raise NotImplementedError

    def peek(self, scene: Scene, grid: Grid) -> float:
        """Clear share of a place on one date, without fetching the whole picture where that can be avoided."""
        return float(self.read(scene, grid).clear.mean())

    def dem(self, grid: Grid) -> np.ndarray:
        raise NotImplementedError
