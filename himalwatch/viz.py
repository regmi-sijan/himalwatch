"""Pictures for people: true-colour JPEGs with the site's outline."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .geo import project


def rgb(chip, gain=None) -> np.ndarray:
    x = np.nan_to_num(chip.bands[[2, 1, 0]]).transpose(1, 2, 0)
    x = np.clip(x, 0, 1.2) ** (1 / 1.7) * .98        # lifts the dark valleys without burning out the snow
    return (np.clip(x, 0, 1) * 255).astype("uint8")


def picture(chip, path: Path | None = None, outline=None, colour=(255, 196, 0), side=640, width=2) -> Image.Image:
    im = Image.fromarray(rgb(chip))
    k = side / max(im.size)
    im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS if k < 1 else Image.BICUBIC)
    if outline is not None and not outline.is_empty:
        g, draw = project(outline, 4326, chip.grid.epsg), ImageDraw.Draw(im)
        q = chip.grid
        for poly in getattr(g, "geoms", [g]):
            for ring in [poly.exterior, *poly.interiors]:
                draw.line([((x - q.x0) / q.res * k, (q.y0 - y) / q.res * k) for x, y in ring.coords], fill=colour, width=width, joint="curve")
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path, quality=84)
    return im
