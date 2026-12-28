"""Real satellite pictures from open archives. No account or key is needed.

Sentinel-2 (10 m, about every 5 days, from 2015/2017) and Landsat 4-9 (30 m, from the 1980s), read as
cloud-optimised files, so only the pixels inside a picture frame are downloaded.
"""
from __future__ import annotations
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlsplit
import numpy as np
import rasterio
import rasterio.errors
import requests
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from ..geo import Grid, sun_position
from .base import BANDS, Chip, ImagerySource, Scene

log = logging.getLogger("himalwatch")
ES = "https://earth-search.aws.element84.com/v1"
PC = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_ES = dict(zip(BANDS, ("blue", "green", "red", "nir", "swir16", "swir22")), mask="scl")
S2_PC = dict(zip(BANDS, ("B02", "B03", "B04", "B08", "B11", "B12")), mask="SCL")
LS_PC = dict(zip(BANDS, ("blue", "green", "red", "nir08", "swir16", "swir22")), mask="qa_pixel")
PROVIDERS = {
    "earthsearch-c1": dict(api=ES, collection="sentinel-2-c1-l2a", assets=S2_ES, kind="s2", gsd=10),
    "earthsearch-l2a": dict(api=ES, collection="sentinel-2-l2a", assets=S2_ES, kind="s2", gsd=10),
    "planetary-s2": dict(api=PC, collection="sentinel-2-l2a", assets=S2_PC, kind="s2", gsd=10, sign=True),
    "planetary-landsat": dict(api=PC, collection="landsat-c2-l2", assets=LS_PC, kind="landsat", gsd=30, sign=True),
}
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff", VSI_CACHE="TRUE",
                GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", AWS_NO_SIGN_REQUEST="YES")


def _next(month: str) -> str:
    y, m = map(int, month.split("-"))
    return f"{y + m // 12}-{m % 12 + 1:02d}"


def scale_offset(kind: str, props: dict, asset: dict) -> tuple[float, float]:
    """Turn stored numbers into reflectance.

    Since processing baseline 04.00 (January 2022) Sentinel-2 numbers carry an extra 1000. Some archives have
    already removed it, some have not. Getting this wrong puts a false jump into every time series.
    """
    if kind == "landsat":
        return 2.75e-05, -0.2
    if props.get("earthsearch:boa_offset_applied") is True:
        return 1e-4, 0.0
    declared = (asset.get("raster:bands") or [{}])[0]
    if "offset" in declared and "earthsearch:boa_offset_applied" not in props:
        return float(declared.get("scale", 1e-4)), float(declared["offset"])
    baseline = str(props.get("s2:processing_baseline") or props.get("processing:version") or "0")
    try:
        newer = float(baseline) >= 4.0
    except ValueError:
        newer = str(props.get("datetime", "")) >= "2022-01-25"
    return 1e-4, (-0.1 if newer else 0.0)


def cloud_from_mask(kind: str, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(valid, cloud). Dark mountain shade is often mislabelled 'cloud shadow', so shadow is not removed here."""
    if kind == "landsat":
        bits = mask.astype("uint16")
        return (bits & 1) == 0, (bits & 0b1110) > 0
    return (mask > 1), np.isin(mask, (8, 9, 10))


class SatelliteSource(ImagerySource):
    name = "satellite"

    def __init__(self, cfg, providers: dict | None = None):
        self.opt = cfg["satellite"]
        self.table = providers or PROVIDERS
        self.cache = cfg.path("dem")
        self.http = requests.Session()
        self.http.headers["User-Agent"] = "himalwatch/0.4 (glacier research)"
        self._tokens: dict[str, tuple[str, float]] = {}
        self.down: dict[str, str] = {}
        self._failed: dict[str, float] = {}               # when an archive last did not answer
        self.refused: set[str] = set()                    # picture stores this network does not let us reach

    # -- searching -----------------------------------------------------------------------------------------
    def _call(self, method, url, **kw):
        for attempt in range(self.opt["retries"]):
            try:
                r = self.http.request(method, url, timeout=self.opt["timeout_s"], **kw)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"{r.status_code} from {url}", response=r)
                r.raise_for_status()
                return r.json()
            except requests.RequestException as err:
                final = attempt == self.opt["retries"] - 1
                code = getattr(getattr(err, "response", None), "status_code", None)
                if final or (code and code < 500 and code != 429):
                    raise
                time.sleep(2 ** attempt)

    def search(self, box, start: date, end: date, providers=None) -> list[Scene]:
        """All overpasses of a box in a period, from the first provider that has any."""
        errors = []
        for name in providers or self.opt["providers"]:
            try:
                scenes = self._search_one(name, box, start, end)
                self.down.pop(name, None)
            except requests.RequestException as err:
                self.down[name] = str(err)
                errors.append(f"{name}: {err}")
                continue
            scenes = [s for s in scenes if not self._stores(s) & self.refused]
            if scenes:
                return scenes
        if errors and len(errors) == len(providers or self.opt["providers"]):
            raise ConnectionError("No image archive could be reached. " + " | ".join(errors))
        return []

    def by_month(self, box, months: list[str], providers=None) -> dict[str, list[Scene]]:
        """All overpasses for each month ("2022-06"). An archive can have holes of many months (the first one lacks May to November
        2022 over Langtang), so what it does not have is asked of the next one."""
        out: dict[str, list[Scene]] = {m: [] for m in months}
        names, answered = providers or self.opt["providers"], False
        for k, name in enumerate(names):
            todo = sorted(m for m in months if not out[m])
            if not todo:
                break
            if k and not providers and self.table[name]["kind"] == "landsat" and answered:     # three times coarser: only if nothing else answers, or when asked for
                continue
            if k and time.time() - self._failed.get(name, 0) < 1800:              # it did not answer a moment ago
                continue
            runs = [[todo[0]]]
            for m in todo[1:]:
                runs[-1].append(m) if m == _next(runs[-1][-1]) else runs.append([m])
            for run in runs:
                end = date.fromisoformat(_next(run[-1]) + "-01") - timedelta(days=1)
                try:
                    found = self.search(box, date.fromisoformat(run[0] + "-01"), min(end, date.today()), [name])
                except ConnectionError:
                    self._failed[name] = time.time()
                    break
                answered = True
                for s in found:
                    out.get(f"{s.day:%Y-%m}", []).append(s)
        if not answered:
            raise ConnectionError("No image archive could be reached. " + " | ".join(f"{n}: {self.down[n]}" for n in names if n in self.down))
        return out

    def _search_one(self, name, box, start, end) -> list[Scene]:
        p = self.table[name]
        body = {"collections": [p["collection"]], "bbox": list(box), "limit": 100,
                "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z"}
        url, feats = p["api"] + "/search", []
        page = self._call("POST", url, json=body)
        while True:
            feats += page["features"]
            nxt = next((l for l in page.get("links", []) if l.get("rel") == "next"), None)
            if not nxt or not page["features"] or len(feats) > 3000:
                break
            if nxt.get("method", "GET").upper() == "POST":
                page = self._call("POST", nxt["href"], json={**body, **nxt.get("body", {})})
            else:
                page = self._call("GET", nxt["href"])
        # Pictures taken on one pass by one satellite are joined into one scene.
        groups: dict[tuple, list] = {}
        for f in feats:
            if p["assets"]["mask"] not in f["assets"] or p["assets"]["swir16"] not in f["assets"]:
                continue
            pr = f["properties"]
            groups.setdefault((pr["datetime"][:10], pr.get("platform", "")), []).append(f)
        out = []
        for (day, sat), items in groups.items():
            newest: dict[str, dict] = {}
            for f in sorted(items, key=lambda f: (str(f["properties"].get("s2:processing_baseline", "")), f["id"])):
                pr = f["properties"]
                key = pr.get("grid:code") or pr.get("s2:mgrs_tile") or f["id"]
                newest[f"{key}"] = f        # the same tile processed twice: keep the newer processing
            items = list(newest.values())
            when = datetime.fromisoformat(items[0]["properties"]["datetime"].replace("Z", "+00:00"))
            cloud = float(np.mean([f["properties"].get("eo:cloud_cover") or 0 for f in items]))
            out.append(Scene(items[0]["id"], when.astimezone(timezone.utc), cloud, name, p["gsd"], items))
        return sorted(out, key=lambda s: s.when)

    # -- reading -------------------------------------------------------------------------------------------
    def _href(self, p, href: str) -> str:
        if href.startswith("s3://"):
            bucket, key = href[5:].split("/", 1)
            href = f"https://{bucket}.s3.amazonaws.com/{key}"
        if p.get("sign"):
            token, expires = self._tokens.get(p["collection"], ("", 0))
            if time.time() > expires - 300:
                got = self._call("GET", p["api"].replace("/stac/v1", f"/sas/v1/token/{p['collection']}"))
                token = got["token"]
                until = got.get("msft:expiry", "")
                expires = (datetime.fromisoformat(until.replace("Z", "+00:00")).timestamp() if until
                           else time.time() + 1800)
                self._tokens[p["collection"]] = (token, expires)
            href += "?" + token
        return href

    @staticmethod
    def _window(href: str, grid: Grid, how: Resampling) -> np.ndarray:
        with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
            with WarpedVRT(src, crs=f"EPSG:{grid.epsg}", transform=grid.transform, width=grid.width,
                           height=grid.height, resampling=how, nodata=0) as vrt:
                return vrt.read(1)

    def _stores(self, scene: Scene) -> set[str]:
        p = self.table[scene.provider]
        return {urlsplit(i["assets"][p["assets"]["mask"]]["href"]).netloc for i in scene.items}

    def peek(self, scene: Scene, grid: Grid) -> float:
        """Share of the frame that is clear. A picture that is refused or missing counts as not clear, and its store is left out
        from then on if it refuses everything. Any other trouble (a lost connection) is raised, so that it is tried again."""
        try:
            return self._peek(scene, grid)
        except rasterio.errors.RasterioIOError as err:
            if not any(code in str(err) for code in ("403", "404")):
                raise
            for store in self._stores(scene) if "403" in str(err) else ():
                if store not in self.refused:
                    self.refused.add(store)
                    log.warning("The picture store %s refuses this network. Its pictures are left out.", store)
            return 0.0

    def _peek(self, scene: Scene, grid: Grid) -> float:
        """Reads only the small cloud-mask layer."""
        p, g = self.table[scene.provider], grid.coarser(max(grid.res, 20))
        valid, cloud, snow = (np.zeros(g.shape, bool) for _ in range(3))
        for item in scene.items:
            mask = self._window(self._href(p, item["assets"][p["assets"]["mask"]]["href"]), g, Resampling.nearest)
            ok, cl = cloud_from_mask(p["kind"], mask)
            new = ok & ~valid
            snow[new] = (mask.astype("uint16") & 32 > 0 if p["kind"] == "landsat" else mask == 11)[new]
            cloud[new], valid = cl[new], valid | ok
        clear = valid & ~cloud
        scene.white = float(snow[clear].mean()) if clear.any() else 0.0
        return float(clear.mean())

    def read(self, scene: Scene, grid: Grid) -> Chip:
        p = self.table[scene.provider]
        bands = np.zeros((6, *grid.shape), "float32")
        valid, cloud = np.zeros(grid.shape, bool), np.zeros(grid.shape, bool)
        jobs = []
        for i, item in enumerate(scene.items):
            for j, key in enumerate([p["assets"][b] for b in BANDS] + [p["assets"]["mask"]]):
                how = Resampling.nearest if j == 6 else (
                    Resampling.average if grid.res > p["gsd"] else Resampling.bilinear)
                jobs.append((i, j, self._href(p, item["assets"][key]["href"]), how))
        with ThreadPoolExecutor(self.opt["threads"]) as pool:
            got = dict(zip([(i, j) for i, j, *_ in jobs],
                           pool.map(lambda a: self._window(a[2], grid, a[3]), jobs)))
        for i, item in enumerate(scene.items):
            ok, cl = cloud_from_mask(p["kind"], got[i, 6])
            # Very dark lakes can have a stored short-wave infrared value of 0. That is a dark lake, not a hole in the picture.
            ok &= np.min([got[i, j] for j in range(4)], axis=0) > 0
            new = ok & ~valid
            for j, b in enumerate(BANDS):
                scale, offset = scale_offset(p["kind"], item["properties"], item["assets"][p["assets"][b]])
                bands[j][new] = got[i, j][new] * scale + offset
            cloud[new], valid = cl[new], valid | ok
        pr = scene.items[0]["properties"]
        az, el = pr.get("view:sun_azimuth"), pr.get("view:sun_elevation")
        if az is None and pr.get("s2:mean_solar_azimuth") is not None:
            az, el = pr["s2:mean_solar_azimuth"], 90 - pr["s2:mean_solar_zenith"]
        if az is None:
            lon1, lat1, lon2, lat2 = grid.lonlat_box()
            az, el = sun_position(scene.when, (lon1 + lon2) / 2, (lat1 + lat2) / 2)
        return Chip(grid, bands, valid, cloud, scene.when, scene.id, scene.provider, scene.gsd, (az, el))

    def band(self, scene: Scene, grid: Grid, name: str) -> np.ndarray:
        """One colour of a scene as reflectance; 0 where there is no picture. Much less to download than read()."""
        p, out = self.table[scene.provider], np.zeros(grid.shape, "float32")
        for item in scene.items:
            asset = item["assets"][p["assets"][name]]
            v = self._window(self._href(p, asset["href"]), grid, Resampling.bilinear)
            scale, offset = scale_offset(p["kind"], item["properties"], asset)
            new = (out == 0) & (v > 0)
            out[new] = v[new] * scale + offset
        return out

    # -- terrain: Copernicus 30 m elevation model ----------------------------------------------------------
    dem_url = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM/"
               "Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM.tif")

    def dem(self, grid: Grid) -> np.ndarray:
        lon1, lat1, lon2, lat2 = grid.lonlat_box()
        out = np.zeros(grid.shape, "float32")
        for lat in range(math.floor(lat1), math.floor(lat2) + 1):
            for lon in range(math.floor(lon1), math.floor(lon2) + 1):
                url = self.dem_url.format(lat=lat, lon=lon)
                part = self._window(url, grid, Resampling.average if grid.res > 30 else Resampling.bilinear)
                out = np.where(out == 0, part, out)
        return out.astype("float32")
