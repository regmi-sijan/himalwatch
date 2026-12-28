import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import pytest
import rasterio
from himalwatch.config import Config
from himalwatch.db import DB
from himalwatch.geo import Grid
from himalwatch.sources.satellite import S2_ES, S2_PC, LS_PC
from himalwatch.sources.base import BANDS

GRID = Grid(32645, 492000.0, 3089000.0, 10.0, 512, 512)       # near Imja


@pytest.fixture
def project(tmp_path):
    cfg = Config(tmp_path / "p")
    return cfg, DB(cfg.path("himalwatch.db"))


def lake_scene(day, offset_dn=0, cloudy=False):
    """Stored numbers for a dark lake (300 m radius) on bare rock, the way an archive would hold them."""
    yy, xx = np.mgrid[0:512, 0:512]
    lake = np.hypot(yy - 256, xx - 256) < 30
    refl = {"blue": (.13, .065), "green": (.15, .055), "red": (.17, .035), "nir": (.21, .018), "swir16": (.24, .008), "swir22": (.20, .006)}
    out = {b: np.where(lake, w, r) for b, (r, w) in refl.items()}
    dn = {b: (v * 10000 + offset_dn).round().astype("uint16") for b, v in out.items()}
    scl = np.where(lake, 6, 5).astype("uint8")
    if cloudy:
        scl[:300] = 9
    return dn, scl


class Archive:
    """A tiny copy of a satellite archive: the search service and the picture files, with partial downloads."""

    def __init__(self, folder: Path):
        self.folder, self.items, self.requests, self.fail = folder, [], [], 0
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def send(self, body, code=200, extra=None, kind="application/json"):
                self.send_response(code)
                for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), **(extra or {})}.items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_POST(self):
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(q)
                if outer.fail:
                    outer.fail -= 1
                    return self.send(b"{}", 503)
                a, b = q["datetime"].split("/")
                hits = [i for i in outer.items if i["collection"] in q["collections"] and a <= i["properties"]["datetime"] <= b]
                start = q.get("next", 0)
                page = hits[start:start + 2]            # two per page, to exercise paging
                links = [{"rel": "next", "method": "POST", "href": outer.url + "/search", "body": {"next": start + 2}}] if start + 2 < len(hits) else []
                self.send(json.dumps({"features": page, "links": links}).encode())

            def do_GET(self):
                if "/token/" in self.path:
                    return self.send(json.dumps({"token": "sig=abc", "msft:expiry": "2099-01-01T00:00:00Z"}).encode())
                name, _, query = self.path.lstrip("/").partition("?")
                outer.requests.append({"file": name, "query": query, "range": self.headers.get("Range"), "how": self.command})
                f = outer.folder / name
                if not f.exists():
                    return self.send(b"", 404)
                data = f.read_bytes()
                r = self.headers.get("Range")
                if r:
                    x, y = r.split("=")[1].split("-")
                    x, y = int(x), min(int(y or len(data) - 1), len(data) - 1)
                    return self.send(data[x:y + 1], 206, {"Content-Range": f"bytes {x}-{y}/{len(data)}", "Accept-Ranges": "bytes"}, "image/tiff")
                self.send(data, 200, {"Accept-Ranges": "bytes"}, "image/tiff")
            do_HEAD = do_GET

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def write(self, name, data, nodata=0):
        with rasterio.open(self.folder / name, "w", driver="GTiff", width=512, height=512, count=1, dtype=data.dtype, crs="EPSG:32645",
                           transform=GRID.transform, tiled=True, blockxsize=256, blockysize=256, compress="deflate", nodata=nodata) as d:
            d.write(data, 1)
        return f"{self.url}/{name}"

    def add(self, day, collection="sentinel-2-c1-l2a", offset_dn=1000, names=S2_ES, declare=True, cloudy=False, cloud=5, **props):
        dn, scl = lake_scene(day, offset_dn, cloudy)
        if names is LS_PC:
            dn = {b: ((v.astype(float) / 10000 + .2) / 2.75e-05).round().astype("uint16") for b, v in lake_scene(day, 0)[0].items()}
            scl = np.where(scl == 9, 1 << 3, 1 << 6).astype("uint16")
        tag, assets = f"{collection}_{day}", {}
        for b in BANDS:
            assets[names[b]] = {"href": self.write(f"{tag}_{b}.tif", dn[b])}
            if declare:
                assets[names[b]]["raster:bands"] = [{"scale": 1e-4, "offset": -.1 if offset_dn else 0}]
        assets[names["mask"]] = {"href": self.write(f"{tag}_mask.tif", scl)}
        self.items.append({"id": tag, "collection": collection, "assets": assets, "properties": {
            "datetime": f"{day}T04:55:00Z", "platform": "x", "eo:cloud_cover": cloud, "view:sun_azimuth": 155.0, "view:sun_elevation": 45.0, **props}})


@pytest.fixture
def archive(tmp_path, monkeypatch):
    folder = tmp_path / "archive"
    folder.mkdir()
    a = Archive(folder)
    # A test server on this machine must be reached directly, whatever proxy the machine uses.
    for k in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(k, "127.0.0.1,localhost")
    yield a
    a.server.shutdown()


@pytest.fixture
def satellite(archive, project):
    from himalwatch.sources.satellite import PROVIDERS, SatelliteSource
    cfg, _ = project
    cfg["satellite"]["retries"] = 2
    table = {k: {**v, "api": archive.url + ("/api/stac/v1" if v.get("sign") else "")} for k, v in PROVIDERS.items()}
    src = SatelliteSource(cfg, table)
    src.dem = lambda grid: np.full(grid.shape, 5000, "float32")
    return src
