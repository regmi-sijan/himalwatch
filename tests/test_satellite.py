"""The real-imagery code, run against a small local copy of the archives' interface."""
from datetime import date
import numpy as np
import rasterio
import rasterio.errors
import pytest
from himalwatch.detect import Terrain, find_lakes
from himalwatch.geo import Grid
from himalwatch.models import Rules, segment
from himalwatch.sources.satellite import LS_PC, S2_ES, S2_PC, scale_offset
from conftest import GRID

VIEW = Grid(32645, 493500.0, 3087500.0, 10.0, 220, 220)
A, B = date(2021, 1, 1), date(2024, 12, 31)


def lake_area(src, scene):
    chip = src.read(scene, VIEW)
    ter = Terrain.of(chip, src.dem(VIEW))
    from himalwatch.config import DEFAULTS
    found = find_lakes(chip, ter, segment(Rules(DEFAULTS["detect"]), chip, ter), DEFAULTS["detect"])
    assert len(found) == 1
    return found[0].area_km2, chip


def test_reads_reflectance_and_finds_the_lake(archive, satellite):
    archive.add("2023-10-20")
    scenes = satellite.search(VIEW.lonlat_box(), A, B)
    area, chip = lake_area(satellite, scenes[0])
    assert chip.band("nir")[0, 0] == pytest.approx(.21, abs=.002)
    assert area == pytest.approx(np.pi * .3 ** 2, rel=.04)


@pytest.mark.parametrize("collection,names,offset,declare,props", [
    ("sentinel-2-c1-l2a", S2_ES, 1000, True, {}),                                            # shifted, and says so
    ("sentinel-2-l2a", S2_ES, 0, True, {"earthsearch:boa_offset_applied": True, "s2:processing_baseline": "05.09"}),   # already corrected
    ("sentinel-2-l2a", S2_ES, 1000, False, {"earthsearch:boa_offset_applied": False, "s2:processing_baseline": "05.09"}),
    ("sentinel-2-l2a", S2_ES, 0, False, {"s2:processing_baseline": "03.01"}),                # before the change
])
def test_january_2022_shift_never_reaches_the_series(archive, satellite, collection, names, offset, declare, props):
    archive.add("2023-10-20", collection, offset, names, declare, **props)
    name = "earthsearch-c1" if collection.endswith("c1-l2a") else "earthsearch-l2a"
    chip = satellite.read(satellite.search(VIEW.lonlat_box(), A, B, [name])[0], VIEW)
    assert chip.band("nir")[0, 0] == pytest.approx(.21, abs=.002)


def test_planetary_computer_and_landsat_agree(archive, satellite):
    archive.add("2023-10-20", "sentinel-2-l2a", 1000, S2_PC, False, **{"s2:processing_baseline": "05.09"})
    archive.add("2023-10-21", "landsat-c2-l2", 0, LS_PC, False)
    for name in ("planetary-s2", "planetary-landsat"):
        area, chip = lake_area(satellite, satellite.search(VIEW.lonlat_box(), A, B, [name])[0])
        assert chip.band("green")[0, 0] == pytest.approx(.15, abs=.002)
        assert area == pytest.approx(np.pi * .3 ** 2, rel=.04)
    assert any(r.get("query") == "sig=abc" for r in archive.requests)        # the access token is attached


def test_paging_retry_and_fallback(archive, satellite):
    for d in range(10, 15):
        archive.add(f"2023-10-{d}")
    archive.fail = 1
    assert len(satellite.search(VIEW.lonlat_box(), A, B)) == 5
    archive.items = [i for i in archive.items if i["collection"] != "sentinel-2-c1-l2a"]
    archive.add("2023-11-02", "sentinel-2-l2a", 0, **{"earthsearch:boa_offset_applied": True})
    got = satellite.search(VIEW.lonlat_box(), A, B)
    assert [s.provider for s in got] == ["earthsearch-l2a"]


def test_no_connection_is_said_plainly(satellite):
    for p in satellite.table.values():
        p["api"] = "http://127.0.0.1:9"
    satellite.opt["retries"] = 1
    with pytest.raises(ConnectionError):
        satellite.search(VIEW.lonlat_box(), A, B)


def test_cloud_and_partial_download(archive, satellite):
    archive.add("2023-07-20", cloudy=True)
    scene = satellite.search(VIEW.lonlat_box(), A, B)[0]
    archive.requests.clear()
    clear = satellite.peek(scene, VIEW)
    assert .1 < clear < .5
    assert {r["file"].rsplit("_", 1)[1] for r in archive.requests} == {"mask.tif"}      # only the small mask layer
    assert all(r["range"] for r in archive.requests if r["how"] == "GET")


def test_outside_the_swath_is_not_ground(archive, satellite):
    archive.add("2023-10-20")
    edge = Grid(32645, GRID.x0 - 1000, GRID.y0, 10.0, 200, 200)
    chip = satellite.read(satellite.search(VIEW.lonlat_box(), A, B)[0], edge)
    assert not chip.valid[:, :95].any() and chip.valid[:, 105:].all()


def test_scale_rule_by_date_when_nothing_is_declared():
    assert scale_offset("s2", {"s2:processing_baseline": "04.00"}, {}) == (1e-4, -.1)
    assert scale_offset("s2", {"s2:processing_baseline": "03.01"}, {}) == (1e-4, 0.0)


def test_a_lake_with_no_infrared_left_is_not_a_hole(archive, satellite):
    """Older pictures store very dark water as exactly 0 in short-wave infrared."""
    archive.add("2021-10-25", offset_dn=0, declare=False, **{"s2:processing_baseline": "03.01"})
    f = next(archive.folder.glob("*swir16.tif"))
    with rasterio.open(f, "r+") as d:
        x = d.read(1)
        x[226:286, 226:286] = 0
        d.write(x, 1)
    chip = satellite.read(satellite.search(GRID.lonlat_box(), date(2021, 10, 1), date(2021, 10, 31))[0], GRID)
    assert chip.valid[240:270, 240:270].all()


def test_a_store_that_refuses_is_left_out(archive, satellite, monkeypatch):
    archive.add("2025-10-20")
    box, when = GRID.lonlat_box(), (date(2025, 10, 1), date(2025, 10, 31))
    scene = satellite.search(box, *when)[0]

    def refuse(*a):
        raise rasterio.errors.RasterioIOError("HTTP response code: 403")
    monkeypatch.setattr(satellite, "_window", refuse)
    assert satellite.peek(scene, GRID) == 0.0 and len(satellite.refused) == 1
    assert satellite.search(box, *when) == []

    def lost(*a):
        raise rasterio.errors.RasterioIOError("CURL error: Connection reset")
    monkeypatch.setattr(satellite, "_window", lost)
    with pytest.raises(rasterio.errors.RasterioIOError):                  # worth another try, so it is not hidden
        satellite.peek(scene, GRID)
