import json
import pytest
from shapely.geometry import Point, box
from himalwatch import borders
from himalwatch.config import Config
from himalwatch.db import DB
from himalwatch.geo import tiles_over


def spot(lon, lat, m=300):
    return borders.degrees(borders.flat(Point(lon, lat)).buffer(m))


@pytest.mark.parametrize("name,lon,lat,country", [
    ("Imja Tsho", 86.925, 27.898, "Nepal"), ("Tsho Rolpa", 86.477, 27.862, "Nepal"), ("Langtang village", 85.51, 28.21, "Nepal"), ("Phoksundo", 82.95, 29.19, "Nepal"),
    ("Paiku Co", 85.58, 28.90, "Tibet"), ("Cirenmaco", 86.066, 28.069, "Tibet"), ("Rongbuk monastery", 86.828, 28.195, "Tibet"), ("Manasarovar", 81.47, 30.67, "Tibet"),
    ("Everest summit", 86.9250, 27.9881, "Nepal and Tibet"), ("Cho Oyu", 86.6608, 28.0942, "Nepal and Tibet"), ("Kangchenjunga", 88.1475, 27.7025, "Nepal and India"), ("Kalapani", 80.95, 30.21, "claimed by Nepal and India")])
def test_known_places_get_the_right_country(name, lon, lat, country):
    assert borders.where(spot(lon, lat))["country"] == country


def test_a_thing_on_the_line_is_shared_and_a_sliver_does_not_count():
    line = borders.lands()["Nepal"].boundary
    p = line.interpolate(line.project(borders.flat(Point(86.30, 27.97))))
    across = borders.where(borders.degrees(p.buffer(400)))
    assert across["country"] == "Nepal and Tibet" and .2 < across["nepal_share"] < .8 and across["border_km"] == 0
    assert borders.where(borders.degrees(p.buffer(40)))["country"] == "Nepal and Tibet"        # nobody can tell its side
    inside = next(c for c in (p.buffer(1500).intersection(borders.lands()["Nepal"]).representative_point(),))
    assert borders.where(borders.degrees(inside.buffer(100)))["country"] == "Nepal"


def test_the_search_goes_100_km_into_tibet():
    a = borders.search_area()
    assert a.contains(Point(86.925, 27.988)) and a.contains(Point(86.83, 28.60)) and not a.contains(Point(86.83, 29.3)) and not a.contains(Point(83.2, 26.8))
    near = borders.search_area(tibet_km=0)
    assert not near.contains(Point(86.83, 28.60)) and near.area < a.area
    window = borders.search_area(only=[85.3, 27.98, 85.9, 29.25])
    assert window.within(box(85.3, 27.98, 85.9, 29.25).buffer(1e-6)) and window.contains(Point(85.6, 28.9))
    assert 600 < len(list(tiles_over(a, 20480))) < 800


def test_every_find_is_labelled_once_and_lakes_know_their_glacier(tmp_path):
    db = DB(tmp_path / "a.db")
    put = lambda kind, g, status="confirmed": db.insert("candidates", kind=kind, status=status, lon=g.centroid.x, lat=g.centroid.y, area_km2=.3, geom=g.wkt, evidence={})
    put("lake", spot(86.925, 27.898))
    put("lake", spot(85.58, 28.90))
    put("glacier", spot(86.97, 27.90))
    assert borders.label(db) == 3 and borders.label(db) == 0
    imja, paiku = db.all("SELECT * FROM candidates WHERE kind='lake' ORDER BY id")
    assert imja["country"] == "Nepal" and 3 < imja["ice_km"] < 5 and paiku["country"] == "Tibet" and paiku["ice_km"] > 100 and paiku["border_km"] > 20
    assert {(c["country"], c["n"]) for c in borders.counts(db) if c["kind"] == "lake"} == {("Nepal", 1), ("Tibet", 1)}


def test_a_search_area_that_grows_adds_squares_and_looks_again(tmp_path):
    from himalwatch.agents import Scanner
    from himalwatch.sweep import Ledger
    from himalwatch.geo import Grid
    import numpy as np

    class High:                                                            # ground at 5,000 m everywhere
        simulated = False
        region = staticmethod(lambda: None)
        dem = staticmethod(lambda grid: np.full(grid.shape, 5000.0, "float32"))
    small, wide = [86.60, 27.95, 86.80, 28.05], [86.60, 27.95, 86.80, 28.60]
    db = DB(tmp_path / "a.db")
    s = Scanner(Config(tmp_path, {"region": {"only": small, "tibet_km": 0.0}}), db, High())
    s.plan()
    first = db.all("SELECT * FROM tiles")
    for t in first:                                                        # as if they had been looked at
        g = Grid(t["epsg"], t["x0"] - 200, t["y0"] + 200, 10.0, 2088, 2088)
        led = Ledger(g)
        led["must"][:] = s._must(g, High.dem(g))
        led.save(s.ledger_path(t["id"]))
    db.run("UPDATE tiles SET status='done', looks='[]'")
    s.plan()
    assert db.value("SELECT count(*) FROM tiles WHERE status<>'done'") == 0
    s = Scanner(Config(tmp_path, {"region": {"only": wide}}), db, High())
    s.plan()
    assert db.value("SELECT count(*) FROM tiles") > len(first) and db.value("SELECT count(*) FROM tiles WHERE status='more' AND note='wider'") >= 1
    assert db.value("SELECT max(far) FROM tiles") == 1 and db.one("SELECT far FROM tiles WHERE id=?", first[0]["id"])["far"] == 0
