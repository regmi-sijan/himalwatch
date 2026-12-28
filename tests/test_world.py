"""The scanner against the invented world, where the right answer is known."""
import json
from datetime import date
import pytest
from shapely import wkt
from himalwatch.agents import Scanner
from himalwatch.config import Config
from himalwatch.db import DB
from himalwatch.sources import open_source


@pytest.fixture(scope="module")
def scanned(tmp_path_factory):
    cfg = Config(tmp_path_factory.mktemp("w"), {"source": "simulated", "scan": {"year": 2025}})
    db = DB(cfg.path("himalwatch.db"))
    s = Scanner(cfg, db, open_source(cfg))
    s.run()
    for r in db.all("SELECT id FROM sites WHERE status='unsure'"):      # what the supervisor orders for doubtful finds
        s.do_second_look(r["id"])
    return cfg, db, s.source.truth(date(2025, 11, 1))


def test_every_lake_is_found_and_nothing_else(scanned):
    _, db, truth = scanned
    sites = [wkt.loads(r["geom"]) for r in db.all("SELECT geom FROM sites WHERE kind='lake' AND status!='rejected'")]
    lakes = [t["geom"] for t in truth if t["kind"] == "lake"]
    assert all(max(s.intersection(t).area / t.area for s in sites) > .75 for t in lakes)
    assert all(any(s.intersects(t) for t in lakes) for s in sites) and len(sites) == len(lakes)


def test_every_glacier_is_touched_by_a_site(scanned):
    _, db, truth = scanned
    sites = [wkt.loads(r["geom"]) for r in db.all("SELECT geom FROM sites WHERE kind='glacier'")]
    assert all(max(s.intersection(t["geom"]).area / t["geom"].area for s in sites) > .4 for t in truth if t["kind"] == "glacier")


def test_every_pixel_is_accounted_for(scanned):
    """Each pixel stands in exactly one line, and what was never seen is on the list with its place."""
    cfg, db, _ = scanned
    tiles = db.all("SELECT * FROM tiles")
    assert {t["status"] for t in tiles} <= {"done", "low"}
    never = 0
    for t in tiles:
        n = json.loads(t["pixels"])
        assert n["total"] == 2048 * 2048 == sum(v for k, v in n.items() if k != "total")
        assert n["searched"] >= .98 * (n["searched"] + n["few_looks"] + n["never_seen"])
        never += n["never_seen"]
    listed = db.value("SELECT coalesce(sum(area_km2),0) FROM candidates WHERE kind='unseen'") * 1e4
    assert listed >= .8 * never - 60


def test_reference_pictures_exist_and_show_the_whole_site(scanned):
    cfg, db, _ = scanned
    import rasterio
    from himalwatch.geo import project
    for r in db.all("SELECT * FROM sites WHERE kind='lake' AND status='confirmed'"):
        with rasterio.open(cfg.path(r["ref_image"])) as src:
            x1, y1, x2, y2 = project(wkt.loads(r["geom"]), 4326, src.crs.to_epsg()).bounds
            b = src.bounds
            assert b.right - b.left >= 2.5 * (x2 - x1) * .98 and b.top - b.bottom >= 2.5 * (y2 - y1) * .98
            assert b.left < x1 and b.right > x2 and b.bottom < y1 and b.top > y2


def test_a_decision_survives_a_new_search(scanned):
    """What you, or a second look, decided about a site is not forgotten when its square is searched again."""
    cfg, db, _ = scanned
    s = Scanner(cfg, db, open_source(cfg))
    c = db.one("SELECT * FROM candidates WHERE kind='lake' AND status='confirmed' AND site_id IS NOT NULL")
    db.run("UPDATE sites SET status='rejected' WHERE id=?", c["site_id"])
    n = db.value("SELECT count(*) FROM sites")
    db.run("UPDATE tiles SET status='swept' WHERE id=?", c["tile"])
    s.list_candidates()
    again = db.one("SELECT * FROM candidates WHERE site_id=?", c["site_id"])
    assert again["status"] == "rejected" and again["reason"] == "decided earlier"
    assert db.value("SELECT count(*) FROM sites") == n                      # nothing entered twice
    db.run("UPDATE sites SET status='confirmed' WHERE id=?", c["site_id"])


def test_a_second_look_cannot_undo_bare_ground(scanned):
    cfg, db, _ = scanned
    s = Scanner(cfg, db, open_source(cfg))
    g = db.one("SELECT * FROM candidates WHERE kind='glacier' AND site_id IS NOT NULL")
    db.run("UPDATE candidates SET status='unsure', reason='bare ground on one day, so perhaps old snow' WHERE id=?", g["id"])
    assert "somebody has to look" in s.do_second_look(g["site_id"])


def test_nothing_on_low_ground_becomes_a_find(scanned):
    cfg, db, _ = scanned
    s = Scanner(cfg, db, open_source(cfg))
    c = db.one("SELECT * FROM candidates WHERE kind='lake' AND status='confirmed' ORDER BY elevation_m LIMIT 1")
    before = db.one("SELECT * FROM sites WHERE id=?", c["site_id"])
    cfg["scan"]["min_elevation_m"] = c["elevation_m"] + 1
    db.run("DELETE FROM sites WHERE id=?", c["site_id"])
    db.run("UPDATE tiles SET status='swept' WHERE id=?", c["tile"])
    s.list_candidates()
    cfg["scan"]["min_elevation_m"] = 2500
    again = [x for x in db.all("SELECT * FROM candidates WHERE tile=? AND kind='lake'", c["tile"]) if abs(x["lon"] - c["lon"]) < 1e-6 and abs(x["lat"] - c["lat"]) < 1e-6]
    assert [x["status"] for x in again] == ["too low"] and again[0]["site_id"] is None
    db.insert("sites", replace=True, **before)
