"""The search: that nothing is skipped, dropped or called finished too early."""
import json
from datetime import date, datetime
import numpy as np
import pytest
from shapely.geometry import Point, box
from himalwatch import search
from himalwatch.agents import Scanner, Supervisor
from himalwatch.config import DEFAULTS
from himalwatch import knowledge
from himalwatch.detect import split_ice
from himalwatch.geo import Grid
from himalwatch.geo import project as project_

project_to = lambda g: project_(g, 32645, 4326)
from himalwatch.sources.base import Chip
from himalwatch.sweep import COLOURS, LAYERS, Ledger, Light, ice_candidates, lake_candidates, plan_looks, see, unseen_places

G = Grid(32645, 480000.0, 3090000.0, 10.0, 200, 200)
P = DEFAULTS["detect"]
FLAT, DEM = np.full(G.shape, 2.0, "float32"), np.full(G.shape, 5000.0, "float32")
ROCK = (.13, .15, .17, .21, .24, .20)


class Flat:
    def dem(self, grid):
        return np.full(grid.shape, 5000.0, "float32")


def ledger(lake=None, days=9, **layers):
    led = Ledger(G)
    led["must"][:], led["seen"][:], led["open"][:] = 1, days, days
    for k, v in layers.items():
        led[k][lake] = v
    return led


def spot(n, r=100, c=100):
    m = np.zeros(G.shape, bool)
    m[r:r + n, c:c + n] = True
    return m


def test_a_lake_of_ten_pixels_is_found():
    m = spot(3) | spot(1, 103, 101)
    got = lake_candidates(ledger(m, wet=8, strong=8), FLAT, DEM, P)
    assert len(got) == 1 and got[0].status == "confirmed" and got[0].area_km2 == pytest.approx(.001)


def test_a_lake_frozen_on_most_days_is_found():
    m = spot(8)
    led = ledger(m, wet=3, strong=3, open=3, ice=6)
    assert lake_candidates(led, FLAT, DEM, P)[0].status == "confirmed"


def test_a_lake_that_is_gone_is_found_in_the_old_pictures():
    m = spot(8)
    led = ledger(m, old_wet=2, old_open=2)
    got = lake_candidates(led, FLAT, DEM, P)
    assert len(got) == 1 and got[0].evidence["gone"] and got[0].status != "rejected"


def test_a_lake_only_ever_in_shade_is_listed_but_not_believed():
    m = spot(8)
    led = ledger(m, seen=0, open=0, dim=6, dim_wet=6)
    got = lake_candidates(led, FLAT, DEM, P)
    assert len(got) == 1 and got[0].status == "unsure" and "shade" in got[0].reason


def test_weak_finds_keep_their_reason():
    m = spot(8)
    steep = np.where(m, 30.0, 2.0).astype("float32")
    got = lake_candidates(ledger(m, wet=8, strong=8), steep, DEM, P)
    assert got[0].status == "rejected" and got[0].reason == "ground is too steep"


def test_ground_never_seen_is_listed():
    m = spot(6)
    got = unseen_places(ledger(m, seen=0, dim=5), DEM, 3)
    assert len(got) == 1 and got[0].reason == "always in mountain shade" and got[0].area_km2 == pytest.approx(.0036)


def test_old_snow_is_not_a_glacier_and_ice_is():
    m = spot(40, 50, 50)
    tilt = np.full(G.shape, 15.0, "float32")
    ice = ice_candidates(ledger(m, ice=9, open=0, late=3), tilt, DEM, P)
    assert [c.status for c in ice] == ["confirmed"]
    assert not ice_candidates(ledger(m, ice=7, open=2, bare=2, late=3), tilt, DEM, P)


def picture(colour, day=(2025, 10, 20), cloud=None):
    m = spot(10)
    bands = np.where(m, np.array(colour)[:, None, None], np.array(ROCK)[:, None, None]).astype("float32")
    return Chip(G, bands, np.ones(G.shape, bool), np.zeros(G.shape, bool) if cloud is None else cloud, datetime(*day, 4, 55), "x", "x", 10.0, (160.0, 50.0)), m


@pytest.mark.parametrize("colour", ["dark", "green", "milky", "bright"])
def test_every_colour_of_lake_gets_a_vote_and_rock_does_not(colour):
    chip, m = picture(COLOURS[colour])
    day = see(chip, Light(Flat(), G), FLAT, P)
    assert day["wet"][m].all() and day["wet"][~m].mean() < .002


def test_a_lake_that_mirrors_the_sun_does_not_count_against_itself():
    chip, m = picture((.118, .150, .125, .114, .164, .152))                # measured over a dark lake near Everest on 15 June 2024
    chip.sun = (110.0, 71.0)
    day = see(chip, Light(Flat(), G), FLAT, P)
    assert not day["wet"][m].any() and not day["open"][m].any()
    chip.sun = (160.0, 45.0)
    assert see(chip, Light(Flat(), G), FLAT, P)["open"][m].all()


def test_lakes_joined_by_loose_pixels_stay_two_lakes():
    a, b = spot(8, 60, 60), spot(8, 60, 80)
    bridge = np.zeros(G.shape, bool)
    bridge[64, 68:80] = True
    led = ledger(a | b, wet=8, strong=8)
    led["wet"][bridge] = 4
    got = lake_candidates(led, FLAT, DEM, P)
    assert len(got) == 2 and all(c.status == "confirmed" for c in got)


def test_examples_from_real_pictures_tell_lakes_from_shade():
    """Every find that was judged by eye must still be told apart by the stored judge."""
    base = dict(colour=[.2, .25, .2, .1], days_wet=8, days_open=8, days_seen=16, white=4, ice_around=.2, slope=2, width=.8, elevation=5000)
    shade = dict(colour=[.14, .14, .13, .11], days_wet=1, days_open=3, days_seen=14, white=9, ice_around=.7, slope=11, width=.6, elevation=6300, wall=30, shade=.4)
    mind = knowledge.judge_in_use()
    like = lambda e, km2: knowledge.likeness(mind, knowledge.facts_of(e, km2))
    assert like(base, .01) > .9 and like(shade, .003) < .1
    known = json.loads((knowledge.DATA / "lake_examples.json").read_text())
    assert len(known) >= 500 and {e["region"] for e in known} == {"Everest", "Langtang"}
    assert np.mean([(like(e["facts"], e["km2"]) > .5) == (e["lake"] == 1) for e in known]) > .93


def test_no_single_fact_outvotes_all_others():
    mind = knowledge.judge_in_use()
    f = knowledge.facts_of(dict(colour=[.2, .25, .2, .1], days_wet=8, days_open=8, days_seen=16, slope=2, width=.8, elevation=5000, wall=1e5, shade=1), .01)
    assert all(abs(v) <= knowledge.MOST * abs(t["weight"]) + 1e-9 for t, v in ((t, knowledge.says(t, f)) for t in mind["terms"]))


def test_a_bright_lake_that_the_mask_calls_cloud_is_still_seen():
    chip, m = picture(COLOURS["bright"], cloud=spot(10))
    assert see(chip, Light(Flat(), G), FLAT, P)["wet"][m].all()
    real, m = picture((.6, .6, .6, .6, .5, .4), cloud=spot(10))             # real cloud is bright in short-wave infrared
    assert not see(real, Light(Flat(), G), FLAT, P)["seen"][m].any()


def test_the_day_that_showed_it_best_is_remembered():
    chip, m = picture(COLOURS["dark"])
    light, led = Light(Flat(), G), Ledger(G)
    led["must"][:] = 1
    led.add(see(chip, light, FLAT, P), 0)
    assert (led["when"][m] == 1).all()
    led.add(see(chip, light, FLAT, P), 4)
    led.add(see(chip, light, FLAT, P), 5, old=True)
    assert (led["when"][m] == 5).all() and (led["when"][~m] == 0).mean() > .99


def test_a_lake_across_two_squares_is_joined(tmp_path):
    whole = ledger(spot(20, 90, 90), wet=8, strong=8)
    for i, cut in enumerate((slice(0, 100), slice(100, 200))):
        part = Ledger(Grid(G.epsg, G.x0 + cut.start * 10, G.y0, 10.0, 100, 200), whole.data[:, :, cut])
        part.save(tmp_path / f"{i}.tif")
    led = Ledger.join(G, [tmp_path / "0.tif", tmp_path / "1.tif"])
    assert (led.data == whole.data).all() and len(lake_candidates(led, FLAT, DEM, P)) == 1


def test_small_ice_that_stands_alone_is_kept_apart():
    m = spot(60, 20, 20) | spot(12, 150, 150)
    lab = split_ice(m, DEM + np.arange(200)[:, None], 10.0, .01)
    assert len(set(np.unique(lab)) - {0}) == 2


def test_too_few_looks_never_strike_a_find_off():
    tilt = np.full(G.shape, 15.0, "float32")
    m = spot(40, 50, 50)
    got = ice_candidates(ledger(m, ice=2, seen=2, open=0, bare=1, late=0), tilt, DEM, P)
    assert [c.status for c in got] == ["unsure"]
    led = ledger(spot(8), wet=1, strong=1, open=1, seen=1)
    assert lake_candidates(led, FLAT, DEM, P)[0].status == "unsure"


def test_a_large_ragged_glacier_is_not_struck_off_as_a_strip():
    y, x = np.mgrid[0:200, 0:200]
    comb = ((y % 25 < 7) & (x > 20) & (x < 180) & (y > 5)) | ((abs(x - 100) < 11) & (y > 5) & (y < 195))      # thin arms and a trunk 210 m wide
    tilt, slope_down = np.full(G.shape, 15.0, "float32"), DEM + 3.0 * (200 - y)
    got = ice_candidates(ledger(comb, ice=9, seen=9, open=0, bare=0, late=3), tilt, slope_down, P)
    assert max(got, key=lambda c: c.area_km2).status == "confirmed"
    line = (abs(x - 100) < 3) & (y > 5) & (y < 195)                       # snow in a gully: 50 m wide
    got = ice_candidates(ledger(line, ice=9, seen=9, open=0, bare=0, late=3), tilt, slope_down, P)
    assert all(c.status != "confirmed" for c in got)


def test_no_ice_drops_out_when_it_is_divided():
    rng = np.random.default_rng(0)
    from scipy import ndimage as ndi
    for k in range(12):
        z = ndi.gaussian_filter(rng.normal(0, 1, (240, 240)), 9) * 9000 + 5500
        m = ndi.gaussian_filter(rng.normal(0, 1, (240, 240)), 7) > .02
        lab = split_ice(m, z, 10.0, .01)
        big = ndi.binary_opening(m, iterations=4)
        assert (lab[big] > 0).mean() > .995, k


def test_a_glacier_with_two_lobes_stays_one_and_a_ridge_divides():
    y, x = np.mgrid[0:400, 0:400] * 10.0
    # One wide tongue, slightly raised along its middle, that ends in two lobes around a rock.
    tongue = 5000 + .25 * (4000 - y) - 8 * ((x - 2000) / 1000) ** 2
    ice = (abs(x - 2000) < 1000) & (y < 3600)
    rock = (abs(x - 2000) < 250) & (y > 2700)
    lab = split_ice(ice & ~rock, tongue + 400 * rock, 10.0, .01)
    assert len(set(np.unique(lab)) - {0}) == 1
    # Ice on both sides of a ridge: two glaciers, and the line between them runs along the ridge.
    crest = 2000 + 300 * np.sin(y / 900)
    lab = split_ice((x > 300) & (x < 3700) & (y > 300) & (y < 3700), 6000 - .3 * abs(x - crest), 10.0, .01)
    west, east = lab[200, 60], lab[200, 340]
    assert west != east and set(np.unique(lab)) == {0, west, east}
    edge = np.array([np.nonzero(row == east)[0].min() for row in lab[60:340]]) * 10
    assert abs(edge - crest[60:340, 0]).max() < 100


def test_days_are_spread_over_the_year_and_the_years():
    days = plan_looks((date(2025, 10, 15), date(2025, 12, 15)), 2017, DEFAULTS["scan"]["looks"])
    assert {d.start.month for d in days} == {5, 9, 10} and {d.start.year for d in days} == {2017, 2023, 2024, 2025} and [d.old for d in days] == [False] * 5 + [True]


def tile(db, tid="T45-1-1", status="done", rounds=0, planted=None, **px):
    n = dict(total=1048576, outside=0, too_low=0, searched=1048576, few_looks=0, never_seen=0, **{}) | px
    db.insert("tiles", replace=True, id=tid, epsg=32645, x0=480000, y0=3090000, size=10240, status=status, rounds=rounds, pixels=n, planted=planted, looks="[]")


def test_an_unfinished_search_is_never_called_finished(project):
    cfg, db = project
    assert not search.state(cfg, db)["done"]
    good = [dict(km2=.005, found=True, sure=True)] * 50
    tile(db, planted=good)
    assert search.state(cfg, db)["done"]
    tile(db, "T45-1-2", status="failed", planted=good)
    assert "still to be searched" in search.state(cfg, db)["why"][0]
    tile(db, "T45-1-2", planted=[dict(km2=.005, found=False, sure=False)] * 10)
    assert "found again" in search.state(cfg, db)["why"][0]
    tile(db, "T45-1-2", searched=900000, never_seen=148576)
    assert "seen clearly" in search.state(cfg, db)["why"][0]


def test_supervisor_orders_more_days_and_then_stops(project, satellite):
    cfg, db = project
    s = Supervisor(cfg, db, satellite)
    tile(db, searched=1048000, few_looks=576)
    s.check_search()
    assert db.one("SELECT * FROM directives")["action"] == "rescan_tile"
    Scanner(cfg, db, satellite).do_rescan_tile("T45-1-1")
    assert db.one("SELECT status, rounds FROM tiles") == dict(status="more", rounds=1)
    tile(db, rounds=1, searched=1048000, few_looks=576)                     # the extra days did not help: shade that never lifts
    s.check_search()
    assert db.value("SELECT count(*) FROM directives") == 1


def test_a_square_that_keeps_failing_is_never_given_up(project, satellite, monkeypatch):
    cfg, db = project
    s = Scanner(cfg, db, satellite)
    tile(db, status="todo")
    monkeypatch.setattr(s, "plan", lambda: None)                            # only this one square
    monkeypatch.setattr(s, "sweep_tile", lambda t: (_ for _ in ()).throw(OSError("network")))
    for _ in range(6):
        assert s.run() == 1
    assert db.one("SELECT status, tries FROM tiles") == dict(status="failed", tries=6)


def test_a_published_map_only_asks_questions(project):
    _, db = project
    here = project_box(86.90)
    db.insert("candidates", kind="lake", status="rejected", reason="ground is too steep", lon=86.9, lat=27.9, geom=here.wkt, area_km2=.01, evidence={})
    got = search.compare(db, [dict(geom=here, props={}), dict(geom=project_box(86.95), props={})], "lake")
    assert [g["status"] for g in got] == ["rejected", "not on our list"]
    assert db.value("SELECT count(*) FROM candidates") == 1 and db.value("SELECT count(*) FROM sites") == 0


def project_box(lon):
    return box(lon, 27.9, lon + .001, 27.901)


def test_only_the_missing_part_is_fetched(project):
    cfg, db = project

    class Source(Flat):
        def read(self, scene, grid):
            self.asked = grid
            n = grid.shape
            return Chip(grid, np.full((6, *n), .2, "float32"), np.ones(n, bool), np.zeros(n, bool), datetime(2025, 10, 1), "s", "x", 10.0, None)

    src = Source()
    hole = spot(20, 60, 90)
    part = Scanner._gap(G, hole)
    assert (part.width, part.height, part.x0 - G.x0, G.y0 - part.y0) == (20, 20, 900, 600)
    chip = Scanner(cfg, db, src)._read_part(None, G, part, margin=5)
    assert src.asked.shape == (30, 30) and chip.bands.shape == (6, 200, 200)
    assert chip.valid[hole].all() and chip.valid.sum() == 900


def test_days_that_cover_half_a_square_still_count():
    looks = [["a", "2025-10-01", "", False, .48, .10], ["b", "2025-10-09", "", False, .45, .30], ["c", "2025-06-01", "", False, .05, .0], ["d", "2017-10-01", "", True, .5, .0]]
    assert [x[0] for x in Scanner._wide_days(looks)] == ["a", "b"] and Scanner._wide_days([]) == []


def test_the_whole_search_runs_through_the_real_picture_code(archive, project, satellite):
    """Every step that a real search takes, also the painted test lakes, which once crashed here and in no invented world."""
    cfg, db = project
    cfg["scan"].update(year=2023, tile_m=3000, planted_every=1, hidden_ice=False)
    cfg["capture"]["history_start"] = "2020-01"
    lonlat = project_to(box(493000, 3085000, 496000, 3088000))
    cfg["region"].update(only=list(lonlat.bounds), tibet_km=0.0)
    for y in (2020, 2021, 2022, 2023):
        for d in ("06-10", "09-20", "10-20", "10-30", "11-20"):
            archive.add(f"{y}-{d}")
    s = Scanner(cfg, db, satellite)
    s.run()
    s.run()
    assert not db.all("SELECT * FROM log WHERE kind='problem'"), db.all("SELECT text FROM log WHERE kind='problem'")
    assert {t["status"] for t in db.all("SELECT status FROM tiles")} == {"done"}
    assert sum(len(json.loads(t["planted"] or "[]")) for t in db.all("SELECT planted FROM tiles")) > 0
    lakes = db.all("SELECT * FROM candidates WHERE kind='lake' AND status='confirmed'")
    assert len(lakes) == 1 and lakes[0]["country"] == "Nepal" and lakes[0]["area_km2"] == pytest.approx(np.pi * .3 ** 2, rel=.05)


def test_a_mistake_in_one_square_does_not_stop_the_search(project, satellite, monkeypatch):
    cfg, db = project
    s = Scanner(cfg, db, satellite)
    tile(db, status="todo")
    monkeypatch.setattr(s, "plan", lambda: None)
    monkeypatch.setattr(s, "sweep_tile", lambda t: (_ for _ in ()).throw(TypeError("a slip in the code")))
    assert s.run() == 1 and db.value("SELECT status FROM tiles") == "failed"


def test_a_river_is_not_a_lake_but_a_lake_on_a_river_is():
    g = Grid(32645, 480000.0, 3090000.0, 10.0, 700, 700)
    flat, high = np.full(g.shape, 1.0, "float32"), np.full(g.shape, 4450.0, "float32")
    yy, xx = np.mgrid[0:700, 0:700]
    river = abs(yy - 350 - 25 * np.sin(xx / 40)) < 4
    pool = (abs(yy - 362 - 25 * np.sin(300 / 40)) < 3) & (abs(xx - 300) < 6)        # left beside the channel when the water falls
    lake = np.hypot(yy - 350 - 25 * np.sin(500 / 40), xx - 500) < 40
    tarn = np.hypot(yy - 120, xx - 200) < 12
    led = Ledger(g)
    led["must"][:], led["seen"][:], led["open"][:] = 1, 12, 12
    for m, n in ((river, 5), (pool, 6), (lake, 12), (tarn, 12)):
        led["wet"][m] = led["strong"][m] = n
    for k, v in zip(("blue", "green", "red", "nir"), (.08, .10, .07, .02)):
        led[k][:] = round(v * 400)
    got = lake_candidates(led, flat, high, P, learned=knowledge.judge_in_use())
    at = lambda r, c: next(x for x in got if x.geom.buffer(15).contains(Point(g.x0 + c * 10, g.y0 - r * 10)))
    assert at(362 + 25 * np.sin(300 / 40), 300).status == "rejected" and at(362 + 25 * np.sin(300 / 40), 300).reason == "part of a river"
    assert at(120, 200).status == "confirmed" and at(120, 200).evidence["river"] == 0
    alone = Ledger(g, led.data.copy())
    assert not any(x.status == "confirmed" and x.area_km2 < .02 for x in lake_candidates(alone, flat, high, P, learned=knowledge.judge_in_use()) if x.evidence["river"] >= .5)


def test_parts_of_one_long_lake_are_joined(project, satellite):
    cfg, db = project
    s = Scanner(cfg, db, satellite)
    for tid, y in (("a", 3090000), ("b", 3096000)):
        g = project_to(box(480000, y, 484000, y + 9000))
        db.insert("candidates", tile=tid, kind="lake", status="confirmed", lon=g.centroid.x, lat=g.centroid.y, area_km2=36.0, geom=g.wkt, evidence={})
    assert s.join_lakes() == 1
    c = db.all("SELECT * FROM candidates")
    assert len(c) == 1 and c[0]["area_km2"] == pytest.approx(60, rel=.01)


@pytest.mark.parametrize("accept, status", [(.0, "confirmed"), (1.01, "not confirmed")])
def test_the_judge_also_decides_about_lakes_seen_only_in_old_pictures(accept, status):
    m = spot(6)
    led = ledger(m, old_wet=1, old_open=1, ice=9, open=0)
    judge = {**knowledge.judge_in_use(), "accept": accept}
    got = lake_candidates(led, np.full(G.shape, 9.0, "float32"), np.full(G.shape, 5500.0, "float32"), P, learned=judge)
    got = [x for x in got if x.share_of((slice(100, 106), slice(100, 106)), m[100:106, 100:106]) > .3]
    assert got and got[0].evidence["gone"] and "likeness" in got[0].evidence
    assert (got[0].status == "confirmed") == (status == "confirmed")
