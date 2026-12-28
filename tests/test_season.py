"""Same month against same month, the normal year, outliers, and the month folders."""
import csv
import json
import sqlite3
from datetime import date, timedelta
import numpy as np
import pytest
from himalwatch import archive, season
from himalwatch.agents import Analyst, Capturer, Supervisor
from himalwatch.agents.analyst import trend, year_frac
from himalwatch.config import DEFAULTS
from himalwatch.db import DB, now
from himalwatch.geo import Grid
from test_agents import add_site, lake  # noqa: F401  (fixture)


def record(area, years=range(2017, 2027), months=range(1, 13), noise=.01, seed=0, missing=0.0):
    """Made-up measurements: area(t, month, year)."""
    r, out = np.random.default_rng(seed), []
    for y in years:
        for m in months:
            if r.random() >= missing:
                d = f"{y}-{m:02d}-{int(r.integers(1, 28)):02d}"
                t = year_frac(d)
                out.append(dict(date=d, t=t, m=m, area_km2=area(t, m, y) * (1 + r.normal(0, noise)), sigma_km2=.002, flag="ok", zone_clear=1.0, extra={}))
    return out


def tide(t):                        # 50 % between low and high water
    return 1 + .25 * np.sin(2 * np.pi * (t % 1 - .4))


def test_only_the_same_month_or_at_most_31_days_apart_is_ever_compared():
    rows = record(lambda t, m, y: 1.0, missing=.7, seed=5)
    pairs = season.matched_pairs(season.monthly(rows))
    assert len(pairs) > 20
    for a, b, same in pairs:
        assert a["year"] < b["year"]
        assert a["month"] == b["month"] if same else season.season_gap(a["date"], b["date"]) <= 31
    # where two years share a month, nothing but shared months is used
    by = {}
    for a, b, same in pairs:
        by.setdefault((a["year"], b["year"]), set()).add(same)
    assert all(len(v) == 1 for v in by.values())
    assert season.season_gap("2020-12-28", "2024-01-03") == 6
    assert season.season_gap("2020-02-29", "2023-02-28") == 0


def test_season_does_not_leak_into_the_trend():
    """Years with different months missing. Plain yearly averages wander with the months; same-month pairs do not."""
    good, plain = [], []
    for k in range(25):
        rows = record(lambda t, m, y: .3 * tide(t) * (1 + .02 * (t - 2017)), seed=k, missing=.55)
        good.append(season.same_month_trend(season.monthly(rows))["slope"] / .006 - 1)
        ys = sorted({r["date"][:4] for r in rows})
        plain.append(trend([int(y) for y in ys], [np.median([r["area_km2"] for r in rows if r["date"][:4] == y]) for y in ys])["slope"] / .006 - 1)
    assert np.std(good) < .2 and np.std(plain) > 3 * np.std(good) and abs(np.mean(good)) < .1


def test_a_seasonal_lake_without_change_is_not_called_changing():
    alarms = 0
    for k in range(80):
        r = np.random.default_rng(500 + k)
        good_year = {y: 1 + r.normal(0, .02) for y in range(2017, 2027)}         # wet and dry years: all months move together
        alarms += season.same_month_trend(season.monthly(record(lambda t, m, y: tide(t) * good_year[y], seed=k, missing=.3)))["p"] < .05
    assert alarms <= 8


def test_normal_year_is_learned_and_growth_is_not_mistaken_for_season():
    n = season.NormalYear(rows := record(lambda t, m, y: tide(t) * (1 + .08 * (t - 2017)), noise=.005))
    p = season.seasonal_pattern(rows, n)
    assert p["swing"] == pytest.approx(50, abs=5) and p["high_month"] in (8, 9) and p["low_month"] in (2, 3)
    assert max(p["swing_by_year"].values()) - min(p["swing_by_year"].values()) < 8
    flat = record(lambda t, m, y: np.exp(.1 * (t - 2017)), noise=.003)
    assert season.seasonal_pattern(flat, season.NormalYear(flat))["swing"] < 2


def test_outlier_is_judged_by_its_own_time_of_year():
    rows = record(lambda t, m, y: tide(t), noise=.01, seed=2)
    low = min(rows, key=lambda r: r["area_km2"])
    assert season.find_outliers(rows) == []                    # low water in spring is normal, not odd
    sept = next(r for r in rows if r["date"].startswith("2021-09"))
    sept["area_km2"] = low["area_km2"]                                                  # the same size in September is odd
    found = season.find_outliers(rows)
    assert [o["date"] for o in found] == [sept["date"]] and -45 < found[0]["off_pct"] < -30 and found[0]["other_years"] == 9


def test_second_picture_decides_whether_an_outlier_is_real():
    rows = record(lambda t, m, y: tide(t), noise=.01, seed=2)
    odd = next(r for r in rows if r["date"].startswith("2021-09"))
    odd["area_km2"] *= .7
    d = date.fromisoformat(odd["date"]) + timedelta(days=10)
    for size, flag, word in ((.7, "unusual", "real"), (1.0, "outlier", "bad picture")):
        extra = {**odd, "date": d.isoformat(), "t": year_frac(d.isoformat()), "m": d.month, "area_km2": tide(year_frac(d.isoformat())) * size}
        both = sorted([dict(r, flag="ok") for r in rows] + [extra], key=lambda r: r["date"])
        got = {o["date"]: o for o in season.find_outliers(both)}
        assert got[odd["date"]]["verdict"].startswith(word)
        assert next(r for r in both if r["date"] == odd["date"])["flag"] == flag


def test_shadow_that_returns_every_december_is_never_called_real():
    rows = record(lambda t, m, y: 1.0, noise=.005, seed=4)
    for r in rows:
        r["extra"] = {"dark": .3 if r["date"][:7] in ("2024-12", "2025-01") else 0.0}
        r["area_km2"] *= 1.3 if r["extra"]["dark"] else 1.0
        r["zone_clear"] = 1.0
    found = season.find_outliers(rows, explain=lambda r, rs: Analyst.likely_cause(r, rs, True))
    assert len(found) == 2 and all(o["verdict"].startswith("not a change") and "shadow" in o["cause"] for o in found)
    assert all(r["flag"] == "outlier" for r in rows if r["extra"]["dark"])


def test_dry_season_is_not_a_flood_but_a_real_drainage_is():
    seasonal = record(lambda t, m, y: .4 if m in (6, 7, 8, 9, 10) else .22, noise=.01)
    events, doubted = Analyst.sudden_losses(seasonal, .3)
    assert events == [] and doubted and "season" in doubted[-1]["why"]
    drained = record(lambda t, m, y: (.4 if m in (6, 7, 8, 9, 10) else .22) * (.4 if t > 2022.6 else 1), noise=.01)
    events, _ = Analyst.sudden_losses(drained, .3)
    assert len(events) == 1 and events[0]["after"][:4] == "2022" and 55 <= events[0]["lost_pct"] <= 65


def test_lake_open_in_a_month_when_it_is_always_frozen():
    rows = [dict(date=f"{y}-02-10", flag="frozen") for y in range(2017, 2026)] + [dict(date="2026-02-10", flag="ok")]
    assert season.odd_ice(rows) == [dict(date="2026-02-10", frozen=False, other_years=9)]
    late = [dict(date=f"{y}-12-05", flag="ok") for y in range(2017, 2026)] + [dict(date="2026-12-28", flag="frozen")]
    assert season.odd_ice(late) == []                    # frozen, but three weeks later in the season than the others


# -- folders ---------------------------------------------------------------------------------------------------
def test_twelve_month_folders_per_site(archive_pics):
    cfg, db, _ = archive_pics
    site = cfg.path("images", "L1_Imja-Tsho")
    assert sorted(p.name for p in site.iterdir()) == [archive.month_folder(m) for m in range(1, 13)]
    assert sorted(p.name for p in (site / "10-Oct").iterdir()) == ["2022-10-25.jpg", "2022-10-25.tif", "2023-10-25.jpg", "2023-10-25.tif"]
    for r in db.all("SELECT date, path FROM images"):
        assert r["path"] == f"images/L1_Imja-Tsho/{archive.month_folder(int(r['date'][5:7]))}/{r['date']}.tif" and cfg.path(r["path"]).exists()


@pytest.fixture
def archive_pics(archive, lake):  # noqa: F811
    cfg, db, src = lake
    db.run("UPDATE sites SET name='Imja Tsho'")
    cfg["capture"]["history_start"] = "2022-10"
    for d in ("2022-10-25", "2023-05-20", "2023-10-25"):
        archive.add(d)
    Capturer(cfg, db, src, today=date(2023, 10, 31)).run()
    return cfg, db, src


def test_index_and_site_tables(archive_pics):
    cfg, db, src = archive_pics
    Analyst(cfg, db, src).run()
    row = next(csv.DictReader(cfg.path("images", "INDEX.csv").open()))
    assert row["folder"] == "L1_Imja-Tsho" and (row["Oct"], row["May"], row["Jan"], row["pictures"]) == ("2", "1", "0", "3")
    table = list(csv.DictReader(cfg.path("analysis", "L1_Imja-Tsho", "all_pictures.csv").open()))
    assert [r["month"] for r in table] == ["May", "Oct", "Oct"] and cfg.path(table[0]["picture"]).exists()


def test_pictures_from_the_first_version_are_moved(archive_pics):
    cfg, db, _ = archive_pics
    for r in db.all("SELECT * FROM images"):                    # put them back the way version 0.1 stored them
        old = f"images/L1/v1_{r['date']}.tif"
        cfg.path("images/L1").mkdir(exist_ok=True)
        cfg.path(r["path"]).rename(cfg.path(old))
        cfg.path(r["path"]).with_suffix(".jpg").unlink()
        db.run("UPDATE images SET path=? WHERE id=?", old, r["id"])
    assert archive.tidy(cfg, db) == 3 and archive.tidy(cfg, db) == 0
    assert not cfg.path("images/L1").exists()
    assert all(cfg.path(r["path"]).exists() and cfg.path(r["path"]).with_suffix(".jpg").exists() for r in db.all("SELECT path FROM images"))


def test_a_new_frame_moves_old_pictures_out_of_the_month_folders(archive_pics):
    cfg, db, src = archive_pics
    c = Capturer(cfg, db, src, today=date(2023, 10, 31))
    c.do_reframe("L1", [494000, 3085900, 495200, 3087000])
    assert not list(cfg.path("images").rglob("*.tif")) and len(list(cfg.path("old_frames").rglob("*.tif"))) == 3
    c.run()
    assert len(list(cfg.path("images").rglob("*.tif"))) == 3


def test_supervisor_asks_for_a_second_picture_from_the_same_month(archive, archive_pics):
    cfg, db, src = archive_pics
    o = dict(date="2023-10-25", off_pct=-20.0, cause="haze", checked=False, verdict="not confirmed: no second picture close to it")
    db.insert("analyses", site_id="L1", model=1, behaviour="stable", result={"outliers": [o]}, created=now())
    sup = Supervisor(cfg, db, src)
    sup.check_outliers()
    sup.check_outliers()                                        # asking twice changes nothing
    assert db.value("SELECT count(*) FROM directives WHERE action='second_picture'") == 1
    archive.add("2023-10-15")
    archive.add("2023-10-23")                                   # only two days away: not allowed
    Capturer(cfg, db, src, today=date(2023, 10, 31)).mailbox()
    assert sorted(r["date"] for r in db.all("SELECT date FROM images WHERE month='2023-10'")) == ["2023-10-15", "2023-10-25"]


def test_project_from_the_first_version_opens(tmp_path):
    p = tmp_path / "x.db"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE sites(id TEXT PRIMARY KEY, kind TEXT, name TEXT)")
    con.execute("CREATE TABLE measurements(image_id INT, model INT, site_id TEXT, date TEXT, flag TEXT, area_km2 REAL, sigma_km2 REAL, zone_clear REAL, extra TEXT)")
    con.commit()
    con.close()
    db = DB(p)
    db.one("SELECT folder FROM sites")
    db.one("SELECT usual_km2, season_pct FROM measurements")


# -- a lake that is covered is not a smaller lake --------------------------------------------------------------
def _views(tmp_path, pictures, n=40):
    """An analyst with one lake of 20 by 20 pixels. `pictures`: (date, kind of picture)."""
    import json as js
    import zlib
    from himalwatch.agents import analyst as an
    from himalwatch.config import Config
    from himalwatch.db import DB
    from himalwatch.geo import project
    from shapely.geometry import box
    tmp_path.mkdir(exist_ok=True)
    cfg = Config(tmp_path)
    db = DB(tmp_path / "t.db")
    geo = project(box(500100, 3099700, 500300, 3099900), 32645, 4326)
    db.insert("sites", id="L1", kind="lake", status="confirmed", confidence=1, lon=geo.centroid.x, lat=geo.centroid.y, epsg=32645, geom=geo.wkt, area_km2=.04)
    db.insert("frames", site_id="L1", version=1, epsg=32645, x0=500000, y0=3100000, res=10, width=n, height=n)
    a = Analyst(cfg, db, type("S", (), {"simulated": True})())
    for i, (day, kind) in enumerate(pictures, 1):
        v = np.full((n, n), an.GROUND, "uint8")
        v[10:30, 10:30] = an.LAKE
        if kind == "half ice":
            v[10:20, 10:30] = an.WHITE
        elif kind == "a little ice":
            v[10:11, 10:30] = an.WHITE
        elif kind == "glare":
            v[10:30, 10:28] = an.GLARE
        elif kind == "half dry":
            v[10:20, 10:30] = an.GROUND
        elif kind == "empty":
            v[10:30, 10:30] = an.GROUND
        elif kind == "joined by shade":
            v[5:35, 5:35] = an.LAKE
        elif kind == "snow":
            v[:] = an.WHITE
        db.insert("images", id=i, site_id="L1", frame=1, date=day, month=day[:7], scene=str(i), provider="t", gsd=10, clear=1, usable=1, path="x")
        db.insert("measurements", image_id=i, model=1, site_id="L1", date=day, flag="ok", area_km2=float((v == an.LAKE).sum()) / 1e4, sigma_km2=.0003, zone_clear=1, extra=js.dumps({"first": "ok"}))
        db.insert("views", image_id=i, model=1, h=n, w=n, data=zlib.compress(v.tobytes()))
    return a.study_site(db.one("SELECT * FROM sites"), 1)


OPEN = [(f"{y}-{m:02d}-15", "open") for y in (2019, 2020, 2021, 2022) for m in (6, 7, 9, 10)]


def test_ice_snow_and_glare_do_not_make_a_lake_smaller(tmp_path):
    r = _views(tmp_path, sorted(OPEN + [("2021-11-15", "half ice"), ("2021-12-15", "snow"), ("2022-01-15", "snow"), ("2022-02-15", "half ice"), ("2022-08-15", "glare")]))
    by = {x["date"]: x for x in r["rows"]}
    assert by["2021-11-15"]["flag"] == by["2021-12-15"]["flag"] == by["2022-01-15"]["flag"] == "frozen" and by["2022-08-15"]["flag"] == "glare"
    assert r["events"] == [] and r["emptied"] == [] and r["outliers"] == [] and r["annual"] == [.04] * 4


def test_a_little_ice_is_counted_as_lake(tmp_path):
    r = _views(tmp_path, sorted(OPEN + [("2021-11-15", "a little ice")]))
    x = next(x for x in r["rows"] if x["date"] == "2021-11-15")
    assert x["flag"] == "ok" and x["area_km2"] == pytest.approx(.04)


def test_winter_shade_that_joins_a_lake_is_not_a_larger_lake(tmp_path):
    r = _views(tmp_path, sorted(OPEN + [(f"{y}-12-20", "joined by shade") for y in (2019, 2020, 2021)] + [("2022-08-15", "joined by shade")]))
    by = {x["date"]: x["flag"] for x in r["rows"]}
    assert [by[f"{y}-12-20"] for y in (2019, 2020, 2021)] == ["shade"] * 3 and by["2022-08-15"] != "shade" and r["annual"][:3] == [.04] * 3


def test_dry_ground_does_make_a_lake_smaller(tmp_path):
    r = _views(tmp_path, OPEN[:12] + [(d, "empty") for d, _ in OPEN[12:]])
    assert r["events"] and r["events"][0]["lost_pct"] == 100 and all(x["flag"] == "ok" for x in r["rows"])
    r = _views(tmp_path / "b", OPEN[:9] + [("2021-07-15", "empty"), ("2021-09-15", "empty")])
    assert [(e["after"], e["by"]) for e in r["emptied"]] == [("2021-06-15", "2021-07-15")]


def test_a_lake_that_fills_is_told_once_and_a_season_is_not_told():
    row = lambda d, a: dict(date=d, area_km2=a, sigma_km2=.001, t=year_frac(d), flag="ok")
    calm = [row(f"{y}-{m:02d}-10", a) for y in range(2018, 2025) for m, a in ((5, .02), (6, .05), (7, .10), (9, .01))]
    assert Analyst.filled(calm) == []                                       # the same rise and fall every year
    got = Analyst.filled([row(f"{y}-{m:02d}-10", .002) for y in range(2018, 2025) for m in (5, 6, 7, 9)] + [row("2025-05-14", .015), row("2025-06-10", .11), row("2025-07-05", .28), row("2025-07-20", .29)])
    assert [(g["date"], g["record"], g["sure"]) for g in got] == [("2025-06-10", True, True), ("2025-07-05", True, True)]


def test_muddy_water_is_not_ice_and_ice_is_not_muddy_water():
    from datetime import datetime, timezone
    from himalwatch.detect import Terrain, black_water, mirror, muddy_water, water_under_glare
    from himalwatch.sources.base import Chip
    g = Grid(32645, 0, 100, 10, 7, 1)
    # muddy lake, grey lake ice, snow, moraine, black lake, mirrored sun, clear lake: medians measured in real pictures of 2024 to 2026
    px = [(.139, .178, .199, .139, .031, .028), (.216, .209, .181, .103, .012, .013), (.868, .855, .826, .699, .028, .028), (.156, .185, .195, .210, .238, .213),
          (-.021, -.014, -.016, -.008, .002, .004), (.163, .163, .152, .136, .144, .134), (.109, .150, .132, .043, .007, .009)]
    c = Chip(g, np.array(px, "float32").T[:, None, :], np.ones((1, 7), bool), np.zeros((1, 7), bool), datetime(2025, 7, 5, tzinfo=timezone.utc), "x", "t")
    ter, p = Terrain(np.zeros((1, 7)), np.zeros((1, 7)), np.zeros((1, 7), bool)), DEFAULTS["detect"]
    assert muddy_water(c, ter, p)[0].tolist() == [True] + [False] * 6
    assert black_water(c, ter, p)[0].tolist() == [False] * 4 + [True, False, False]
    assert mirror(c)[0].tolist() == [False] * 5 + [True, False]
    # lakes with part of the sun in them (August 2025, June 2019 and 2026), the moraine beside them, and snow
    px = [(.211, .212, .120, .079, .075, .067), (.393, .425, .420, .293, .223, .193), (.146, .227, .243, .126, .075, .078), (.234, .266, .285, .296, .356, .353), (.868, .855, .826, .699, .028, .028)] + [(.2, .2, .2, .2, .2, .2)] * 2
    c = Chip(g, np.array(px, "float32").T[:, None, :], c.valid, c.cloud, c.when, "x", "t", 10, (120, 70))
    assert water_under_glare(c, ter, p)[0].tolist() == [True] * 3 + [False] * 4
    c.sun = (160, 40)
    assert not water_under_glare(c, ter, p).any()                             # in autumn the sun is too low for that


def test_fresh_snow_is_not_a_larger_glacier(tmp_path):
    """The real case: three glaciers seemed to grow by 16 to 43 % because the last two autumns were snowy."""
    import zlib
    from himalwatch.agents.analyst import GROUND, WHITE
    from himalwatch.config import Config
    db, n = DB(tmp_path / "t.db"), 80
    db.insert("frames", site_id="G", version=1, epsg=32645, res=20, x0=0, y0=0, width=n, height=n)
    rows, r = [], np.random.default_rng(1)
    for y in range(2018, 2027):
        for m in (9, 10, 11):
            v, late = np.full((n, n), GROUND, "uint8"), y >= 2025 and m > 9
            v[:40, 20:60] = WHITE
            if late:
                v[30:70, 10:70][r.random((40, 60)) < .7] = WHITE                # snow on the ground below and beside it
            i, d = len(rows) + 1, f"{y}-{m:02d}-15"
            db.insert("images", id=i, site_id="G", frame=1, date=d, month=d[:7], scene=str(i), provider="t", gsd=20, clear=1, usable=1, path="x")
            db.insert("views", image_id=i, model=1, h=n, w=n, data=zlib.compress(v.tobytes()))
            rows.append(dict(image_id=i, site_id="G", date=d, m=m, t=year_frac(d), flag="ok", extra={}))
    Analyst(Config(tmp_path), db, None).fresh_snow(rows, 1)
    assert [x["date"][:7] for x in rows if x["flag"] == "snow"] == ["2025-10", "2025-11", "2026-10", "2026-11"]


def test_a_pond_that_dries_every_spring_has_not_drained():
    """The real case: a pond near Thame, empty from winter to June and full again each monsoon."""
    size = {1: 0, 3: 0, 4: 0, 5: .002, 6: .008, 7: .042, 8: .041, 9: .040, 10: .034, 11: .026}
    rows = record(lambda t, m, y: size[m] + .0005, months=list(size), seed=4)
    for y in (2017, 2018, 2019, 2020, 2021, 2022, 2023):                        # its dry months were frozen, or cloudy, until 2024
        rows = [r for r in rows if not (r["date"][:4] == str(y) and r["m"] < 7)]
    sure, _ = Analyst.sudden_losses(rows, .3)
    assert not sure
    dead = [r for r in rows if r["date"] < "2025-10"] + [{**r, "area_km2": r["area_km2"] * .2} for r in rows if r["date"] >= "2025-10"]
    sure, _ = Analyst.sudden_losses(dead, .3)
    assert len(sure) == 1 and sure[0]["after"].startswith("2025-0")
