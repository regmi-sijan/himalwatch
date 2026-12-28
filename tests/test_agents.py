import json
from datetime import date, timedelta
import numpy as np
import pytest
from himalwatch.agents import Analyst, Capturer, Scanner, Supervisor
from himalwatch.agents.analyst import fdr, trend
from himalwatch.agents.base import Interrupted
from himalwatch.db import now
from himalwatch.geo import Grid, load_region, tiles_over
from himalwatch.models import champion
from himalwatch.plugins import dry_run, fingerprint, load_approved


def add_site(db, geom, sid="L1", kind="lake"):
    from shapely.geometry import Polygon
    c, b = geom.representative_point(), geom.bounds
    db.insert("sites", id=sid, kind=kind, status="confirmed", confidence=.9, lon=c.x, lat=c.y, minlon=b[0], minlat=b[1], maxlon=b[2], maxlat=b[3],
              epsg=32645, geom=geom.wkt, area_km2=.28, created=now())


@pytest.fixture
def lake(project, satellite):
    from shapely.geometry import Point
    from himalwatch.geo import project as to
    cfg, db = project
    add_site(db, to(Point(494560, 3086440).buffer(300), 32645, 4326))
    return cfg, db, satellite


def test_frame_is_at_least_two_and_a_half_times_the_site():
    for w, h in ((800, 500), (3100, 9000), (40, 60)):
        g = Grid.around((0, 0, w, h), 32645, 10, 2.5, 1200, 30000)
        assert g.width * 10 >= 2.5 * w and g.height * 10 >= 2.5 * h


def test_country_grid_covers_nepal():
    tiles = list(tiles_over(load_region("builtin"), 10240))
    assert 1300 < len(tiles) < 2300                       # 147,000 km2 plus the edges
    assert {t[1] for t in tiles} == {32644, 32645}


def test_never_more_often_than_weekly_and_always_the_same_frame(archive, lake):
    cfg, db, src = lake
    cfg["capture"].update(cadence="weekly", history_start="2023-10")
    for d in range(1, 31, 2):
        archive.add(f"2023-10-{d:02d}")
    cap = Capturer(cfg, db, src, today=date(2023, 10, 31))
    cap.run()
    days = [date.fromisoformat(r["date"]) for r in db.all("SELECT date FROM images ORDER BY date")]
    assert 3 <= len(days) <= 5 and min(b - a for a, b in zip(days, days[1:])) >= timedelta(days=7)
    from himalwatch.sources.base import Chip
    assert len({Chip.load(cfg.path(r["path"])).grid for r in db.all("SELECT path FROM images")}) == 1
    before = len(days)
    cap.run()                                             # a second round must not take them again
    assert db.value("SELECT count(*) FROM images") == before


def test_monthly_picks_the_clear_day(archive, lake):
    cfg, db, src = lake
    cfg["capture"]["history_start"] = "2023-10"
    archive.add("2023-10-05", cloudy=True, cloud=2)       # the archive calls this scene nearly cloud-free, but not here
    archive.add("2023-10-25", cloud=30)
    Capturer(cfg, db, src, today=date(2023, 10, 31)).run()
    assert [r["date"] for r in db.all("SELECT date FROM images")] == ["2023-10-25"]


def test_stop_file_and_pause_interrupt_the_work(archive, lake):
    cfg, db, src = lake
    cfg["capture"]["history_start"] = "2023-10"
    archive.add("2023-10-25")
    cfg.path("STOP").write_text("x")
    with pytest.raises(Interrupted):
        Capturer(cfg, db, src, today=date(2023, 10, 31)).run()
    cfg.path("STOP").unlink()
    db.meta("pause:capturer", "test")
    with pytest.raises(Interrupted):
        Capturer(cfg, db, src, today=date(2023, 11, 30)).checkpoint()


def test_supervisor_stops_a_failing_scan(project, satellite):
    cfg, db = project
    s = Supervisor(cfg, db, satellite)
    got = [s.watch("scanner", "tile", {"status": "failed", "tile": str(i)}) for i in range(5)]
    assert got == [None] * 4 + ["stop"]


def test_supervisor_pauses_the_analyst_when_the_sensor_jumps(project, satellite):
    cfg, db = project
    for site in range(6):
        for y in range(2018, 2026):
            db.insert("images", site_id=f"L{site}", frame=1, date=f"{y}-10-15", month=f"{y}-10", provider="earthsearch-l2a", usable=1,
                      dark_nir=.05 + (.1 if y >= 2022 else 0))
    Supervisor(cfg, db, satellite).check_analyst()
    assert "January 2022" in db.meta("pause:analyst")


def series(values, start=2017, sigma=.004, ice=0.0):
    return [dict(area_km2=v, sigma_km2=sigma, date=f"{start + i // 6}-{5 + i % 6:02d}-15", t=start + i // 6 + (4 + i % 6) / 12, flag="ok", extra={"ice": ice}) for i, v in enumerate(values)]


def test_sudden_loss_is_dated_and_noise_is_not_an_event():
    rng = np.random.default_rng(0)
    calm = .4 + rng.normal(0, .006, 60)
    assert Analyst.sudden_losses(series(calm), .3) == ([], [])
    drop = calm.copy()
    drop[31:] -= .25
    e, _ = Analyst.sudden_losses(series(drop), .3)
    assert len(e) == 1 and e[0]["after"] == "2022-05-15" and e[0]["by"] == "2022-06-15" and 55 < e[0]["lost_pct"] < 70
    drop[31] = .27                                        # a hazy picture halfway must widen the period, not set the date
    e, _ = Analyst.sudden_losses(series(drop), .3)
    assert (e[0]["after"], e[0]["by"]) == ("2022-05-15", "2022-07-15")
    dip = calm.copy()
    dip[30] = .1                                          # one bad picture
    assert Analyst.sudden_losses(series(dip), .3) == ([], [])


def test_trend_and_false_alarm_control():
    t = trend(range(2017, 2026), [1 + .05 * i for i in range(9)])
    assert t["slope"] == pytest.approx(.05) and t["p"] < .001
    rng = np.random.default_rng(1)
    p = [trend(range(9), rng.normal(0, 1, 9))["p"] for _ in range(400)]
    assert sum(x < .05 for x in p) > 5 and sum(fdr(p, .05)) <= 2


def test_log_cannot_be_rewritten(project):
    _, db = project
    db.log("supervisor", "info", "hello")
    for sql in ("DELETE FROM log", "UPDATE log SET text='x'"):
        with pytest.raises(Exception, match="append-only"):
            db.run(sql)


GOOD = "import numpy as np\nNAME='wet'\nKIND='lake'\ndef measure(bands, clear, dem, outline, res):\n    return {'mean_nir': float(bands[3][outline].mean()) if outline.any() else 0.0}\n"


def test_new_code_runs_only_after_approval_and_never_after_a_change(project):
    cfg, db = project
    f = cfg.path("plugins", "plugin_1.py")
    f.write_text(GOOD)
    n = db.insert("proposals", kind="plugin", title="t", why="w", path="proposals/plugin_1.py", sha256=fingerprint(f), status="waiting", created=now())
    assert load_approved(cfg, db) == []
    db.run("UPDATE proposals SET status='approved' WHERE id=?", n)
    assert [m.NAME for m in load_approved(cfg, db)] == ["wet"]
    f.write_text(GOOD + "# changed\n")
    assert load_approved(cfg, db) == []
    assert dry_run(f)[0]
    f.write_text("NAME=1")
    assert not dry_run(f)[0]


class FakeClaude:
    """Stands in for the Anthropic client."""

    def __init__(self, answer, stop="end_turn"):
        self.answer, self.stop, self.calls, self.messages = answer, stop, [], self

    def create(self, **kw):
        from types import SimpleNamespace as N
        self.calls.append(kw)
        return N(content=[N(type="text", text=json.dumps(self.answer))], stop_reason=self.stop, usage=N(input_tokens=200_000, output_tokens=10_000, server_tool_use=None))


def test_claude_reviews_within_budget_and_can_only_pick_from_the_list(project, satellite):
    from himalwatch.brain import Brain
    cfg, db = project
    from shapely.geometry import box
    add_site(db, box(86.9, 27.8, 86.91, 27.81))
    fake = FakeClaude({"summary": "ok", "directives": [{"action": "remeasure", "id": "L1", "reason": "r"}, {"action": "remeasure", "id": "nowhere", "reason": "r"}], "ideas": []})
    cfg["claude"]["monthly_budget_usd"] = 1.5
    brain = Brain(cfg, db, fake)
    s = Supervisor(cfg, db, satellite, brain=brain)
    s.think()
    assert [d["args"] for d in db.all("SELECT args FROM directives")] == ['{"site": "L1"}']
    assert brain.spent() == pytest.approx(.2 * 4 + .01 * 20)              # $1.00 at Opus prices
    assert fake.calls[0]["output_config"]["format"]["type"] == "json_schema"
    brain.ask("x", "claude-opus-5-6", "again", {"type": "object"})
    assert not brain.available and brain.ask("x", "claude-opus-5-6", "third") is None and len(fake.calls) == 2


def test_cut_off_answers_are_ignored(project):
    from himalwatch.brain import Brain
    cfg, db = project
    assert Brain(cfg, db, FakeClaude({"a": 1}, "max_tokens")).ask("x", "claude-opus-5-6", "q", {"type": "object"}) is None


def test_literature_parser_keeps_relevant_papers():
    from himalwatch.literature import parse
    items = [{"title": ["Expansion of <i>glacial</i> lakes &amp; floods"], "DOI": "10.1/A", "issued": {"date-parts": [[2021, 3]]}},
             {"title": ["Cooking rice"], "DOI": "10.1/B", "issued": {"date-parts": [[2020]]}}, {"title": ["Zooplankton of mountain lakes"], "DOI": "10.1/D"}, {"DOI": "10.1/C"}]
    items[0]["abstract"] = "<jats:p>Lakes  grew.</jats:p>"
    assert parse({"items": items}) == [{"abstract": "Lakes grew.", "doi": "10.1/a", "title": "Expansion of glacial lakes & floods", "year": 2021, "journal": ""}]


def test_a_busy_paper_index_is_asked_again_and_then_left_alone(project):
    from types import SimpleNamespace as NS
    from himalwatch import literature
    calls = []
    busy, fine = NS(status_code=429, headers={}), NS(status_code=200, headers={}, raise_for_status=lambda: None, json=lambda: {"message": {"items": [{"title": ["Glacier retreat"], "DOI": "10.1/x"}]}})
    http = lambda answers: NS(get=lambda *a, **k: (calls.append(1), answers.pop(0))[1])
    assert len(literature.search(project[1], "x", http=http([busy, fine]), patience=(0, 0))) == 1 and len(calls) == 2
    with pytest.raises(literature.Busy):
        literature.search(project[1], "x", http=http([busy] * 3), patience=(0, 0))


def test_pilot_path_finds_measures_and_reports(archive, project, satellite):
    """look here -> photograph -> measure -> report, through the real-imagery code."""
    from himalwatch.dashboard import build
    from himalwatch.geo import _tf
    cfg, db = project
    cfg["capture"]["history_start"], cfg["scan"]["year"], cfg["scan"]["find"] = "2018-05", 2023, ["lake"]
    for y in range(2018, 2024):
        for m in ("06-10", "09-12", "10-20"):
            archive.add(f"{y}-{m}")
    s = Scanner(cfg, db, satellite)
    lon, lat = _tf(32645, 4326).transform(494560, 3086440)
    assert "km2" in s.do_look_here(lon, lat, "Test Tsho")
    Capturer(cfg, db, satellite, today=date(2023, 12, 1)).run()
    Analyst(cfg, db, satellite).run()
    r = json.loads(db.value("SELECT result FROM analyses"))
    assert r["years"] == list(range(2018, 2024)) and r["behaviour"] == "stable"
    assert np.allclose(r["annual"], np.pi * .3 ** 2, rtol=.04)
    satellite.region = lambda: None
    page = build(cfg, db, satellite, single_file=True).read_text()
    assert "Test Tsho" in page and "Test world" in page          # the wording exists, but only shows for simulated data
    assert '"simulated":false' in page


def test_going_back_to_an_older_model(project):
    cfg, db = project
    v = champion(db, cfg)[0]
    db.run("UPDATE models SET status='retired'")
    db.insert("models", kind="rules", spec=dict(cfg["detect"], ndwi_min=.2), status="champion", score={}, created=now())
    assert champion(db, cfg)[2]["ndwi_min"] == .2
    from himalwatch.cli import main
    main(["--project", str(cfg.root), "rollback", str(v)])
    assert champion(db, cfg)[0] == v


def test_exam_punishes_lakes_drawn_too_wide(satellite, archive):
    """A model one pixel too generous all round must not look perfect."""
    from himalwatch.agents.supervisor import exam
    from himalwatch.detect import Terrain
    from himalwatch.config import DEFAULTS
    from himalwatch.models import Rules
    from scipy import ndimage as ndi
    from test_satellite import VIEW
    archive.add("2023-10-20")
    chip = satellite.read(satellite.search(VIEW.lonlat_box(), date(2023, 1, 1), date(2023, 12, 31))[0], VIEW)
    ter = Terrain.of(chip, satellite.dem(VIEW))
    truth = (chip.band("nir") < .1).astype("uint8")

    class Wide(Rules):
        def predict(self, chip, ter):
            p = super().predict(chip, ter)
            p[1] = ndi.grey_dilation(p[1], 3)
            return p
    good, wide = exam(Rules(DEFAULTS["detect"]), [(chip, ter, truth)])[0], exam(Wide(DEFAULTS["detect"]), [(chip, ter, truth)])[0]
    assert good[0] > .98 and abs(good[1]) < .01
    assert wide[0] < .95 and wide[1] > .05


def test_months_that_one_archive_lacks_come_from_the_next(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from himalwatch.config import Config
    from himalwatch.sources.base import Scene
    from himalwatch.sources.satellite import SatelliteSource
    src, asked = SatelliteSource(Config(tmp_path)), []
    have = {"earthsearch-c1": ("2022-01", "2022-02", "2022-12"), "earthsearch-l2a": ("2022-01", "2022-05", "2022-06"), "planetary-s2": ()}

    def search_one(name, box, a, b):
        asked.append((name, str(a), str(b)))
        return [Scene(f"{name} {m}", datetime.fromisoformat(m + "-10").replace(tzinfo=timezone.utc), 5, name, items=[]) for m in have[name] if str(a) <= m + "-10" <= str(b)]
    monkeypatch.setattr(src, "_search_one", search_one)
    got = src.by_month((85, 28, 86, 29), [f"2022-{m:02d}" for m in range(1, 13)])
    assert {m: v[0].provider for m, v in got.items() if v} == {"2022-01": "earthsearch-c1", "2022-02": "earthsearch-c1", "2022-12": "earthsearch-c1",
                                                              "2022-05": "earthsearch-l2a", "2022-06": "earthsearch-l2a"}
    assert ("earthsearch-l2a", "2022-03-01", "2022-11-30") in asked and not any(n == "planetary-landsat" for n, *_ in asked)
    monkeypatch.setattr(src, "_search_one", lambda *a: (_ for _ in ()).throw(__import__("requests").ConnectionError("offline")))
    with pytest.raises(ConnectionError):
        src.by_month((85, 28, 86, 29), ["2022-01"])


def test_a_lake_that_fills_is_told_once_to_a_person(project, satellite):
    from shapely.geometry import Point
    cfg, db = project
    add_site(db, Point(85.65, 28.40).buffer(.003), "L9")
    full = dict(date="2025-07-05", km2=.283, usual_km2=.002, years=5, record=True, sure=True)
    gone = dict(after="2025-07-05", by="2025-09-23", before_km2=.283, after_km2=.099, lost_pct=65, days=80, sure=True)
    db.insert("analyses", site_id="L9", model=1, behaviour="unclear", result=dict(filled=[full], emptied=[]), created=now())
    s = Supervisor(cfg, db, satellite)
    s.warn()
    s.warn()
    said = lambda: [r["text"] for r in db.all("SELECT text FROM log WHERE kind='warning' ORDER BY id")]
    assert len(said()) == 1 and "0.283 km2" in said()[0] and "never been so large" in said()[0]
    db.run("UPDATE analyses SET result=?", json.dumps(dict(filled=[full], emptied=[gone])))
    s.warn()
    assert len(said()) == 2 and "80 days later" in said()[1]
    from himalwatch.dashboard import newest
    told = [dict(at="", text=x) for x in ("L9: 0.283 km2 of water on 2025-07-05. A second picture shows much water too.", "L9: 0.283 km2 of water on 2025-07-05. Only one picture shows it so far.",
                                          "L9: 0.283 km2 of water on 2025-07-05 were down to 0.099 km2 80 days later.")]
    assert newest(told) == [told[0], told[2]]


def test_a_glacier_is_photographed_in_autumn_on_the_day_with_the_least_snow(archive, project, satellite, monkeypatch):
    from shapely.geometry import Point
    from himalwatch.geo import project as to
    cfg, db = project
    ring = to(Point(494560, 3086440).buffer(300), 32645, 4326)
    add_site(db, ring, "G1", "glacier")
    add_site(db, ring, "L1", "lake")
    cfg["capture"].update(cadence="monthly", history_start="2023-10")
    for d in (3, 8, 13, 18):
        archive.add(f"2023-10-{d:02d}")
    snow = {3: .9, 8: .5, 13: .2, 18: .7}

    def peek(sc, grid):
        sc.white = snow[sc.day.day]
        return 1.0
    monkeypatch.setattr(satellite, "peek", peek)
    Capturer(cfg, db, satellite, today=date(2023, 10, 31)).run()
    assert db.value("SELECT date FROM images WHERE site_id='G1'") == "2023-10-13"
    assert db.value("SELECT date FROM images WHERE site_id='L1'") != "2023-10-13"        # a lake takes the first clear day


def test_famous_lakes_outside_the_chosen_region_are_left_alone(project, monkeypatch):
    """The real case: a test limited to one square near Langtang went to look for Imja Tsho, 130 km away."""
    from himalwatch import search
    cfg, db = project
    cfg["region"].update(boundary="builtin", only=[86.8, 27.8, 87.0, 28.0])
    src = type("S", (), {"simulated": False, "region": lambda self: None})()
    s = Supervisor(cfg, db, src)
    monkeypatch.setattr(s, "check_search", lambda: None)
    s.check_scanner()
    assert [json.loads(r["args"])["name"] for r in db.all("SELECT args FROM directives WHERE action='look_here'")] == ["Imja Tsho"]


def test_an_order_is_not_lost_when_the_connection_is(project, satellite, monkeypatch):
    cfg, db = project
    cap, tries = Capturer(cfg, db, satellite), []

    def down(site, months, providers=None):
        tries.append(site)
        raise ConnectionError("no route")
    monkeypatch.setattr(cap, "do_refetch", down)
    for s in ("L1", "L2"):
        db.insert("directives", created=now(), target="capturer", action="refetch", args=json.dumps(dict(site=s, months=["2023-10"])), reason="", status="open")
    cap.mailbox()
    assert tries == ["L1"] and db.value("SELECT count(*) FROM directives WHERE status='open'") == 2
