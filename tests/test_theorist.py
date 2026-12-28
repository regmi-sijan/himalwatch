"""The theorist, the hidden glaciers and the questions to a person."""
import json
import numpy as np
import pytest
from datetime import date
from himalwatch import ask, knowledge as kn, motion, rubble
from himalwatch.agents import Theorist
from himalwatch.db import now
from himalwatch.sources.base import ImagerySource


@pytest.mark.parametrize("bad", ["__import__('os').system('x')", "open('x')", "green.real", "green**99", "[green][0]", "lambda: green", "3 + 4", "green if red else nir", "secret", "'a'*3", "log(green, base=2)", "(1 < green < 2)*red"])
def test_a_formula_can_only_calculate(bad):
    with pytest.raises(kn.NotAllowed):
        kn.check(bad)


def test_every_idea_in_the_library_and_every_term_of_the_judge_can_be_calculated():
    facts = {k: .5 for k in kn.FACTS}
    for i in kn.ideas():
        assert np.isfinite(kn.value(i["formula"], facts)) and i["claim"] and i["who"], i["key"]
    assert 0 < kn.likeness(kn.judge_in_use(), facts) < 1


def world(n=420, seed=0):
    """Finds in which something the judge does not know yet (rubble around the find) really matters, and noise that does not."""
    r, out = np.random.default_rng(seed), []
    for k in range(n):
        lake, on = r.random() < .5, 0.0
        g = float(np.clip(r.normal(.16 if lake else .12, .04), .02, .6))
        on = float(np.clip(r.normal(.7 if lake else .25, .2), 0, 1))
        e = dict(colour=[g * 1.05, g, g * .9, g * float(np.clip(r.normal(.45 if lake else .7, .2), .1, 1.4))], days_wet=int(r.integers(2, 9)), days_open=9, days_seen=18, white=int(r.integers(0, 9)), ice_around=float(r.random() * .6),
                 slope=float(r.random() * 9), width=float(r.uniform(.3, .9)), elevation=5000.0, on_rubble=on, wall=float(r.random() * 40), gone=False, in_shade=False, checks={})
        out.append(dict(lon=86 + float(r.random()), lat=27.6 + float(r.random() * .6), km2=float(10 ** r.uniform(-3.1, -1.8)), lake=int(lake), facts=e))
    return out


@pytest.fixture
def scholar(project):
    cfg, db = project
    for e in world():
        db.insert("examples", region="test", who="test", at=now(), **e)
    t = Theorist(cfg, db, ImagerySource())
    cfg["supervisor"]["literature"] = False
    return t


def test_the_theorist_takes_up_an_idea_that_is_true_and_leaves_noise_alone(scholar):
    t = scholar
    got = t.run()
    used = {i["formula"] for i in t.db.all("SELECT * FROM ideas WHERE status='used'")}
    assert got["passed"] and any("on_rubble" in f for f in used), used
    assert not any(f in used for f in ("max(wall, 0)", "relief/sqrt(km2*1000000)"))
    assert got["end"]["mistakes"] < got["start"]["mistakes"] and got["exam_new"]["mistakes"] < got["exam_old"]["mistakes"]
    judge = kn.judge_in_use(t.cfg)
    assert judge["version"] == 1 and judge["examples"] == 420
    text = t.cfg.path("report", "what_i_know.md").read_text()
    assert "10.1017/jog.2016.120" in text and "Ideas that proved themselves" in text
    assert t.run() is None                                                 # nothing new, so nothing to study
    assert "number 0 is in use" in t.unlearn() and kn.judge_in_use(t.cfg)["version"] == 0


def test_with_nothing_to_find_the_judge_is_not_made_more_complicated(project):
    cfg, db = project
    r = np.random.default_rng(3)
    for e in world(300, 5):
        e["facts"]["on_rubble"] = float(r.random())
        db.insert("examples", region="test", who="test", at=now(), **e)
    cfg["supervisor"]["literature"] = False
    got = Theorist(cfg, db, ImagerySource()).run()
    assert len(got["added"]) <= 1 and got["exam_new"]["mistakes"] <= got["exam_old"]["mistakes"] + .02


def test_the_last_test_is_always_the_same_quarter_of_the_map():
    names = [kn.block(86 + i / 20, 27.6 + j / 20) for i in range(30) for j in range(20)]
    share = np.mean([kn.held_back(n) for n in names])
    assert .18 < share < .32 and [kn.held_back(n) for n in names] == [kn.held_back(n) for n in names]


class Panel:
    """Stands in for Claude: one good idea, one that tries to run code, one that is already on the list."""
    available = True

    def panel(self, state):
        assert "facts" in state and "weak" in state
        return [dict(claim="Ponds lie on rubble.", formula="on_rubble*(slope < 8)", field="glaciologist"), dict(claim="bad", formula="__import__('os')", field="x"), dict(claim="again", formula="on_rubble", field="y")]

    def read_paper(self, paper, facts):
        return dict(ideas=[])


def test_ideas_from_the_panel_are_tested_like_all_others_and_code_is_refused(scholar):
    scholar.brain = Panel()
    scholar.run()
    rows = scholar.db.all("SELECT * FROM ideas WHERE who LIKE 'panel%'")
    assert [r["formula"] for r in rows] == ["on_rubble*(slope < 8)"] and rows[0]["tested"] == 1


def picture(seed=1, size=360):
    from scipy import ndimage as ndi
    return (.25 + .05 * ndi.gaussian_filter(np.random.default_rng(seed).normal(0, 1, (size, size)), 1.5) * 4).astype("float32")


def test_movement_is_measured_and_solid_ground_stays():
    a = picture()
    b = a.copy()
    b[100:260, 100:260] = np.roll(a, (-3, 2), (0, 1))[100:260, 100:260]      # this part went 30 m north and 20 m east
    s = motion.track(a, b)
    mid, far = (slice(48, 72), slice(48, 72)), (slice(5, 20), slice(5, 20))
    assert abs(np.median(s.dx[mid]) - 2) < .1 and abs(np.median(s.dy[mid]) - 3) < .1 and np.median(s.r[mid]) > .95
    assert np.median(s.still[far]) > .95 and np.median(s.still[mid]) < .5
    solid = np.ones(s.dx.shape, bool)
    solid[36:84, 36:84] = False
    solid[36:39, 36:84] = True                                              # a little moving ground slipped in
    tilted, noise = motion.settle(motion.Shift(s.dx + .4, s.dy - .2, s.r, s.still), solid)
    assert abs(np.median(tilted.dx[far])) < .05 and noise < .1


def test_only_the_same_path_and_season_are_compared():
    looks = [["", d, "", False, 1.0, .1] for d in ("2019-11-12", "2019-11-19", "2019-11-22", "2024-11-15", "2024-11-17", "2026-06-20", "2021-11-21")]
    days = motion.pairs(looks)
    assert days and all(motion.path_of(date.fromisoformat(a)) == motion.path_of(date.fromisoformat(b)) and int(b[:4]) - int(a[:4]) >= 4 and b[5:7] == "11" for a, b in days)


def test_a_hidden_tongue_is_found_and_a_changing_hillside_is_not():
    y, x = np.mgrid[0:240, 0:240] * 30.0
    dem = 5200 - .12 * y + .6 * np.maximum(abs(x - 3600) - 400, 0)                      # a valley that falls to the south
    ice = (abs(x - 3600) < 500) & (y < 1500)
    tongue = (abs(x - 3600) < 380) & (y >= 1500) & (y < 4500)
    hill = (abs(x - 6300) < 300) & (abs(y - 3000) < 500)
    still = np.where(tongue | hill, .3, .95)
    layers = dict(vx=np.zeros(x.shape), vy=np.zeros(x.shape), speed=np.zeros(x.shape), off=np.zeros(x.shape), pairs=np.full(x.shape, 4), still=still)
    got = rubble.rubble_bodies(layers, rubble.ground(dem), ice, np.ones(x.shape), np.zeros(x.shape), np.ones(x.shape, bool), dem)
    sure = [b for b in got if b["status"] == "confirmed"]
    assert len(sure) == 1
    m = np.zeros(x.shape, bool)
    m[sure[0]["at"]] = sure[0]["mask"]
    assert (m & tongue).sum() > .85 * tongue.sum() and (m & ~tongue).sum() < .1 * tongue.sum()
    green = rubble.rubble_bodies(layers, rubble.ground(dem), ice, np.ones(x.shape), np.full(x.shape, .4), np.ones(x.shape, bool), dem)
    assert not green                                                       # meadows are not glaciers


def test_your_answer_settles_a_find_and_becomes_an_example(project):
    cfg, db = project
    e = dict(world(1)[0]["facts"], likeness=.5, checks={"ground is too steep": 1.0})
    for k, lon in enumerate((86.5, 86.6, 86.7)):
        db.insert("candidates", tile="T", kind="lake", status="unsure", reason="?", confidence=.5, lon=lon, lat=27.9, area_km2=.002, elevation_m=5000, geom="POLYGON((0 0,1 0,1 1,0 0))", evidence=e, created=now())
    assert len(ask.choose(cfg, db, 2)) == 2
    n = ask.take_answers(db, [dict(lon=86.5, lat=27.9, answer="lake"), dict(lon=86.6, lat=27.9, answer="not a lake"), dict(lon=86.7, lat=27.9, answer="cannot tell"), dict(lon=80, lat=30, answer="lake")])
    assert n == dict(lakes=1, others=1, skipped=2)
    assert [c["status"] for c in db.all("SELECT * FROM candidates ORDER BY lon")] == ["confirmed", "rejected", "unsure"]
    assert db.value("SELECT count(*) FROM examples WHERE who='you'") == 2 and len(ask.choose(cfg, db, 5)) == 1
    ask.judge_again(cfg, db)
    assert [c["status"] for c in db.all("SELECT * FROM candidates ORDER BY lon")][:2] == ["confirmed", "rejected"]      # you have the last word
