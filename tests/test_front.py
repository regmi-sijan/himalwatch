"""The lower end of a glacier: found, and followed in metres."""
import json
import numpy as np
import pytest
from scipy import ndimage as ndi
from himalwatch import front, motion, rubble
from himalwatch.geo import Grid


def valley(bend=0.0, n=260, res=10.0, width=300, tip=1500):
    """Ice in a valley that falls to the south, with a rounded end. Returns grid, terrain, and ice for a tongue that reaches `tip` metres down."""
    g = Grid(32645, 500000, 3100000, res, n, n)
    y, x = np.mgrid[0:n, 0:n] * res
    middle = n * res / 2 + bend * np.sin(y / (n * res) * np.pi) * 300
    side = np.abs(x - middle)
    dem = 5600 - .15 * y + .0006 * np.maximum(side - 100, 0) ** 2

    def ice(reach):
        head = (y < 500) & (side < 900 - y * .8)
        r = width / 2
        tongue = (side <= r) & (y <= reach - r) | (np.hypot(side, y - (reach - r)) <= r) & (y > reach - r)
        return head | tongue
    return g, dem.astype("float32"), ice, middle


@pytest.mark.parametrize("bend", [0, 1])
def test_the_end_is_found_and_the_line_runs_down_the_middle(bend):
    g, dem, ice, middle = valley(bend)
    ends = front.find_ends(ice(1500), dem, g)
    assert len(ends) == 1
    e = ends[0]
    assert abs((g.y0 - e.low[1]) - 1500) < 60
    on = [(x - g.x0, g.y0 - y) for x, y in e.line if 800 < g.y0 - y < 1400]
    assert max(abs(x - np.interp(y, np.arange(260) * 10.0, middle[:, 0])) for x, y in on) < 45


@pytest.mark.parametrize("bend", [0, 1])
def test_retreat_is_measured_to_a_few_metres(bend):
    g, dem, ice, _ = valley(bend)
    e = front.find_ends(ice(1500), dem, g)[0]
    along, side = front.ruler(e.line, g)
    seen = np.ones(g.shape, bool)
    at = [front.reach(ice(t), seen, along, side, e.wide, g.res)["reach"] for t in (1560, 1500, 1440, 1340)]
    assert np.allclose(np.diff(at), [-60, -60, -100], atol=12)


def test_a_cloud_over_the_end_is_noticed_and_loose_snow_is_not_ice():
    g, dem, ice, _ = valley()
    e = front.find_ends(ice(1500), dem, g)[0]
    along, side = front.ruler(e.line, g)
    seen, snow = np.ones(g.shape, bool), ice(1500)
    clean = front.reach(snow, seen, along, side, e.wide, g.res)
    snow[165:175, 120:140] = True                                          # an old patch of snow 150 m below the end
    assert front.reach(snow, seen, along, side, e.wide, g.res)["reach"] == clean["reach"]
    seen[140:160] = False
    assert clean["hidden"] == 0 and front.reach(ice(1500), seen, along, side, e.wide, g.res)["hidden"] > .2


def test_a_frozen_stream_below_the_end_is_not_the_glacier():
    g, dem, ice, _ = valley()
    e = front.find_ends(ice(1500), dem, g)[0]
    along, side = front.ruler(e.line, g)
    seen, frozen = np.ones(g.shape, bool), ice(1500)
    clean = front.reach(frozen, seen, along, side, e.wide, g.res)["reach"]
    frozen[140:215, 127:131] = True                                        # 40 m wide, 600 m long, as below Rikha Samba in October
    assert abs(front.reach(frozen, seen, along, side, e.wide, g.res)["reach"] - clean) < 10


def test_where_two_glaciers_touch_is_not_an_end():
    g, dem, ice, _ = valley()
    both = ice(1500).copy()
    both[140:200, 90:170] = True
    assert not front.find_ends(ice(1500), dem, g, any_ice=both)


def test_snow_in_a_gully_below_does_not_hide_the_end():
    g, dem, ice, _ = valley()
    both = ice(1500).copy()
    both[150:230, 128:132] = True                                          # 40 m wide, straight below the end, as below Rikha Samba
    assert len(front.find_ends(ice(1500), dem, g, any_ice=both)) == 1


def test_the_speed_of_early_and_late_years_uses_separate_pictures():
    look = lambda d, snow=.2: [None, d, "", None, 1.0, snow]
    days = [look(d) for d in ("2017-11-02", "2018-11-02", "2021-11-01", "2022-11-01", "2023-10-31", "2026-10-30")]
    early, late = motion.eras(days)
    assert early and late and max(b for _, b in early) < "2023" and min(a for a, _ in late) >= "2021"
    assert all(int(b[:4]) - int(a[:4]) >= 3 for a, b in early + late)


def _ground(slow, noise=.5, n=160):
    """A valley with ice under rubble that flows south, and solid ground around it."""
    rng = np.random.default_rng(3)
    ice = np.zeros((n, n), bool)
    ice[30:130, 60:85] = True
    z = dict(solid=~ice, pairs=np.full((n, n), 4.0), early_days=["2018-11-02 2021-11-01"], late_days=["2023-11-02 2026-11-01"], early_pairs=np.full((n, n), 3.0), late_pairs=np.full((n, n), 3.0))
    fuzz = lambda: noise * ndi.gaussian_filter(rng.normal(size=(n, n)), 2) * 5
    for name, v in (("", 6.0), ("early_", 6.0), ("late_", 6.0 * slow)):
        z[name + "vx"], z[name + "vy"] = fuzz() * (.3 if not name else 1), fuzz() * (.3 if not name else 1) - v * ice
    z["off"] = np.full((n, n), .3)
    return z, ice


@pytest.mark.parametrize("slow,want", [(.5, "slower"), (1.6, "faster"), (1.0, "about the same")])
def test_ice_under_rubble_is_followed_by_its_speed(slow, want):
    z, ice = _ground(slow)
    got = rubble.pace(z, ice)
    assert got["pace"] == want
    assert abs(got["speed"] - 6) < .6 and abs(got["early"] - 6) < .6 and abs(got["late"] - 6 * slow) < .6


def test_no_speed_is_claimed_where_nothing_flows():
    z, ice = _ground(1.0)
    assert rubble.pace({k: v for k, v in z.items() if k != "solid"}, ice) is None      # a file of version 0.7.0
    still = np.roll(ice, 40, 1)                                             # solid ground beside it
    got = rubble.pace(z, still)
    assert got["flows"] < .15 and "pace" not in got or got.get("pace") == "unclear"


def test_noisy_years_give_no_verdict_on_the_speed():
    z, ice = _ground(.5, noise=40)
    assert rubble.pace(z, ice)["pace"] == "unclear"


def test_a_line_that_folds_back_is_not_used_as_a_ruler():
    turn = np.linspace(0, np.pi, 14)
    straight = np.stack([np.zeros(40), -np.arange(40) * 30.0], 1)
    hook = np.r_[straight[:20], np.stack([130 - 130 * np.cos(turn), -600 - 130 * np.sin(turn)], 1), np.stack([np.full(12, 260.0), -600 + np.arange(12) * 30.0], 1)]
    for line, bad in ((straight, False), (front._even(hook), True)):
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        assert front._folds(line, s, 600.0) is bad
