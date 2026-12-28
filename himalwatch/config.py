"""Settings. Everything has a default; config.yaml only needs the lines you want to change."""
from __future__ import annotations
import copy
from pathlib import Path
import yaml

DEFAULTS: dict = {
    "source": "satellite",            # satellite | simulated | simulated-hard (test worlds)
    # Nature does not stop at a border. So the search takes in all of Nepal, `tibet_km` beyond its northern border, and a rim of
    # `buffer_km` on every side. Every find is labelled Nepal, Tibet, India or shared (borders.py).
    # only: [west, south, east, north] in degrees searches one window, to go region by region, for example [85.3, 27.98, 85.9, 29.25].
    "region": {"boundary": "builtin", "buffer_km": 5.0, "tibet_km": 100.0, "only": None},
    "satellite": {
        # Tried in this order for every month. Landsat fills the years before Sentinel-2.
        "providers": ["earthsearch-c1", "earthsearch-l2a", "planetary-s2", "planetary-landsat"],
        "timeout_s": 60, "retries": 3, "threads": 6,
    },
    "scan": {
        "season": ["10-15", "12-15"],  # month-day window for the one-off reference scan
        "year": "latest",
        "tile_m": 20480, "coarse_res": 40, "fine_res": 10,
        "min_elevation_m": 2500,       # judged pixel by pixel; lower ground is counted as "too low". 0 searches everything
        # How many different days each map square is looked at, and why. See sweep.py.
        "looks": {"reference": 3, "early_autumn": 2, "high_sun": 1, "last_year": 2, "year_before": 3, "first_year": 2},
        "need_looks": 3,               # a pixel counts as searched after this many sunlit, cloud-free looks
        "allow_short": 0.0002,         # keep looking until at most this share of the pixels falls short
        "gap_looks": 6, "snow_looks": 5, "old_extra": 2,   # extra days: for pixels not seen often enough, to tell old snow from
                                                     # glaciers, and where the old pictures leave holes
        "extra_looks": 4,              # how many more days the supervisor may order at a time
        "peeks": 5,                    # cloud masks compared for each day that is chosen
        "planted_every": 10,           # every tenth square is also searched with made-up lakes painted in, to measure misses
        "good_clear": 0.92,            # stop looking for a better date at this clear share
        "max_scene_tries": 4,
        "tiles_per_cycle": 40,
        "find": ["lake", "glacier"],
        "hidden_ice": True,            # also look for glacier ice under rubble (needs pictures four or more years apart)
    },
    "capture": {
        "frame_factor": 2.5,           # picture side = 2.5 x the site's own width and height
        "min_frame_m": 1200, "max_frame_m": 30000,
        "fine_up_to_m": 6000,          # frames up to this side are kept at 10 m a pixel, larger ones at 20 m
        "history_start": "2017-01",
        "cadence": "monthly",          # monthly | weekly
        "min_days_between": 7,         # hard ceiling: never more often than weekly
        "good_clear": 0.90, "usable_clear": 0.70, "tries_per_month": 3,
        "tries_least_snow": 6,         # glaciers, August to November: passes to compare for the one with the least snow
        "at_once": 6,                  # months fetched side by side
        "images_per_cycle": 3000, "disk_budget_gb": 100,
        "min_lake_km2": 0.0, "min_glacier_km2": 0.0,   # raise these to follow only bigger sites
    },
    "analysis": {
        # Every comparison between years is same month against same month, or at most 31 days apart in the season.
        # Lakes are judged on all months in which they are open. Glaciers are judged on the least snowy months; their other
        # months are still used for the normal year and for finding outliers.
        "glacier_months": [8, 9, 10, 11],
        "lake_months": [5, 6, 7, 8, 9, 10, 11],   # when lakes are mostly open: sets the open-water size that ice is judged by
        "outlier_limit": 4.0,                     # times the normal spread for that time of year
        "min_years": 5,
        "fdr": 0.10,                   # of the sites called growing or shrinking, at most this share may be luck
        "least_change_pct": 5,         # over the whole period; and the shore must have moved by about one pixel on average
        "zone_clear": 0.97,            # share of the site itself that must be cloud-free
        "drain_fraction": 0.30,
    },
    # Starting values of the numbers the supervisor is allowed to tune.
    "detect": {
        "ndwi_min": 0.10, "ndwi_seed": 0.25, "water_nir_max": 0.24, "water_swir_max": 0.07,
        "water_slope_max": 14.0, "ndsi_min": 0.42, "ice_nir_min": 0.11, "ice_slope_max": 42.0,
        "min_lake_km2": 0.001, "min_glacier_km2": 0.02,
        "confirm": 0.60, "reject": 0.30,
    },
    "supervisor": {"experiments_per_cycle": 6, "min_gain": 0.004, "min_confidence": 0.90,
                   "deep_learning": "auto", "literature": True,
                   "planted_goal": 0.95, "max_rounds": 3,   # share of planted lakes of 0.003 km2 or more that must be found again
                   "second_pictures": 150,      # extra pictures a round, to check outliers
                   "second_looks": 40},         # unsure finds looked at again in a round, about a minute each
    "autonomy": {"tune_numbers": True, "retrain_models": True},
    "claude": {"enabled": "auto", "supervisor_model": "claude-opus-5-6",
               "vision_model": "claude-sonnet-5-6", "monthly_budget_usd": 10.0},
}


def merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if key not in out:
            raise KeyError(f"Unknown setting: {key}")
        out[key] = merge(out[key], value) if isinstance(out[key], dict) else value
    return out


class Config(dict):
    """The settings plus the project folder that all files live in."""

    def __init__(self, root: str | Path, overrides: dict | None = None):
        self.root = Path(root).expanduser().resolve()
        path = self.root / "config.yaml"
        from_file = yaml.safe_load(path.read_text()) if path.exists() else {}
        super().__init__(merge(merge(DEFAULTS, from_file or {}), overrides or {}))
        for name in ("references", "images", "dem", "models", "plugins", "sweep", "proposals", "labels", "report", "analysis"):
            (self.root / name).mkdir(parents=True, exist_ok=True)

    def path(self, *parts) -> Path:
        return self.root.joinpath(*map(str, parts))
