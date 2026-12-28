"""Comparing like with like.

Every comparison over time in this program goes through here. A picture is only ever compared with pictures from the
same calendar month of other years or, where a year has none, with pictures taken at most 31 days earlier or later in
the season. Each site's normal year (how it usually looks in each month) is learned from all its years together, and
a picture that does not fit its own time of year is an outlier.
"""
from __future__ import annotations
import itertools
import math
from datetime import date
from functools import lru_cache
import numpy as np

WINDOW = 31                         # days: "the same month, or within one month"
CLOSE = 16                          # days: near enough to call an odd picture wrong


@lru_cache(maxsize=None)
def day_of_year(d: str) -> int:
    """1 to 365; 29 February counts as the 28th, so that a date means the same thing every year."""
    x = date.fromisoformat(d)
    return date(2001, x.month, min(x.day, 28) if x.month == 2 else x.day).timetuple().tm_yday


def season_gap(a: str, b: str) -> int:
    """Days between two dates when the year is ignored: 28 December and 3 January are 6 days apart."""
    g = abs(day_of_year(a) - day_of_year(b))
    return min(g, 365 - g)


def monthly(rows) -> list[dict]:
    """One value per month of each year (the median, if a month has several pictures)."""
    cells: dict[tuple, list] = {}
    for r in rows:
        cells.setdefault((int(r["date"][:4]), r.get("epoch", 0), int(r["date"][5:7])), []).append(r)
    out = []
    for (y, e, m), rs in sorted(cells.items()):
        mid = sorted(rs, key=lambda r: r["area_km2"])[len(rs) // 2]
        out.append(dict(year=y, epoch=e, month=m, area=float(np.median([r["area_km2"] for r in rs])), t=float(np.mean([r["t"] for r in rs])),
                        date=mid["date"], sigma=float(np.median([r["sigma_km2"] for r in rs]))))
    return out


def matched_pairs(cells) -> list[tuple]:
    """(earlier, later, same_month) for every two years: the same calendar month wherever both years have it,
    otherwise the closest pictures within 31 days of the season."""
    by: dict[tuple, dict] = {}
    for c in cells:
        by.setdefault((c["epoch"], c["year"]), {})[c["month"]] = c
    out = []
    for (ka, a), (kb, b) in itertools.combinations(sorted(by.items()), 2):
        if ka[0] != kb[0]:
            continue
        both = a.keys() & b.keys()
        if both:
            out += [(a[m], b[m], True) for m in sorted(both)]
            continue
        near = sorted((season_gap(x["date"], y["date"]), i, j) for i, x in a.items() for j, y in b.items())
        seen_a, seen_b = set(), set()
        for g, i, j in near:
            if g <= WINDOW and i not in seen_a and j not in seen_b:
                out.append((a[i], b[j], False))
                seen_a.add(i)
                seen_b.add(j)
    return out


def _weighted_median(values, weights):
    order = np.argsort(values)
    c = np.cumsum(weights[:, order], 1)
    return values[order][(c >= c[:, -1:] / 2).argmax(1)]


def same_month_trend(cells, seed=0, shuffles=4000, redraws=500) -> dict | None:
    """Change per year from same-month pairs only (a seasonal Theil-Sen slope).

    The test shuffles whole years. Months of one year rise and fall together, so counting each month as separate
    evidence, as the textbook seasonal test does, would make chance look like change."""
    pairs = matched_pairs(cells)
    years = sorted({c["year"] for c in cells})
    if len(years) < 3 or not pairs:
        return None
    n, idx = len(years), {y: i for i, y in enumerate(years)}
    ya, yb = np.array([idx[a["year"]] for a, _, _ in pairs]), np.array([idx[b["year"]] for _, b, _ in pairs])
    dt = np.array([b["t"] - a["t"] for a, b, _ in pairs])
    slope = np.array([b["area"] - a["area"] for a, b, _ in pairs]) / dt
    score = np.zeros((n, n))
    np.add.at(score, (ya, yb), np.sign(slope))
    score -= score.T
    i, j = np.triu_indices(n, 1)
    seen = abs(score[i, j].sum())
    rng = np.random.default_rng(seed)
    if n <= 7:
        order = np.array(list(itertools.permutations(range(n))))
        p = float((np.abs(score[order[:, i], order[:, j]].sum(1)) >= seen - 1e-9).mean())
    else:
        order = rng.permuted(np.tile(np.arange(n), (shuffles, 1)), axis=1)
        p = float((1 + (np.abs(score[order[:, i], order[:, j]].sum(1)) >= seen - 1e-9).sum()) / (shuffles + 1))
    draws = rng.multinomial(n, np.full(n, 1 / n), redraws)
    w = (draws[:, ya] * draws[:, yb]).astype(float)
    w = w[w.sum(1) > 0]
    spread = _weighted_median(slope, w)
    most = np.abs(score).sum() / 2
    return dict(slope=float(np.median(slope)), low=float(np.percentile(spread, 2.5)), high=float(np.percentile(spread, 97.5)), p=p,
                tau=float(score[i, j].sum() / most) if most else 0.0, n=n, pairs=len(pairs), same_month=int(sum(s for *_, s in pairs)),
                months=sorted({a["month"] for a, _, _ in pairs}))


class NormalYear:
    """What a site usually looks like in each month, learned from all years.

    Area = that year's level x the month's usual share. Both are found by median polish, which one odd picture cannot
    pull off course. Growth within the year is taken out first, so that a growing lake is not mistaken for a seasonal one."""

    def __init__(self, rows):
        self.rows = rows
        cells = monthly(rows)
        area = np.array([c["area"] for c in cells])
        self.floor = max(.02 * float(np.median(area)), 1e-6)
        pairs = matched_pairs(cells)
        rate = [(self.log(b["area"]) - self.log(a["area"])) / (b["t"] - a["t"]) for a, b, _ in pairs]
        self.rate = float(np.median(rate)) if rate else 0.0
        table = {((c["epoch"], c["year"]), c["month"]): self.flat(c["area"], c["t"]) for c in cells}
        self.level = {k: 0.0 for k, _ in table}
        self.month = {m: 0.0 for _, m in table}
        for _ in range(12):
            for k in self.level:
                self.level[k] = float(np.median([v - self.month[m] for (kk, m), v in table.items() if kk == k]))
            for m in self.month:
                self.month[m] = float(np.median([v - self.level[k] for (k, mm), v in table.items() if mm == m]))
            mid = float(np.median(list(self.month.values())))
            self.month = {m: v - mid for m, v in self.month.items()}
        self.months_in = {k: sum(kk == k for kk, _ in table) for k in self.level}

    def log(self, a):
        return math.log(max(a, self.floor))

    def flat(self, area, t):
        """Log area with the steady growth inside the year removed."""
        return self.log(area) - self.rate * (t - math.floor(t) - .5)

    @staticmethod
    def key(r):
        return r.get("epoch", 0), int(r["date"][:4])

    def share(self, r) -> float:
        """How far above or below its own year's level a picture is (log scale)."""
        return self.flat(r["area_km2"], r["t"]) - self.level.get(self.key(r), float("nan"))

    def yearly(self, least=2) -> dict[int, float]:
        """Each year's area with the season taken out."""
        out: dict[int, tuple] = {}
        for (e, y), v in self.level.items():
            n = self.months_in[e, y]
            if n >= least and n > out.get(y, (0, 0))[0]:
                out[y] = (n, math.exp(v))
        return {y: v for y, (_, v) in sorted(out.items())}

    def expected(self, r, least_years=3):
        """(usual area for this time of year, spread, number of other years) for one picture, without using the picture itself."""
        k = self.key(r)
        others: dict[int, list] = {}
        for o in self.rows:
            if o["date"][:4] != r["date"][:4] and season_gap(o["date"], r["date"]) <= WINDOW:
                others.setdefault(int(o["date"][:4]), []).append(self.share(o))
        if len(others) < least_years:
            return None
        usual = np.array([np.median(v) for v in others.values()])
        mid = float(np.median(usual))
        # This year's level, judged from the rest of the year.
        rest = [self.flat(o["area_km2"], o["t"]) - self.month.get(int(o["date"][5:7]), 0.0) for o in self.rows
                if self.key(o) == k and abs(o["t"] - r["t"]) > 45 / 365]
        if len(rest) >= 2:
            level = float(np.median(rest))
        else:
            near = [v - self.rate * (y - k[1]) for (e, y), v in self.level.items() if e == k[0] and 0 < abs(y - k[1]) <= 2]
            if not near and k not in self.level:
                return None
            level = float(np.median(near)) if near else self.level[k]
        spread = max(1.4826 * float(np.median(np.abs(usual - mid))), 1.5 * r["sigma_km2"] / max(r["area_km2"], self.floor), .02)
        inside = self.rate * (r["t"] - math.floor(r["t"]) - .5)
        return math.exp(level + mid + inside), spread, len(others)


def _measure_oddness(rows, normal, limit, least) -> dict[int, int]:
    odd = {}
    for i, r in enumerate(rows):
        e = normal.expected(r)
        r["usual"], r["off"], r["z"] = (e[0] if e else None), None, None
        if e:
            r["off"] = normal.log(r["area_km2"]) - normal.log(e[0])
            r["z"] = r["off"] / e[1]
            if abs(r["z"]) > limit and abs(math.exp(r["off"]) - 1) > least:
                odd[i] = e[2]
    return odd


def find_outliers(rows, limit=4.0, least=.05, explain=None) -> list[dict]:
    """Pictures that do not fit their time of year, compared with all other years.

    Each is then checked against any other picture from the same month. `explain(row, alike)` may name a cause and say
    whether that cause is something other than the site itself (shadow, ice); such a picture is never called real,
    however often it repeats, because the same shadow falls every year."""
    odd = _measure_oddness(rows, NormalYear(rows), limit, least)
    if odd:                                         # once more, against a normal year the odd pictures had no part in
        calm = [r for i, r in enumerate(rows) if i not in odd]
        if len(calm) >= 4:
            odd = _measure_oddness(rows, NormalYear(calm), limit, least)
    out = []
    for i, years in odd.items():
        r = rows[i]
        cause, foreign = explain(r, rows) if explain else ("unknown", False)
        near = [o for j, o in enumerate(rows) if j != i and abs(o["t"] - r["t"]) <= WINDOW / 365.25 and o["off"] is not None]
        close = [o for o in near if abs(o["t"] - r["t"]) <= CLOSE / 365.25]
        agree = [o for o in near if o["off"] * r["off"] > 0 and abs(o["off"]) > .5 * abs(r["off"])]
        r["flag"] = "unusual" if agree and not foreign else "outlier"
        out.append(dict(date=r["date"], km2=round(r["area_km2"], 5), usual_km2=round(r["usual"], 5), off_pct=round(100 * (math.exp(r["off"]) - 1), 1),
                        times_spread=round(abs(r["z"]), 1), other_years=years, checked=bool(agree or close or foreign), cause=cause,
                        verdict=("not a change of the site itself" if foreign else
                                 "real: another picture within a month shows it too" if agree else
                                 "bad picture: another one close to it looks normal" if close else "not confirmed: no second picture close to it"),
                        second=(agree or close or [{}])[0].get("date")))
    return out


def seasonal_pattern(rows, normal: NormalYear, least_years=3) -> dict | None:
    """The usual year in numbers: each month against the year's level, with the range over the years."""
    share: dict[int, dict[int, list]] = {}
    for r in rows:
        share.setdefault(int(r["date"][5:7]), {}).setdefault(int(r["date"][:4]), []).append(normal.share(r))
    pct = lambda v: round(100 * (math.exp(v) - 1), 1)
    months = []
    for m, by in sorted(share.items()):
        if len(by) >= least_years:
            v = [float(np.median(x)) for x in by.values()]
            months.append(dict(month=m, typical=pct(np.median(v)), low=pct(min(v)), high=pct(max(v)), years=len(v)))
    if len(months) < 3:
        return None
    top, bottom = max(months, key=lambda x: x["typical"]), min(months, key=lambda x: x["typical"])
    # Is the season itself changing? Same months in every year, or the comparison would not be fair.
    years = sorted({y for by in share.values() for y in by})
    common = [m for m, by in share.items() if len(by) >= .7 * len(years)]
    swing = {}
    for y in years:
        v = [float(np.median(share[m][y])) for m in common if y in share[m]]
        if len(common) >= 3 and len(v) >= max(3, .75 * len(common)):
            swing[y] = round(100 * (math.exp(max(v)) - math.exp(min(v))), 1)
    return dict(months=months, swing=round(top["typical"] - bottom["typical"], 1), high_month=top["month"], low_month=bottom["month"], swing_by_year=swing)


def odd_ice(rows, least_years=5, days=12) -> list[dict]:
    """Dates when a lake was open although it is nearly always frozen then, or the other way round. Lakes freeze within days,
    so here the pictures of other years must lie within 12 days of the season, not a whole month."""
    seen = [r for r in rows if r["flag"] in ("ok", "frozen", "unusual")]
    out = []
    for r in seen:
        other: dict[str, bool] = {}
        for o in seen:
            if o["date"][:4] != r["date"][:4] and season_gap(o["date"], r["date"]) <= days:
                other[o["date"][:4]] = o["flag"] == "frozen"
        frozen, share = r["flag"] == "frozen", np.mean(list(other.values())) if other else 0
        if len(other) >= least_years and (share >= .85 and not frozen or share <= .15 and frozen):
            out.append(dict(date=r["date"], frozen=frozen, other_years=len(other)))
    return out


def loss_against_last_year(rows, k, since=0, least=2) -> dict | None:
    """After a drop at picture k: is the site also smaller than in the same months before the drop?

    `since`: first picture after an earlier loss. Older ones show a lake that no longer exists."""
    pairs = []
    for r in rows[k:]:
        if r["t"] - rows[k]["t"] > 1.0:
            break
        before = [o for o in rows[since:k] if r["t"] - o["t"] < 2.2 and season_gap(o["date"], r["date"]) <= WINDOW]
        same = [o for o in before if o["date"][5:7] == r["date"][5:7]] or before
        if same:
            pairs.append((float(np.median([o["area_km2"] for o in same])), r["area_km2"], int(r["date"][5:7])))
    if len(pairs) < least:
        return None
    return dict(before=float(np.median([a for a, _, _ in pairs])), after=float(np.median([b for _, b, _ in pairs])),
                lost=float(np.median([1 - b / max(a, 1e-6) for a, b, _ in pairs])), months=sorted({m for *_, m in pairs}))
