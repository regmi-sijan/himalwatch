"""What the theorist knows, and how an idea has to prove itself.

An idea is a claim in plain words, where it came from, and a small formula over things measured for every find. A formula can only
add, divide, compare and the like: it cannot open files or run programs. Whether an idea is true does not matter here because a
famous paper says so. It has to make better judgements on places that were held back.

The judge itself is simple on purpose (a weighted sum of such formulas), so that every decision can be read and explained."""
from __future__ import annotations
import ast
import hashlib
import json
import math
from pathlib import Path
import numpy as np

DATA = Path(__file__).parent / "data"
# Everything a formula may use. All of it is measured in the pictures and the elevation model.
FACTS = {
    "blue": "average blue light on the days it looked like water", "green": "the same, green", "red": "the same, red", "nir": "the same, near infrared",
    "days_wet": "days it looked like water", "days_open": "days without snow or ice on it", "days_seen": "days seen in sun and without cloud", "white": "days under ice or snow",
    "ice_around": "share of ice and snow around it", "slope": "slope of the ground, degrees", "relief": "height difference inside it, m", "bowl": "how much higher the shore is, m",
    "wall": "angle of the ground to the south, degrees", "shade": "share of days in mountain shade", "elevation": "height above the sea, m", "km2": "area",
    "width": "how wide for its area", "compact": "how round", "uneven": "how much its parts differ", "kept": "share of days with water in the first year", "neighbours": "other finds within 500 m",
    "on_rubble": "share of its surroundings that is glacier under rubble", "to_ice": "distance to the nearest ice that lasts, km, 6 at most",
    "plain": "slope of the ground within 600 m, degrees", "river": "share of it that lies in a river's bed"}
CALLS = {"log": lambda x: math.log(max(x, 1e-6)), "sqrt": lambda x: math.sqrt(max(x, 0)), "min": min, "max": max, "abs": abs}
OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b if abs(b) > 1e-9 else 0.0}
TESTS = {ast.Lt: lambda a, b: a < b, ast.Gt: lambda a, b: a > b, ast.LtE: lambda a, b: a <= b, ast.GtE: lambda a, b: a >= b}


class NotAllowed(ValueError):
    pass


def check(formula: str) -> ast.AST:
    """Refuses everything that is not simple arithmetic over the known facts."""
    if len(formula) > 200:
        raise NotAllowed("too long")
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as err:
        raise NotAllowed(f"not a formula: {err.msg}") from None
    used = 0
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            if n.id in FACTS:
                used += 1
            elif n.id not in CALLS:
                raise NotAllowed(f"unknown name: {n.id}")
        elif isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in CALLS or n.keywords or not 1 <= len(n.args) <= 4:
                raise NotAllowed("only " + ", ".join(CALLS) + " may be called")
        elif isinstance(n, ast.Constant):
            if isinstance(n.value, bool) or not isinstance(n.value, (int, float)) or abs(n.value) > 1e6:
                raise NotAllowed("only ordinary numbers")
        elif isinstance(n, ast.Compare):
            if len(n.ops) != 1 or type(n.ops[0]) not in TESTS:
                raise NotAllowed("only one comparison at a time")
        elif not isinstance(n, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.USub, ast.Load, *OPS, *TESTS)):
            raise NotAllowed(f"{type(n).__name__} is not allowed")
    if not used:
        raise NotAllowed("uses no measured fact")
    return tree.body


def value(formula: str, facts: dict, _seen={}) -> float:
    node = _seen.get(formula)
    if node is None:
        node = _seen[formula] = check(formula)

    def go(n):
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.Name):
            return float(facts[n.id])
        if isinstance(n, ast.BinOp):
            return OPS[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp):
            return -go(n.operand)
        if isinstance(n, ast.Compare):
            return float(TESTS[type(n.ops[0])](go(n.left), go(n.comparators[0])))
        return float(CALLS[n.func.id](*[go(a) for a in n.args]))
    out = go(node)
    return float(np.clip(out, -1e6, 1e6)) if math.isfinite(out) else 0.0


def facts_of(e: dict, km2: float) -> dict:
    """The measured facts of a find, under the names that formulas use."""
    b, g, r, n = [max(float(x), .002) for x in e["colour"]]
    return dict(blue=b, green=g, red=r, nir=n, days_wet=e["days_wet"], days_open=max(e["days_open"], 1), days_seen=max(e["days_seen"], 1), white=e.get("white", 0), ice_around=e.get("ice_around", 0),
                slope=e["slope"], relief=e.get("relief", 0), bowl=e.get("bowl", 0), wall=e.get("wall", 0), shade=e.get("shade", 0), elevation=e["elevation"], km2=km2, width=e["width"],
                compact=e.get("compact", .5), uneven=e.get("uneven", 0), kept=e.get("kept", .5), neighbours=e.get("neighbours", 0), on_rubble=e.get("on_rubble", 0), to_ice=e.get("to_ice", 1.0), plain=e.get("plain", e["slope"]), river=e.get("river", 0))


# -- the judge ------------------------------------------------------------------------------------------------------
def table(formulas: list[str], rows: list[dict]) -> np.ndarray:
    return np.array([[value(f, r) for f in formulas] for r in rows], float).reshape(len(rows), len(formulas))


def fit(x: np.ndarray, y: np.ndarray, strength=1.0) -> tuple[np.ndarray, float]:
    """Logistic regression with a pull towards zero, so that few examples cannot give wild weights. x is already on one scale."""
    n, k = x.shape
    a = np.c_[x, np.ones(n)]
    w, pull = np.zeros(k + 1), np.r_[np.full(k, strength), 1e-6]
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(a @ w, -35, 35)))
        step = np.linalg.solve((a * (p * (1 - p) + 1e-9)[:, None]).T @ a + np.diag(pull), a.T @ (p - y) + pull * w)
        w -= step
        if abs(step).max() < 1e-8:
            break
    return w[:k], float(w[k])


MOST = 3.0          # no single fact may count for more than three times its usual spread, or one strange number outvotes all others


def scale(x):
    s = x.std(0)
    return x.mean(0), np.where(s > 1e-9, s, 1.0)


def level(x, m, s):
    return np.clip((x - m) / s, -MOST, MOST)


def teach(terms: list[dict], rows: list[dict], y, accept=.6, note="") -> dict:
    x = table([t["formula"] for t in terms], rows)
    m, s = scale(x)
    w, b = fit(level(x, m, s), np.asarray(y, float))
    return dict(note=note, accept=accept, examples=len(rows), lakes=int(np.sum(y)), bias=round(b, 5),
                terms=[dict({k: v for k, v in t.items() if k in ("name", "formula", "why", "source")}, mean=round(float(a), 6), scale=round(float(c), 6), weight=round(float(d), 5)) for t, a, c, d in zip(terms, m, s, w)])


def says(term: dict, facts: dict) -> float:
    """How much one term speaks for (+) or against (-) a find."""
    return term["weight"] * float(level(value(term["formula"], facts), term["mean"], term["scale"]))


def likeness(judge: dict, facts: dict) -> float:
    z = judge["bias"] + sum(says(t, facts) for t in judge["terms"])
    return 1 / (1 + math.exp(-min(max(z, -60), 60)))


def explain(judge: dict, facts: dict, most=4) -> list[tuple[str, float]]:
    """What spoke for (+) and against (-) a find, strongest first."""
    parts = [(t["name"], says(t, facts)) for t in judge["terms"]]
    return sorted(parts, key=lambda p: -abs(p[1]))[:most]


def judge_in_use(cfg=None) -> dict:
    """The judge of this project, or the one that came with the program."""
    own = cfg.path("models", "lake_judge.json") if cfg is not None else None
    return json.loads((own if own is not None and own.exists() else DATA / "lake_judge.json").read_text(encoding="utf-8"))


# -- examinations ---------------------------------------------------------------------------------------------------
def block(lon: float, lat: float) -> str:
    """Neighbouring finds share light, rock and snow, so they are always kept together: blocks of about 5 km."""
    return f"{math.floor(lon * 20)}_{math.floor(lat * 20)}"


def held_back(name: str) -> bool:
    """A quarter of all blocks is kept for the last test. The choice depends only on the place, so it never changes."""
    return int(hashlib.sha256(("exam" + name).encode()).hexdigest(), 16) % 4 == 0


def loss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def blind(formulas, rows, y, blocks, folds=8) -> np.ndarray:
    """A judgement of every example by a judge that never saw its block."""
    x, y, out = table(formulas, rows), np.asarray(y, float), np.zeros(len(rows))
    group = np.array([int(hashlib.sha256(("fold" + b).encode()).hexdigest(), 16) % folds for b in blocks])
    for g in np.unique(group):
        a, b = group != g, group == g
        if len(np.unique(y[a])) < 2:
            out[b] = y[a].mean() if a.any() else .5
            continue
        m, s = scale(x[a])
        w, c = fit(level(x[a], m, s), y[a])
        out[b] = 1 / (1 + np.exp(-np.clip(level(x[b], m, s) @ w + c, -35, 35)))
    return out


def compare(old: np.ndarray, new: np.ndarray, y, blocks, seed=0, n=2000) -> tuple[float, float]:
    """(gain, how sure): how much smaller the mistakes got, and in what share of redrawn sets of blocks they are smaller."""
    d = loss(old, np.asarray(y, float)) - loss(new, np.asarray(y, float))
    names, idx = np.unique(blocks, return_inverse=True)
    total, count = np.bincount(idx, d), np.bincount(idx)
    pick = np.random.default_rng(seed).integers(0, len(names), (n, len(names)))
    means = total[pick].sum(1) / count[pick].sum(1)
    return float(d.mean()), float((means > 0).mean())


def marks(p, y, accept=.6) -> dict:
    """The school report: how well lakes and look-alikes are told apart."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    pos, neg = p[y == 1], p[y == 0]
    auc = float(np.mean((pos[:, None] > neg[None]) + .5 * (pos[:, None] == neg[None]))) if len(pos) and len(neg) else float("nan")
    yes = p >= accept
    return dict(examples=len(y), lakes=int(y.sum()), auc=round(auc, 4), mistakes=round(float(loss(p, y).mean()), 4), accepted=int(yes.sum()), right=int((yes & (y == 1)).sum()),
                found=round(float((yes & (y == 1)).sum() / max(y.sum(), 1)), 3), true=round(float((yes & (y == 1)).sum() / max(yes.sum(), 1)), 3), lost=int(((p < .1) & (y == 1)).sum()))


def ideas() -> list[dict]:
    return json.loads((DATA / "ideas.json").read_text(encoding="utf-8"))
