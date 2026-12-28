"""Agent 4. Watches every step of the other three, interrupts when something looks wrong, sends them orders, reads
the literature, and makes the system better by testing challengers against the current model.

What it may do by itself: tune the numbers in `detect`, train and promote models, order second looks, re-measure.
What waits for a person: running new code, spending beyond the budget. See docs/guide.md, "How far it may go alone".
"""
from __future__ import annotations
import json
from datetime import date
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from shapely import wkt
from shapely.geometry import Point
from .. import labels, literature, search, viz
from ..borders import area_of
from ..brain import Brain
from ..db import now
from ..geo import project
from ..models import DeepNet, Rules, Trees, champion, segment, torch_ready
from ..plugins import dry_run, fingerprint
from .base import Agent

SEASON_BREAK = "2022-01-25"         # the day Sentinel-2's number scale changed
# How far each tunable number may ever move. The supervisor cannot leave these ranges.
LIMITS = {"ndwi_min": (0, .35), "ndwi_seed": (.1, .5), "water_nir_max": (.08, .35), "water_swir_max": (.02, .15), "water_slope_max": (8, 25)}


def iou(a, b) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def exam(model, samples) -> np.ndarray:
    """Marks per picture, two columns: overlap with the checked water (1.0 is perfect), and area error (0.0 is perfect).

    Shoreline pixels count in full. A model that draws every lake one pixel too wide would look fine on open water and
    still get every area wrong."""
    marks = []
    for chip, ter, truth in samples:
        known = truth < 255
        water = segment(model, chip, ter)[1] > .5
        reach = ndi.binary_dilation(truth == 1, iterations=30)          # judge the lake and its surroundings, not the whole valley
        drawn, right = water & known & reach, (truth == 1) & reach
        marks.append((iou(drawn, right), drawn.sum() / max(right.sum(), 1) - 1))
    return np.array(marks)


class Supervisor(Agent):
    name = "supervisor"

    def __init__(self, *a, brain: Brain | None = None, **k):
        super().__init__(*a, **k)
        self.brain = brain or Brain(self.cfg, self.db)
        self.trouble = 0

    # -- order book ----------------------------------------------------------------------------------------
    def order(self, target, action, reason, **args) -> int | None:
        """Give an agent a job, unless the same job was already given."""
        key = json.dumps(args)
        if self.db.value("SELECT 1 FROM directives WHERE target=? AND action=? AND args=?", target, action, key):
            return None
        n = self.db.insert("directives", created=now(), target=target, action=action, args=args, reason=reason)
        what = args.get("site") or args.get("tile") or args.get("name") or args.get("image") or "all"
        self.say(f"To the {target}: {action.replace('_', ' ')}, {what} ({reason})", "order", **args)
        return n

    def propose(self, kind, title, why, path=None, sha=None):
        if not self.db.value("SELECT 1 FROM proposals WHERE title=?", title):
            self.db.insert("proposals", created=now(), kind=kind, title=title, why=why, path=path, sha256=sha)
            self.say(f"Idea waiting for you: {title}", "proposal")

    # -- live watching: called after every piece of work ---------------------------------------------------
    def watch(self, agent, event, facts) -> str | None:
        if event == "tile":
            self.trouble = self.trouble + 1 if facts.get("status") == "failed" else 0
            if self.trouble >= 5:
                self.trouble = 0
                self.say("Five tiles in a row failed. I stopped the scan: this looks like a network or archive problem, not a map problem.", "interrupt")
                return "stop"
            if facts.get("found", 0) > 400:
                self.say(f"Tile {facts['tile']} gave {facts['found']} objects, far more than plausible.", "problem")
        if event == "site" and agent == "analyst" and facts.get("touching", 0) >= 3 and facts.get("bounds"):
            self.order("capturer", "reframe", f"{facts['site']} reaches the edge of its picture in {facts['touching']} views", site=facts["site"], bounds=facts["bounds"])
        return None

    # -- the round-up after each cycle ---------------------------------------------------------------------
    def run(self) -> dict:
        self.mailbox()
        self.check_scanner()
        self.check_capturer()
        self.check_analyst()
        self.check_outliers()
        self.warn()
        changed = self.improve()
        self.read_up()
        self.think()
        return dict(new_model=changed)

    def check_search(self):
        """Is the search good enough? Where it is not, order more days for that square. It is never called finished when it is not."""
        opt, scan = self.cfg["supervisor"], self.cfg["scan"]
        for t in self.db.all("SELECT * FROM tiles WHERE status='done'"):
            n, marks = json.loads(t["pixels"]), json.loads(t["planted"] or "[]")
            short, must = n["few_looks"] + n["never_seen"], n["searched"] + n["few_looks"] + n["never_seen"]
            lost = [m for m in marks if m["km2"] >= .003 and not m["found"]]
            before = self.db.meta(f"short:{t['id']}")
            if t["rounds"] >= opt["max_rounds"] or not must:
                continue
            if short > max(scan["allow_short"] * must, 8) and (before is None or short < .9 * before):
                why = f"{short:,} pixels there were not seen clearly often enough"
            elif lost and not (before == 0 and t["rounds"]):
                why = f"{len(lost)} test {'lake was' if len(lost) == 1 else 'lakes were'} not found again there"
            else:
                continue
            self.db.meta(f"short:{t['id']}", short)
            self.order("scanner", "rescan_tile", why, tile=t["id"], round=t["rounds"] + 1)
        st = search.state(self.cfg, self.db)
        said = "The search meets its goals." if st["done"] else "The search is not finished: " + "; ".join(st["why"]) + "."
        if st["tiles"] and said != self.db.meta("search_said"):
            self.db.meta("search_said", said)
            self.say(said, "result" if st["done"] else "info")

    def check_scanner(self):
        self.check_search()
        room = self.cfg["supervisor"]["second_looks"] - (self.db.value("SELECT count(*) FROM directives WHERE action='second_look' AND status='open'") or 0)
        for s in self.db.all("SELECT * FROM sites WHERE status='unsure' AND NOT EXISTS (SELECT 1 FROM directives d WHERE d.action='second_look' AND "
                             "json_extract(d.args,'$.site')=sites.id) ORDER BY area_km2 DESC LIMIT ?", max(room, 0)):    # the largest first, the rest next round
            verdict = self.look_with_claude(s)
            if verdict is None:
                self.order("scanner", "second_look", f"only {s['confidence']:.0%} sure it is a {s['kind']}", site=s["id"])
        if not self.source.simulated and not self.db.value(f"SELECT count(*) FROM tiles WHERE status IN {search.WAITING}"):
            known = json.loads((Path(__file__).parents[1] / "data" / "known_lakes.json").read_text())["lakes"]
            ground = area_of(self.cfg, self.source)
            for k in (k for k in known if ground.contains(Point(k["lon"], k["lat"]))):      # famous lakes outside the chosen region are not its business
                hit = self.db.one("SELECT id FROM sites WHERE kind='lake' AND status='confirmed' AND abs(lon-?)<.02 AND abs(lat-?)<.018", k["lon"], k["lat"])
                if hit:
                    self.db.run("UPDATE sites SET name=? WHERE id=? AND name IS NULL", k["name"], hit["id"])
                else:
                    self.order("scanner", "look_here", f"{k['name']} is well known but was not found", lon=k["lon"], lat=k["lat"], name=k["name"])

    def look_with_claude(self, s):
        if not self.brain.available or not s["ref_image"]:
            return None
        jpg = self.cfg.path(s["ref_image"]).with_suffix(".jpg")
        got = self.brain.judge_picture(jpg.read_bytes(), s["kind"]) if jpg.exists() else None
        if not got or got["what"] == "cannot tell":
            return None
        status = "confirmed" if got["what"] == s["kind"] else "rejected"
        self.db.run("UPDATE sites SET status=? WHERE id=?", status, s["id"])
        self.db.run("UPDATE candidates SET status=?, reason=? WHERE site_id=?", status, "judged by eye: " + got["why"][:200], s["id"])
        self.say(f"{s['id']} {status} by eye: {got['why']}", "judgement")
        return status

    def check_capturer(self):
        """Cadence, identical frames, and months without a usable view."""
        gap = self.cfg["capture"]["min_days_between"]
        rows = self.db.all("SELECT id, site_id, date, julianday(date)-julianday(lag(date) OVER (PARTITION BY site_id, frame ORDER BY date)) d FROM images WHERE excluded IS NULL")
        for r in rows:
            if r["d"] is not None and r["d"] < gap:
                self.order("analyst", "exclude_picture", f"only {r['d']:.0f} days after the previous one", image=r["id"], reason="taken too soon after the last")
        want = self.cfg["capture"]
        for s in self.db.all("SELECT s.id, s.geom, f.* FROM sites s JOIN frames f ON f.site_id=s.id WHERE s.status='confirmed' AND s.kind<>'tongue' "
                             "AND f.version=(SELECT max(version) FROM frames WHERE site_id=s.id)"):
            x1, y1, x2, y2 = project(wkt.loads(s["geom"]), 4326, s["epsg"]).bounds
            for side, have in ((x2 - x1, s["width"] * s["res"]), (y2 - y1, s["height"] * s["res"])):
                if have < .97 * min(side * want["frame_factor"], want["max_frame_m"]):
                    self.order("capturer", "reframe", f"the picture is smaller than {want['frame_factor']} times the site", site=s["id"], bounds=[x1, y1, x2, y2])
                    break
        bad = self.db.all("SELECT site_id, group_concat(DISTINCT month) m, count(DISTINCT month) n FROM images i WHERE usable=0 AND substr(site_id,1,1)<>'T' AND substr(month,6) NOT IN ('06','07','08','09') "
                          "AND NOT EXISTS (SELECT 1 FROM images j WHERE j.site_id=i.site_id AND j.month=i.month AND j.usable=1) GROUP BY site_id HAVING n BETWEEN 1 AND 24")
        if not self.source.simulated:
            for b in bad[:20]:
                self.order("capturer", "refetch", f"{b['n']} dry-season months without a clear view; trying Landsat", site=b["site_id"],
                           months=b["m"].split(","), providers=["planetary-landsat"])
        total = self.db.value("SELECT count(*) FROM images") or 0
        if total > 200:
            wet = self.db.one("SELECT avg(usable) u, count(*) n FROM images WHERE substr(month,6) IN ('06','07','08','09')")
            if wet["n"] and wet["u"] < .5:
                self.propose("idea", "Add radar pictures (Sentinel-1) for the monsoon",
                             f"Only {wet['u']:.0%} of June to September pictures are usable because of cloud. Radar sees through cloud. The free archive this "
                             "program uses charges for Sentinel-1 downloads, so it needs an account with another provider and your decision.")

    def check_analyst(self):
        """Did a sensor change, rather than a glacier, cause a jump?"""
        step = []
        for s in self.db.all("SELECT DISTINCT site_id FROM images WHERE provider NOT LIKE '%landsat'"):
            v = self.db.all("SELECT substr(date,6,2) m, date, dark_nir FROM images WHERE site_id=? AND dark_nir IS NOT NULL AND substr(date,6,2) IN ('10','11') AND provider NOT LIKE '%landsat'", s["site_id"])
            for m in ("10", "11"):              # October with October, November with November
                a, b = [x["dark_nir"] for x in v if x["m"] == m and x["date"] < SEASON_BREAK], [x["dark_nir"] for x in v if x["m"] == m and x["date"] >= SEASON_BREAK]
                if len(a) >= 3 and len(b) >= 3:
                    step.append(np.median(b) - np.median(a))
        if len(step) >= 5:
            mid = float(np.median(step))
            self.db.meta("sensor_step", round(mid, 4))
            if abs(mid) > .05:
                self.db.meta("pause:analyst", f"dark ground changes by {mid:+.2f} at the January 2022 sensor update; the brightness correction is wrong")
                self.say(f"I paused the analyst: brightness jumps by {mid:+.3f} in January 2022 at {len(step)} sites. That is the satellite, not the ice.", "interrupt")
        poor = [d["site_id"] for d in self.db.all("SELECT site_id, result FROM analyses")
                if (r := json.loads(d["result"]))["pictures"] >= 30 and r["used"] < .1 * r["pictures"]]
        if poor and poor != self.db.meta("poor_sites"):
            self.db.meta("poor_sites", poor)
            self.say(f"{len(poor)} sites have almost no usable pictures, so nothing is claimed about them: {', '.join(poor[:8])}", "problem")

    def check_outliers(self):
        """An odd picture is not believed and not thrown away. A second picture from the same month decides."""
        left, asked = self.cfg["supervisor"]["second_pictures"], 0
        found = [(r["site_id"], o) for r in self.db.all("SELECT site_id, result FROM analyses") for o in json.loads(r["result"]).get("outliers", [])]
        for site, o in sorted(found, key=lambda x: x[1]["date"], reverse=True):         # newest first
            if not o["checked"] and asked < left:
                asked += self.order("capturer", "second_picture", f"{o['off_pct']:+.0f}% against the usual size at this time of year ({o['cause']})",
                                    site=site, day=o["date"]) is not None
        real = [(s, o) for s, o in found if o["verdict"].startswith("real")]
        key = sorted({f"{s} {o['date'][:7]}" for s, o in real})
        if key and key != self.db.meta("real_outliers"):
            self.db.meta("real_outliers", key)
            self.say(f"{len(key)} odd {'month' if len(key) == 1 else 'months'} confirmed as real, because a second picture shows the same: {', '.join(key[-6:])}", "result")

    def warn(self):
        """Water that gathers fast, and water that is suddenly gone. Each case is told once, the newest first. This is no flood warning:
        between two clear pictures there can be weeks."""
        told, new = set(self.db.meta("warned") or []), []
        for r in self.db.all("SELECT a.site_id, a.result, s.name FROM analyses a JOIN sites s ON s.id=a.site_id WHERE s.kind='lake'"):
            d, who = json.loads(r["result"]), r["name"] or r["site_id"]
            for f in d.get("filled", []):
                new.append((f["date"], f"{r['site_id']} fills {f['date'][:7]}", f"{who}: {f['km2']:.3f} km2 of water on {f['date']}. At that time of year it usually has {f['usual_km2']:.3f} km2 ({f['years']} earlier years)."
                            + (" It has never been so large before." if f["record"] else "") + (" A second picture shows much water too." if f["sure"] else " Only one picture shows it so far.")
                            + " Water that gathers fast can also leave fast. Please look."))
            for e in d.get("emptied", []):
                new.append((e["by"], f"{r['site_id']} empty {e['by']}", f"{who}: {e['before_km2']:.3f} km2 of water on {e['after']} were down to {e['after_km2']:.3f} km2 {e['days']} days later."
                            + ("" if e["sure"] else " Only one picture shows the high water, so please check it.")))
        new = sorted((x for x in new if x[1] not in told), reverse=True)
        for _, key, text in new[:12]:
            self.say(text, "warning")
        if len(new) > 12:
            self.say(f"{len(new) - 12} older cases of lakes that filled or emptied fast are in the report of each lake.", "info")
        if new:
            self.db.meta("warned", sorted(told | {x[1] for x in new}))

    # -- getting better: challengers against the champion --------------------------------------------------
    def improve(self) -> int | None:
        auto, opt = self.cfg["autonomy"], self.cfg["supervisor"]
        counts = {r["split"]: r["n"] for r in self.db.all("SELECT l.split, count(*) n FROM labels l JOIN sites s ON s.id=l.site_id WHERE s.kind='lake' GROUP BY l.split")}
        if min((counts.get(k, 0) for k in ("train", "choose", "test")), default=0) < 5:
            if not self.db.meta("asked_for_labels"):
                self.db.meta("asked_for_labels", True)
                self.propose("idea", "Import a published lake inventory", "I can only improve myself safely if I can mark my own work against outlines that "
                             "people have checked. Import one with `himalwatch import-inventory`. Until then I keep the starting model.")
            return None
        self.db.run("UPDATE proposals SET status='done', decided=? WHERE title='Import a published lake inventory' AND status='waiting'", now())
        size = sum(counts.values())
        if self.db.meta("last_exam") == [size, champion(self.db, self.cfg)[0]]:
            return None                                             # nothing new to learn from
        cid, champ, numbers = champion(self.db, self.cfg)
        train, choose = labels.load_split(self.cfg, self.db, "train"), labels.load_split(self.cfg, self.db, "choose")
        base = exam(champ, choose)[:, 0]
        rng = np.random.default_rng(1000 + cid)
        rivals = []
        if auto["tune_numbers"] and champ.kind == "rules":
            rivals.append(("rules", "tuned numbers", self.tune(numbers, train, rng, opt["experiments_per_cycle"] * 8)))
        if auto["retrain_models"]:
            rivals.append(("trees", f"boosted trees trained on {len(train)} checked pictures", Trees.train(train, seed=cid)))
            if opt["deep_learning"] is True or (opt["deep_learning"] == "auto" and torch_ready() and len(train) >= 12):
                rivals.append(("unet", f"U-Net trained on {len(train)} checked pictures", DeepNet.train(train, seed=cid)))
        best = []
        for kind, idea, rival in rivals:
            marks = exam(rival, choose)[:, 0]
            sure = self.confidence(base, marks, rng)
            passed = marks.mean() > base.mean() + opt["min_gain"] and sure >= opt["min_confidence"]
            eid = self.db.insert("experiments", created=now(), kind=kind, idea=idea, champion=cid, score_champion=float(base.mean()),
                                 score_challenger=float(marks.mean()), confidence=sure, decision="passed round 1" if passed else "kept champion", detail={})
            self.say(f"Experiment {eid}: {idea} scored {marks.mean():.3f} against {base.mean():.3f}. {'Goes to the final test.' if passed else 'Not clearly better.'}", "experiment")
            if passed:
                best.append((float(marks.mean()), kind, idea, rival, eid))
        new = None
        for one in sorted(best, key=lambda b: -b[0])[:2]:           # the locked test is opened for two challengers at most
            new = self.final_test(one, champ, cid, numbers)
            if new:
                break
        self.db.meta("last_exam", [size, champion(self.db, self.cfg)[0]])
        return new

    def final_test(self, best, champ, cid, numbers) -> int | None:
        """The locked test set is only opened for a challenger that has already won round 1."""
        _, kind, idea, rival, eid = best
        test = labels.load_split(self.cfg, self.db, "test")
        old, new = exam(champ, test), exam(rival, test)
        bias_old, bias_new = float(np.median(old[:, 1])), float(np.median(new[:, 1]))
        old, new = old[:, 0], new[:, 0]
        why = ("lower overlap" if new.mean() < old.mean() else "worse on its weakest pictures" if np.percentile(new, 10) < np.percentile(old, 10) - .05
               else "it draws lakes the wrong size" if abs(bias_new) > abs(bias_old) + .01 else None)
        detail = dict(test_old=float(old.mean()), test_new=float(new.mean()), size_error_old=round(bias_old, 4), size_error_new=round(bias_new, 4))
        if why:
            self.db.run("UPDATE experiments SET decision='failed the final test', detail=? WHERE id=?", json.dumps({**detail, "why": why}), eid)
            self.say(f"{idea} failed the final test: {why} (overlap {new.mean():.3f} against {old.mean():.3f}, size error {bias_new:+.1%} against {bias_old:+.1%}). The champion stays.", "experiment")
            return None
        spec = rival.numbers if kind == "rules" else numbers
        self.db.run("UPDATE models SET status='retired' WHERE status='champion'")
        mid = self.db.insert("models", kind=kind, spec=spec, status="champion", parent=cid, created=now(),
                             score=dict(test=round(float(new.mean()), 4), before=round(float(old.mean()), 4), size_error=round(bias_new, 4), pictures=len(test)))
        if kind != "rules":
            path = self.cfg.path("models", f"{mid}_{kind}.{'joblib' if kind == 'trees' else 'pt'}")
            rival.save(path)
            self.db.run("UPDATE models SET path=? WHERE id=?", str(path), mid)
        self.db.run("UPDATE experiments SET decision='promoted', detail=? WHERE id=?", json.dumps({**detail, "model": mid}), eid)
        self.say(f"New model, version {mid}: {idea}. Overlap with checked lakes on places it had never seen: {new.mean():.3f}, before {old.mean():.3f}. Typical size error {bias_new:+.1%}, before {bias_old:+.1%}. "
                 "All lake pictures will be measured again, so that old and new years stay comparable.", "promotion")
        return mid

    def tune(self, numbers, train, rng, tries) -> Rules:
        """Evolution: mutate the numbers, keep what scores better on the training places."""
        best, score, step = dict(numbers), exam(Rules(numbers), train)[:, 0].mean(), .25
        for i in range(tries):
            trial = dict(best)
            for k in rng.choice(list(LIMITS), rng.integers(1, 4), replace=False):
                lo, hi = LIMITS[k]
                trial[k] = float(np.clip(trial[k] + rng.normal(0, step) * (hi - lo), lo, hi))
            got = exam(Rules(trial), train)[:, 0].mean()
            if got > score:
                best, score = trial, got
            elif i % 8 == 7:
                step *= .7
        return Rules({k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()})

    @staticmethod
    def confidence(a, b, rng, n=4000) -> float:
        """How sure we are that b beats a, by redrawing the same exam pictures many times."""
        d = b - a
        return float((d[rng.integers(0, len(d), (n, len(d)))].mean(1) > 0).mean())

    # -- reading and thinking ------------------------------------------------------------------------------
    def read_up(self):
        if not self.cfg["supervisor"]["literature"] or self.source.simulated or self.db.meta("last_reading") == str(date.today()):
            return
        self.db.meta("last_reading", str(date.today()))
        kinds = {r["behaviour"] for r in self.db.all("SELECT DISTINCT behaviour FROM analyses")}
        topics = ["glacial lake area change Nepal Himalaya Sentinel-2", "glacier area change Nepal remote sensing"]
        topics += ["glacial lake outburst flood drainage Nepal detection satellite"] if "drained" in kinds else []
        topics += [f"{s['name']} glacial lake" for s in self.db.all("SELECT name FROM sites WHERE name IS NOT NULL AND kind='lake' LIMIT 4")]
        found = 0
        try:
            for t in topics:
                found += len(literature.search(self.db, t))
        except literature.Busy:
            self.say("The paper index is busy, so I read again tomorrow.", "reading")
        if found:
            self.say(f"Read around the subject: {found} papers new to me.", "reading")

    def facts(self) -> dict:
        d = self.db
        return dict(sites=d.all("SELECT kind, status, count(*) n, round(sum(area_km2),2) km2 FROM sites GROUP BY kind, status"),
                    pictures=d.one("SELECT count(*) total, sum(usable) usable FROM images"), model=d.one("SELECT id, kind, score FROM models WHERE status='champion'"),
                    behaviour=d.all("SELECT s.kind, a.behaviour, count(*) n FROM analyses a JOIN sites s ON s.id=a.site_id GROUP BY 1,2"),
                    notable=[dict(id=r["site_id"], name=r["name"], behaviour=r["behaviour"], **{k: json.loads(r["result"]).get(k) for k in ("years", "annual", "trend", "events", "unusual", "outliers")})
                             for r in d.all("SELECT a.*, s.name FROM analyses a JOIN sites s ON s.id=a.site_id WHERE a.behaviour IN ('drained','growing') ORDER BY s.area_km2 DESC LIMIT 25")],
                    problems=d.all("SELECT agent, text FROM log WHERE kind IN ('problem','interrupt') ORDER BY id DESC LIMIT 15"),
                    unsure=d.all("SELECT id, kind, confidence, note FROM sites WHERE status='unsure' LIMIT 15"))

    def think(self):
        """With Claude: one review per day. Orders are limited to a short list; ideas wait for the owner."""
        if not self.brain.available or self.db.meta("last_thought") == str(date.today()):
            return
        self.db.meta("last_thought", str(date.today()))
        got = self.brain.review(self.facts())
        if not got:
            return
        self.say(got["summary"], "summary")
        for d in got["directives"][:5]:
            if d["action"] == "rescan_tile" and self.db.value("SELECT 1 FROM tiles WHERE id=?", d["id"]):
                self.order("scanner", "rescan_tile", d["reason"], tile=d["id"], round=(self.db.value("SELECT rounds FROM tiles WHERE id=?", d["id"]) or 0) + 1)
            elif self.db.value("SELECT 1 FROM sites WHERE id=?", d["id"]):
                self.order("scanner" if d["action"] == "second_look" else "analyst", d["action"], d["reason"], site=d["id"])
        for idea in got["ideas"][:3]:
            self.propose("idea", idea["title"], idea["why"])

    def draft_plugin(self, need: str) -> str:
        """Ask Claude to write a new measurement. The file is tried on made-up data and then waits for approval."""
        got = self.brain.write_plugin(need)
        if not got:
            return "Claude is not available (no key, or this month's budget is used up)."
        n = (self.db.value("SELECT max(id) FROM proposals") or 0) + 1
        path = self.cfg.path("proposals", f"plugin_{n}.py")
        path.write_text(got["code"])
        self.propose("plugin", got["title"], got["why"], str(path.relative_to(self.cfg.root)), fingerprint(path))
        return f"Proposal saved as {path}. Read it, then run: himalwatch approve {n}"
