"""Agent 5. The scientist of the team. It learns from published research and from every find that was judged by eye, by the program
or by you, turns what it learns into ideas, and lets each idea prove itself before it may change a judgement.

  1. gather    all finds with a known answer
  2. read      papers about whatever the judge gets wrong most often
  3. think     a panel of specialists proposes ideas and a sceptic picks them apart (only with a Claude key)
  4. invent    new formulas of its own
  5. test      every idea, on places the judge did not learn from
  6. examine   old judge against new judge on a quarter of the map that no test has used
  7. remember  what helped, what did not and why; old ideas get another chance when there are more examples

It may change one thing only: how the judge weighs measured facts. It cannot run new code, it cannot touch what you decided, and
every step can be undone (`himalwatch unlearn`). It is not all-knowing. Its strength is that it keeps count and forgets nothing."""
from __future__ import annotations
import json
from collections import Counter
from datetime import date
import numpy as np
from .. import knowledge as kn
from .. import literature
from ..db import now
from .base import Agent

# Where a judge can go wrong, and what to read about it.
SPOTS = {
    "ponds on rubble-covered ice": ("on_rubble > 0.3", "supraglacial pond detection debris-covered glacier Himalaya"),
    "spots in ice and snow": ("ice_around > 0.6", "supraglacial lake crevasse shadow snow misclassification optical satellite"),
    "black lakes": ("(green < 0.07)*(nir < 0.04)", "dark clear alpine lake mapping mountain shadow Sentinel-2"),
    "very small finds": ("km2 < 0.002", "small glacial lakes detection limit Sentinel-2 10 m"),
    "ground often in shade": ("shade > 0.3", "topographic shadow removal water index mountain lakes"),
    "low valleys": ("elevation < 3500", "river water misclassification glacial lake mapping"),
    "high faces": ("elevation > 5500", "high elevation glacial lake mapping snow shadow Himalaya"),
}
SURE_READ, SURE_OWN, MOST_NEW, MOST_DROPS = .90, .97, 4, 5
LUCK = .6        # a formula found by trial has to help a good deal more than one with a reason behind it


class Theorist(Agent):
    name = "theorist"

    def __init__(self, *a, brain=None, **k):
        super().__init__(*a, **k)
        self.brain = brain

    def run(self) -> dict | None:
        self.mailbox()
        self.library()
        n = self.gather()
        if self.db.meta("theorist_seen") == n and self.db.meta("last_study_day") == str(date.today()):
            return None
        self.read()
        self.think()
        got = self.study()
        self.db.meta("theorist_seen", n)
        self.db.meta("last_study_day", str(date.today()))
        self.notebook()
        return got

    # -- 1. what is already known ------------------------------------------------------------------------------
    def library(self):
        for i in kn.ideas():
            if not self.db.value("SELECT 1 FROM ideas WHERE key=?", i["key"]):
                self.db.insert("ideas", key=i["key"], field=i["field"], claim=i["claim"], formula=i["formula"], doi=i.get("doi"), who=i["who"], read=i.get("read"), belief=.6 if i.get("doi") else .5, status="new", created=now())

    def gather(self) -> int:
        """The examples that came with the program, and everything you have judged since."""
        if not self.db.value("SELECT 1 FROM examples"):
            for e in json.loads((kn.DATA / "lake_examples.json").read_text(encoding="utf-8")):
                self.db.insert("examples", region=e["region"], lon=e["lon"], lat=e["lat"], km2=e["km2"], lake=e["lake"], facts=e["facts"], who=e["by"], at=e.get("at", ""))
        return self.db.value("SELECT count(*) FROM examples")

    def examples(self):
        rows = self.db.all("SELECT * FROM examples ORDER BY id")
        facts = [kn.facts_of(json.loads(r["facts"]), r["km2"]) for r in rows]
        return facts, np.array([r["lake"] for r in rows]), np.array([kn.block(r["lon"], r["lat"]) for r in rows])

    # -- 2. reading ---------------------------------------------------------------------------------------------
    def weak_spots(self) -> list[dict]:
        facts, y, blocks = self.examples()
        if len(y) < 40:
            return []
        p = kn.blind([t["formula"] for t in kn.judge_in_use(self.cfg)["terms"]], facts, y, blocks)
        wrong, out = (p > .5) != (y == 1), []
        for name, (test, topic) in SPOTS.items():
            m = np.array([kn.value(test, f) > 0 for f in facts])
            if m.sum() >= 8:
                out.append(dict(name=name, finds=int(m.sum()), wrong=int(wrong[m].sum()), share=float(wrong[m].mean()), topic=topic))
        return sorted(out, key=lambda s: -s["share"])

    def read(self):
        if not self.cfg["supervisor"]["literature"] or self.source.simulated:
            return
        spots = self.weak_spots()
        found = []
        try:
            for s in spots[:3]:
                found += literature.search(self.db, s["topic"], rows=10)
        except literature.Busy:
            self.say("The paper index is busy. I read on another day and work with what I know.", "reading")
        if found:
            self.say(f"Read about {', '.join(s['name'] for s in spots[:3])}, where the judge errs most: {len(found)} papers new to me, {sum(bool(p.get('abstract')) for p in found)} with a summary.", "reading")
        if self.brain is not None and self.brain.available:
            for p in self.db.all("SELECT * FROM papers WHERE abstract IS NOT NULL AND said IS NULL ORDER BY year DESC LIMIT 12"):
                got = self.brain.read_paper(p, kn.FACTS)
                self.db.run("UPDATE papers SET said=? WHERE doi=?", json.dumps(got or {}), p["doi"])
                for i in (got or {}).get("ideas", []):
                    self.take(i, f"{p['title'][:80]} ({p['year']})", "summary", p["doi"])

    # -- 3. thinking --------------------------------------------------------------------------------------------
    def think(self):
        """Many kinds of scientists look at the same weak spots. Then a sceptic looks at their ideas."""
        if self.brain is None or not self.brain.available:
            return
        state = dict(facts=kn.FACTS, judge=[dict(name=t["name"], formula=t["formula"], weight=t["weight"]) for t in kn.judge_in_use(self.cfg)["terms"]], weak=self.weak_spots(),
                     tried=[dict(claim=i["claim"], formula=i["formula"], status=i["status"], gain=i["gain"]) for i in self.db.all("SELECT * FROM ideas WHERE status<>'new' ORDER BY id DESC LIMIT 60")])
        got = self.brain.panel(state)
        n = sum(self.take(i, f"panel: {i.get('field', '')}", "own reasoning") for i in got)
        if n:
            self.say(f"The panel of specialists brought {n} new ideas to test.", "ideas")

    def take(self, idea, who, read, doi=None) -> bool:
        """Put an idea on the list, if its formula is plain arithmetic over measured facts and it is new."""
        try:
            kn.check(idea["formula"])
        except (kn.NotAllowed, KeyError):
            return False
        if self.db.value("SELECT 1 FROM ideas WHERE formula=?", idea["formula"]):
            return False
        n = (self.db.value("SELECT max(id) FROM ideas") or 0) + 1
        self.db.insert("ideas", key=f"idea-{n}", field=str(idea.get("field", ""))[:60], claim=str(idea.get("claim", ""))[:400], formula=idea["formula"], doi=doi, who=who[:160], read=read, belief=.4, status="new", created=now())
        return True

    # -- 4. inventing -------------------------------------------------------------------------------------------
    @staticmethod
    def invent(facts, miss, rng, tries=400, keep=10) -> list[str]:
        """Random small formulas. Those that go together with the judge's mistakes are worth a real test."""
        names = [k for k in kn.FACTS if np.ptp([f[k] for f in facts]) > 0]
        shapes = ("log(max({a}, 0.001)/max({b}, 0.001))", "{a}*{b}", "{a}/(1 + abs({b}))", "({a} > {x})*{b}", "({a} < {x})*{b}", "({a} > {x})*({b} < {z})", "max({a}, {x})", "min({a}, {x})")
        out, seen = [], set()
        for _ in range(tries):
            a, b = rng.choice(names, 2, replace=False)
            cut = lambda k: float(f"{np.quantile([f[k] for f in facts], rng.uniform(.15, .85)):.3g}")
            f = str(rng.choice(shapes)).format(a=a, b=b, x=cut(a), z=cut(b))
            if f in seen:
                continue
            seen.add(f)
            v = np.array([kn.value(f, r) for r in facts])
            if v.std() > 1e-9:
                out.append((abs(float(np.corrcoef(v, miss)[0, 1])), f))
        return [f for _, f in sorted(out, reverse=True)[:keep]]

    # -- 5 and 6. testing ---------------------------------------------------------------------------------------
    def study(self) -> dict | None:
        facts, y, blocks = self.examples()
        n = len(y)
        if n < 60 or min(y.sum(), n - y.sum()) < 20:
            self.say(f"{n} examples are too few to learn from safely. Judge some unsure finds (`himalwatch ask`).", "info")
            return None
        locked = np.array([kn.held_back(b) for b in blocks])
        F, Y, B = [f for f, k in zip(facts, locked) if not k], y[~locked], blocks[~locked]
        judge = kn.judge_in_use(self.cfg)
        terms, before = list(judge["terms"]), [t["formula"] for t in judge["terms"]]
        rng, seed = np.random.default_rng(n), int(n)
        p = first = kn.blind(before, F, Y, B)
        waiting = [i for i in self.db.all("SELECT * FROM ideas") if i["formula"] not in before and (i["status"] in ("new", "helps") or n >= 1.25 * (i["last_n"] or 0))]
        own = []
        for f in self.invent(F, Y - p, rng):
            if not self.db.value("SELECT 1 FROM ideas WHERE formula=?", f):
                own.append(dict(id=None, key="own", claim="Found by trial, without a theory behind it.", formula=f, who="found by trial", field="trial", doi=None))
        results = {}
        for i in waiting + own:
            q = kn.blind([t["formula"] for t in terms] + [i["formula"]], F, Y, B)
            results[i["formula"]] = (*kn.compare(p, q, Y, B, seed), i)
        added = []
        while len(added) < MOST_NEW:
            # The best of those that passed. The others are asked again, because two ideas often say the same thing.
            left = sorted((r for f, r in results.items() if f not in {t["formula"] for t in terms}), key=lambda r: -r[0])[:12]
            left = [(*kn.compare(p, kn.blind([t["formula"] for t in terms] + [i["formula"]], F, Y, B), Y, B, seed), i) for _, _, i in left] if added else left
            good = [r for r in left if r[1] >= (SURE_OWN if r[2]["field"] == "trial" else SURE_READ) and r[0] > .0005]
            if not good:
                break
            gain, sure, i = max(good, key=lambda r: r[0] * (LUCK if r[2]["field"] == "trial" else 1))
            terms.append(dict(name=i["key"] if i["id"] else i["formula"], formula=i["formula"], why=i["claim"], source=i["doi"] or i["who"]))
            added.append((i, gain, sure))
            p = kn.blind([t["formula"] for t in terms], F, Y, B)
        dropped = []
        for _ in range(MOST_DROPS):                                       # what no longer helps goes: a simpler judge errs less
            trial = [(*kn.compare(kn.blind([t["formula"] for t in terms if t is not x], F, Y, B), p, Y, B, seed), x) for x in terms if len(terms) > 4]
            worst = min(trial, key=lambda r: r[0], default=None)
            if worst is None or worst[0] > 0:
                break
            terms = [t for t in terms if t is not worst[2]]
            dropped.append(worst[2])
            p = kn.blind([t["formula"] for t in terms], F, Y, B)
        # The last test, on blocks that nothing above has touched.
        fair = lambda use: kn.teach(use, F, Y)
        G, T = [f for f, k in zip(facts, locked) if k], y[locked]
        exam = lambda use: kn.marks([kn.likeness(j, f) for j in [fair(use)] for f in G], T)
        worse = lambda a, b: b["mistakes"] > a["mistakes"] or b["lost"] > a["lost"]
        a, b = exam(judge["terms"]), exam(terms)
        lucky = {i["formula"] for i, _, _ in added if i["field"] == "trial"}
        if worse(a, b) and lucky and len(lucky) < len(added):              # a formula found by luck may spoil it for one with a reason: one more hearing without it
            fewer = [t for t in terms if t["formula"] not in lucky]
            c = exam(fewer)
            if not worse(a, c):
                terms, b, added = fewer, c, [x for x in added if x[0]["formula"] not in lucky]
        changed = [t["formula"] for t in terms] != before
        passed = not changed or not worse(a, b)
        use = terms if passed else judge["terms"]
        final = kn.blind([t["formula"] for t in use], facts, y, blocks)
        accept = self.threshold(final, y)
        fresh = kn.teach(use, facts, y, accept, f"Learned from {n} finds in real Sentinel-2 pictures, judged by eye. Study of {date.today()}.")
        fresh["blind"] = kn.marks(final, y, accept)
        version = self.keep(fresh)
        for f, (gain, sure, i) in results.items():
            used = passed and f in {t["formula"] for t in terms}
            if i["id"] is None and not used:
                continue
            if i["id"] is None:
                self.take(dict(claim=i["claim"], formula=f, field="trial"), "found by trial", "none")
            row = self.db.one("SELECT * FROM ideas WHERE formula=?", f)
            belief = round(.4 * (row["belief"] or .5) + .6 * sure, 3)
            self.db.run("UPDATE ideas SET status=?, tested=tested+1, last_n=?, gain=?, sure=?, belief=? WHERE id=?", "used" if used else "helps" if sure >= SURE_READ and gain > .0005 else "no help", n, round(gain, 5), round(sure, 3), belief, row["id"])
        for x in dropped if passed else []:
            self.db.run("UPDATE ideas SET status='dropped', last_n=? WHERE formula=?", n, x["formula"])
        report = dict(examples=n, lakes=int(y.sum()), tested=len(results), added=[dict(claim=i["claim"], formula=i["formula"], source=i["doi"] or i["who"], gain=round(g, 4), sure=round(c, 3)) for i, g, c in added],
                      dropped=[t["name"] for t in dropped], start=kn.marks(first, Y), end=kn.marks(p, Y), exam_old=a, exam_new=b, passed=bool(passed), changed=changed, version=version, accept=accept, blind=fresh["blind"])
        self.db.insert("studies", at=now(), examples=n, version=version, report=report)
        self.db.insert("experiments", created=now(), kind="theory", idea=f"lake judge {version}: {len(added)} ideas added, {len(dropped)} terms dropped, {len(results)} tested", champion=None, score_champion=1 - a["mistakes"],
                       score_challenger=1 - b["mistakes"], confidence=None, decision="promoted" if passed else "kept champion", detail=report)
        self.say(f"Studied {n} judged finds and tested {len(results)} ideas. " + (f"{len(added)} now help the judge, {len(dropped)} old terms were dropped. " if passed and changed else "The final test did not confirm the new ideas, so the judge keeps its terms. " if changed else "None of them clearly helps. ")
                 + f"On places it had not seen: {fresh['blind']['right']} of {fresh['blind']['accepted']} accepted finds were lakes, and it accepted {fresh['blind']['right']} of {fresh['blind']['lakes']} lakes.", "result")
        return report

    @staticmethod
    def threshold(p, y, want=.95) -> float:
        """From which likeness on a find is believed: 95 of 100 believed finds should be real, judged on places not learned from."""
        for t in np.arange(.6, .91, .05):
            yes = p >= t
            if yes.sum() >= 10 and y[yes].mean() >= want:
                return round(float(t), 2)
        return .9

    # -- 7. remembering -----------------------------------------------------------------------------------------
    def keep(self, judge) -> int:
        """The newest judge goes to work; every earlier one stays on file."""
        folder = self.cfg.path("models")
        n = max([int(p.stem.rsplit("_", 1)[1]) for p in folder.glob("lake_judge_*.json")], default=0)
        if n == 0:                                                         # the one that came with the program is number 0
            (folder / "lake_judge_0.json").write_text((kn.DATA / "lake_judge.json").read_text(encoding="utf-8"), encoding="utf-8")
        judge = dict(judge, version=n + 1)
        text = json.dumps(judge, indent=1)
        (folder / f"lake_judge_{n + 1}.json").write_text(text, encoding="utf-8")
        (folder / "lake_judge.json").write_text(text, encoding="utf-8")
        return n + 1

    def unlearn(self, version: int | None = None) -> str:
        folder, now_ = self.cfg.path("models"), kn.judge_in_use(self.cfg).get("version", 0)
        version = max(now_ - 1, 0) if version is None else version
        path = folder / f"lake_judge_{version}.json"
        if not path.exists():
            return f"There is no judge number {version}."
        (folder / "lake_judge.json").write_text(json.dumps(dict(json.loads(path.read_text(encoding="utf-8")), version=version), indent=1), encoding="utf-8")
        self.say(f"You went back to judge number {version}.", "decision")
        return f"Judge number {version} is in use again."

    def notebook(self):
        """report/what_i_know.md: everything the theorist believes, why, and what turned out wrong."""
        judge, last = kn.judge_in_use(self.cfg), self.db.one("SELECT * FROM studies ORDER BY id DESC LIMIT 1")
        ideas, out = self.db.all("SELECT * FROM ideas ORDER BY belief DESC"), ["# What the theorist knows", ""]
        src = lambda i: f"[{i['who']}](https://doi.org/{i['doi']}), read: {i['read']}" if i["doi"] else i["who"]
        if last:
            r = json.loads(last["report"])
            b = r["blind"]
            out += [f"Last study: {last['at'][:10]}, {r['examples']} finds judged by eye ({r['lakes']} lakes). {r['tested']} ideas tested.", "",
                    f"On places it had not learned from, {b['right']} of {b['accepted']} finds it accepted were lakes, and it accepted {b['right']} of {b['lakes']} lakes. Real lakes it would have struck off: {b['lost']}.", ""]
        out += ["## How it judges a find now", "", "| What counts | Formula | Weight |", "|---|---|---|"] + [f"| {t['name']} | `{t['formula']}` | {t['weight']:+.2f} |" for t in sorted(judge["terms"], key=lambda t: -abs(t["weight"]))]
        inside = {t["formula"] for t in judge["terms"]}                     # proved in an earlier study, or came with the program
        ideas = [dict(i, status="inside") if i["status"] == "new" and i["formula"] in inside else i for i in ideas]
        for title, want in (("Ideas that proved themselves", ("used",)), ("Already part of the judge when this study began", ("inside",)), ("Help, but say the same as something already in use", ("helps",)), ("Tested, but not shown to help so far", ("no help", "dropped")), ("Not tested yet", ("new",))):
            some = [i for i in ideas if i["status"] in want]
            if some:
                out += ["", f"## {title}", ""] + [f"* {i['claim']} `{i['formula']}` ({src(i)})" + (f". Chance that it helps: {i['belief']:.0%}. Tested {i['tested']} time{'s' * (i['tested'] != 1)}." if i["tested"] else "") for i in some]
        spots = self.weak_spots()
        if spots:
            out += ["", "## Where it is still wrong most often", ""] + [f"* {s['name']}: {s['wrong']} of {s['finds']} wrong" for s in spots if s["wrong"]]
        papers = self.db.all("SELECT * FROM papers ORDER BY added DESC LIMIT 30")
        if papers:
            read = self.db.value("SELECT count(*) FROM papers WHERE said IS NOT NULL")
            out += ["", "## Papers on its desk", "", f"Summaries of {read} papers were read with Claude." if read else "Only collected so far. To understand what a paper says it needs a Claude key; without one these are for you to read.", ""] + [f"* [{p['title']}](https://doi.org/{p['doi']}), {p['year']}" for p in papers]
        self.cfg.path("report", "what_i_know.md").write_text("\n".join(out) + "\n", encoding="utf-8")
