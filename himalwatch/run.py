"""One round of work: scan, photograph, measure, supervise, report. Repeating it is what makes the archive grow."""
from __future__ import annotations
import time
from datetime import date
from . import archive
from .agents import Analyst, Capturer, Scanner, Supervisor, Theorist
from .agents.base import Interrupted, log
from .config import Config
from .db import DB
from .sources import open_source


class Watch:
    def __init__(self, root, overrides=None, source=None, brain=None, today: date | None = None):
        self.cfg = Config(root, overrides)
        self.db = DB(self.cfg.path("himalwatch.db"))
        moved = archive.tidy(self.cfg, self.db)
        if moved:
            log.info("Moved %d pictures into the month folders.", moved)
        self.source = source or open_source(self.cfg)
        self.supervisor = Supervisor(self.cfg, self.db, self.source, brain=brain)
        a = (self.cfg, self.db, self.source, self.supervisor)
        self.scanner, self.capturer, self.analyst = Scanner(*a), Capturer(*a, today=today), Analyst(*a)
        self.theorist = Theorist(*a, brain=self.supervisor.brain)

    def step(self, agent) -> bool:
        try:
            agent.run()
            return True
        except Interrupted as stop:
            agent.say(f"Stopped: {stop}", "interrupt")
        except ConnectionError as err:
            agent.say(f"No connection: {err}", "problem")
        return False

    def cycle(self, report=True):
        for agent in (self.scanner, self.capturer, self.analyst, self.supervisor):
            if self.cfg.path("STOP").exists():
                log.warning("A STOP file is in %s. Remove it (or run `himalwatch resume`) to go on.", self.cfg.root)
                break
            self.step(agent)
        # The supervisor's orders are carried out in the same round, so a doubtful site is settled today, not next week.
        again = {r["target"] for r in self.db.all("SELECT DISTINCT target FROM directives WHERE status='open'")}
        if self.db.value("SELECT 1 FROM sites WHERE kind='tongue' AND status='confirmed' AND id NOT IN (SELECT site_id FROM images)"):
            again.add("capturer")                                           # glacier ends that were found just now
        for agent in (self.scanner, self.capturer, self.analyst):       # the analyst also re-measures after a model change
            if (again and agent is not self.scanner or agent.name in again or agent is self.analyst) and not self.cfg.path("STOP").exists():
                self.step(agent)
        if not self.source.simulated and not self.cfg.path("STOP").exists():
            self.learn()
        if report:
            from .dashboard import build
            return build(self.cfg, self.db, self.source)

    def learn(self) -> dict | None:
        """The theorist studies; if the judge changed, every find is judged again."""
        before = self.db.value("SELECT max(version) FROM studies")
        self.step(self.theorist)
        if self.db.value("SELECT max(version) FROM studies") == before:
            return None
        from .ask import judge_again
        moved = judge_again(self.cfg, self.db)
        if moved:
            self.theorist.say("Judged all finds again: " + ", ".join(f"{n} from {k}" for k, n in moved.items()), "result")
        return moved

    def forever(self, hours: float):
        while True:
            self.cycle()
            if self.cfg.path("STOP").exists():
                return
            left = self.db.value("SELECT count(*) FROM tiles WHERE status IN ('todo','more')")
            time.sleep(60 if left else hours * 3600)       # still scanning: go straight on
