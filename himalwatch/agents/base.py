"""What the agents share: a log, a mailbox of directives, and a place where the supervisor can interrupt."""
from __future__ import annotations
import json
import logging
from ..db import DB, now

log = logging.getLogger("himalwatch")


class Interrupted(Exception):
    """Raised inside an agent when the supervisor, or you, tells it to stop."""


class Agent:
    name = "agent"

    def __init__(self, cfg, db: DB, source, supervisor=None):
        self.cfg, self.db, self.source, self.supervisor = cfg, db, source, supervisor

    def say(self, text: str, kind="info", **data):
        self.db.log(self.name, kind, text, **data)
        log.info("%-10s %s", self.name, text)

    def checkpoint(self, event: str | None = None, **facts):
        """Called after every piece of work. The supervisor sees each result here and may step in at once."""
        if self.cfg.path("STOP").exists():
            raise Interrupted("a STOP file is in the project folder")
        if self.db.meta(f"pause:{self.name}"):
            raise Interrupted(f"{self.name} is paused: {self.db.meta(f'pause:{self.name}')}")
        if self.supervisor and event:
            order = self.supervisor.watch(self.name, event, facts)
            if order == "stop":
                raise Interrupted(f"the supervisor stopped the {self.name}")

    def mailbox(self):
        """Work through the supervisor's open directives before anything else."""
        offline = set()
        for d in self.db.all("SELECT * FROM directives WHERE target=? AND status='open' ORDER BY id", self.name):
            if d["action"] in offline:
                continue
            if self.cfg.path("STOP").exists():
                raise Interrupted("a STOP file is in the project folder")
            handler = getattr(self, "do_" + d["action"], None)
            if handler is None:
                status, result = "declined", "unknown action"
            else:
                try:
                    result = handler(**json.loads(d["args"] or "{}"))
                    status = "done"
                except Interrupted:
                    raise
                except ConnectionError as err:      # the order stays open and is tried again next round
                    offline.add(d["action"])
                    self.say(f"No connection for the order {d['action'].replace('_', ' ')}. It stays open. ({str(err)[:160]})", "problem")
                    continue
                except Exception as err:            # one bad order must not stop the rest
                    log.exception("directive %s failed", d["id"])
                    status, result = "failed", f"{type(err).__name__}: {err}"
            self.db.run("UPDATE directives SET status=?, result=?, closed=? WHERE id=?", status, str(result), now(), d["id"])
            self.say(f"Directive {d['id']} ({d['action'].replace('_', ' ')}) {status}: {result}", "directive")
