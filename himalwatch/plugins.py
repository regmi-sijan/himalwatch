"""Extra measurements written later, by you or by the supervisor.

A plugin is one Python file with `NAME`, `KIND` ("lake", "glacier" or "any") and
`measure(bands, clear, dem, outline, res) -> dict of numbers`. A file only runs after `himalwatch approve`, which
stores its fingerprint. If the file changes afterwards, it stops running until it is approved again.
"""
from __future__ import annotations
import hashlib
import importlib.util
import logging
import subprocess
import sys
from pathlib import Path
import numpy as np

log = logging.getLogger("himalwatch")


def fingerprint(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_approved(cfg, db) -> list:
    out = []
    for p in db.all("SELECT * FROM proposals WHERE kind='plugin' AND status='approved'"):
        path = cfg.path("plugins", Path(p["path"]).name)
        if not path.exists() or fingerprint(path) != p["sha256"]:
            log.warning("Plugin %s is missing or was changed after approval; not running it.", path.name)
            continue
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out.append(mod)
    return out


CHECK = '''
import importlib.util, sys, numpy as np
spec = importlib.util.spec_from_file_location("p", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
assert isinstance(m.NAME, str) and m.KIND in ("lake", "glacier", "any")
r = np.random.default_rng(0)
o = np.zeros((64, 64), bool); o[20:40, 20:44] = True
out = m.measure(r.random((6, 64, 64), "float32"), np.ones((64, 64), bool), r.random((64, 64)) * 500 + 5000, o, 10.0)
assert isinstance(out, dict) and out and all(isinstance(k, str) and np.isfinite(float(v)) for k, v in out.items())
print("ok:", {k: round(float(v), 4) for k, v in out.items()})
'''


def dry_run(path: Path) -> tuple[bool, str]:
    """Run the file on made-up data in a separate process, before it is allowed near real data."""
    try:
        r = subprocess.run([sys.executable, "-I", "-c", CHECK, str(path)], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return False, "did not finish within 60 seconds"
    return r.returncode == 0, (r.stdout if r.returncode == 0 else r.stderr)[-1500:].strip()


def run_all(mods, kind, chip, dem, outline) -> dict:
    out = {}
    for m in mods:
        if m.KIND in (kind, "any"):
            try:
                got = m.measure(chip.bands.copy(), chip.clear.copy(), dem.copy(), outline.copy(), chip.grid.res)
                out.update({f"{m.NAME}.{k}": round(float(v), 6) for k, v in got.items() if np.isfinite(float(v))})
            except Exception as err:        # a faulty extra must never cost the main measurement
                log.warning("Plugin %s failed: %s", m.NAME, err)
    return out
