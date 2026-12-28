"""The shared notebook of the agents: one SQLite file."""
from __future__ import annotations
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS tiles(
  id TEXT PRIMARY KEY, epsg INT, x0 REAL, y0 REAL, size REAL, status TEXT DEFAULT 'todo',
  scene TEXT, scene_date TEXT, clear REAL, note TEXT, tries INT DEFAULT 0);
CREATE TABLE IF NOT EXISTS candidates(
  id INTEGER PRIMARY KEY, tile TEXT, kind TEXT, status TEXT, reason TEXT, confidence REAL, lon REAL, lat REAL, area_km2 REAL,
  elevation_m REAL, geom TEXT, evidence TEXT, site_id TEXT, created TEXT);
CREATE INDEX IF NOT EXISTS cand_tile ON candidates(tile);
CREATE INDEX IF NOT EXISTS cand_place ON candidates(kind, lon, lat);
CREATE TABLE IF NOT EXISTS sites(
  id TEXT PRIMARY KEY, kind TEXT, name TEXT, status TEXT, confidence REAL, lon REAL, lat REAL,
  minlon REAL, minlat REAL, maxlon REAL, maxlat REAL, epsg INT, geom TEXT, area_km2 REAL,
  elevation_m REAL, in_region INT DEFAULT 1, ref_scene TEXT, ref_date TEXT, ref_image TEXT,
  origin TEXT, note TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS frames(
  site_id TEXT, version INT, epsg INT, x0 REAL, y0 REAL, res REAL, width INT, height INT,
  reason TEXT, created TEXT, PRIMARY KEY(site_id, version));
CREATE TABLE IF NOT EXISTS images(
  id INTEGER PRIMARY KEY, site_id TEXT, frame INT, date TEXT, month TEXT, scene TEXT, provider TEXT,
  gsd REAL, clear REAL, usable INT, path TEXT, dark_nir REAL, excluded TEXT, tries INT DEFAULT 1,
  UNIQUE(site_id, frame, date));
CREATE INDEX IF NOT EXISTS images_site ON images(site_id, month);
CREATE TABLE IF NOT EXISTS gaps(site_id TEXT, month TEXT, reason TEXT, tries INT DEFAULT 1, PRIMARY KEY(site_id, month));
CREATE TABLE IF NOT EXISTS measurements(
  image_id INT, model INT, site_id TEXT, date TEXT, flag TEXT, area_km2 REAL, sigma_km2 REAL,
  zone_clear REAL, extra TEXT, PRIMARY KEY(image_id, model));
CREATE TABLE IF NOT EXISTS outlines(image_id INT, model INT, wkt TEXT, PRIMARY KEY(image_id, model));
CREATE TABLE IF NOT EXISTS views(image_id INT, model INT, h INT, w INT, data BLOB, PRIMARY KEY(image_id, model));
CREATE INDEX IF NOT EXISTS meas_site ON measurements(site_id, model, date);
CREATE TABLE IF NOT EXISTS analyses(site_id TEXT PRIMARY KEY, model INT, behaviour TEXT, result TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS models(
  id INTEGER PRIMARY KEY, kind TEXT, spec TEXT, path TEXT, status TEXT, score TEXT, parent INT, created TEXT);
CREATE TABLE IF NOT EXISTS labels(
  id INTEGER PRIMARY KEY, site_id TEXT, image_id INT, mask TEXT, origin TEXT, block TEXT, split TEXT,
  UNIQUE(image_id, origin));
CREATE TABLE IF NOT EXISTS experiments(
  id INTEGER PRIMARY KEY, created TEXT, kind TEXT, idea TEXT, champion INT, score_champion REAL,
  score_challenger REAL, confidence REAL, decision TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS directives(
  id INTEGER PRIMARY KEY, created TEXT, target TEXT, action TEXT, args TEXT, reason TEXT,
  status TEXT DEFAULT 'open', result TEXT, closed TEXT);
CREATE TABLE IF NOT EXISTS proposals(
  id INTEGER PRIMARY KEY, created TEXT, kind TEXT, title TEXT, why TEXT, path TEXT, sha256 TEXT,
  status TEXT DEFAULT 'waiting', decided TEXT);
CREATE TABLE IF NOT EXISTS papers(doi TEXT PRIMARY KEY, title TEXT, year INT, journal TEXT, topic TEXT, added TEXT);
CREATE TABLE IF NOT EXISTS examples(id INTEGER PRIMARY KEY, region TEXT, lon REAL, lat REAL, km2 REAL, lake INT, facts TEXT, who TEXT, at TEXT);
CREATE TABLE IF NOT EXISTS ideas(id INTEGER PRIMARY KEY, key TEXT UNIQUE, field TEXT, claim TEXT, formula TEXT, doi TEXT, who TEXT, read TEXT,
  belief REAL, status TEXT, tested INT DEFAULT 0, last_n INT, gain REAL, sure REAL, created TEXT);
CREATE TABLE IF NOT EXISTS studies(id INTEGER PRIMARY KEY, at TEXT, examples INT, version INT, report TEXT);
CREATE TABLE IF NOT EXISTS claude_usage(id INTEGER PRIMARY KEY, at TEXT, purpose TEXT, model TEXT,
  tokens_in INT, tokens_out INT, searches INT, usd REAL);
CREATE TABLE IF NOT EXISTS log(id INTEGER PRIMARY KEY, at TEXT, agent TEXT, kind TEXT, text TEXT, data TEXT);
CREATE TRIGGER IF NOT EXISTS log_keep_1 BEFORE UPDATE ON log BEGIN SELECT RAISE(ABORT, 'the log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS log_keep_2 BEFORE DELETE ON log BEGIN SELECT RAISE(ABORT, 'the log is append-only'); END;
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DB:
    def __init__(self, path: str | Path):
        self.con = sqlite3.connect(str(path), timeout=60)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)
        for table, column, kind in (("sites", "folder", "TEXT"), ("measurements", "usual_km2", "REAL"), ("measurements", "season_pct", "REAL"),
                                    ("tiles", "looks", "TEXT"), ("tiles", "pixels", "TEXT"), ("tiles", "planted", "TEXT"), ("tiles", "rounds", "INT DEFAULT 0"), ("papers", "abstract", "TEXT"), ("papers", "said", "TEXT"), ("tiles", "far", "INT"),
                                    *((t, c, k) for t in ("candidates", "sites") for c, k in (("country", "TEXT"), ("nepal_share", "REAL"), ("border_km", "REAL"), ("ice_km", "REAL")))):
            if column not in {r["name"] for r in self.con.execute(f"PRAGMA table_info({table})")}:      # projects from version 0.1
                self.con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")

    def all(self, sql, *args) -> list[dict]:
        return [dict(r) for r in self.con.execute(sql, args)]

    def one(self, sql, *args) -> dict | None:
        row = self.con.execute(sql, args).fetchone()
        return dict(row) if row else None

    def value(self, sql, *args):
        row = self.con.execute(sql, args).fetchone()
        return row[0] if row else None

    def run(self, sql, *args) -> int:
        with self.con:
            return self.con.execute(sql, args).lastrowid

    def insert(self, table: str, replace=False, **cols) -> int:
        cols = {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in cols.items()}
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        return self.run(f"{verb} INTO {table}({','.join(cols)}) VALUES({','.join('?' * len(cols))})", *cols.values())

    def meta(self, key: str, value=None):
        if value is not None:
            self.run("INSERT OR REPLACE INTO meta VALUES(?,?)", key, json.dumps(value))
            return value
        got = self.value("SELECT value FROM meta WHERE key=?", key)
        return json.loads(got) if got is not None else None

    def forget(self, key: str):
        self.run("DELETE FROM meta WHERE key=?", key)

    def log(self, agent: str, kind: str, text: str, **data):
        self.insert("log", at=now(), agent=agent, kind=kind, text=text, data=data)
