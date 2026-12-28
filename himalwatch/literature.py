"""Looks up published papers in Crossref (free, no key), with their summaries where the journal gives them away."""
from __future__ import annotations
import html
import logging
import re
import time
import requests
from .db import now

log = logging.getLogger("himalwatch")
MUST = re.compile(r"\b(glaci(?!al.interglacial)|glof|himal|nepal|snow|ice\b|cryosph|moraine)|(?=.*\blakes?\b)(?=.*(satellite|remote|sentinel|landsat|shadow|water ind|segmentation|surface water))", re.I)
NOT = re.compile(r"zooplankton|algae|taphonomy|drinking|hydropower|pollen|diatom|sediment core", re.I)


def parse(message: dict) -> list[dict]:
    out = []
    for it in message.get("items", []):
        title = html.unescape((it.get("title") or [""])[0]).strip()
        if not title or not it.get("DOI") or not MUST.search(title) or NOT.search(title):
            continue
        year = ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        said = html.unescape(re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", it.get("abstract") or ""))).strip()
        out.append(dict(abstract=said[:4000] or None, doi=it["DOI"].lower(), title=re.sub(r"\s+", " ", re.sub("<[^>]+>", "", title)), year=year,
                        journal=html.unescape((it.get("container-title") or [""])[0])))
    return out


class Busy(Exception):
    """The paper index asks us to come back later."""


def search(db, topic: str, rows=12, since=2005, http=requests, patience=(5, 20)) -> list[dict]:
    """New papers on a topic. If the index is busy, waits as long as it asks for (30 seconds at most) and then raises Busy."""
    ask = lambda: http.get("https://api.crossref.org/works", timeout=30, params={
            "query.bibliographic": topic, "rows": rows, "filter": f"from-pub-date:{since},type:journal-article",
            "select": "DOI,title,issued,container-title,abstract"}, headers={"User-Agent": "himalwatch (research)"})
    try:
        r = ask()
        for wait in patience:
            if getattr(r, "status_code", 200) not in (429, 503):
                break
            told = str(getattr(r, "headers", {}).get("Retry-After", ""))
            time.sleep(min(30, max(wait, int(told) if told.isdigit() else 0)))
            r = ask()
        if getattr(r, "status_code", 200) in (429, 503):
            raise Busy
        r.raise_for_status()
        papers = parse(r.json()["message"])
    except (requests.RequestException, KeyError, ValueError) as err:
        log.info("Literature search not available: %s", err)
        return []
    new = []
    for p in papers:
        if not db.value("SELECT 1 FROM papers WHERE doi=?", p["doi"]):
            db.insert("papers", topic=topic, added=now(), **p)
            new.append(p)
    return new
