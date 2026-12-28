"""The `himalwatch` command."""
from __future__ import annotations
import argparse
import json
import logging
import shutil
import sys
import webbrowser
from datetime import date
from pathlib import Path

HELP = """Himal Watch follows Nepal's glaciers and glacial lakes with free satellite pictures.

  himalwatch demo              try everything on an invented test world, no internet needed
  himalwatch pilot             first real test: four well-known lakes
  himalwatch run               one round of real work (scan, photograph, measure, supervise)
  himalwatch run --forever     keep going, one round a day
  himalwatch scan              only the search for lakes and glaciers
  himalwatch search            how thorough the search was, and every candidate with its reason
  himalwatch ask               a page with the finds it is unsure of: you look, it learns
  himalwatch study             the theorist reads, tests ideas and improves the judge
  himalwatch status            where things stand
"""


def project(args, **kw):
    from .run import Watch
    return Watch(args.project, **kw)


def cmd_init(args):
    root = Path(args.project).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "config.yaml"
    if not path.exists():
        path.write_text("# Only write the settings you want to change. All settings and defaults: himalwatch/config.py\n"
                        "capture:\n  history_start: 2017-01\n  cadence: monthly          # or weekly\n"
                        "  min_lake_km2: 0.02        # start with the larger sites; lower later to follow them all\n  min_glacier_km2: 1.0\n  disk_budget_gb: 100\n"
                        "claude:\n  monthly_budget_usd: 10\n")
    print(f"Project folder: {root}\nSettings: {path}")


def cmd_run(args):
    w = project(args)
    if args.forever:
        print("Running until you press Ctrl+C, or put a file named STOP in the project folder.")
        w.forever(args.every_hours)
    else:
        print(f"\nReport: {w.cycle()}")


def cmd_agent(args):
    w = project(args)
    w.step({"scan": w.scanner, "capture": w.capturer, "analyse": w.analyst, "supervise": w.supervisor}[args.cmd])
    cmd_status(args)


def cmd_pilot(args):
    """Real imagery, four lakes, and a comparison with published areas."""
    cmd_init(args)
    w = project(args, overrides={"capture": {"history_start": args.since, "min_lake_km2": 0.0}, "scan": {"find": ["lake"]}})
    known = json.loads((Path(__file__).parent / "data" / "known_lakes.json").read_text())["lakes"]
    for k in known:
        print(w.scanner.do_look_here(k["lon"], k["lat"], k["name"]), flush=True)
    w.step(w.capturer)
    w.step(w.analyst)
    print(f"\n{'Lake':<18}{'Year':>6}{'Measured km2':>15}{'Published km2':>16}{'Difference':>12}")
    for k in known:
        r = w.db.one("SELECT a.result FROM analyses a JOIN sites s ON s.id=a.site_id WHERE s.name=?", k["name"])
        got = json.loads(r["result"]) if r else {"years": [], "annual": []}
        by = dict(zip(got["years"], got["annual"]))
        for p in k["published"]:
            m = by.get(p["year"])
            print(f"{k['name']:<18}{p['year']:>6}" + (f"{m:>15.3f}{p['km2']:>16.2f}{100 * (m / p['km2'] - 1):>11.1f}%" if m else f"{'no clear view':>15}{p['km2']:>16.2f}"))
        if not k["published"] and got["years"]:
            print(f"{k['name']:<18}{got['years'][-1]:>6}{got['annual'][-1]:>15.3f}{'-':>16}")
    from .dashboard import build
    show(build(w.cfg, w.db, w.source), args)


def cmd_demo(args):
    """The invented world: all four agents, then the comparison with the known truth."""
    from . import labels
    from .run import Watch
    root = Path(args.project).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        sys.exit(f"Demo folder is not empty: {root}. Use --project with a new or empty folder.")
    with (root / "config.yaml").open("x", encoding="utf-8") as config:
        config.write(f"source: simulated\ncapture:\n  history_start: {args.since}\nscan:\n  year: 2026\n  planted_every: 1\n")
    w = Watch(root, today=date(2026, 12, 20))
    print("Test world: every place and number is invented.\n1. Scanning")
    w.step(w.scanner)
    print("2. Comparing glaciers with a (made-up) published map")
    from shapely.geometry import mapping
    layer = root / "invented_glacier_map.geojson"
    layer.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "Test glacier " + t["id"]}, "geometry": mapping(t["geom"])}
        for t in w.source.truth(date(2017, 10, 1)) if t["kind"] == "glacier"]}))
    print("  ", labels.import_inventory(w.cfg, w.db, layer, "glacier", complete=True))
    print("3. Photographing and measuring (several minutes)")
    w.cycle(report=False)
    print("4. Giving the supervisor checked lake outlines, so it can try to improve")
    n = labels.add_labels(w.cfg, w.db, lambda d: w.source.truth(date.fromisoformat(d)), "test-truth")
    print(f"   {n} marked pictures")
    w.step(w.supervisor)
    w.step(w.capturer)
    w.step(w.analyst)
    print("\nLakes: what the agents say, against the truth\n" + verify(w))
    from .dashboard import build
    build(w.cfg, w.db, w.source, single_file=True)
    show(build(w.cfg, w.db, w.source), args)


def verify(w) -> str:
    """Every open-water picture against the true area on its own day; every change against the truth without the season."""
    from shapely import wkt
    lines, errs = [f"{'Site':<16}{'True fate':<11}{'Agents say':<12}{'True change':>12}{'Measured':>10}{'Season swing':>14}{'Odd pictures':>14}"], []
    names = {"drains": "drained"}
    now_true = [t for t in w.source.truth(date(2026, 11, 1)) if t["kind"] == "lake"]
    for r in w.db.all("SELECT a.*, s.geom FROM analyses a JOIN sites s ON s.id=a.site_id WHERE s.kind='lake' ORDER BY s.area_km2 DESC"):
        d, g = json.loads(r["result"]), wkt.loads(r["geom"])
        if not d["years"]:
            continue
        lake = w.source.lakes[max(range(len(now_true)), key=lambda i: now_true[i]["geom"].intersection(g).area)]
        a, b = (w.source.lake_area(lake, date(y, 7, 1), True) for y in (d["years"][0], d["years"][-1]))
        for m in w.db.all("SELECT date, area_km2 FROM measurements WHERE site_id=? AND model=? AND flag IN ('ok','unusual')", r["site_id"], r["model"]):
            errs.append(100 * abs(m["area_km2"] / w.source.lake_area(lake, date.fromisoformat(m["date"])) - 1))
        real = sum(o["verdict"].startswith("real") for o in d["outliers"])
        lines.append(f"{r['site_id']:<16}{names.get(lake['fate'], lake['fate']):<11}{r['behaviour']:<12}{100 * (b / a - 1):>11.0f}%{100 * (d['annual'][-1] / d['annual'][0] - 1):>9.0f}%"
                     f"{(d.get('season') or {}).get('swing', 0):>13.0f}%{len(d['outliers']):>9} ({real} real)")
    errs.sort()
    return "\n".join(lines + [f"Typical error of one picture's lake area: {errs[len(errs) // 2]:.1f}% ({len(errs)} pictures, 9 in 10 within {errs[int(.9 * len(errs))]:.1f}%)"])


def cmd_status(args):
    w = project(args)
    d = w.db
    print(f"Project {w.cfg.root}  ({w.source.name} pictures)")
    from . import search
    st = search.state(w.cfg, d)
    print("Map squares:", ", ".join(f"{n} {k}" for k, n in st["tiles"].items()) or "not planned yet")
    if st["tiles"]:
        print("Search:     ", "meets its goals" if st["done"] else "not finished: " + "; ".join(st["why"]), "(more: himalwatch search)")
    print("Sites:      ", ", ".join(f"{r['n']} {r['kind']}s {r['status']}" for r in d.all("SELECT kind, status, count(*) n FROM sites GROUP BY 1,2")) or "none yet")
    q = d.one("SELECT count(*) n, coalesce(sum(usable),0) u FROM images")
    print(f"Pictures:    {q['n']} ({q['u']} usable), {(d.meta('bytes') or 0) / 1e9:.1f} GB")
    print("Behaviour:  ", ", ".join(f"{r['n']} {r['behaviour']}" for r in d.all("SELECT behaviour, count(*) n FROM analyses GROUP BY 1")) or "nothing measured yet")
    m = d.one("SELECT * FROM models WHERE status='champion'")
    print(f"Lake model:  version {m['id']} ({m['kind']})" if m else "Lake model:  starting rules")
    for a in ("scanner", "capturer", "analyst", "supervisor"):
        if d.meta(f"pause:{a}"):
            print(f"PAUSED:      {a}: {d.meta(f'pause:{a}')}")
    n = d.value("SELECT count(*) FROM proposals WHERE status='waiting'")
    if n:
        print(f"Waiting for you: {n} proposals (himalwatch proposals)")


def cmd_search(args):
    """How thorough was the search, and the full list of candidates."""
    from . import search
    w = project(args)
    print(search.words(search.state(w.cfg, w.db)))
    path = w.cfg.path("report", "candidates.csv")
    print(f"\nAll {search.table(w.db, path)} candidates, also the rejected ones, with reasons: {path}")


def cmd_check_map(args):
    """Published maps are only used to ask: what did we miss? Whether something is a lake is still decided from the pictures."""
    from . import labels, search
    from .geo import utm_epsg, project as to
    w = project(args)
    region = w.scanner.region()
    layer = [x for x in labels.read_layer(args.file) if x["geom"].intersects(region)]
    got = search.compare(w.db, layer, args.kind)
    sizes = search.SIZES if args.kind == "lake" else ((0, .05, "below 0.05 km²"), (.05, 1, "0.05 to 1 km²"), (1, 1e9, "1 km² or more"))
    for g in got:
        g["km2"] = to(g["geom"], 4326, utm_epsg(g["lon"])).area / 1e6
    print(f"{len(got)} {args.kind}s on {Path(args.file).name} lie in the search area.")
    for lo, hi, name in sizes:
        q = [g for g in got if lo <= g["km2"] < hi]
        if q:
            print(f"  {name:<22} {sum(g['status'] in ('confirmed', 'unsure') for g in q):>6} of {len(q)} found in the pictures")
    if args.kind == "glacier":
        a = search.agreement(w.db, [x["geom"] for x in layer], region)
        print(f"  Area on the map {a['map']:.1f} km², in the pictures {a['mine']:.1f} km², on both {a['both']:.1f} km². The pictures show {a['both'] / max(a['map'], 1e-9):.0%} of the map's glacier area; {a['both'] / max(a['mine'], 1e-9):.0%} of what they show is on the map.")
    lost = [g for g in got if g["status"] not in ("confirmed", "unsure")]
    path = w.cfg.path("report", f"not_found_{args.kind}s.csv")
    path.write_text("lon,lat,km2,what_we_have,reason\n" + "".join(f"{g['lon']:.5f},{g['lat']:.5f},{g['km2']:.5f},{g['status']},{g['reason']}\n" for g in lost))
    squares = set()
    for g in lost:
        p = to(g["geom"].representative_point(), 4326, utm_epsg(g["lon"]))
        squares |= {t["id"] for t in w.db.all("SELECT id FROM tiles WHERE status='done' AND epsg=? AND x0<=? AND x0+size>? AND y0>=? AND y0-size<?", utm_epsg(g["lon"]), p.x, p.x, p.y, p.y)}
    for t in sorted(squares):
        w.supervisor.order("scanner", "rescan_tile", f"{Path(args.file).name} shows {args.kind}s there that the pictures did not", tile=t, round=(w.db.value("SELECT rounds FROM tiles WHERE id=?", t) or 0) + 1)
    print(f"{len(lost)} not found: {path}\n{len(squares)} map squares will be looked at on more days in the next round. Nothing was copied from the map.")


def cmd_judge(args):
    w = project(args)
    status = "confirmed" if args.answer == "yes" else "rejected"
    if not w.db.one("SELECT 1 FROM sites WHERE id=?", args.site):
        sys.exit("No such site. The ids are in report/candidates.csv.")
    w.db.run("UPDATE sites SET status=? WHERE id=?", status, args.site)
    w.db.run("UPDATE candidates SET status=?, reason='you decided' WHERE site_id=?", status, args.site)
    w.supervisor.say(f"You decided: {args.site} is {status}", "decision")
    print(status)


def cmd_ask(args):
    from .ask import page
    w = project(args)
    path, n = page(w.cfg, w.db, w.source, args.n)
    if not n:
        sys.exit("There is nothing to ask: no unsure finds are left.")
    print(f"{n} places to look at: {path}\nWhen you stop, press 'Save my answers to a file', then run: himalwatch answers answers.json")
    show(path, args)


def cmd_answers(args):
    from .ask import take_answers
    w = project(args)
    w.theorist.library()
    w.theorist.gather()
    n = take_answers(w.db, json.loads(Path(args.file).read_text(encoding="utf-8")))
    w.supervisor.say(f"You judged {n['lakes'] + n['others']} finds: {n['lakes']} lakes, {n['others']} not.", "decision")
    print(f"Thank you. {n['lakes']} lakes, {n['others']} not a lake, {n['skipped']} left open. Now run: himalwatch study")


def cmd_study(args):
    w = project(args)
    w.db.forget("theorist_seen")
    moved = w.learn()
    print("Finds judged again: " + (", ".join(f"{n} from {k}" for k, n in moved.items()) or "no change") if moved is not None else "Nothing new was learned.")
    print(f"Everything it knows, and why: {w.cfg.path('report', 'what_i_know.md')}")


def cmd_unlearn(args):
    from .ask import judge_again
    w = project(args)
    print(w.theorist.unlearn(args.version))
    judge_again(w.cfg, w.db)


def cmd_report(args):
    from .dashboard import build
    w = project(args)
    show(build(w.cfg, w.db, w.source, single_file=args.single_file), args)


def show(path, args):
    print(f"\nReport: {path}")
    if not args.no_open and sys.stdout.isatty():
        webbrowser.open(Path(path).as_uri())


def cmd_import(args):
    from . import labels
    w = project(args)
    region = w.scanner.region()
    print(labels.import_inventory(w.cfg, w.db, args.file, args.kind, args.complete, region))
    if args.kind == "lake" and args.year:
        layer = labels.read_layer(args.file)
        if args.year_field:
            layer = [x for x in layer if str(x["props"].get(args.year_field, ""))[:4] == str(args.year)]
        polys = [dict(kind="lake", geom=x["geom"]) for x in layer]
        from shapely import STRtree, wkt
        import shapely
        tree = STRtree([p["geom"] for p in polys])
        sites = {s["id"]: s for s in w.db.all("SELECT * FROM sites")}
        n = 0
        # Only polygons near each site are drawn; a national map has thousands.
        near = {i for s in sites.values() for i in tree.query(shapely.box(s["minlon"] - .05, s["minlat"] - .05, s["maxlon"] + .05, s["maxlat"] + .05))}
        keep = [polys[i] for i in sorted(near)]
        n = labels.add_labels(w.cfg, w.db, lambda d: keep, Path(args.file).stem[:40], per_site=2, years=[args.year])
        print(f"{n} pictures from {args.year} are now marked and can be used for training and testing.")


def cmd_export(args):
    from . import export
    w = project(args)
    out = Path(args.out or w.cfg.path("report"))
    print(export.kml(w.db, out / "himalwatch.kml"), "sites ->", out / "himalwatch.kml", "(open in Google Earth)")
    print(export.geojson(w.db, w.cfg, out / "outlines.geojson"), "dated outlines ->", out / "outlines.geojson")
    print("Tables ->", ", ".join(map(str, export.csvs(w.db, w.cfg, out))))


def cmd_proposals(args):
    w = project(args)
    for p in w.db.all("SELECT * FROM proposals ORDER BY id"):
        print(f"[{p['id']}] {p['status']:<9} {p['kind']:<7} {p['title']}\n     {p['why']}" + (f"\n     file: {w.cfg.path(p['path'])}" if p["path"] else ""))


def cmd_decide(args):
    from .db import now
    from .plugins import dry_run, fingerprint
    w = project(args)
    p = w.db.one("SELECT * FROM proposals WHERE id=?", args.id)
    if not p:
        sys.exit("No such proposal.")
    if args.cmd == "approve" and p["kind"] == "plugin":
        path = w.cfg.path(p["path"])
        print(f"{p['title']}\n{p['why']}\n\n----- {path} -----\n{path.read_text()}\n-----")
        if input("This is new code. It will run with your user's rights. Try it on made-up data? Type yes: ").strip().lower() != "yes":
            sys.exit("Not approved.")
        ok, said = dry_run(path)
        print(("Trial run passed. " if ok else "Trial run FAILED.\n") + said)
        if not ok or input("Use it on your data from now on? Type yes: ").strip().lower() != "yes":
            sys.exit("Not approved.")
        shutil.copy(path, w.cfg.path("plugins", path.name))
        w.db.run("UPDATE proposals SET sha256=? WHERE id=?", fingerprint(path), args.id)
        w.db.run("DELETE FROM measurements")
    status = "approved" if args.cmd == "approve" else "rejected"
    w.db.run("UPDATE proposals SET status=?, decided=? WHERE id=?", status, now(), args.id)
    w.supervisor.say(f"You {status} proposal {args.id}: {p['title']}", "decision")
    print(status)


def cmd_new_measure(args):
    print(project(args).supervisor.draft_plugin(args.need))


def cmd_control(args):
    w = project(args)
    if args.cmd == "stop":
        w.cfg.path("STOP").write_text("Remove this file, or run `himalwatch resume`, to let the agents work again.\n")
        print("The agents stop after the picture they are working on.")
    else:
        w.cfg.path("STOP").unlink(missing_ok=True)
        for a in ("scanner", "capturer", "analyst", "supervisor", "theorist"):
            w.db.forget(f"pause:{a}")
        print("The agents may work again.")


def cmd_rollback(args):
    w = project(args)
    if not w.db.one("SELECT 1 FROM models WHERE id=?", args.version):
        sys.exit("No such model version.")
    w.db.run("UPDATE models SET status='retired' WHERE status='champion'")
    w.db.run("UPDATE models SET status='champion' WHERE id=?", args.version)
    w.supervisor.say(f"You went back to model version {args.version}", "decision")
    print("Done. The next round measures any picture that this version has not measured yet.")


def cmd_schedule(args):
    exe, root = shutil.which("himalwatch") or f"{sys.executable} -m himalwatch", Path(args.project).expanduser().resolve()
    if sys.platform == "darwin":
        words = "".join(f"<string>{w}</string>" for w in [*exe.split(" -m "), ] if w) if " -m " not in exe else f"<string>{sys.executable}</string><string>-m</string><string>himalwatch</string>"
        plist = (f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
                 f'<plist version="1.0"><dict><key>Label</key><string>org.himalwatch.daily</string><key>ProgramArguments</key><array>{words}'
                 f'<string>--project</string><string>{root}</string><string>run</string></array><key>StartInterval</key><integer>{int(args.every_hours * 3600)}</integer>'
                 f'<key>StandardOutPath</key><string>{root}/run.log</string><key>StandardErrorPath</key><string>{root}/run.log</string></dict></plist>\n')
        path = root / "org.himalwatch.daily.plist"
        path.write_text(plist)
        print(f"Wrote {path}. Nothing is switched on yet.\nTo switch on:\n  cp '{path}' ~/Library/LaunchAgents/ && launchctl load ~/Library/LaunchAgents/{path.name}\n"
              f"To switch off:\n  launchctl unload ~/Library/LaunchAgents/{path.name}")
    else:
        print(f"Add this line with `crontab -e`:\n17 */{max(1, int(args.every_hours))} * * * {exe} --project '{root}' run >> '{root}/run.log' 2>&1" if args.every_hours < 24 else
              f"Add this line with `crontab -e`:\n17 5 * * * {exe} --project '{root}' run >> '{root}/run.log' 2>&1")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="himalwatch", description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=None, help="folder for everything the agents save (default ~/HimalWatch)")
    ap.add_argument("--no-open", action="store_true", help="do not open the report in the browser")
    ap.add_argument("-q", "--quiet", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = lambda name, fn, text: (lambda p: (p.set_defaults(fn=fn), p)[1])(sub.add_parser(name, help=text))
    add("init", cmd_init, "make the project folder and a settings file")
    add("demo", cmd_demo, "all four agents on an invented test world").add_argument("--since", default="2018-05")
    add("pilot", cmd_pilot, "first real test on four well-known lakes").add_argument("--since", default="2017-05")
    p = add("run", cmd_run, "one full round of work")
    p.add_argument("--forever", action="store_true")
    p.add_argument("--every-hours", type=float, default=24)
    for name, text in (("scan", "only agent 1"), ("capture", "only agent 2"), ("analyse", "only agent 3"), ("supervise", "only agent 4")):
        add(name, cmd_agent, text)
    add("status", cmd_status, "where things stand")
    add("report", cmd_report, "rebuild the report page").add_argument("--single-file", action="store_true")
    add("search", cmd_search, "how thorough the search was, and the list of all candidates")
    p = add("check-map", cmd_check_map, "ask a published map what the search missed, and look there again")
    p.add_argument("file")
    p.add_argument("--kind", choices=["lake", "glacier"], required=True)
    p = add("judge", cmd_judge, "settle an unsure site yourself")
    p.add_argument("site")
    p.add_argument("answer", choices=["yes", "no"])
    add("ask", cmd_ask, "a page with the finds it is unsure of, for you to judge").add_argument("-n", type=int, default=100)
    add("answers", cmd_answers, "bring in the answers you saved on that page").add_argument("file")
    add("study", cmd_study, "the theorist learns from all judged finds and tests its ideas")
    add("unlearn", cmd_unlearn, "go back to an earlier judge").add_argument("version", type=int, nargs="?")
    p = add("import-inventory", cmd_import, "bring in a published map of glaciers or lakes")
    p.add_argument("file")
    p.add_argument("--kind", choices=["lake", "glacier"], required=True)
    p.add_argument("--complete", action="store_true", help="set aside sites that this map does not list")
    p.add_argument("--year", type=int, help="year the lake outlines were drawn from; turns them into training and test material")
    p.add_argument("--year-field", help="column that holds the year, if the file covers several")
    add("export", cmd_export, "files for Google Earth, QGIS and spreadsheets").add_argument("--out")
    add("proposals", cmd_proposals, "ideas and code waiting for you")
    for name in ("approve", "reject"):
        add(name, cmd_decide, f"{name} a proposal").add_argument("id", type=int)
    add("new-measure", cmd_new_measure, "ask the supervisor (with Claude) to write a new measurement").add_argument("need")
    add("stop", cmd_control, "stop all agents")
    add("resume", cmd_control, "let the agents work again")
    add("rollback", cmd_rollback, "go back to an earlier model version").add_argument("version", type=int)
    add("schedule", cmd_schedule, "how to run it by itself every day").add_argument("--every-hours", type=float, default=24)
    args = ap.parse_args(argv)
    if args.project is None:
        args.project = "~/HimalWatch-demo" if args.cmd == "demo" else "~/HimalWatch"
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("rasterio").setLevel(logging.ERROR)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        args.fn(args)
    except KeyboardInterrupt:
        print("\nStopped. Everything saved so far is kept; run the same command to go on.")
    except BrokenPipeError:
        sys.stderr.close()
    except ConnectionError as err:
        sys.exit(f"{err}\nCheck the internet connection and try again. Nothing was lost.")
