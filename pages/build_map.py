"""Convert the published results into the datasets for the browser map."""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BORDERS = ROOT / "himalwatch" / "data" / "borders.geojson"
REGIONS = ("langtang", "everest")


def rows(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def record(identifier, title, kind, center, source, measurements, **extra):
    return dict(id=identifier, title=title, kind=kind, center=center, source=source,
                measurements={key: value for key, value in measurements.items() if value not in ("", None)},
                **extra)


def feature(entry, geometry):
    return dict(type="Feature", geometry=geometry, properties={
        "id": entry["id"], "kind": entry["kind"], "status": entry.get("status", ""),
    })


def point(entry):
    return feature(entry, dict(type="Point", coordinates=entry["center"]))


def polygon_rings(polygon):
    rings = []
    for boundary in polygon:
        raw = boundary.findtext(".//{*}coordinates")
        if raw:
            rings.append([[round(float(x), 6), round(float(y), 6)]
                          for x, y, *_ in (value.split(",") for value in raw.split())])
    return rings


def regional_results(region):
    filename = f"{region}_region_finds"
    markers = {}
    for row in rows(filename):
        number = row["number"]
        markers[number] = record(
            f"{region}-{number}", f"{region.title()} detection #{number}", row["kind"],
            [float(row["longitude"]), float(row["latitude"])], f"{filename}.csv",
            {"Area (km²)": row["area_km2"], "Elevation (m)": row["elevation_m"],
             "Days seen clearly": row["days_seen_clearly"], "Speed (m/year)": row["speed_m_per_year"],
             "Distance to nearest glacier (km)": row["km_to_nearest_glacier"]},
            status=row["status"], country=row["country"], note=row["why_unsure"],
        )

    geometry = []
    for item in ElementTree.parse(RESULTS / f"{filename}.kml").findall(".//{*}Placemark"):
        number = item.findtext("{*}name", "").split(":", 1)[0]
        if number not in markers:
            continue
        polygons = [polygon_rings(poly) for poly in item.findall(".//{*}Polygon")]
        polygons = [rings for rings in polygons if rings]
        if polygons:
            geometry.append(feature(markers[number], dict(type="MultiPolygon", coordinates=polygons)))
    return list(markers.values()), geometry


def histories():
    for row in rows("glacier_ends_test"):
        positions = [[int(year), float(value)]
                     for year, value in (token.split(":") for token in row["positions_m"].split())]
        yield record(
            row["end_id"], f'{row["test_square"]} glacier end · {row["end_id"]}', "glacier end",
            [float(row["lon"]), float(row["lat"])], "glacier_ends_test.csv",
            {"Elevation (m)": row["height_m"], "Estimated movement (m)": row["moved_m"],
             "Estimated rate (m/year)": row["m_per_year"], "Rate range from (m/year)": row["likely_from"],
             "Rate range to (m/year)": row["likely_to"], "Images used": row["pictures_used"]},
            status=row["says"], country=row["country"], series=positions, metric="Terminus position (m)",
            note="Positions are relative to the first observation. Negative values indicate movement up the valley.",
        )

    for row in rows("test_squares_lakes_and_glaciers"):
        areas = [[int(key[4:]), float(value)] for key, value in row.items()
                 if re.fullmatch(r"km2_\d{4}", key) and value]
        yield record(
            row["site"], f'{row["square"]} {row["kind"]} · {row["site"]}', row["kind"],
            [float(row["lon"]), float(row["lat"])], "test_squares_lakes_and_glaciers.csv",
            {"Elevation (m)": row["elevation_m"], "Reported change (%)": row["change_pct"],
             "Measurable images": row["measurable"], "Images": row["pictures"]},
            status=row["verdict"], country=row["country"], series=areas, metric="Area (km²)",
            note="Whole-glacier area is a separate measurement from terminus position."
            if row["kind"] == "glacier" else "",
        )

    known = json.loads((BORDERS.parent / "known_lakes.json").read_text())
    centers = {item["name"].split()[0]: [item["lon"], item["lat"]] for item in known["lakes"]}
    # Approximate lake center from https://mapcarta.com/26228990.
    centers["Tilicho"] = [83.85266, 28.69107]
    lakes = defaultdict(list)
    for row in rows("real_lakes_2019_2025"):
        lakes[row["lake"]].append(row)
    for name, values in lakes.items():
        measured = [[int(row["year"]), float(row["area_km2"])] for row in values
                    if row["area_km2"] and row["use"] == "ok"]
        published = [[int(row["year"]), float(row["published_GLO_km2"])] for row in values
                     if row["published_GLO_km2"]]
        yield record(
            f"named-{name.lower()}", f"{name} lake", "lake", centers[name], "real_lakes_2019_2025.csv",
            {}, country="Nepal", series=measured, comparison=published, metric="Area (km²)",
            note="Approximate map location. Early-script autumn measurements marked usable in the CSV. "
                 "Comparison values come from the Glacial Lake Observatory.",
        )


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def collection(features):
    return dict(type="FeatureCollection", features=features)


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    for region in REGIONS:
        entries, polygons = regional_results(region)
        write(output / f"{region}.json", dict(entries=entries, outlines=collection(polygons)))
    write(output / "history.json", list(histories()))
    write(output / "borders.geojson", json.loads(BORDERS.read_text()))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
