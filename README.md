# Himal Watch

Himal Watch finds the glaciers and glacial lakes of Nepal, and of Tibet up to 100 km behind the border, in free satellite pictures. It photographs each one again and again, and measures what changed since 2017. It needs no account and no key.

[Browse the interactive glacier and glacial lake results map](https://regmi-sijan.github.io/himalwatch/).

![Rikha Samba Glacier in 2018 and 2025, the movement of 42 glacier ends, and a check against the eye](results/glacier_ends.png)

*Top: the lower end of Rikha Samba Glacier in October 2018 and October 2025. The solid red line is where the program puts the end of the ice, the dashed line is its place in 2018. Bottom left: all 42 tested glacier ends with a clear answer. Bottom right: the program against readings by eye.*

> **This is not a flood warning system.** It finds changes weeks to months after they happen. Do not use it to decide whether a place is safe.

## The five agents

| Agent | What it does |
|---|---|
| Scanner | Looks at every 10 m pixel on ten or more days and lists every lake and glacier, with the evidence |
| Capturer | Saves the same frame of each site every month |
| Analyst | Measures every picture and compares each month only with the same month of other years |
| Supervisor | Checks the others, orders second looks, and trains better models |
| Theorist | Forms ideas about what tells a lake from shade, and keeps only those that work on places it has not learned from |

## Start

You need Python 3.10 or newer. In a terminal, inside this folder:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[deep,gis]"      # leave out "deep" to skip PyTorch

himalwatch demo                   # an invented test world, no internet needed
himalwatch pilot                  # first real test: four well-studied lakes, next to published numbers
```

The demo uses `~/HimalWatch-demo` by default and requires a new or empty folder. To run it again, choose a fresh folder, for example `himalwatch --project ~/HimalWatch-demo-2 demo`.

Then, for the real search:

```bash
himalwatch init                   # writes the settings file
himalwatch run                    # one round: search, photograph, measure, report
himalwatch export                 # Google Earth (KML), QGIS (GeoJSON), spreadsheets (CSV)
```

Pictures and reports go to `~/HimalWatch`, not into this folder. On a Mac, do not put this repository directly into your home folder: a Mac takes `himalwatch` and `HimalWatch` for the same name. **They need a lot of room:** `init` allows up to 100 GB. To try one small area first, set `region: only:` in `config.yaml`. The [full guide](docs/guide.md) explains every step.

## How well does it work?

Everything here was measured on real Sentinel-2 pictures.

| Test | Result |
|---|---|
| Lakes in Nepal that are on a published map | Langtang region: 62 of 63 accepted. Everest region: 181 of 189 accepted |
| Lakes in Tibet, 60 accepted ones picked at random | 51 are lakes, 3 are not, 6 cannot be told |
| Lake areas against the Glacial Lake Observatory, 10 lakes | typical difference 6 % |
| Glacier area on which two published maps agree | 76 % found around Langtang, 73 % around Everest |
| The flood of 16 August 2024 at Thame | reported a sudden loss of 74 % of the lake, without being told |
| 78 glacier ends, 2017 to 2026 | 32 retreating, 10 steady, 0 advancing, 31 unclear, 5 with too few clear years |

**Read these numbers with care:**

* **"By eye" means by an AI.** Claude wrote this program and also did the checks by eye. No glaciologist has checked the results yet.
* Some rules were repaired on the same places they were tested on, the glacier ends above all. Expect more mistakes in new places.
* Only the regions around Langtang and Everest have been searched completely, and one small area in Mustang. The rest of Nepal has not.

## What it cannot do

* It does not see how thick the ice is. A glacier can thin for years before its end moves.
* It can miss lakes under about 0.001 km², ground that is always in shade, and glacier ends that hardly move.
* It does not look for new lakes that appear after the search.
* It cannot tell yet whether ice under rubble is slowing down.
* Clouds hide most of the monsoon, from June to September.

## What is in this repository

| Folder | Content |
|---|---|
| `himalwatch/` | the program |
| `tests/` | the tests. Run them with `pip install pytest && pytest` (about 6 minutes) |
| `docs/guide.md` | the full guide: methods, all tests, all limits |
| `results/` | maps, tables and Google Earth files from real pictures, with [an explanation of each](results/README.md) |

## Sources and credits

* Contains modified Copernicus Sentinel data 2017 to 2026, read through [Earth Search](https://earth-search.aws.element84.com/v1).
* Heights: Copernicus DEM GLO-30. © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.
* Borders (`himalwatch/data/borders.geojson`): © OpenStreetMap contributors, [ODbL](https://opendatacommons.org/licenses/odbl/).
* The published maps and papers used for comparison are named in the [full guide](docs/guide.md).
