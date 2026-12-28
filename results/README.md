# Results from real satellite pictures

All files here were made from real Sentinel-2 pictures, on 26 to 28 December 2026. "By eye" means by Claude, the AI that wrote the program. No glaciologist has checked these files yet.

## The two searched regions

Every lake, glacier and glacier part under rubble that the program found, from Nepal up to 100 km into Tibet. Made on 27 December 2026, before version 0.7.0.

| File | What it is |
|---|---|
| `langtang_region_map.jpg`, `everest_region_map.jpg` | the maps |
| `langtang_region_finds.csv`, `everest_region_finds.csv` | one row per find, with place, country, size, and a link to Google Maps |
| `langtang_region_finds.kml`, `everest_region_finds.kml` | the same, to open in Google Earth |

| | Langtang | Everest |
|---|---|---|
| Lakes, accepted / unsure | 623 / 826 | 968 / 1,044 |
| Glaciers and ice patches, accepted / unsure | 384 / 271 | 496 / 180 |
| Glacier parts under rubble, accepted / unsure | 65 / 268 | 90 / 270 |

**"Unsure" does not mean lake.** Many of these are shade, wet snow or river pools. The column `why_unsure` gives the reason. Use only the accepted ones for counting.

## What changed over the years

| File | What it is |
|---|---|
| `glacier_ends.png` | Rikha Samba Glacier in 2018 and 2025, all 42 glacier ends with a clear answer, and the check against the eye (version 0.8.0) |
| `glacier_ends_test.csv` | all 78 tested glacier ends. `moved_m`: metres since the first year, below zero means up the valley. `likely_from` and `likely_to`: the range for `m_per_year` |
| `two_real_floods.png` | two lakes that burst: near Thame in August 2024, and at the Purepu glacier in Tibet in July 2025 |
| `test_squares_lakes_and_glaciers.csv` | 64 lakes and 17 glaciers followed since 2017 (version 0.7.0). It compares whole glaciers, and 16 of the 17 came out "unclear". For glaciers, `glacier_ends_test.csv` replaces it |
| `real_lakes_2019_2025.png`, `real_lakes_2019_2025.csv` | the first test: Imja, Thulagi and Tilicho against a published series. Made with a separate early script, not with this program |

## What the program learned

`what_the_theorist_knows.md` lists the rules by which it tells a lake from shade, and the ideas that did not work.

## Credits

Contains modified Copernicus Sentinel data 2017 to 2026. Border of Nepal: © OpenStreetMap contributors, ODbL. The published lake areas in `real_lakes_2019_2025.csv` are from the Glacial Lake Observatory, CC BY 4.0, <https://doi.org/10.5281/zenodo.17802333>.
