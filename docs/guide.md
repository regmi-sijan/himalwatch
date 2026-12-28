# Himal Watch: the full guide

The short version is in the [README](../README.md).

**Who "I" and "by eye" mean here.** This program was written by Claude, an AI, on request. Where this guide says "I looked" or "by eye", Claude looked at the satellite pictures, not a glaciologist. No specialist has checked the results yet.

Five agents that find Nepal's glaciers and glacial lakes, photograph each one from space again and again, measure what changed, check each other's work, and learn.

| Agent | What it does |
|---|---|
| **1. Scanner** | Looks at **every 10 m pixel of the country on about ten or more different days** and keeps count for each pixel. Lists every candidate with the evidence for and against it, looks again where it is unsure, then fixes the list of sites, each with a reference picture. |
| **2. Capturer** | Draws a frame 2.5 times as wide and as tall as the site, then saves that same frame every month (or week). Same corners every time, so pictures line up pixel for pixel. Never two pictures within 7 days. |
| **3. Analyst** | Measures every picture and learns each site's normal year. Compares each month only with the same month of other years, then says: growing, shrinking, stable, drained, or odd for the season. For glaciers it follows the lower end in metres: retreating, advancing or steady. |
| **4. Supervisor** | Watches every step of the others, interrupts, gives orders, searches published papers, and trains challengers to replace the current model. |
| **5. Theorist** | Reads papers, forms ideas about what tells a lake from shade, tests every idea on places it has not learned from, keeps what works and forgets what does not. Learns again whenever new finds have been judged. |

## Start

You need Python 3.10 or newer. In a terminal, inside the main folder of this repository:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[deep,gis]"      # leave out "deep" to skip PyTorch

himalwatch demo                   # invented test world, no internet, about 5 to 15 minutes
himalwatch pilot                  # first REAL test: Imja Tsho, Lower Barun, Thulagi, Tsho Rolpa
```

`pilot` prints your measured areas next to published ones. **Look at that table before you trust anything else.** If the numbers are close, go on:

```bash
himalwatch init                   # settings file; starts with the larger sites
himalwatch scan                   # only the search; repeat until `himalwatch search` says it meets its goals
himalwatch search                 # how thorough the search was, and every candidate with its reason
himalwatch run                    # one round
himalwatch ask                    # a page with the lakes it is unsure of: you answer lake, not a lake, or can't tell
himalwatch answers answers.json   # hand your answers over; the theorist learns from them
himalwatch run --forever          # one round a day until you stop it
himalwatch schedule               # how to let your computer do that by itself
himalwatch status
himalwatch export                 # Google Earth (KML), QGIS (GeoJSON), spreadsheets (CSV)
```

Real runs save to `~/HimalWatch` and can resume after an interruption. The demo uses `~/HimalWatch-demo` by default and requires a new or empty folder. To run it again, choose a fresh folder, for example `himalwatch --project ~/HimalWatch-demo-2 demo`.

## Nepal, Tibet, or both

Ice and water do not stop at a border, so the search does not either. It covers all of Nepal, **100 km into Tibet**, and a rim of 5 km into India, so that no glacier on the ridge is cut in half. That is 706 squares of 20 km instead of 445. Squares that touch Nepal are searched first.

Every find says where it lies, in the report (with a button for each country), in every table and in Google Earth:

| Column | Meaning |
|---|---|
| `country` | Nepal, Tibet, India, or `Nepal and Tibet` for one that lies on both sides |
| `share_in_nepal` | how much of a shared one lies in Nepal, from 0 to 1 |
| `km_to_nepals_border` | how far it is from the line |
| `km_to_nearest_glacier` | for lakes. Published lake maps call a lake "glacial" up to 10 km from a glacier ([Wang et al. 2020](https://doi.org/10.5194/essd-12-2169-2020)); Tibet's plateau has many that no glacier feeds |

"Shared" means at least 1,000 m² on each side, more than 100 m from the line. A thing that lies wholly within 100 m of the line is also called shared, because its side cannot be told. "Tibet" stands for the Tibet Autonomous Region of China. The land between the Kuti river and the watershed in the far north-west (Kalapani, Limpiyadhura, Lipulekh) is labelled "claimed by Nepal and India"; its outline here is rough.

The line is OpenStreetMap's. Up to version 0.5.0 the program used a coarser one, which was up to 11 km off: it left out 731 km² of Nepal, the summit of Everest among them.

To go region by region, or not as far into Tibet, put this in `config.yaml`:

```yaml
region:
  only: [85.3, 27.98, 85.9, 29.35]     # west, south, east, north. Leave this line out to search everything
  tibet_km: 100
```

If you change the area later, the program adds the new squares and looks again only where an old square now holds more ground.

## How it avoids missing a lake or a glacier

On any single day some lakes are frozen, some lie in mountain shade, some are under cloud, and some are bright enough for the picture's own mask to call them cloud. So one picture is never enough.

1. **Every pixel, many days.** The area is cut into 706 squares. Each is looked at on 14 days or more, chosen for different reasons: the reference season, early autumn (least snow, lakes open), early summer (high sun, little shade, lakes thawed), the two years before, and the first year (for lakes that have since gone).
2. **A ledger.** Every pixel keeps count: how often it was seen in sunlight without cloud, how often it looked like water, like ice, like bare ground. A pixel only counts as searched after three clear looks.
3. **It goes after the gaps.** Where pixels fall short it picks the days on which the sun reaches exactly those pixels and the sky there is clear. Ground that is never seen goes on the list as a place of its own, with a link.
4. **Four tests for water.** Water colour, short-wave infrared, dark and flat, and the learned model. One is enough for a vote; votes on two days make a candidate.
   A lake can mirror a high sun (May to early August) and then looks like bare rock, so such a day can speak for a lake but never against it.
   On real pictures a judge learned from examples has the last word: 937 finds from the Everest and Langtang regions, 348 of them in Tibet, checked by eye, taught it to tell lakes from shade, blue glacier ice, marsh and river pools (`data/lake_judge.json`, examples in `data/lake_examples.json`). No single clue may outvote all others. A find of 0.02 km² or more needs stronger evidence, and a small one below 3,800 m stays "unsure", because it could be a river bend. Long thin water on gentle ground is struck off as a river.
5. **Ice must stay.** Ice counts as a glacier only if it is there on nearly every day, also at the time of least snow in several years. Otherwise it is old snow.
   **Ice under rubble** looks like rock, so it is found by what it does: the program compares autumn pictures four or more years apart, taken from the same satellite track. Rock looks the same again. The surface of a glacier has moved, sunk or melted. Gentle, bare valley ground next to clean ice whose surface was remade is listed as a glacier part under rubble (`scan: hidden_ice`).
6. **Nothing disappears quietly.** Every candidate, also a rejected one, is in `report/candidates.csv` with its reason. Too few looks can make a find "unsure", but never strike it off. A square whose download fails is tried again until it works.
7. **It tests itself.** In every tenth square made-up lakes are painted into a copy of the pictures and searched for. The share found again is shown in the report. The days are also split into two halves that search without knowing each other.
8. **It does not call itself finished too early.** The supervisor orders more days where pixels or test lakes were missed. `himalwatch search` says "NOT finished" and why, until every square is done, 99.9 % of the ground has been seen, and 95 % of the test lakes of 0.003 km² or more are found again.

**Two regions have been searched on real pictures** (27 December 2026), each from Nepal up to 100 km into Tibet: Langtang (8,877 km², of which 1,960 in Nepal) and Everest (7,475 km², of which 1,680 in Nepal). More than 99 % of the ground was seen clearly on three days or more.

| Accepted by the program | Nepal | Shared | Tibet |
|---|---|---|---|
| **Langtang:** lakes | 214 (2.5 km²) | 0 | 409 (351 km², of which Paiku Co alone 271) |
| ... glaciers and ice patches | 123 (125 km²) | 17 (47 km²) | 244 (289 km²) |
| ... glacier parts under rubble | 20 (32 km²) | 1 (1 km²) | 44 (67 km²) |
| ... lakes still unsure | 143 | 0 | 683 |
| **Everest:** lakes | 650 (19 km²) | 0 | 318 (15 km²) |
| ... glaciers and ice patches | 227 (224 km²) | 25 (169 km²) | 244 (289 km²) |
| ... glacier parts under rubble | 40 (100 km²) | 0 | 50 (77 km²) |
| ... lakes still unsure | 669 | 1 | 374 |

A glacier is counted whole where it reaches over the edge of the searched region. "Glaciers and ice patches" is a count of pieces of clean ice, divided along the ridges, not of named glaciers.

**How sure is this in Tibet?** The published maps used here end at Nepal's border, so Tibet could only be checked by eye, by the AI that wrote this program, not by a glaciologist:

* Of 60 accepted lakes in Tibet picked at random at the end, 51 are lakes, 3 are not, and 6 cannot be told. Of 30 in Nepal picked the same way, none is clearly wrong and 3 cannot be told.
* Before the judge had learned from Tibet, only about 25 of 60 were lakes. **New ground needs new examples**: expect the same in other parts of Nepal and use `himalwatch ask`.
* Of 50 pieces of clean ice, all show ice or snow. Two are mostly steep faces in shade.
* Of 50 glacier parts under rubble, 37 are clear, 2 are bare hillside and 11 cannot be told. Their edges often take in some of the moraine beside the ice.

**Compared with published maps, inside Nepal.** The maps were used for comparison only; nothing was copied from them into the lists.

| | Langtang | Everest |
|---|---|---|
| Lakes on the published map of 2022 (Kumar and Vijay) | 63 | 189, and one on the edge |
| ... accepted / unsure / not on the list | 62 / 1 / 0 | 181 / 6 / 2 |
| Glacier area on which ICIMOD (2020) and RGI 7.0 agree | 184 km² | 408 km² |
| ... found by its clean ice alone | 63 % | 55 % |
| ... found with the parts under rubble | **76 %** | **73 %** |
| Of the ice found, on at least one of the two maps | 92 % | 92 % |

The rule for ice under rubble was set by looking at Langtang. Everest is the fair test: the rule was used there unchanged. One fault of the lake judge was found by looking at Everest lakes that the published map has and the program doubted, so that comparison is not fully independent any more.

**By eye, without knowing the program's answer:** 33 clearly visible lakes were marked in 40 random windows of the Langtang region before its list was opened. It accepts 28, is unsure about 4 and has missed 1. Of 12 tiny or doubtful spots it accepts 5 and does not list 4. So it can still miss lakes of a few pixels.

**What the theorist gained.** Tibet was its first real test: rivers, marshes and blue ice that it had never seen. After it had learned from 348 finds there and thought again, it was examined on a quarter of the places that no test had used. Of the 145 finds it accepts there, 137 are lakes, and it accepts 137 of the 150 lakes.

**In invented test worlds** it was tested like this. Tested on three invented worlds (seeds 41 to 43 of `simulated-hard`) that were not used while building the search for lakes. (The rule for accepting glaciers was adjusted once after seeing them, so the snowfield count is less independent.) They are hard on purpose.

| In three hard test worlds | Version 0.2.1 | Version 0.3.0 |
|---|---|---|
| Lakes found | 125 of 270 | **265 of 270** |
| ... of 0.003 km² or more | 125 of 200 | **199 of 200** |
| ... frozen in the scan season | 8 of 48 | 48 of 48 |
| ... wrongly called cloud by the picture's mask | 7 of 24 | 24 of 24 |
| ... in winter shade | 11 of 24 | 21 of 24 |
| ... on rubble-covered ice | 7 of 18 | 17 of 18 |
| ... gone since 2021 | 0 of 24 | 23 of 24 |
| Glaciers and ice patches found | 55 of 57 | 57 of 57 |
| False lakes accepted | 0 | 3 |
| Snowfields wrongly accepted as glaciers | 256 | 91 |

Of the 5 missed lakes, 3 stand on the list as rejected ("ground is too steep"). "Found" means accepted or unsure. Run the test yourself: `source: simulated-hard` in `config.yaml`.

The extra seasons are only used to *find* things. Whether a lake grew or shrank is still judged same month against same month.

Then ask a published map what was missed. Nothing is copied from it; the program only looks at those places again:

```bash
himalwatch check-map lakes.gpkg --kind lake
himalwatch judge L086928E27898N yes          # settle an unsure site yourself
himalwatch check-map glaciers.shp --kind glacier   # also says how much of the area agrees
```

## The theorist: how it learns

It works like a careful research group, not like an oracle.

1. **Gather.** Every find that was judged by eye, by the first tests or by you, becomes an example.
2. **Read.** It looks up where the judge errs most and searches Crossref for papers about exactly that. With a Claude key it reads their summaries and draws ideas from them; without one it only collects them for you.
3. **Think.** An idea is a sentence, a source and a small formula over 25 measured facts, for example "a high wall to the south matters less, the more often water was seen there". It starts with 36 ideas and also tries formulas of its own. With a Claude key, eight kinds of specialists (glaciologist, hydrologist, optics, rivers and moraines, sun and shade, statistics and so on) propose more, and a sceptic picks them apart.
4. **Test.** Each idea is tried on places it did not learn from, in blocks of 5 km. An idea without a reason behind it has to help much more than one with a reason.
5. **Examine.** The new judge replaces the old one only if it does no worse on a quarter of the map that no test has used.
6. **Remember.** What helped, what did not, and how sure it is. Failed ideas get another chance when there are a quarter more examples.

```bash
himalwatch study                  # learn now
himalwatch unlearn                # go back to the judge before
```

`report/what_i_know.md` is its notebook. It cannot run new program code, and it cannot change what you decided. It is **not** super-intelligent: it knows what its examples show. The best way to make it better is `himalwatch ask`.

## A test to the end, on real pictures (lakes, version 0.7.0)

Three squares of about 15 to 20 km were searched from an empty folder. Then the larger finds were photographed every month since 2017 and followed to the report: 64 lakes, 17 glaciers, 7,947 pictures, of which 3,111 show their site well enough to measure it. Two squares lie around Langtang. The third, around Thame, is the fair one: its flood was found before any rule was changed for that place. (A false alarm at a pond there then led to one more repair.)

**It showed that version 0.6.0 judged lakes badly.** Three faults were found and repaired:

| Fault in 0.6.0 | What happened | Now |
|---|---|---|
| Ice, snow or the sun's glare on a lake counted as lost water | 32 of 59 lakes were called "drained" | 4 of 64, and all four are true by eye |
| Fresh snow beside a glacier counted as glacier | glaciers seemed to grow by 16 to 43 % | such pictures are set aside; no glacier is called growing |
| Months that one archive lacks stayed empty without a word | 22 of 120 months over Langtang | the next archive is asked |

**Lake areas against two published maps**, year by year, lakes of 0.02 km² or more:

| | 0.6.0 | 0.7.0 |
|---|---|---|
| Glacial Lake Observatory, 10 lakes: typical difference | 9 % | **6 %** |
| ... more than 30 % off | 27 % of the lake-years | **none** |
| A U-Net map of the Langtang side, 22 to 25 lakes: typical difference | 20 % | **9 %** |
| ... more than 30 % off | 40 % | **10 %** |

**Two real floods.**

* **16 August 2024, Thame.** Nobody told the program. It says that lake `L086573E27828N` lost 74 % of its area between 30 July and 18 September 2024, and it keeps its two neighbours, which did not drain, as they were. Looking back with only the pictures of each date, it would have said so at the end of October, ten weeks after the flood: August was cloudy, and it wants a second picture.
* **8 July 2025, Purepu glacier in Tibet.** The search found the lake by itself. With only the pictures up to 15 June 2025 it would have told you that this lake had grown to 0.105 km², where 0.021 is usual, and on 7 July that it had reached 0.272 km² or more, where 0.001 is usual. **This is not a fair test:** the rule that says so was written after seeing this lake.

**Which lakes change.** It names 6 as growing, 1 as shrinking and 4 with a sudden loss. Looking at their first and last pictures, 10 of these 11 are clearly right; one small one is doubtful. Another 12 are stable. 38 are "unclear", most of them small, and 3 have too few years. A change is only named if the shore has moved by about one pixel (10 m) on average, because less cannot be seen.

The glaciers of this test came out "unclear" in 16 of 17 cases, because their whole area was compared. That is why version 0.8.0 follows their lower ends.

## Glaciers: the lower end, in metres (new in version 0.8.0)

The whole area of a glacier wobbles by 3 to 10 % from picture to picture, because snow higher up hides its edge. The lower end melts first and is seen best. So this is what the program now does with every glacier that has five clear autumns:

1. It finds the lower ends: low points of the ice, on a tongue at least 150 m wide, with bare ground or a lake below. Where two glaciers only touch, there is no end.
2. It lays a **ruler** down the middle of the tongue, 900 m up and 700 m on beyond the end, and photographs this piece close up from August to November of every year.
3. In every picture it asks: how far down the ruler does the ice reach? Dark, dirty ice counts as ice. Loose snow does not. Pictures with fresh snow, cloud or a cloud's shadow at the end are set aside.
4. It compares the same months of different years and says **retreating**, **advancing**, **steady** (less than 60 m, if at all) or **unclear**. A change must be larger than 20 m, larger than twice the scatter, and unlikely to be luck.

The report has a filter "Glacier ends", with two pictures of the same month to slide over each other and a chart in metres. The folder of each end holds `all_pictures.csv` and `end_by_year.csv`.

**The test.** 78 ends on the glaciers of five real squares (three around Langtang, one around Thame, one around Rikha Samba in Mustang), from 2,558 pictures of 2017 to 2026, of which 943 were good enough to measure:

| It says | Ends |
|---|---|
| **retreating** | 32, by 5 to 65 m a year, the middle one by 15 |
| **steady** | 10 |
| **advancing** | 0 |
| **unclear** | 31 |
| **too few clear years** | 5 |

I looked at the first and last picture of all 32 that retreat, with the program's line drawn in: 30 clearly show it, 2 are doubtful because of snow.

* **Against the eye.** For 33 ends I read the change off the first and last picture before looking at the program's number. This showed rulers that lay beside or across the ice, and frozen streams that were taken for ice, and both were repaired. After that, 23 of the ends can be compared: the typical difference is 21 m, 19 of 23 agree within 50 m, the worst is 122 m off. Wherever the eye saw more than 30 m, the program says the same direction (17 of 17). For 12 of the 23 I had already seen the program's trend; the other 11 agree a little better (13 m). **The rules were repaired on these same glaciers**, so expect somewhat more mistakes elsewhere.
* **Against published numbers.** Rikha Samba: the program finds a glacier of 5.25 km² that ends at 5,390 m; [published](https://ui.adsabs.harvard.edu/abs/2016AGUFM.C11C0799G/abstract) are 5.37 km² and 5,392 m. Its end moved up by 246 m from 2018 to 2025, or 35 m a year (likely 29 to 48). For 1989 to 2013 field workers measured 18 m a year ([Stumm et al. 2021](https://doi.org/10.5194/essd-13-3791-2021)). The years differ, so this is no proof that either is wrong or that the glacier is now twice as fast. Yala: no answer, because too few autumns were clear and free of snow.
* **What is still weak.** Ends in deep autumn shade and broad, ragged edges come out "unclear", and so do most ends in Mustang, where fresh snow is common in autumn. Between lines of rubble the size of a retreat is uncertain, only its direction is good. One end in the test sits on a heap of avalanche ice, which is not a real end. Nine years are short: a glacier that loses 3 m a year still looks "steady".

**Ice under rubble** has no visible edge, so its size cannot be followed. Its movement can. For each glacier the report says how much of it lies under rubble, how much of that still flows, and how fast, with the error measured on solid ground. In the test 46 such parts flow at 1.4 to 14 m a year where they flow at all, the middle one at 4.2 (error about 0.8). A study of the same valley says that rubble-covered tongues fell below 5 m a year between 2016 and 2022 ([Silwal et al. 2026](https://eprints.whiterose.ac.uk/id/eprint/243270/)). **Whether they get slower cannot be told yet:** with three years in each half the error is as large as the speed.

**A fault of earlier versions.** In all three test squares of 0.7.0 the search for ice under rubble had never run, and the program did not say so: the days it had chosen lay too close together. Now it looks for its own autumn pictures, four or more years apart, and says plainly where none exist. The first round of 0.8.0 goes back to such squares by itself.

## Where the pictures are

One folder per lake or glacier, twelve month folders in it, and in each month folder one or more pictures per year:

```
HimalWatch/
  images/
    INDEX.csv                          which folder is which site, and how many pictures each month has
    L086928E27898N_Imja-Tsho/
      01-Jan/  02-Feb/  ...  10-Oct/  11-Nov/  12-Dec/
                             2017-10-20.jpg    to look at
                             2017-10-20.tif    the same picture with all six colour bands, used for measuring
                             2018-10-15.jpg    ...
  analysis/
    L086928E27898N_Imja-Tsho/          the same folder name
      all_pictures.csv                 every picture, sorted by month: area, usual area for that time of year, judgement
      same_month_by_year_km2.csv       one row per month, one column per year
      normal_year.csv                  the usual rise and fall over the twelve months
      outliers.csv                     pictures that do not fit their time of year, with a verdict
```

A folder is named after the site's position (86.928 E, 27.898 N) plus its name if it has one. If a lake outgrows its frame, the older, smaller pictures move to `old_frames/`, so a month folder never mixes two frames. Pictures saved by version 0.1 are moved into this layout the first time you run version 0.2.

## Same month against same month

Every decision between years follows one rule: **a picture is compared with the same calendar month of other years. Only if two years share no month at all are pictures up to 31 days apart in the season used.**

* **Growing or shrinking.** The change per year is the middle value of all same-month pairs, for example October 2018 with October 2023. The test treats each year as one piece of evidence, because the months of a year rise and fall together.
* **Sudden loss.** A drop only counts if the lake is also smaller than in the same months before the drop. A lake that shrinks every dry season is not reported.
* **Doubtful finds.** The scanner looks again at the time of year when the find showed best, in this year and the two before.
* **Glaciers** are judged on August to November, when snow is lowest, each month against itself. In those months the clear day with the least snow is chosen. If more than 5 % of the ground beside the glacier that is usually bare is white, the picture is set aside. Their other months are used for the normal year and for finding outliers.
* **A covered lake is not a smaller lake.** Where water was seen within about a year and now lies ice, snow, glare or deep shade, nobody can tell. If more than 8 % of a lake is covered like that, the picture says nothing about its size.
* **A lake that comes back has not drained.** If two pictures within a year show it full again, it is a pond that fills and empties.

## Lakes that fill or empty fast

Ponds on a glacier can fill within weeks and leave in a day. The report has a box "Please look at these lakes" for water that is at least three times what earlier years had at that season, and for water that was gone by the next clear picture. Each case is told once. **It is not a flood warning:** there is one picture a month at best, clouds hide most of the monsoon, and a lake can fill and break between two pictures.

## The normal year, and outliers

All pictures of all years together teach the program how each site usually looks in each month. Every picture is then compared with that. One that does not fit gets a verdict:

| Verdict | Meaning | Used in the trend? |
|---|---|---|
| real | another picture within a month shows the same | yes, and reported |
| bad picture | another picture within 16 days looks normal | no |
| not a change of the site itself | mountain shadow or ice explains it | no |
| not confirmed | no second picture close to it | no |

The supervisor sends the capturer for a second picture whenever an odd one stands alone, still at least 7 days from any other. At least three other years with pictures from the same time of year are needed before anything is called odd.

## Why not Google Maps or Google Earth pictures?

Two reasons. Google's policy for its map tiles forbids image analysis, machine interpretation, object detection and storing the pictures ([policy](https://developers.google.com/maps/documentation/tile/policies)). And a Google map is a patchwork of dates, so it cannot give one picture a month.

This program uses the satellites themselves. No account or key is needed:

| Source | Detail | Since | Used for |
|---|---|---|---|
| Sentinel-2, via Earth Search | 10 m | 2015 (regular from 2017) | everything |
| Sentinel-2, via Planetary Computer | 10 m | 2015 | when the first is down or lacks a month |
| Landsat 4 to 9, via Planetary Computer | 30 m | 1980s | older history, and dry-season gaps |
| Copernicus elevation model | 30 m | one date | slopes, ridges, mountain shadow |

Google Earth still helps for looking by eye. Every site in the report links to it, and `himalwatch export` writes a file that opens all sites in it.

## Why the reference scan is October 15 to December 15

In deep winter the lakes are frozen and fresh snow hides the edges of glaciers, so both disappear from view. Straight after the monsoon the sky is clear and snow is lowest. Change it with `scan: season:` in `config.yaml`.

## Compare with published maps (please do this)

Two maps make the results much better, because people checked them:

* **Lakes.** Glacial Lake Observatory, 2017 to 2024, CC BY 4.0, <https://doi.org/10.5281/zenodo.17802333>. Gives the supervisor something to mark its own work against. Without it, it does not try to improve.
* **Glaciers.** Randolph Glacier Inventory 7.0, region 15 (South Asia East), from <https://nsidc.org/data/nsidc-0770/versions/7>. One outline per glacier from about the year 2000. Needs a free NASA Earthdata login.

```bash
himalwatch import-inventory lakes.gpkg --kind lake --year 2023      # add --year-field NAME if the file holds many years
himalwatch import-inventory RGI2000-v7.0-G-15_south_asia_east.shp --kind glacier --complete
```

Published totals to compare your counts with: 3,808 glaciers in Nepal in 2010 (ICIMOD, Landsat) and 2,070 glacial lakes of at least 0.003 km² in Nepal (ICIMOD and UNDP, 2020).

## How far it may go alone

It develops by itself in these ways, with no questions asked:

* tunes its own detection numbers, by trying many and keeping what scores better
* trains boosted trees and a small deep network (U-Net) on checked outlines
* replaces its lake model when a challenger wins twice: once on places kept for choosing, once on a locked set of places it never trained on
* measures every old picture again after a change, so 2017 and 2026 are always measured by the same eye
* orders second looks, new frames and other satellites; pauses an agent whose results stop making sense

**One thing waits for you: new program code.** The supervisor can write a new measurement (`himalwatch new-measure "..."`, needs Claude) and list ideas, but a new file only runs after `himalwatch approve`. If agents rewrote their own code unseen, a small mistake could bend every lake's history and nobody could say when it began. For work that may one day be used to judge flood danger, that record matters more than speed.

Your controls: `himalwatch stop`, `himalwatch resume`, `himalwatch rollback 1`. The log cannot be edited or deleted through the program.

## Thinking with Claude (optional)

`pip install "anthropic>=1.0"` and set `ANTHROPIC_API_KEY`. The supervisor then judges doubtful pictures by eye, writes a daily summary and can draft new measurements. Spending stops at `claude: monthly_budget_usd` (10 by default). Everything else works without it.

## Know the limits

* **Only the Everest and Langtang regions, with the land behind them in Tibet, have been searched on real pictures so far.** The judge learned from these two; other parts of Nepal and Tibet will need more examples.
* **What still fools it in Tibet:** blue bare glacier ice, frozen marsh, and pools in river beds. It cannot tell a reservoir from a lake.
* **What it can still miss:** lakes under about 0.001 km² (ten pixels); ground that never comes out of the shade, which is listed; and the lowest ends of glaciers that hardly move any more, such as the last kilometre of Lirung and Ngozumpa.
* **Steep ice is listed, not counted.** Ice on steep faces above a glacier stands on the list as "a steep face". The two published maps do not agree on it either. It is the largest part of what those maps have and this program does not count.
* **Tiny glaciers** under 0.1 km² are often missed or left unsure, because old snow looks the same.
* **No radar yet.** Radar sees through cloud and shade, but no free source was found that this program can read without an account.
* **The first years are for learning.** Outliers need three other years at the same time of year; a trend needs five years.
* **Glaciers are harder than lakes.** Permanent snowfields look like clean ice, and ice covered in rubble looks like rock. Import the glacier inventory for names and for one outline per glacier. Trust the lower ends more than the whole areas. Nothing here says how thick the ice is or how much of it is lost: a glacier can thin for years before its end moves.
* **Monsoon.** From June to September most pictures are cloud. The best one is still saved each month, marked as not usable.
* **Mountain shadow** can look like water. A separate dark patch is left out, but shadow that touches the lake can still make it look larger. The report puts a warning on lakes that lie partly in shadow.
* **Test-world scores are not real-world scores.** In the demo most lake areas are within 1 % of the truth. Real water, ice and haze are messier; the `pilot` table and an imported inventory tell you how good it really is.
* **10 m is as close as free pictures get.** A pond smaller than about 50 by 60 m cannot be followed.
* **This is not a flood warning system.** It finds change after the fact, weeks to months later.
* **New lakes** that appear after the search are not looked for yet. Only the sites on the list are photographed.
* **A lake that fills suddenly can grow past the edge of its picture.** Then its area is a minimum. This happened with the Purepu lake.
* **Tiny ponds on glaciers** (under about 0.01 km²) change with every picture. Do not read much into their numbers.
* **Size of the job.** See "Disk and time" below. Start with the larger sites.

## Disk and time

Measured on real pictures: about 0.25 MB for a picture of a small lake and 2 to 6 MB for one of a larger glacier; three to four pictures a second on a fast connection. With one picture a month for ten years:

| What you follow | Disk |
|---|---|
| One small lake (1.2 km frame) | about 20 MB |
| One glacier of 3 to 18 km² | 120 MB to 1 GB |
| All 2,070 lakes | about 50 GB |
| All 3,808 glaciers | several hundred GB |

**The search** is the heavy part. Measured in the Everest region: about 4 minutes for a square of 20 km on a fast connection, with two running side by side. There are 706 squares, and low ground goes quickly, so allow about two days for everything. It can be stopped at any time and carries on where it was. The ledger itself takes a few GB.

So `init` starts with lakes from 0.02 km² and glaciers from 1 km², and stops at 100 GB. Lower the limits in `config.yaml` when you are ready. The first scan of the country and the first ten years of pictures will take days on a home connection, mostly waiting for downloads. Later rounds only fetch what is new.

## How it is built

```
himalwatch/
  agents/scanner.py  capturer.py  analyst.py  supervisor.py  theorist.py
  sources/satellite.py   real pictures        sources/simulated.py   invented test world
  sweep.py     the pixel ledger, candidates, painted test lakes     search.py   how thorough the search was
  borders.py   the search area, and which country a find lies in
  detect.py    water, ice, separate objects   models.py    rules, boosted trees, U-Net
  motion.py    movement between two autumns  rubble.py    ice under rubble
  front.py     the lower ends of glaciers, and the ruler along them
  knowledge.py what the theorist knows, and how ideas are tested      ask.py   the question page
  season.py    same-month comparison, normal year, outliers      archive.py   folders and tables
  labels.py    checked outlines, train/choose/test split
  brain.py     Claude (optional)              literature.py  Crossref paper search
  plugins.py   approved extra measurements    db.py          the shared notebook (SQLite)
```

Methods: water and ice from band ratios (NDWI, NDSI) with terrain; area error from the shoreline pixels (Hanshaw and Bookhagen, 2014); the normal year by median polish; trends by a seasonal Theil–Sen slope over same-month pairs, tested by shuffling whole years; glacier ends as the distance down a centre line, a relative of the box method ([Moon and Joughin 2008](https://doi.org/10.1029/2007JF000927)); ice under rubble from image correlation on the same track ([Chudley et al. 2022](https://doi.org/10.5194/tc-16-2629-2022)) with slope limits ([Smith et al. 2015](https://doi.org/10.5194/tc-9-1747-2015)); false alarms over many sites held down with Benjamini–Hochberg; unusual sites with an isolation forest. Sentinel-2's number scale changed on 25 January 2022; the program corrects for it, and the supervisor pauses the analysis if a jump on that date still shows.

Run the tests with `pip install pytest && pytest`.

**Do not use the results of versions 0.6.0 and older for how lakes changed.** They called frozen lakes drained. Your pictures and finds stay good: the first round of a newer version measures all pictures again by itself.

Borders: © OpenStreetMap contributors, [ODbL](https://opendatacommons.org/licenses/odbl/). To search another area, set `region: boundary:` to a GeoJSON file.
