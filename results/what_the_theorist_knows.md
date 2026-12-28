# What the theorist knows

Last study: 2026-12-28, 937 finds judged by eye (508 lakes). 42 ideas tested.

On places it had not learned from, 471 of 488 finds it accepted were lakes, and it accepted 471 of 508 lakes. Real lakes it would have struck off: 4.

## How it judges a find now

| What counts | Formula | Weight |
|---|---|---|
| brown-marsh-on-gentle-ground | `log(blue/green)*(to_ice >= 6)*(plain < 13)` | +2.97 |
| infrared against green | `log(nir/green)` | -2.15 |
| red against green | `log(red/green)` | -2.11 |
| blue against green | `log(blue/green)` | -1.89 |
| wall-and-shade | `max(wall, 0)*shade` | -1.54 |
| small-on-a-plain | `log(km2*10000)*(plain < 3)` | -1.48 |
| wall-and-seldom-wet | `max(wall, 0)*shade/(1 + days_wet)` | -1.47 |
| size | `log(km2*10000)/2.302585` | +1.33 |
| very high ground | `max(elevation-5500, 0)/500` | -0.93 |
| black like a moorland lake | `(green < 0.07)*(nir < 0.04)` | +0.89 |
| wide or thin | `width` | +0.69 |
| days it looked like water | `min(days_wet, 10)` | +0.62 |
| days under ice or snow | `min(white/days_seen, 1)` | -0.59 |
| width/(1 + abs(wall)) | `width/(1 + abs(wall))` | +0.53 |

## Already part of the judge when this study began

* A steep wall to the south, and often in shade: probably shade. `max(wall, 0)*shade` (geometry of the sun)
* A high wall to the south matters less, the more often water was seen there. `max(wall, 0)*shade/(1 + days_wet)` (own idea, after a lake below a high wall was wrongly doubted)
* On a plain, small pools belong to a river or a marsh; large ones are lakes. `log(km2*10000)*(plain < 3)` (own observation, on the plateau of Tibet)
* Brown water far from ice is marsh on gentle ground. Between steep slopes it is a tarn. `log(blue/green)*(to_ice >= 6)*(plain < 13)` (own observation, after black tarns near Gosaikunda were lost)

## Tested, but not shown to help so far

* Water reflects green light and swallows infrared (the water index of McFeeters). `(green - nir)/(green + nir)` ([McFeeters 1996](https://doi.org/10.1080/01431169608948714), read: from memory, record checked). Chance that it helps: 74%. Tested 1 time.
* Bare glacier ice is bright in infrared; water is not, not even milky water. On ice that is seldom free of snow, a bright find is ice. `(nir > 0.15)*(days_open < 6)*ice_around` (own observation, on the bare glaciers of Tibet). Chance that it helps: 74%. Tested 1 time.
* Water collects in hollows, so the shore stands higher. `max(min(bowl, 20), -20)` (physics of water). Chance that it helps: 71%. Tested 1 time.
* The height difference counts more in a small find than in a large one. `relief/sqrt(km2*1000000)` (physics of water). Chance that it helps: 70%. Tested 1 time.
* On a wide plain far from ice, a small dark spot is marsh or a river pool more often than a lake. `(plain < 3)*(to_ice >= 6)` (own observation, on the plateau of Tibet). Chance that it helps: 68%. Tested 1 time.
* Ponds are densest where the tongue slopes 6 degrees or less. `(slope <= 6)*1` ([Steiner et al. 2019](https://doi.org/10.1017/jog.2019.40), read: full text). Chance that it helps: 64%. Tested 1 time.
* A lake is level, so the ground model should show hardly any height difference inside it. `log(1 + relief)` (physics of water). Chance that it helps: 64%. Tested 1 time.
* Level ground with ice around it can be a frozen lake that opens for a few days only. `(slope < 4)*ice_around` (own idea). Chance that it helps: 63%. Tested 1 time.
* Dark and steep is shade; dark and level is a clear lake. `(nir < 0.04)*slope` (own idea). Chance that it helps: 62%. Tested 1 time.
* Ponds on a glacier tongue come in groups. `log(1 + neighbours)` ([Steiner et al. 2019](https://doi.org/10.1017/jog.2019.40), read: full text). Chance that it helps: 59%. Tested 1 time.
* Blue ice looks wet on one or two autumn days only, with ice all around. A pond shows on more days. `ice_around*(days_wet < 3)*(green > 0.2)` (own observation, on the bare glaciers of Tibet). Chance that it helps: 56%. Tested 1 time.
* Black tarns such as those of Gosaikunda lie far from ice, but high up and between steep slopes. `(green < 0.07)*(plain > 15)*(elevation > 3800)` (own observation, after black tarns near Gosaikunda were lost). Chance that it helps: 56%. Tested 1 time.
* Far from ice and low down, a wet spot between slopes is a river. `(to_ice >= 6)*(plain > 13)*(elevation < 3800)` (own observation, after black tarns near Gosaikunda were lost). Chance that it helps: 55%. Tested 1 time.
* Water that was already there years ago is more likely a lake: two in five pond places held water in several years. `kept` ([Miles et al. 2017](https://doi.org/10.1017/jog.2016.120), read: full text). Chance that it helps: 55%. Tested 1 time.
* Bare blue ice looks like milky water on a few autumn days: bright, seldom wet, with ice all around. `ice_around*(green > 0.25)*(days_wet/days_seen < 0.2)` (own observation, on the plateau of Tibet). Chance that it helps: 52%. Tested 1 time.
* Below 3,500 m long thin water is a river. `(elevation < 3500)*(1 - min(compact, 1))` (own observation). Chance that it helps: 51%. Tested 1 time.
* Glacial lakes lie between slopes, river pools and marshes on wide plains. `min(plain, 25)` (own observation, on the plateau of Tibet). Chance that it helps: 50%. Tested 1 time.
* The farther from ice, the less likely that a wet spot is a lake that ice made. `to_ice` (own observation, on the plateau of Tibet). Chance that it helps: 48%. Tested 1 time.
* Lakes have a simple outline; shade between rocks and ice is ragged. `compact` (own idea). Chance that it helps: 48%. Tested 1 time.
* Marsh water is brown: hardly any blue compared with green, and no ice near. `log(blue/green)*(to_ice >= 6)` (own observation, on the plateau of Tibet). Chance that it helps: 46%. Tested 1 time.
* Shade moves with the seasons and water stays, so shade speaks only against a find that is seldom wet. `shade*(1 - min(days_wet/days_open, 1))` (own idea, after a lake below a high wall was wrongly doubted). Chance that it helps: 46%. Tested 1 time.
* In the mountains, blue against infrared shows lakes well, but also shade. `(blue - nir)/(blue + nir)` ([Huggel et al. 2002](https://doi.org/10.1139/t01-099), read: from memory, record checked). Chance that it helps: 43%. Tested 1 time.
* Meltwater ponds are common on gentle glacier tongues that lie under rubble, so water-like spots there are more often water. `on_rubble` ([Miles et al. 2017](https://doi.org/10.1017/jog.2016.120), read: full text). Chance that it helps: 42%. Tested 1 time.
* Ground that is often in shade is also wrongly called water more often. `shade` (geometry of the sun). Chance that it helps: 41%. Tested 1 time.
* Rock flour makes glacier lakes bright in red compared with infrared. `log(red/nir)` (physics of light). Chance that it helps: 38%. Tested 1 time.
* In a lake all parts are water on the same days. `uneven` (own idea). Chance that it helps: 28%. Tested 1 time.
* A group of water-like spots means ponds on a tongue, but shade on a mountain face. `on_rubble*log(1 + neighbours)` ([Steiner et al. 2019](https://doi.org/10.1017/jog.2019.40), read: full text). Chance that it helps: 24%. Tested 1 time.
* Not only the days without ice count: a lake that is hardly ever open deserves less trust. `days_wet/days_seen` (own idea). Chance that it helps: 23%. Tested 1 time.
* Steep ground to the south throws shade in autumn. `max(wall, 0)` (geometry of the sun). Chance that it helps: 21%. Tested 1 time.
* In shade only blue sky light is left, so a strong blue tint speaks for shade on snow. `log(blue/red)*ice_around` (physics of light). Chance that it helps: 21%. Tested 1 time.
* Shade is dark in all colours at once. `log(blue + green + red)` (physics of light). Chance that it helps: 20%. Tested 1 time.
* Small dark spots inside ice are gaps between ice blocks, not ponds. Seen by eye in the Everest icefalls. `ice_around*(km2 < 0.003)` (own observation). Chance that it helps: 20%. Tested 1 time.

## Where it is still wrong most often

* low valleys: 6 of 28 wrong
* very small finds: 26 of 338 wrong
* high faces: 10 of 207 wrong
* ponds on rubble-covered ice: 15 of 335 wrong
* black lakes: 6 of 136 wrong
* spots in ice and snow: 11 of 273 wrong
