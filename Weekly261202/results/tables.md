# Rebuilt tables (from rebuild_tables.py)

## Key results (counts of correct answers)

| arm | 4B, of 91 | 27B, of 91 | 4B, of 200 | 27B, of 200 |
|---|---|---|---|---|
| cloud alone | 82 | 82 | 184 | 184 |
| plan once | 48 (worse) | 74 (inconclusive) | 138 | 175 |
| check every step | 49 (worse) | 75 (inconclusive) | 139 | 175 |
| triggered log-prob | 46 | 76 | 137 | 177 |
| local alone, per-chunk vote | 35 | 56 | 107 | 139 |
| 27B alone, whole record in one call (Option A) | | not scored yet | | not scored yet |

The record-dependent set holds 91 of the 200 evaluation questions.

## Each arm against cloud alone (points, 95 percent patient cluster interval)

| worker | arm | on the 91 | verdict | only arm right | only cloud alone right | on the 200 | verdict |
|---|---|---|---|---|---|---|---|
| 4B | plan once | -37.4 (-47.7 to -26.5) | worse | 0 | 34 | -23.0 (-30.5 to -15.0) | worse |
| 4B | check every step | -36.3 (-46.0 to -25.6) | worse | 0 | 33 | -22.5 (-28.5 to -15.5) | worse |
| 4B | triggered log-prob | -39.6 (-50.6 to -28.3) | no verdict | 0 | 36 | -23.5 (-31.0 to -15.5) | no verdict |
| 4B | local alone, per-chunk vote | -51.6 (-62.8 to -42.1) | no verdict | 1 | 48 | -38.5 (-46.5 to -30.5) | no verdict |
| 27B | plan once | -8.8 (-14.1 to -4.2) | inconclusive | 0 | 8 | -4.5 (-8.0 to -1.5) | close |
| 27B | check every step | -7.7 (-12.9 to -3.2) | inconclusive | 0 | 7 | -4.5 (-7.5 to -1.5) | close |
| 27B | triggered log-prob | -6.6 (-11.8 to -2.2) | no verdict | 0 | 6 | -3.5 (-6.0 to -1.0) | no verdict |
| 27B | local alone, per-chunk vote | -28.6 (-39.8 to -17.5) | no verdict | 0 | 26 | -22.5 (-29.5 to -15.5) | no verdict |

## Check every step against plan once (the switch) and rescued against broken

| worker | set | difference (interval) | rescued | broken |
|---|---|---|---|---|
| 4B | 91 | +1.1 (-4.0 to 5.8) | 3 | 2 |
| 4B | 200 | +0.5 (-2.0 to 3.0) | 5 | 4 |
| 27B | 91 | +1.1 (-3.7 to 6.0) | 3 | 2 |
| 27B | 200 | +0.0 (-2.5 to 2.5) | 3 | 3 |

## Supervision over the same worker alone (plan once minus local alone)

| worker | on the 91 | on the 200 |
|---|---|---|
| 4B | +14.3 (-1.2 to 29.9) | +15.5 (5.5 to 26.0) |
| 27B | +19.8 (7.2 to 31.1) | +18.0 (11.0 to 25.0) |

## Cost and work (cloud dollars at list price; seconds of local worker time per question)

| worker | arm | set | arm dollars | cloud alone dollars | ratio | seconds per question | right with no worker finding |
|---|---|---|---|---|---|---|---|
| 4B | plan once | 91 | 0.2372 | 2.4254 | 0.098 | 228.6 | 5 |
| 4B | plan once | 200 | 0.4662 | 5.3284 | 0.087 | 226.1 | 32 |
| 4B | check every step | 91 | 0.6295 | 2.4254 | 0.260 | 323.9 | 5 |
| 4B | check every step | 200 | 1.2983 | 5.3284 | 0.244 | 314.2 | 29 |
| 4B | triggered log-prob | 91 | 0.2758 | 2.4254 | 0.114 | 235.1 | 5 |
| 4B | triggered log-prob | 200 | 0.5453 | 5.3284 | 0.102 | 232.1 | 32 |
| 27B | plan once | 91 | 0.2296 | 2.4254 | 0.095 | 507.6 | 0 |
| 27B | plan once | 200 | 0.4683 | 5.3284 | 0.088 | 495.2 | 4 |
| 27B | check every step | 91 | 0.5082 | 2.4254 | 0.209 | 586.6 | 0 |
| 27B | check every step | 200 | 1.0958 | 5.3284 | 0.206 | 560.1 | 3 |
| 27B | triggered log-prob | 91 | 0.3796 | 2.4254 | 0.157 | 546.1 | 0 |
| 27B | triggered log-prob | 200 | 0.7833 | 5.3284 | 0.147 | 519.2 | 5 |

## 27B alone against 4B alone (both per-chunk votes; descriptive)

| set | 27B alone | 4B alone | difference (interval) | only 27B right | only 4B right |
|---|---|---|---|---|---|
| 91 | 56 | 35 | +23.1 (12.2 to 35.4) | 26 | 5 |
| 200 | 139 | 107 | +16.0 (9.0 to 23.5) | 48 | 16 |
