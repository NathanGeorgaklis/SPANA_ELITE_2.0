# Ball path rule "off the grass AND still" v1 — measurement record

Design, settings and pass bar: `DESIGN.md` in this folder (written before building). Code: commit 061bfab.

## Protocol (written 2026-12-03 BEFORE any run)
Mac, checkout at 061bfab. Output `~/spana-ball-run/ops/<run>/`. Script `runs/off_pitch_static/run.sh` (Mac, not in git).
Per run and clip:
1. `spana.cli ball --tracks <existing player tracks>` on the run's saved ball detections -> `spana.ball` 1.4.0
   (config: `rule_on.config.yaml` untiled, `rule_on_tiled.config.yaml` tiled; the `ball` and `ball_grass` sections
   are those of the default / tiling config);
2. `spana.cli ball-path` twice on that one ball document: `config/default.yaml` (rule OFF) and
   `rule_on.config.yaml` (rule ON; `ball-path` reads the `ball_path` section only);
3. `tools.ball_score` on both, frozen labels (FRESH_02 / 05 / 07 v1, FRESH_08 v2, FRESH_03 v2).
Runs: v1 tiled (`~/spana-ball-run/tile`), v2a untiled (`~/spana-ball-run/v2a`), v2a tiled (`~/spana-ball-run/v2a/tile`),
v1 untiled (below). Saved paths compared for bar item 3: `tile/`, `v2a/`, `v2a/tile/`, and for v1 untiled `v5/`
(FRESH_02 / 05 / 07 / 08) and `unseen/` (FRESH_03).

DEVIATION from "ball detections reused", for v1 untiled only, stated before running: the saved v1 untiled ball
detections were written before config 2.22.0 and lack the three tile keys, so `spana.cli ball` refuses them (as
INTERFACES says). They are NOT edited. The five clips are detected again with the same model record
(`models/rfdetr_v1.json`), backend local, torch / mps, `config/default.yaml`. If the rule-off path of this run
differs from the saved path, that is reported as a difference of the re-detection, and bar item 3 is then read on
the other three runs; bar items 1 and 2 compare rule on with rule off inside the same run in every case.

How the bar is read:
1. FRESH_08, v1 tiled and v2a tiled: the background object's stretch is `off_pitch_static` and its wrong SEEN are gone.
2. Per run and clip: every frame scored HIT with the rule off is scored HIT with the rule on (zero lost).
3. Rule off: `frames` and `gaps` equal those of the saved 1.0.0 path.
Also reported, not part of the bar: every `off_pitch_static` stretch of every run with its class by the labels
(REAL / FALSE / MIXED / UNLABELLED), and coverage / wrong SEEN with the rule on.

## Result (measured 2026-12-03 on the Mac, checkout 061bfab; frozen labels; 1175 scored frames per run)
Outputs `~/spana-ball-run/ops/<run>/` (`<clip>.ball.json` 1.4.0, `path_off.json`, `path_on.json`, `score_off.json`,
`score_on.json`); log `runs/off_pitch_static/run.log`; comparison `runs/off_pitch_static/analyse.py` (Mac, not in git).

| run | wrong SEEN, rule off -> on (clips 02 / 05 / 07 / 08 / 03) | correct SEEN lost | pooled coverage off = on | rule off = saved path |
|---|---|---|---|---|
| v1 untiled | 0 / 0 / 0 / 0 / 1 -> same | 0 | 0.687 | yes, all 5 |
| v1 tiled | 42 / 0 / 0 / 17 / 1 -> 42 / 0 / 0 / **0** / 1 | 0 | 0.706 | yes, all 5 |
| v2a untiled | 0 / 0 / 0 / 10 / 3 -> same | 0 | 0.723 | yes, all 5 |
| v2a tiled | 0 / 0 / 0 / 18 / 2 -> 0 / 0 / 0 / **0** / 2 | 0 | 0.764 | yes, all 5 |

PASS BAR 1-3: MET (a regression result on the design clips, not independent evidence).
1. Both FRESH_08 background objects are `off_pitch_static` and their wrong SEEN are gone: v1 tiled frames 313-331
   (17 sightings, 0 on the grass, extent 0.156 diameters; 17 wrong -> 0), v2a tiled frames 287-320 (18 sightings,
   0 on the grass, extent 0.063; 18 wrong -> 0).
2. Correct SEEN lost: 0 in every run and clip (HIT frames identical with the rule on and off; none gained either).
3. Rule off: frames and gaps equal the saved 1.0.0 paths in all 20 run x clip pairs. This includes v1 untiled: the
   re-detection (deviation above) reproduced the saved paths exactly, so the deviation changed nothing.
Only these two stretches were removed in the 20 pairs. No other stretch was touched.

What kept the real ball (FRESH_08, ball in the air): v2a untiled frames 128-153 (18 sightings, 0 on the grass, extent
24.7 diameters, 18 labelled hits) and v2a tiled frames 128-156 (22 sightings, 0 on the grass, extent 26.1, 22 hits).
A plain "off the grass" rule would have removed both. The margin on these clips: removed 0.063 and 0.156, kept
24.7 and 26.1, threshold 1.0 (not fitted, not moved).

Not covered, as designed, and still there with the rule on:
- FRESH_02 v1 tiled, 42 wrong SEEN: six false stretches, ALL sightings on the grass, extent 0.25-0.81 diameters
  (still objects on the grass: the parked movement rule's ground, not this rule's);
- FRESH_08 v2a untiled, 10 wrong SEEN at a player's foot: on the grass, extent 7.6;
- FRESH_07 v2a tiled: a false confident stretch (frames 55-84, on the grass, extent 2.4; 4 labelled wrong
  sightings, 0 wrong SEEN in the score);
- FRESH_03: 1-3 wrong SEEN inside long real stretches (MIXED).
Observation only, nothing built or tuned from it: the FRESH_02 objects would need a stillness rule that also
holds ON the grass, where a real ball at rest (free kick, corner) looks the same.

Checks F / G / H of the v2a record are not re-read from this: the rule is OFF in config/default.yaml, and with it on
v2a untiled still has 13 wrong SEEN. v2a stays not adopted, tiling stays off.

## Still open
The unseen clip (FRESH_09 or FRESH_10, labelled by Nathan): no correct SEEN lost with the rule on. Only then is
`ball_path.off_pitch_static` switched on in config/default.yaml (a decision row of its own).
