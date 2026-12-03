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

## Unseen clip FRESH_09 — protocol (written 2026-12-03 BEFORE any detector or tracker ran on the clip)
Clip `FRESH_09_G3_2705_attack_box_keeper_action` (DEV, Game 3; video sha256 1416b2fd...cfe9; 391 frames, 30 fps).
Labels: pack `~/spana-ball-run/pack_F09` (every frame, raw pictures only), labelled by Nathan, frozen as v1 on the
Mac with `tools.freeze_ball_labels --pack --record --video` before any inference on the clip: 391 frames, VISIBLE
265, OUT 125, HIDDEN 1, UNSURE 0; record sha256 4bc3754c093df6553891f52cc8769833061c3be8eb4d87ae79bb1384fa10d39e.
Runs, same four as on the design clips, output `~/spana-ball-run/ops_f09/<run>/`, script
`runs/off_pitch_static/run_f09.sh` (Mac):
- v1 untiled: `detect --backend local` (models/rfdetr_v1.json, torch / mps, config/default.yaml, person view +
  `--ball-out`), `track` (player tracks, used by every run's `ball --tracks`), `ball`, `ball-path` off / on;
- v1 tiled, v2a untiled, v2a tiled: `detect --ball-out` with the run's config and model record, `ball`,
  `ball-path` off / on. Configs as in the protocol above. One setting, nothing changed after seeing a result.
BAR (from DESIGN.md): with the rule on, no frame scored HIT with the rule off is lost, in any of the four runs.
Reported with it: wrong SEEN off / on, every removed stretch with its class by the labels, coverage.
What this spends: FRESH_09 is no longer an unseen clip afterwards, for this rule or for any later detector or
ball rule; FRESH_10 is the one unused clip left. v2a's numbers on FRESH_09 are what check I of the 2026-11-24
rule would read; they are reported, and v2a stays not adopted whatever they are (it failed check A).
If the rule removes nothing on this clip, the bar is met trivially and that is said: it then shows only that
the rule does no harm here, not that it helps.

## Unseen clip FRESH_09 — result (measured 2026-12-03 on the Mac, checkout 061bfab, labels v1 as frozen)
Outputs `~/spana-ball-run/ops_f09/<run>/`; log `runs/off_pitch_static/run_f09.log` (the script was restarted once
after the first run: the shell that started it was closed; finished files were kept, nothing was re-made).
265 labelled VISIBLE frames, 391 scored.

| run | correct SEEN, rule off = on | correct SEEN lost | wrong SEEN, rule off = on | coverage | stretches removed |
|---|---|---|---|---|---|
| v1 untiled | 98 | 0 | 107 | 0.370 | none |
| v1 tiled | 41 | 0 | 185 | 0.155 | none |
| v2a untiled | 139 | 0 | 18 | 0.525 | none |
| v2a tiled | 113 | 0 | 122 | 0.426 | none |

BAR: MET, TRIVIALLY. No correct SEEN is lost in any run, because the rule removes NOTHING on this clip: no confident
stretch here is off the grass and still. As written in the protocol, this shows only that the rule does no harm on
FRESH_09, not that it helps. Its evidence of helping is still only FRESH_08 (design clip, tiled runs). In the default
configuration (detector v1, untiled) the rule has changed no answer on any of the six labelled clips.
The real ball in the air at the start of the clip (v2a, frames 4-40: 2 of 20 / 26 sightings on the grass, extent 56-57
diameters) is kept.

### What FRESH_09 shows instead (not this rule's ground)
The ball path is badly wrong on this clip, in every run, for a reason this rule does not address: a SPARE BALL lying
still ON THE GRASS beside the goal, behind the goal line (picture `runs/off_pitch_static/F09_v1_untiled_wrong.jpg`
on the Mac; about x 220-350, y 460-480). The match ball is out of the picture on frames 67-191.
- v1 untiled: 107 wrong of 205 answers. The spare ball is the answer on frames 63-195 (77 sightings, all on the
  grass) and 256-308 (32 sightings), 109 wrong sightings in all; the match ball is answered on 193-241 and 323-380.
- v1 tiled: 185 wrong: the spare ball is one stretch over frames 63-322 (243 sightings) and again 364-390.
- v2a untiled: 18 wrong: the spare ball only on 268-294 (21 sightings, extent 0.55).
- v2a tiled: 122 wrong: the spare ball on 71-208 (83 sightings), and a MIXED stretch 193-321 (42 hits, 72 wrong).
Extent of the spare-ball stretches: 0.39, 0.55, 1.02, 6.4, 7.2, 10.5 diameters. The larger values belong to the long
stretches while the camera pans; whether that is drift of the camera estimate or the hypothesis taking other
objects in was NOT examined. So a stillness test alone, as built here, would not have caught them all even on
the grass.
Against the ball bar of 2026-11-23 (95 % upper bound on wrong SEEN <= 2 % on unseen clips): detector v1 untiled, the
adopted configuration, has 107 wrong of 205 answers on FRESH_09: far outside it. v2a untiled: 18 of 157; what
check I of the 2026-11-24 rule would read, also outside it. v2a stays not adopted, tiling stays off.
FRESH_09 is no longer an unseen clip. FRESH_10 is the one unused clip left.

## Still open
- Nathan: whether `ball_path.off_pitch_static` is switched on in config/default.yaml (a decision row of its own).
- The spare ball on the grass (parked movement rule, DECISIONS 2026-11-29) is now the largest known ball error.
- FRESH_09 labels v1 are frozen on the Mac only (`data/ball_labels/FRESH_09_G3_2705_attack_box_keeper_action/v1`,
  record sha256 above); not in git yet.
