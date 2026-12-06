# Ball path on unseen footage of DEV Game 2 — six new clips and a full half

Asked by Nathan 2026-12-04 ("Start step 4 and then step 2"), with his choices: six 13-second clips from Game 2,
the second half of Game 2 at 30 frames a second, 12 labelled windows of 5 s drawn at random before the run.
Why: the ball bar (2026-11-23: 95 % upper bound on wrong SEEN <= 2 %, unseen clips only, pooled) has never been
shown; all ten FRESH clips are used; nothing longer than 3 minutes has been run.

Configuration measured, both parts, unchanged throughout: main at b97f5fc + this branch (tools only),
`config/default.yaml` (schema 2.24.0: detector v1 `models/rfdetr_v1.json`, local backend torch / mps, tiling OFF,
`off_pitch_static` OFF, `spare_ball` ON), `detect --ball-out` -> `track` -> `ball --tracks` -> `ball-path` ->
`tools.ball_score`. No setting is changed between writing this and the result.

Source: `DEV_G2_NWS_SPIRIT_SD_RAIDERS_full_copy2.mp4` on the Mac (1920x1080, 60 fps, AV1, 7181.7 s). Stream times
below are seconds in that file. Read from the broadcast clock on contact sheets: first half kick-off ~91 s, first
half ends ~3090 s, second half kick-off ~4035 s (clock 50:45 at 4380 s, 90:00 at ~6735 s), the file ends at
7181.7 s with play still on (clock 90:00 + 7:03 at 7160 s).

## Part A — six new clips (protocol written 2026-12-04 BEFORE any clip is cut)

How they were picked: by the assistant from contact sheets only (`runs/ball_demo/sheets.py` on the Mac: raw frames,
320 px thumbnails, one every 5 s over 90-2700 s, then one every 1-2 s around candidates). No detector, tracker or
ball pass has been run on any of this footage (the only Game 2 spans ever run are FRESH_03 2712-2725, the demo
2730-2910, FRESH_04 / 05 / 06 at 5108 / 5705 / 6300 and the UT_G2 player clips at 1140 / 1440 / 2280). Aim, as
Nathan chose: restarts, which the ten FRESH clips barely cover. All six are in the first half, so none overlaps
part B. They are CHOSEN, not random: they say how the path does on these situations, not how often they occur.

| clip | stream s | what the contact sheet shows |
|---|---|---|
| FRESH_11_G2_0195_goal_kick | 195-208 | ball placed in the goal area, keeper's goal kick (~205), long ball |
| FRESH_12_G2_0247_free_kick_delivery | 247-260 | wide free kick waiting, delivery (~255), crowded goalmouth |
| FRESH_13_G2_0526_throw_in | 526-539 | ball out, player holds it over his head on the line, throw (~537), play |
| FRESH_14_G2_1497_corner_flag_view | 1497-1510 | corner seen from behind the stand, delivery (~1503), goalmouth |
| FRESH_15_G2_2062_corner_crowded_goalmouth | 2062-2075 | corner, crowded goalmouth, clearance, on-screen graphic |
| FRESH_16_G2_2248_free_kick_restart | 2248-2261 | free kick taken among a crowd of players, play goes wide |

Cut: `ffmpeg -ss <start> -i SOURCE -t 13 -an -vf fps=30 -c:v libx264 -crf 12 -preset medium -pix_fmt yuv420p`
(30 fps like the ten FRESH clips; a re-encode, since the source is 60 fps). Label packs: `tools.label_pack --kind
ball --step-s 0.01` (every frame, ~390 per clip). Nathan labels; `tools.freeze_ball_labels`; the frozen labels go
into git BEFORE any inference on a clip. Then per clip the pipeline above (stride 1) and `tools.ball_score`.

## Part B — second half of Game 2 (protocol written 2026-12-04 BEFORE cutting, drawing or running)

Footage: the source from 4030 s to its end, cut without re-encoding into consecutive files:
`ffmpeg -ss 4030 -i SOURCE -an -c copy -f segment -segment_time 790 -reset_timestamps 1 G2H2_S%d.mp4`
(expected: four files of ~13 minutes; cuts fall on keyframes). Each file is run on its own, whole, with
`detect --stride 2` (every second frame = 30 a second). Why separate files and not one run: the Mac has 8 GB and
`detect` cannot resume; a failure then costs one file, not the day. Cost, stated: the ball and player trackers
start fresh at each seam (three seams). This is the first run of this length; the task allows it (CLAUDE.md: no
full-match runs unless the task says so — Nathan asked for this one).

Labelled windows: 3 per file, 12 in all (if ffmpeg makes another number of files, this is amended before the
draw), each 300 source frames = 5 s = 150 labelled frames on the run's own frame grid, 1800 frames in all. Drawn by
`draw_windows.py` in this folder, seed 20261204, before the run starts: uniform over the file, a draw thrown away
only when it overlaps a kept window or footage already used (stream 5103-5126, 5700-5723, 6295-6318: FRESH_04 / 05
/ 06 with 5 s either side). Stoppages, replays or graphics that a window lands on are kept: that is what a half
contains. The draw is recorded below before the run. Packs: `tools.label_pack --kind ball --step-s 0.03 --window
...` on each file (raw frames only). Nathan labels each pack; frozen; in git.
Order: the run starts as soon as the windows are drawn and recorded (it takes about half a day); it is not held
for the labels. DECISIONS 2026-11-08 asks that labels are frozen before inference is SCORED against them: until
all four packs are frozen nothing of the run is scored, rendered or shown, and no answer position is read; only the
progress log and the unlabelled summary counts below.

## How the results are read (written 2026-12-04 before any result)

1. Per clip / per file and pooled, from `tools.ball_score`: labelled frames by state, SEEN answers, coverage
   (correct SEEN / VISIBLE), wrong SEEN by kind, the exact one-sided 95 % upper bound, every wrong frame.
2. THE BAR. Deciding pool = every unseen frame measured in the adopted configuration since its last change:
   FRESH_10 (already measured: 56 answers, 1 wrong), the six clips of part A and the twelve windows of part B.
   Bound <= 2 % = bar met; otherwise not met. Nothing is dropped from the pool after seeing results.
3. Also reported, not deciding: the twelve windows alone (random, so the only number that speaks for a whole
   half), and the six clips alone (chosen hard moments).
4. Whole half, unlabelled, per file and overall: share of frames SEEN, gaps per minute, gap lengths (median, p90,
   longest), gaps by kind, `spare_ball` / `off_pitch_static` stretches, processing speed. These say how often the
   path answers and for how long it goes quiet; they say NOTHING about whether answers are right.
5. Limits, stated now: frames inside one clip or window are not independent, so the bound is narrower than the
   real uncertainty; one match, one venue, one broadcast; Game 2 was used in design (FRESH_03 / 04 / 05 / 06), the
   same match but other minutes. If any result here leads to a rule or setting change, these clips and windows
   become design material and stop counting as unseen.

## Cuts and draw, as made (2026-12-04 UTC, on the Mac; BEFORE any run)

Cut script `runs/unseen_g2/cut.sh` (Mac, not in git); files under `~/spana-ball-run/unseen_g2/`. No deviation
from the protocol. Six clips, each 1920x1080, 30 fps, 390 frames:

| clip | sha256 |
|---|---|
| FRESH_11_G2_0195_goal_kick | 3086df25bdc8abad5c746bd83a4f72d53e47b3c3cc06167d88d1939d4a036c02 |
| FRESH_12_G2_0247_free_kick_delivery | b45d31db8ad50a92710d30fb5fc8513c247113a26348bf5c05b09005c5e811da |
| FRESH_13_G2_0526_throw_in | 6a5ea19bc791e919872a83ff8cdc3973e20e1ea32c11ad8c42ff644333ea83c2 |
| FRESH_14_G2_1497_corner_flag_view | 4bb48bf485f2b18c2927779d1c0a008e2666ad6edc5a4c688be17f9e41779ee1 |
| FRESH_15_G2_2062_corner_crowded_goalmouth | 6ed414148115ec407eb22cbf4c58230484a28610210ecfee94799cecee12eba1 |
| FRESH_16_G2_2248_free_kick_restart | f72d950e0c77f53a6f1cda985ff85ee6f788ee152472d03401acf98cc9559e69 |

Second half: ffmpeg made four files as expected (60 fps, stream copy). Stream start of each = source duration
(7181.703 s) minus the durations of the files from there to the end.

| file | frames | duration s | starts at stream s | sha256 | windows drawn (file frames, STOP excluded) | stream s |
|---|---|---|---|---|---|---|
| G2H2_S0 | 47462 | 791.03 | 4029.62 | cdd03ff80b3b90b5fffc5606d30335d9a7ec3aa437e84a8bafe251bfd4a153fa | 512:812, 23112:23412, 32128:32428 | 4038, 4415, 4565 |
| G2H2_S1 | 47640 | 794.00 | 4820.65 | 0d2d4c95256927d3ab6fd65b7bb67324744f4c96348858face9d8d5838195359 | 5428:5728, 11296:11596, 13376:13676 | 4911, 5009, 5044 |
| G2H2_S2 | 47280 | 788.00 | 5614.65 | 742dfb2c6ac5eeb37e8bf94dea45e4e2be3dae7c90469a2b9896bffa744fb338 | 6560:6860, 34600:34900, 36716:37016 | 5724, 6191, 6227 |
| G2H2_S3 | 46743 | 779.05 | 6402.65 | b4f98a2f69c752c30c1cc6b13549dc5967cf23dbc60af7e9aac074236c004f58 | 11526:11826, 13350:13650, 24382:24682 | 6595, 6625, 6809 |

Draw: `draw_windows.py --seed 20261204 --per-segment 3 --window-frames 300 --stride 2 --segment
G2H2_S0:47462:4029.62:60 --segment G2H2_S1:47640:4820.65:60 --segment G2H2_S2:47280:5614.65:60 --segment
G2H2_S3:46743:6402.65:60 --exclude 5103:5126 --exclude 5700:5723 --exclude 6295:6318`; output `windows.json` in
this folder; no draw was thrown away. The draw is as it fell: nobody looked at the windows before recording it
(the first, 4038 s, is three seconds after the second-half kick-off; the S2 window at 5724 s starts one second
after the excluded FRESH_05 span).

## Amendment 1 (2026-12-05, BEFORE any inference on a clip is scored and before any result exists)

Nathan, while labelling (FRESH_11 / 12 / 13 exported by hand), told why test labels should not come from a model:
"just create the pre-draw boxes for Fresh 15 and Fresh 16 labels please". Done as asked, and recorded as a
deviation from part A ("labels frozen BEFORE any inference on a clip") for these two clips only:
- Pre-drawn boxes: detector v2a with tiling (`models/rfdetr_v2a.json`, `records/ball_spare_ball_v1_2026-12-03/
  rule_on_tiled.config.yaml`; `detect --ball-out` only, no tracker, no ball pass, no path). Chosen because it is NOT
  the configuration under test (v1, untiled) and finds the most balls; it is still the same model family trained
  on mostly the same data, so its mistakes are not independent of v1's. Per frame the highest-scoring ball box
  becomes a VISIBLE answer in a labeller progress file; a frame with no ball box is left unanswered. Nathan checks
  and corrects every frame, exports, and the export is frozen as v1 like the others.
- How these two clips are read: their labels are MODEL-ASSISTED. A person tends to accept a box that is roughly
  right, so wrong answers on them can be under-counted. The deciding pool of "How the results are read", item 2,
  is therefore the hand-labelled material only: FRESH_10, FRESH_11 / 12 / 13 / 14 and the twelve windows.
  FRESH_15 / 16 are scored and reported separately, marked model-assisted, and the pooled number with them is
  given next to the deciding one. (Assistant's reading, set before any result; Nathan may change it before results.)
- Everything else in the protocol stands. FRESH_14 and the twelve windows are labelled by hand from raw frames.
The half run finished on the Mac 2026-12-05 21:31 (all four files, no failure); nothing of it has been read
beyond the log lines.

## Amendment 1 WITHDRAWN (2026-12-05, minutes later; Nathan: "disregard")

No pre-drawn boxes were made. The detector had been started on FRESH_15 and was stopped before it wrote
anything: no detections file, no progress file, nothing read, FRESH_16 not started. The original protocol stands
unchanged: all six clips are labelled by hand from raw frames, and the deciding pool is FRESH_10, the six clips
and the twelve windows.

## Amendment 2 (2026-12-06 Mac time, BEFORE anything of the half run is read or scored and before any result)

Nathan, after the four window packs were built: "pre-draw the labels for the new packs you just built". Done as
asked, for the four window packs (G2H2_S0 ... S3) only; the six clips stay hand-labelled from raw frames.
- Source of the boxes: detector v2a with tiling (`models/rfdetr_v2a.json`, `records/ball_spare_ball_v1_2026-12-03/
  rule_on_tiled.config.yaml`), `detect --ball-out --stride 2` on the twelve windows only. Detector only: no tracker,
  no ball pass, no path. NOT the half run's own output and not the configuration under test (v1, untiled); still
  the same model family on mostly the same data, so its mistakes are not independent of v1's.
- Per frame the highest-scoring ball box becomes a VISIBLE answer in a labeller progress file marked
  MODEL-ASSISTED in its version notes (the mark is carried into the frozen record); a frame with no ball box is
  left unanswered. Nathan checks and corrects every frame, exports, and the export is frozen as v1.
- The saved pre-drawn file is kept, so after freezing it is reported how many pre-drawn answers Nathan kept
  unchanged, moved, or replaced by HIDDEN / OUT, and how many empty frames he filled.
- Consequence for reading the results (assistant's reading, set before any result; Nathan may change it before
  results): a person tends to accept a box that is roughly right, so wrong answers on the windows can be
  under-counted. The bar of item 2 is DECIDED on the hand-labelled material only: FRESH_10 and the six clips.
  The twelve windows are scored and reported as a MODEL-ASSISTED estimate for a whole half, and the pooled
  number with them is given next to the deciding one. Stated plainly: there is then no hand-labelled random
  sample of the half; the deciding material is chosen clips only.
- The rest of the protocol stands: nothing of the half run is read, scored, rendered or shown before the four
  window records are frozen.

## Labels as frozen (2026-12-05 UTC, on the Mac; Mac commit f6b450b, merged into this branch)

Six clips, by hand from raw frames, every frame, frozen BEFORE any inference on them:

| clip | frames | VISIBLE | HIDDEN | OUT | UNSURE | record sha256 |
|---|---|---|---|---|---|---|
| FRESH_11_G2_0195_goal_kick | 390 | 335 | 4 | 51 | 0 | 1a51456024b232ecfbb8bc4832c484817b424b8a28989947fd9c9b1d1be8ed3c |
| FRESH_12_G2_0247_free_kick_delivery | 390 | 339 | 0 | 51 | 0 | ee6a964ae9378f21195e6593ec905ac4fae919c4e47bc6b903e4322c51eae629 |
| FRESH_13_G2_0526_throw_in | 390 | 320 | 3 | 1 | 66 | 5eb88f59d273d274038890254827718c2b0ad14573ff2a327a5b118e86595be5 |
| FRESH_14_G2_1497_corner_flag_view | 390 | 383 | 7 | 0 | 0 | 3d0b8521455956d6e1aa20301e296db8736ddc065ce6672eb4dc30cf1687d6aa |
| FRESH_15_G2_2062_corner_crowded_goalmouth | 390 | 291 | 23 | 76 | 0 | 7a985a896340533fc696de389371e322668c4fb07910d6a8894cab6aef095fa3 |
| FRESH_16_G2_2248_free_kick_restart | 390 | 129 | 96 | 165 | 0 | 7c7ddda01b3c30bd05a240f84612f31845a4b1b53458e9d9bffc720432e66b10 |

No other ball boxed on any clip. FRESH_13 has 66 UNSURE frames (not scored). FRESH_15 / 16 were labelled by hand
(amendment 1 was withdrawn before any box was made).

Window packs, MODEL-ASSISTED (amendment 2), frozen before anything of the half run is read. Pre-drawn files:
`~/spana-ball-run/unseen_g2/prelabel/<file>_PREDRAWN_ball_progress.json` (kept). What Nathan did with the
pre-drawn answers (`runs/unseen_g2/prelabel_diff.py`, Mac; "moved" = any box edge changed by 0.5 px or more):

| pack | frames | VISIBLE / HIDDEN / OUT | pre-drawn | kept as drawn | moved | changed to HIDDEN | changed to OUT | empty frames -> VISIBLE / HIDDEN / OUT | record sha256 |
|---|---|---|---|---|---|---|---|---|---|
| G2H2_S0 | 450 | 306 / 10 / 134 | 325 | 263 | 25 | 7 | 30 | 18 / 3 / 104 | f112371f8b4299d538ba507f701ac71d2b9156e0671bc5474e9e51eeb5e4678e |
| G2H2_S1 | 450 | 432 / 16 / 2 | 434 | 424 | 3 | 6 | 1 | 5 / 10 / 1 | 10302f7b843ac102a80abad5dcf964fc5cc16f52b42fa0adf08361b31fbee32f |

Read: on S0 Nathan changed 62 of 325 pre-drawn answers (19 %; the largest moves are 660-1250 px, i.e. the box was
on another object), on S1 10 of 434 (2 %). Both packs were loaded at 09:22 Mac time and exported at 09:33 and
09:35: about 13 minutes for 900 frames. G2H2_S2 / S3 are pre-drawn (421 and 430 of 450 frames) and not labelled yet.

G2H2_S2 / S3 frozen 2026-12-05 UTC (Mac commit 994a72b), before anything of the half run was read:

| pack | frames | VISIBLE / HIDDEN / OUT | pre-drawn | kept as drawn | moved | changed to HIDDEN | changed to OUT | empty frames -> VISIBLE / HIDDEN / OUT | record sha256 |
|---|---|---|---|---|---|---|---|---|---|
| G2H2_S2 | 450 | 420 / 30 / 0 | 421 | 364 | 43 | 14 | 0 | 13 / 16 / 0 | 123c993c01265a2deb2cdf2ffc5c6b6ed20a7f74eece7930a801b3a78fa6e848 |
| G2H2_S3 | 450 | 440 / 10 / 0 | 430 | 418 | 9 | 3 | 0 | 13 / 7 / 0 | 5c7cca16c00bc01f6e1e3a6376d065ba210ab9a0d37d16e3d231a2a07818a1b8 |

Over the four packs Nathan changed 141 of 1610 pre-drawn answers (8.8 %) and answered all 190 empty frames.

## RESULT (measured 2026-12-05 UTC on the Mac; code 05a55f3 = main b97f5fc for the pipeline; `config/default.yaml`)

Protocol followed; deviations are amendment 2 (window labels model-assisted) only. Scripts on the Mac, not in
git: `runs/unseen_g2/{run_half.sh, run_clips.sh, freeze.sh, analyse.py}`; scores `~/spana-ball-run/unseen_g2/
clips_run/score_clips.json` and `half2/score_windows.json`.

THE BAR IS NOT MET. Deciding pool (hand-labelled: FRESH_10 + the six clips): 38 wrong of 1197 SEEN answers
= 3.2 %, 95 % upper bound 4.1 % (bar: <= 2 %).

| material | scored frames | SEEN answers | wrong | upper bound | coverage (correct SEEN / VISIBLE) |
|---|---|---|---|---|---|
| FRESH_11 goal kick | 390 | 316 | 0 | 0.9 % | 0.943 |
| FRESH_12 free-kick delivery | 390 | 297 | 1 | 1.6 % | 0.873 |
| FRESH_13 throw-in | 324 (66 UNSURE) | 94 | 24 | 34.0 % | 0.219 |
| FRESH_14 corner, flag view | 390 | 192 | 11 | 9.3 % | 0.473 |
| FRESH_15 corner, crowded goalmouth | 390 | 180 | 0 | 1.7 % | 0.619 |
| FRESH_16 free-kick restart | 390 | 62 | 1 | 7.4 % | 0.473 |
| six clips pooled | 2274 | 1141 | 37 | 4.2 % | 0.614 |
| G2H2_S0 windows (model-assisted) | 450 | 278 | 29 | 14.0 % | 0.814 |
| G2H2_S1 windows (model-assisted) | 450 | 413 | 0 | 0.7 % | 0.956 |
| G2H2_S2 windows (model-assisted) | 450 | 331 | 38 | 14.8 % | 0.698 |
| G2H2_S3 windows (model-assisted) | 450 | 393 | 3 | 2.0 % | 0.886 |
| twelve windows pooled (model-assisted) | 1800 | 1415 | 70 | 6.0 % | 0.842 |
| everything incl. FRESH_10 | | 2612 | 108 | 4.8 % | |

The wrong answers come in runs, not as scattered frames (frame numbers of the clip / file):
- FRESH_13 frames 67-90: 24 answers ~350-400 px from the labelled ball.
- FRESH_14 frames 170-179: 10 answers 300-650 px away; one near miss at 291.
- G2H2_S0 frames 744-810 (window at stream 4038 s, just after the second-half kick-off): 24 answers where Nathan
  says no match ball is in the picture (WRONG_PHANTOM), 4 answers ~1200 px from the labelled ball at 740-768.
- G2H2_S2 frames 6678-6740 (window at stream 5724 s): 30 answers 700-950 px from the labelled ball; 6790-6798:
  8 answers where the label says HIDDEN.
- Single frames: FRESH_12 117, FRESH_16 5, G2H2_S0 32298, G2H2_S3 13374 (within 50 px: near misses of the
  10.8 px radius) and G2H2_S3 11544-11546 (550-650 px).
So four episodes carry 100 of the 108 wrong answers. They have NOT been examined (no frame looked at): what
object the path followed there is not known. On both S0 and S2 the wrong runs lie where Nathan moved or removed
pre-drawn boxes, i.e. the model-assisted labels disagreed with the detector there, they did not hide the error.

Whole half, unlabelled (says nothing about correctness): 94,563 analysed frames (3,152 s), SEEN on 58,905 = 62.3 %
(per file 59.7 / 63.0 / 70.5 / 55.9 %). 2,498 quiet spells (~48 a minute), median 0.07 s (two frames), p90 1.1 s;
42 longer than 5 s (438 s together, 14 % of the half), 15 longer than 10 s, longest 33 s. `spare_ball` stretches
10, `off_pitch_static` 0. Speed: detection 2.57 analysed frames a second (2 h 34 min per 13-minute file), the
whole half 12 h 48 min on the Mac, no failure.

Limits as written in the protocol; in addition the errors are clustered, so the per-frame bound understates the
uncertainty in both directions: four episodes decide the number. All of this material is now used: any rule
change made from it turns it into design material.

## Diagnosis of the four episodes (2026-12-06 Mac time; Nathan: "yes, examine the four episodes")

From here on the six clips and twelve windows are DESIGN material, no longer unseen. Method: sheets of chosen
frames with the label (green) and the path's answer (red) plus 2x crops, and the stretch evidence of the path
(`runs/unseen_g2/episode.py`, Mac; sheets `~/spana-ball-run/unseen_g2/episodes/e1..e4*.jpg`). No rerun.

All four are the same failure: a STILL object that is not the match ball, kept as the answer ONLY by the player
guard of the spare-ball rule (`spare_min_player_gap_d` 10.0: a still, never-moved stretch is kept when a person is
within 10 ball diameters on any one sighting). In every case the stretch is still (`move_d` far under 1.5) and
not linked to movement; without the guard the rule would have removed it.

| episode | wrong | what the path followed | stretch | move_d | nearest person over the stretch (d) | typical distance to a person |
|---|---|---|---|---|---|---|
| FRESH_13 67-90 | 24 | a spare ball lying at the bottom edge of the picture, beside a spectator | S000001, frames 5-314 | 0.28 | 0.0 | ~45 px = 1.2 d throughout |
| FRESH_14 170-179 | 10 | a yellow ball lying behind the fence beyond the corner | S000002, 0-179 | 0.19 | 1.1 | 100-280 px = 4-12 d |
| G2H2_S0 740-810 | 28 | a small white object on the grass at the foot of the goalpost | S000002, 740-858 | 0.95 | 7.8 | 150-200 px = 12-16 d |
| G2H2_S2 6678-6802 | 38 | the same kind of white object at the foot of the goalpost | S000111, 6678-6802 | 0.34 | 8.1 | 140-300 px = 9-19 d |

Further facts:
- FRESH_13, G2H2_S0 and G2H2_S2: while the still object is answered, the real ball is tracked too and MOVES
  (a confident stretch with `moved` true overlaps the still one: S000005, S000005, S000114). Where both are
  confident the path says CONFLICT (no answer), so the still object also costs coverage (FRESH_13: 224 frames).
- FRESH_14: the real ball is also lying still (at the corner flag, S000001, nearest person 2.3 d) while the
  spare ball is answered; the two still stretches conflict until the corner is taken, then the spare ball is the
  only confident stretch for ten frames.
- Nathan's labels were right in all four, including the 24 OUT frames of G2H2_S0 (the match ball had left the
  picture; the path answered the object at the post).
- FRESH_13: the first 66 frames are UNSURE in the labels (not scored); the path answers the spare ball there too.
- The eight remaining wrong answers: five within 50 px of the label (near misses of the 10.8 px radius), three
  on G2H2_S3 11544-11546 550-650 px away (not examined).
What this means: the guard was added so a real dead ball at a player's feet is kept (FRESH_10). As built it
keeps ANY still object that a person comes within 10 diameters of once, and spectators, ball kids and a
goalkeeper near his post all count. Options, not decided, not built:
(1) a still, never-moved stretch that overlaps in time a confident stretch that moved is a spare ball whatever
    the guard says (would cover FRESH_13, S0, S2; not FRESH_14);
(2) a tighter guard: near a person on most sightings and much closer than 10 d (would cover FRESH_14, S0, S2;
    not FRESH_13, where a spectator stands over the ball);
(3) both. Either must still keep FRESH_10's real ball, and is a change made FROM this material, so it needs
    new unseen footage to count.

## Evidence gathered before designing "option 3" (2026-12-06; Nathan: "build option 3") — STOPPED on part 2

Before writing any design: every confident, still, never-moved stretch that the guard keeps today, on all 13
labelled clips and the four half files, adopted configuration, with its class by the labels and its distance to
people over the stretch (`runs/unseen_g2/explore_guard.py`, Mac; saved runs, nothing rerun). Distances in ball
diameters; "med" = median over the stretch's sightings.

| stretch | class | correct / wrong sightings | nearest person: min / med | overlaps a moved confident stretch |
|---|---|---|---|---|
| FRESH_12 S000001 (free kick waiting, 9 s) | REAL | 269 / 1 | 0.0 / 9.0 | no |
| FRESH_14 S000001 (ball at the corner flag) | REAL | 169 / 0 | 2.0 / 7.2 | no |
| FRESH_15 S000001 (corner waiting) | REAL | 84 / 0 | 0.0 / 5.5 | no |
| G2H2_S0 S000403 | REAL | 144 / 0 | 0.0 / 0.0 | no |
| FRESH_10 three stretches | REAL | 55 / 1 | 0.0 / 0.0 | no |
| FRESH_02 three, FRESH_05 two stretches | REAL | 49 / 0 | 0.0-2.5 / 0.0-3.8 | no |
| FRESH_13 S000001 (spare ball by spectator) | FALSE | 0 / 222 | 0.0 / 1.1 | yes, 223 frames |
| FRESH_14 S000002 (ball behind the fence) | FALSE | 0 / 178 | 1.2 / 2.4 | no |
| G2H2_S0 S000002 (object at the goalpost) | FALSE | 0 / 28 | 9.8 / 12.9 | yes, 4 frames |
| G2H2_S2 S000111 (object at the goalpost) | FALSE | 0 / 50 | 8.6 / 14.5 | yes, 44 frames |
| G2H2_S3 S000191 (the 3 unexamined wrong answers) | FALSE | 0 / 17 | 0.8 / 3.7 | yes, 46 frames |

Part 1 (a still, never-moved stretch that overlaps a moved confident stretch is a spare ball, whatever the
guard says) separates cleanly on this material: it takes four of the five FALSE stretches and none of the REAL
ones. It would not take the ball behind the fence on FRESH_14.
Part 2 (a tighter guard) is CONTRADICTED by the evidence and is not built: a real ball waiting for a free kick
or a corner has people FARTHER away (median 9.0 / 7.2 / 5.5 d) than the spare ball behind the fence (2.4 d) or
the spare ball by the spectator (1.1 d). Any guard tight enough to drop the fence ball drops those real balls
first: 522 correct answers on FRESH_12 / 14 / 15. Distance to people does not tell a waiting match ball from a
spare ball. (The assistant's option 2 of the diagnosis was wrong on this.)
Unlabelled half, for scale: 113 guard-kept still stretches, 352 s together; 61 of them overlap a moved stretch
and would be removed by part 1; their class is not known.
Risk of part 1, stated: where a real dead ball and another confidently moving object overlap, today's answer is
CONFLICT (silence); with part 1 the dead ball is removed and the moving object answered. Not seen on any
labelled clip; cannot be ruled out.
