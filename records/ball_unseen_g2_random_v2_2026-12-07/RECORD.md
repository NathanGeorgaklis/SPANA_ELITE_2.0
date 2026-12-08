# Ball bar on a frozen unseen draw: twelve random clips of DEV Game 2 (v2)

TASK of 2026-12-07 (Nathan). Owner: QA / Regression. Branch `evaluation/ball-unseen-g2-random-v2` from
`evaluation/freeze-sheet-v1` at ffa05b6. Primary: the ball bar. Secondary: the occlusion stage (side measurement).

THIS PROTOCOL IS WRITTEN AND COMMITTED BEFORE ANYTHING IS DRAWN, CUT, VIEWED OR RUN.

## Frozen configuration (step 1)

- Code and config: commit `7d1c2bc` (freeze commit, pushed before this record). `config/default.yaml` schema
  2.31.0, sha256 `7ca140b7d0d79e36a24112f2c521fa2d21c74ec0046584ea1977cf58be602837`.
- Switches (Nathan, 2026-12-07): `ball_path.still_rivals_silent` ON, `still_jump_silent` ON, `outlier_silent` ON,
  `ball_occlusion.enabled` OFF. Otherwise as the run of 2026-12-06: detector v1 (`models/rfdetr_v1.json`), local
  backend torch / mps, tiling off, `off_pitch_static` off, `spare_ball` on, `spare_moving_rival` on,
  `link_same_hypothesis` off. Scorer `config/ball_score.yaml` 1.1.0, unchanged.
- Full suite on the freeze commit: 1,012 passed, 12 skipped, 2 failed (the two known `test_botsort_compare`).
- Known, unmeasured quirk left in on purpose: a sighting the outlier rule silences still counts toward `move_d`.
- From the freeze commit on, no code, config, scorer or label changes until the result is written. Commits after
  it on this branch are records, the draw script and frozen labels only. If something breaks: stop and report,
  no patch and re-run.

## Draw

- Source and pool as `records/ball_unseen_g2_random_2026-12-06/RECORD.md`: Game 2 first half, stream 96-2700 s.
  Same limit: unseen FOOTAGE of a match whose other parts are design material, not an unseen match.
- Excluded: the spans excluded then (384 s) and the six clips of that draw with 5 s either side
  (376-399, 1201-1224, 1517-1540, 1680-1703, 1951-1974, 2526-2549). Left: 2,082 s = 34.7 min never drawn,
  viewed, labelled or run.
- TWELVE clips of 13 s, start seconds from `draw_clips.py` in this folder: `random.Random(2026120702)`, uniform
  over whole seconds of the pool, a draw thrown away only when it overlaps an excluded span or a kept clip.
  **Seed 2026120702, recorded here before the script is run.** One draw; no re-draw whatever it lands on
  (stoppages, replays, graphics are kept).
- Names `FRESH_23..34_G2_<start>_random` in order of start second. Cut as before:
  `ffmpeg -ss <start> -i SOURCE -t 13 -an -vf fps=30 -c:v libx264 -crf 12 -preset medium -pix_fmt yuv420p`.
  sha256 of every cut goes into this record.
- The rest of the pool (about 32 min) is not touched.

## Labels

- `tools.label_pack --kind ball --step-s 0.01` (every frame, 390 a clip). Labelled by Nathan in the labeller:
  VISIBLE (box) / HIDDEN / OUT / UNSURE as now; on a HIDDEN frame a best-guess point wherever he can judge it.
- The pipeline under test (detector v1 untiled, tracker, ball, path, ball-state) does not run on a clip before
  its labels are frozen and in git.
- Model assist, offered, his choice per clip: boxes pre-drawn by detector v2a WITH tiling
  (`models/rfdetr_v2a.json`, `records/ball_spare_ball_v1_2026-12-03/rule_on_tiled.config.yaml`), detector only,
  the highest-scoring ball box per frame, frames without one left empty; as on 2026-12-06. It is not the detector
  under test and its output is used for nothing else. It draws no HIDDEN points. Recorded per clip: by hand or
  model-assisted, and how many pre-drawn answers he changed (`runs/unseen_g2/prelabel_diff.py`).
- Stated with the result: on model-assisted clips a ball the assisting detector missed is easier to overlook and
  a box it drew on something else easier to accept; both make wrong answers look rarer.
- `tools.freeze_ball_labels`; frozen labels committed before any run.

## Run

One run per clip, from an export of the freeze commit next to the data:
`detect --backend local --ball-out` -> `track` -> `ball --tracks` -> `ball-path` -> `tools.ball_score`, all with
`config/default.yaml`. Then, side measurement: `ball-state --path --ball --tracks` twice, with
`config/default.yaml` (switch off) and with a run-time copy of it in which only `ball_occlusion.enabled` is true
(written by the run script next to the outputs; the default is not changed).

## Ball bar (primary, official, unchanged)

Pooled over these twelve clips only: the exact one-sided 95 % binomial upper bound on wrong SEEN / SEEN answers is
below 2 %. Fewer than 149 SEEN answers: "not shown", not met.

Reported with it, per clip and pooled: wrong SEEN / SEEN answers, binomial upper bound, correct SEEN, coverage
(correct SEEN / VISIBLE labels), UNKNOWN frames, every wrong frame, and whether one clip holds more than a third
of the wrong answers.

For information only, NOT the bar: a clip-level bootstrap 95 % upper bound, because wrong answers come in runs.
The twelve clips are resampled with replacement 10,000 times (`random.Random(2026120702)`), each time
wrong / SEEN answers pooled over the resample; the 95th percentile is the bound.

Every wrong answer is put in one class, by reading the saved documents and the frames:
- still object: the answering stretch never moved (`moved` false);
- single frame / short run: at most 3 wrong frames in a row on a stretch that moved, ball not just kicked;
- kick / flight: wrong on a ball in the air or in the 0.2 s after it was struck;
- other (named).

## Occlusion bar (secondary, side measurement; `ball_occlusion.enabled` on by the run-time copy)

Definitions of `records/ball_occlusion_anchor_release_2026-12-07/RECORD.md`, item 2 as corrected (DECISIONS
2026-12-07):

- 1a anchored, 1b free: checkable inferred frames (label VISIBLE, path not SEEN, a position inferred) with the
  label box centre inside the radius >= 90 %, each on its own.
- 2: wrong anchor = an anchored occlusion where the ball is next seen at a different player AND the occlusion
  still carries one or more inferred positions; <= 2 % of the anchored occlusions where the ball was seen again.
- 3: inferred positions on frames labelled OUT: 0.
- 4: SEEN frames, positions and path score identical switch off vs on.

Each item split anchored / free and short gap (unseen run of 1-3 frames) / real occlusion. Coverage given up:
VISIBLE-label frames the path misses and HIDDEN-label frames, with / without a position. HIDDEN best-guess points
(information; DECISIONS 2026-11-22: never scored as ball positions): of the HIDDEN frames that carry a point and
an inferred position, the share with the point inside the radius, and the median distance. With fewer than 30
checkable frames in a case, the item is reported as "not shown".

## Afterwards

Whatever the result, the twelve clips are design material once scored.

## Draw and cuts (2026-12-07, after the protocol commit 99335a3; no model run)

`draw_clips.py`, seed 2026120702, run once (`clips.json`): drawn in order 220, 1364, 664, 850, 1984, 2411, 1227,
2377, 98, 941, 1026, 1613; thrown away (overlap an excluded span) 1477, 397, 1235, 1231.

Cut on the Mac by `runs/unseen_g2/cut_random_v2.sh`; each clip 390 frames at 30 fps; packs of 390 raw frames in
`~/spana-ball-run/unseen_g2_random_v2/packs/`.

| clip | stream s | sha256 of the cut |
|---|---|---|
| FRESH_23_G2_0098_random | 98-111 | 41f9fcc2ea7a6606f7e037cfa655c2d55d6d230793b79380c0ef93964003cac7 |
| FRESH_24_G2_0220_random | 220-233 | e70d5668921ba73a3a2480b296e29e7be4fee7e157b42816cbecc91b21b8735a |
| FRESH_25_G2_0664_random | 664-677 | e91571a6d1689bce5a36cf77171eb1f159f29a314d3a0a9da41f72b097ac34a7 |
| FRESH_26_G2_0850_random | 850-863 | 47ff7d0102d74184295e24c6e52e08f0c1597b4274d79384488a8b42f9d6b012 |
| FRESH_27_G2_0941_random | 941-954 | 8dc3a4ad0e1b2f7988d6c06910a12b34f4c5be12f3625f090361087f2aa97d3e |
| FRESH_28_G2_1026_random | 1026-1039 | 44152e6a4a29da9504fca758ca9ec488cda14e89edbe1999123a8746effa6f87 |
| FRESH_29_G2_1227_random | 1227-1240 | 84ba5fce7da2e70b5ce6682ee7e20d4b8a8ddddbf853fe1030feff1446fda5c8 |
| FRESH_30_G2_1364_random | 1364-1377 | be209d1a8b58815784f660de38bf6e1727d9fa3064d80fcbad4db315c4ab5de2 |
| FRESH_31_G2_1613_random | 1613-1626 | 58786bf422fe949928c4592d6f9ce4dcabbf7286e85f03281351b9b63d0cba94 |
| FRESH_32_G2_1984_random | 1984-1997 | 0cf1535fe632155f691e5a2b06b01ed5e4ec363a7c1fe87eb006058eeb53b75d |
| FRESH_33_G2_2377_random | 2377-2390 | 616388ec200b7355b74aad6cddfeb2f7430d73e9ef3e13204dc0f98048a40804 |
| FRESH_34_G2_2411_random | 2411-2424 | d40a8020fc5f66dcceb867261e7313d2f404d4b83e0094eeb82b7bb2a9ab8638 |

Nobody has viewed the clips; the assistant has opened no frame. The only model that runs on them before the
labels are frozen is the assisting detector (v2a, tiled), for the optional pre-drawn boxes
(`runs/unseen_g2/prelabel_random_v2.sh`).

## Labels (frozen 2026-12-08, v1; Mac commit a64f279, here by cherry-pick; BEFORE the pipeline under test ran)

Labelled by Nathan in the labeller, every frame (390 a clip). Pre-drawn boxes: detector v2a with tiling, detector
only (`runs/unseen_g2/prelabel_random_v2.sh`); on his request none were made for FRESH_29, 33 and 34.

| clip | VISIBLE | HIDDEN | OUT | how | pre-drawn | kept as drawn | box moved | pre-drawn -> HIDDEN / OUT | empty -> VISIBLE / HIDDEN / OUT |
|---|---|---|---|---|---|---|---|---|---|
| FRESH_23 | 390 | 0 | 0 | model-assisted | 298 | 147 | 151 | 0 / 0 | 92 / 0 / 0 |
| FRESH_24 | 385 | 5 | 0 | model-assisted | 363 | 341 | 22 | 0 / 0 | 22 / 5 / 0 |
| FRESH_25 | 352 | 4 | 34 | model-assisted | 346 | 296 | 35 | 1 / 14 | 21 / 3 / 20 |
| FRESH_26 | 362 | 28 | 0 | model-assisted | 352 | 324 | 19 | 9 / 0 | 19 / 19 / 0 |
| FRESH_27 | 388 | 0 | 2 | model-assisted | 388 | 385 | 2 | 0 / 1 | 1 / 0 / 1 |
| FRESH_28 | 0 | 0 | 390 | model-assisted (12 boxes, all rejected) | 12 | 0 | 0 | 0 / 12 | 0 / 0 / 378 |
| FRESH_29 | 142 | 24 | 224 | BY HAND | - | - | - | - | - |
| FRESH_30 | 269 | 4 | 117 | model-assisted | 273 | 221 | 21 | 2 / 29 | 27 / 2 / 88 |
| FRESH_31 | 390 | 0 | 0 | model-assisted | 385 | 384 | 1 | 0 / 0 | 5 / 0 / 0 |
| FRESH_32 | 253 | 26 | 111 | model-assisted | 318 | 177 | 43 | 19 / 79 | 33 / 7 / 32 |
| FRESH_33 | 0 | 0 | 390 | BY HAND | - | - | - | - | - |
| FRESH_34 | 0 | 0 | 390 | BY HAND | - | - | - | - | - |
| all | 2,931 | 91 | 1,658 | | 2,735 | 2,275 | 294 | 31 / 135 | 220 / 36 / 519 |

- No UNSURE frame, no `other_balls` box. 4,680 frames.
- Three clips (FRESH_28, 33, 34) are labelled OUT on every frame: every SEEN answer there is a wrong answer.
- HIDDEN best-guess points: NONE. None of the 91 HIDDEN frames carries a point, so "accuracy on HIDDEN best-guess
  points" cannot be measured on this draw. Reported as such; the labels are not reopened.
- Model-assisted on 9 of 12 clips: the caution of the protocol applies. On FRESH_23 half of the pre-drawn boxes
  were moved (largest moves over 1,000 px: the assisting detector's top box was on something else).
- Record hashes: `data/ball_labels/<clip>/v1/FROZEN.json`.

## RESULT (2026-12-08, Mac, one run 17:06-17:43; export of 6657275 = freeze commit 7d1c2bc + records + frozen labels)

`runs/unseen_g2/run_random_v2.sh`, output `~/spana-ball-run/unseen_g2_random_v2/run/` (`score.json`,
`analysis.txt`; the analysis script `analyse_v2.py` was written before the run). Protocol followed without
deviation. Nothing failed; nothing was patched, re-run, re-drawn or re-labelled. No setting changed after the freeze.

### Ball bar (primary): MET

**Pooled 23 wrong SEEN of 2,161 SEEN answers = 1.06 %; exact one-sided 95 % binomial upper bound 1.51 % (bar: below 2 %).**

| clip | labels V / H / O | wrong / SEEN answers | upper bound | correct SEEN / VISIBLE (coverage) | frames not SEEN |
|---|---|---|---|---|---|
| FRESH_23 (assisted) | 390 / 0 / 0 | 0 / 96 | 3.1 % | 96 / 390 = 0.25 | 294 |
| FRESH_24 (assisted) | 385 / 5 / 0 | 0 / 297 | 1.0 % | 297 / 385 = 0.77 | 93 |
| FRESH_25 (assisted) | 352 / 4 / 34 | 3 / 253 | 3.0 % | 250 / 352 = 0.71 | 137 |
| FRESH_26 (assisted) | 362 / 28 / 0 | 1 / 291 | 1.6 % | 290 / 362 = 0.80 | 99 |
| FRESH_27 (assisted) | 388 / 0 / 2 | 0 / 380 | 0.8 % | 380 / 388 = 0.98 | 10 |
| FRESH_28 (assisted) | 0 / 0 / 390 | 0 / 0 | - | - | 390 |
| FRESH_29 (by hand) | 142 / 24 / 224 | 1 / 109 | 4.3 % | 108 / 142 = 0.76 | 281 |
| FRESH_30 (assisted) | 269 / 4 / 117 | 8 / 202 | 7.0 % | 194 / 269 = 0.72 | 188 |
| FRESH_31 (assisted) | 390 / 0 / 0 | 0 / 366 | 0.8 % | 366 / 390 = 0.94 | 24 |
| FRESH_32 (assisted) | 253 / 26 / 111 | 10 / 167 | 9.9 % | 157 / 253 = 0.62 | 223 |
| FRESH_33 (by hand) | 0 / 0 / 390 | 0 / 0 | - | - | 390 |
| FRESH_34 (by hand) | 0 / 0 / 390 | 0 / 0 | - | - | 390 |
| **pooled** | 2,931 / 91 / 1,658 | **23 / 2,161** | **1.51 %** | 2,138 / 2,931 = 0.73 | 2,519 of 4,680 |

Outcomes pooled: 2,138 correct SEEN, 781 VISIBLE without an answer, 1,738 correct silences on HIDDEN / OUT, 12 wrong
position, 11 SEEN while the ball is OUT, 0 SEEN on a HIDDEN ball.

To be read with the result:
- **Clip-level bootstrap (information only, not the bar): 95th percentile 2.23 %, median 1.03 %.** Above 2 %: the
  result leans on which clips were drawn.
- **One clip holds more than a third of the wrong answers: FRESH_32, 10 of 23 (43 %); FRESH_30 holds 8 (35 %).**
  Two clips hold 78 %.
- Three clips have no ball in the picture on any frame (FRESH_28, 33, 34): no answer was given on any of their
  1,170 frames (correct), and they add no SEEN answer. The 2,161 answers come from nine clips.
- Nine of the twelve clips carry model-assisted labels (caution of the protocol). One label slip of that kind was
  met in the occlusion numbers below (FRESH_27 frame 26); it is not corrected.
- Unseen FOOTAGE of a match whose other parts are design material, not an unseen match.

### Every wrong answer, by class (saved documents; one frame of FRESH_32 viewed after scoring)

| class | wrong | frames | what happened |
|---|---|---|---|
| still object | 0 | - | no answering stretch that never moved |
| single frame / short run | 7 | FRESH_25 34, 375-376; FRESH_26 279; FRESH_29 84; FRESH_30 31-32 | the last one or two sightings of a stretch sit on something else (105-171 px) or the box is off as the ball is about to be covered (11-20 px; FRESH_29 84: 10.9 px against 10.8). One-sided history: the outlier rule is silent there by design |
| kick / flight | 6 | FRESH_30 68, 118-119, 324-326 | the ball is struck and not detected in flight; the followed hypothesis stays on / returns to something at the spot it left (71-417 px; frame 119: the ball is already out of the picture) |
| other: a moving non-ball object | 10 | FRESH_32 282-285, 287-291, 299 | the ball has left the picture (label OUT from 279); a player's white shorts, walking across the goalmouth, are detected at 0.38-0.80 and followed for 18 frames as a moving, confident stretch (`moved`, a player box at it). One object, one run |

No still-object error: the class of the first draw (16 of 29) did not occur. First wrong layer in all 23: the
detector (a non-ball detected, the ball missed); the path holds no evidence against them under its present rules.

### Occlusion stage (secondary, side measurement; `ball_occlusion.enabled` on by a run-time copy of the config)

| # | item | result | |
|---|---|---|---|
| 1a | anchored: checkable inferred frames inside the region >= 90 % | 73 / 74 = 98.6 % | MET |
| 1b | free: the same >= 90 % | 35 / 40 = 87.5 % | **NOT MET** |
| 2 | wrong anchor (corrected definition) <= 2 % | 0 / 36 = 0 % (first definition, information: 3 / 36) | MET |
| 3 | inferred positions on OUT frames: 0 | 8 | **NOT MET** |
| 4 | SEEN identical off vs on | identical, 12 of 12 clips; switch off infers nothing | MET |

| split | anchored inside / checkable | free inside / checkable | OUT inferred (anch / free) | occlusions (anch / free / unknown) |
|---|---|---|---|---|
| short gap (1-3 frames) | 19 / 19 | 14 / 14 | 0 / 1 | 20 / 12 / 14 |
| real occlusion (longer) | 54 / 55 = 98.2 % | 21 / 26 = 80.8 % | 0 / 7 | 16 / 15 / 13 |

- Item 2 rests on 36 anchored occlusions seen again: 0 wrong allows no tighter statement than "none seen in 36".
- The 6 frames outside the region: FRESH_26 267 (anchored, 60 px against 57); FRESH_30 114-117 (free: the ball is
  struck at 113, the line continues its slow roll, and the inference is "reacquired" by the WRONG SEEN answer of
  frame 118); FRESH_27 26 (free: THE LABEL jumps 600 px for that one frame and back; a label slip, not corrected).
- The 8 OUT frames: FRESH_32 286, 292-298, free inferences along the line of the white shorts, between the wrong
  SEEN answers above. Both failed items come from wrong SEEN answers of the path that the stage trusts as SEEN.
- Coverage: VISIBLE-label frames the path misses given a position 114 / 781 = 14.6 %; HIDDEN-label frames 4 / 91
  = 4.4 %; 131 inferred frames withdrawn. Ends: anchored reacquired 21, miss 7, seen elsewhere 7, anchor lost 1;
  free reacquired 17, miss 2, seen elsewhere 5, out of picture 3.
- HIDDEN best-guess points: none in the labels; not measurable on this draw.

### Afterwards

The twelve clips FRESH_23..34 are DESIGN MATERIAL from this result on and must never again be presented as
unseen. Never drawn, viewed, labelled or run: about 32 min of the Game 2 first half (2,082 s less these 156 s
and their surroundings).
