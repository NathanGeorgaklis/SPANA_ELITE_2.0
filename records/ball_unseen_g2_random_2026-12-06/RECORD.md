# Ball bar on new unseen footage: six clips of DEV Game 2 drawn at random

Asked by Nathan 2026-12-06 ("take the clips from a DEV game", "6 clips sounds good"; step 4 of the plan of that
day). Why: the ball bar (2026-11-23: 95 % upper bound on wrong SEEN <= 2 %, unseen clips only, pooled) is not met
and every labelled clip and window is design material by now.

Written 2026-12-06 BEFORE any clip was cut or looked at. The draw below was made by the script in this folder in
the same step; nothing of the footage was viewed for it.

## Footage

- Source: `DEV_G2_NWS_SPIRIT_SD_RAIDERS_full_copy2.mp4` on the Mac, the only complete DEV match there (Games 1 and
  3 exist on the Mac only as the FRESH clips). LIMIT, stated: same match, pitch, kits and camera as the design
  material of 2026-12-04; unseen FOOTAGE, not an unseen match.
- Pool: the first half, stream 96-2700 s (kick-off ~91 s; 2700 s on is FRESH_03 and the demo). The second half is
  not used: all of it has been run and counted.
- Excluded, with at least 5 s either side: FRESH_11 / 12 / 13 / 15 (190-213, 242-265, 521-544, 2057-2080), the
  UT_G2 player clips and FRESH_14 / 16 (1110-1200, 1410-1515, 2243-2340; the player clips' lengths are not
  recorded, so wide spans).
- No detector, tracker or ball pass has been run on any other part of the pool.

## Selection: RANDOM, not chosen

Six clips of 13 s, start seconds drawn by `draw_clips.py` (seed 20261206, uniform over whole seconds of the pool,
a draw thrown away only when it overlaps an excluded span or a kept clip). A change from what the assistant first
proposed to Nathan (picking from contact sheets): by now the assistant knows which situations fail, so a picked
set would be biased either way; a random set also estimates what the bar is about, the wrong-answer rate over a
half as it is. Stoppages, replays or graphics that a clip lands on are kept. Told to Nathan with the packs, before
he labels.

Draw (`clips.json`): drawn in order 2531, 381, 1206, 1522, 1685, 1956; thrown away 1398, 2326, 1100, 191.

| clip | stream s |
|---|---|
| FRESH_17_G2_0381_random | 381-394 |
| FRESH_18_G2_1206_random | 1206-1219 |
| FRESH_19_G2_1522_random | 1522-1535 |
| FRESH_20_G2_1685_random | 1685-1698 |
| FRESH_21_G2_1956_random | 1956-1969 |
| FRESH_22_G2_2531_random | 2531-2544 |

## Protocol

- Cut: `ffmpeg -ss <start> -i SOURCE -t 13 -an -vf fps=30 -c:v libx264 -crf 12 -preset medium -pix_fmt yuv420p`
  (as the six clips of 2026-12-04).
- Labels: `tools.label_pack --kind ball --step-s 0.01` (every frame, ~390 per clip), labelled by Nathan BY HAND
  from raw frames (no pre-drawn boxes), `tools.freeze_ball_labels`, frozen labels in git BEFORE any detector,
  tracker or ball pass runs on a clip.
- Configuration under test: ONE, written into this record (commit, config, every switch) after Nathan's decision
  on `ball_path.still_rivals_silent` and BEFORE the first clip is run. No clip is run before that line exists; no
  setting changes after it.
- Pipeline per clip: `detect --backend local --ball-out` -> `track` -> `ball --tracks` -> `ball-path` ->
  `tools.ball_score` (scorer of 2026-12-06, `config/ball_score.yaml` 1.1.0), stride 1.
- PASS BAR (the ball bar, unchanged): pooled over these six clips only, the exact one-sided 95 % upper bound on
  wrong SEEN / SEEN answers is <= 2 %. Reported with it: per clip wrong / answers, coverage (correct SEEN /
  VISIBLE labels), every wrong frame. With fewer than 149 SEEN answers the bound cannot reach 2 % even with no
  wrong answer; that would be reported as "not shown", not as met.
- Whatever the result, these six clips are design material afterwards.

## Cuts and packs (2026-12-06, Mac, `runs/unseen_g2/cut_random.sh`; no model run)

Each clip 390 frames at 30 fps; packs of 390 raw frames each in `~/spana-ball-run/unseen_g2_random/packs/`.

| clip | sha256 of the cut |
|---|---|
| FRESH_17_G2_0381_random | f25eebd0fc2025567db7af198c9f4f17d74bb805feffdb89ed3caf5194aed832 |
| FRESH_18_G2_1206_random | d0fa62cffe62623eb27675ef14903004994997565a2341b9e11dae487a08986c |
| FRESH_19_G2_1522_random | 2a1674ff6d2674a62b8cf52aa4bd820a322b796c04c171f67ad2df38e075b01f |
| FRESH_20_G2_1685_random | 8c6ce70f72164e92df1e2e4ba237af1cd2ff1a5d74e9f0800cb74119ecaeabf9 |
| FRESH_21_G2_1956_random | 7509673f8514623506adbe1e98e1547780a90200c2f22e9733f875bebc5ce773 |
| FRESH_22_G2_2531_random | 692338564be47175365f8d46e4bd849ac20732cde48d296728b5a9dfa314ecef |

Waiting for: Nathan's labels (by hand), then his decision on `still_rivals_silent`, then the configuration line.

## Amendment 1 (2026-12-07, BEFORE any model ran on the clips): the labels are MODEL-ASSISTED

Nathan, after the packs were built: "can you pre label the six packs please". He was told on 2026-12-05 why test
labels should come from a person, and the protocol above said "by hand". His call; recorded before the detector
is started.

- Boxes pre-drawn by detector v2a WITH tiling (`models/rfdetr_v2a.json`,
  `records/ball_spare_ball_v1_2026-12-03/rule_on_tiled.config.yaml`), the highest-scoring ball box per frame,
  frames without a ball box left empty. Detector only: no tracker, no ball pass, no path. NOT the configuration
  under test (detector v1, untiled), as for the twelve windows of 2026-12-06.
- Nathan checks and corrects every frame; the pre-drawn file is marked MODEL-ASSISTED in its `version_notes`;
  frozen, in git, before the configuration under test runs on a clip. How many pre-drawn answers he changed is
  reported (`runs/unseen_g2/prelabel_diff.py`).
- Consequence, stated with the result: a bar result on these clips is a result on model-assisted labels. A ball
  the assisting detector did not box is easier to overlook, and a box it drew on something else easier to
  accept; both would make wrong answers look rarer. The detector output made for the pre-drawing is used for
  nothing else.
- Everything else of the protocol is unchanged.

## Labels (frozen 2026-12-07, v1, Mac commit 4f26e7f; before the configuration under test ran on any clip)

| clip | frames | VISIBLE | HIDDEN | OUT | how | pre-drawn | kept as drawn | box moved | pre-drawn -> HIDDEN / OUT | empty -> VISIBLE / HIDDEN / OUT |
|---|---|---|---|---|---|---|---|---|---|---|
| FRESH_17 | 390 | 348 | 5 | 37 | BY HAND (the export carries no model-assisted note; boxes are his own) | (321) | - | - | - | - |
| FRESH_18 | 390 | 374 | 16 | 0 | model-assisted | 349 | 318 | 24 | 7 / 0 | 32 / 9 / 0 |
| FRESH_19 | 390 | 390 | 0 | 0 | model-assisted | 384 | 384 | 0 | 0 / 0 | 6 / 0 / 0 |
| FRESH_20 | 390 | 373 | 17 | 0 | model-assisted | 379 | 317 | 49 | 13 / 0 | 7 / 4 / 0 |
| FRESH_21 | 390 | 382 | 8 | 0 | model-assisted | 372 | 367 | 5 | 0 / 0 | 10 / 8 / 0 |
| FRESH_22 | 390 | 204 | 47 | 139 | model-assisted | 173 | 156 | 3 | 11 / 3 | 45 / 36 / 136 |

No UNSURE frame, no `other_balls` box in any of the six. FRESH_17 was exported before its pre-drawn file was
loaded: against the detector's boxes his own differ by a few px on most frames and by hundreds of px on some (the
detector's top box was on something else there). FRESH_19: every pre-drawn box accepted unchanged.

## Configuration under test (written 2026-12-07 BEFORE the first clip is run; nothing changes after this line)

Code and config of commit `evaluation/ball-unseen-g2-random-v1` at this commit (= main 44c9b03 + `ball/hypothesis-link`
+ `ball/still-rivals` with its switch on), `config/default.yaml` schema 2.27.0: detector v1
(`models/rfdetr_v1.json`), local backend torch / mps, tiling OFF (`ball.tile_size_frac` 0), `off_pitch_static`
OFF, `spare_ball` ON, `spare_moving_rival` ON, `link_same_hypothesis` OFF, `still_rivals_silent` ON (Nathan,
2026-12-07, before this line). Scorer `config/ball_score.yaml` 1.1.0 (floor 0.01 x height, box scale 0.7).
Run on the Mac from an export of this commit next to the data (the Mac checkout stays where it is); model weights
from the checkout's `models/` folder.

## RESULT (2026-12-07, Mac, export of commit 5da476f, `runs/unseen_g2/run_random.sh`; run 16:55-17:15)

Output `~/spana-ball-run/unseen_g2_random/run/` (`score.json`). Protocol followed without deviation after
amendment 1; no setting changed after the configuration line.

THE BALL BAR IS NOT MET: pooled 29 wrong SEEN of 1,504 SEEN answers = 1.93 %, 95 % upper bound 2.62 % (bar: <= 2 %).

| clip | labels | wrong / SEEN answers | upper bound | correct SEEN / VISIBLE (coverage) |
|---|---|---|---|---|
| FRESH_17 (by hand) | 390 | 19 / 200 | 13.6 % | 0.52 |
| FRESH_18 (assisted) | 390 | 2 / 259 | 2.4 % | 0.69 |
| FRESH_19 (assisted) | 390 | 0 / 372 | 0.8 % | 0.95 |
| FRESH_20 (assisted) | 390 | 8 / 301 | 4.7 % | 0.79 |
| FRESH_21 (assisted) | 390 | 0 / 325 | 0.9 % | 0.85 |
| FRESH_22 (assisted) | 390 | 0 / 47 | 6.2 % | 0.23 |
| pooled | 2340 (2071 VISIBLE, 93 HIDDEN, 176 OUT) | 29 / 1504 | 2.62 % | 0.71 (1475 / 2071) |

Outcomes pooled: 1475 correct SEEN, 570 VISIBLE without an answer, 266 correct silences on HIDDEN / OUT, 26 wrong
position, 3 SEEN on a HIDDEN ball, 0 on an OUT label. Five of the six clips carry model-assisted labels; the one
hand-labelled clip carries 19 of the 29 wrong answers.

The wrong answers (read from the saved path, no re-run):
- FRESH_17 frames 35-60, 16 wrong: ONE still stretch (26 frames, 16 sightings, `move_d` 0.49, a player box
  touching it), more than 1,100 px from the ball, with no other stretch at the same time. Kept by the player
  guard; it has no rival, so neither the moving-rival nor the still-rivals rule applies.
- The other 13, on stretches that moved (the tracked ball itself): FRESH_17 118, 121 (90 and 117 px) and 231
  (20 px); FRESH_18 208 (405 px) and 336 (106 px); FRESH_20 217 (672 px), 224, 243, 307, 322 (14-35 px) and
  254-256 (SEEN while the ball is labelled HIDDEN). Single frames or short runs where the followed hypothesis
  is on something else for a moment or lags the ball.

Not examined further here: these clips are design material from now on, and what to do next is Nathan's choice.
