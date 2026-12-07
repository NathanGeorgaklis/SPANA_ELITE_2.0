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
