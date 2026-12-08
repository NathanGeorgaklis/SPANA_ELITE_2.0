# Ball occlusion inference v1: measurement on DEV

Design, interface, priors and protocol: `DESIGN.md` in this folder (written first). Code: c74dd3f on
`ball/occlusion-inference`. Measured 2026-12-07 on the Mac from an export of c74dd3f
(`runs/unseen_g2/measure_occlusion.py`, outputs `~/spana-ball-run/occlusion/`). Only `spana.cli ball-state` ran,
on the saved ball paths (`ball_path` switches as in the default: still jump and outlier OFF) and the saved player
tracks. No detector, tracker, path or full-match run. ALL 23 FILES ARE DESIGN MATERIAL; no number here is unseen.

All 23 files were measured (the six older clips' tracks were found and their hashes equal the `tracks_sha256` of
the saved ball documents). 102,760 frames.

## 1. SEEN does not change (the proof that inferred frames do not leak)

On every one of the 23 files the SEEN frames and positions of `ball_state` are exactly the path's, switch off and
on. The path score is therefore the same: 35 wrong / 5,001 answers, 4,966 correct SEEN, off and on. Switch off:
no inferred frame, no occlusion, every unseen frame UNKNOWN / DISABLED.

## 2. What the stage did (switch on)

| frames | count | share |
|---|---|---|
| SEEN (the path's) | 63,873 | 62.2 % |
| OCCLUDED_ANCHORED | 6,537 | 6.4 % |
| OCCLUDED_FREE | 2,864 | 2.8 % |
| LOST | 15,224 | 14.8 % |
| UNKNOWN | 14,262 | 13.9 % |

2,607 occlusions: ANCHORED 959, FREE 922, UNKNOWN 726 (two players equally close 433, too little history 209,
player just tracked 49, path conflict 35).

## 3. Reacquisition (needs no labels)

| case | reappeared inside the radius | outside (not joined) | hit rate | median time unseen |
|---|---|---|---|---|
| ANCHORED | 622 | 232 | 72.8 % | 0.10 s (hits), 0.13 s (misses) |
| FREE | 744 | 56 | 93.0 % | 0.07 s, 0.17 s |
| **both** | **1,366** | **288** | **82.6 %** | |

Given up before the ball came back: 221 (anchor track lost 65, longer than the maximum 64, out of the picture 58,
new identity doubt on the anchor 18, camera break 16). Open at the end of a clip: 3.
READ WITH CARE: most of these gaps are one to three frames, the easiest case there is.

Wrong anchor: 50 of the 954 anchored occlusions where the ball reappeared = 5.2 % (the ball came back at another
player than the one it was anchored to).

## 4. Against the labels

| label | frames | inferred position | UNKNOWN | LOST |
|---|---|---|---|---|
| HIDDEN | 346 | 74 (21 %): anchored 36, free 38 | 151 (44 %) | 118 (34 %) |
| OUT | 1,000 | 34 (3.4 %), all anchored: WRONG, the ball is not in the picture (FRESH_11 28, FRESH_17 6) | 401 | 565 |
| VISIBLE, missed by the path | 2,027 | 644 (32 %) | | |

(3 HIDDEN frames are SEEN by the path: FRESH_20 254-256, known since the error-class record.)

The inferred position on the 644 VISIBLE-but-missed frames, where the label box is truth:

| | frames | label inside the uncertainty radius | inside the scorer's tolerance |
|---|---|---|---|
| anchored | 389 | 198 (51 %) | |
| free | 255 | 195 (76 %) | |
| **both** | **644** | **393 (61 %)** | **140 (22 %)** |

Error: median 37.5 px (1.55 ball sizes), 90th percentile 379 px (11.8 ball sizes).
Hidden positions themselves cannot be scored: one HIDDEN label of 346 carries a point.

## 5. Per file

`SEEN same | path wrong / answers | VISIBLE missed: inferred, in radius, median px | reacquired / missed | wrong anchor`

| file | SEEN same | path | inferred of missed | in radius | median px | reacq | wrong anchor |
|---|---|---|---|---|---|---|---|
| FRESH_02 | yes | 0 / 36 | 24 of 93 | 21 | 7.2 | 8 / 1 | 0 of 9 |
| FRESH_05 | yes | 0 / 123 | 7 of 7 | 7 | 18.3 | 8 / 2 | 1 of 7 |
| FRESH_07 | yes | 0 / 99 | 16 of 25 | 16 | 12.4 | 6 / 3 | 0 of 7 |
| FRESH_08 | yes | 0 / 60 | 53 of 102 | 31 | 35.0 | 6 / 1 | 0 of 0 |
| FRESH_03 | yes | 1 / 314 | 35 of 59 | 35 | 9.8 | 22 / 0 | 0 of 9 |
| FRESH_09 | yes | 0 / 99 | 31 of 166 | 31 | 5.2 | 2 / 0 | 0 of 0 |
| FRESH_10 | yes | 1 / 56 | 1 of 320 | 1 | 7.6 | 0 / 0 | 0 of 1 |
| FRESH_11 | yes | 0 / 316 | 19 of 19 | 1 | 361.9 | 1 / 0 | 0 of 0 |
| FRESH_12 | yes | 1 / 297 | 29 of 42 | 17 | 57.0 | 3 / 1 | 0 of 1 |
| FRESH_13 | yes | 0 / 293 | 2 of 27 | 2 | 19.0 | 1 / 0 | 0 of 1 |
| FRESH_14 | yes | 1 / 182 | 9 of 201 | 5 | 70.9 | 3 / 1 | 0 of 0 |
| FRESH_15 | yes | 0 / 180 | 38 of 111 | 13 | 211.3 | 3 / 0 | 0 of 2 |
| FRESH_16 | yes | 0 / 62 | 4 of 67 | 4 | 3.8 | 0 / 0 | 0 of 0 |
| G2H2_S0 | yes | 1 / 250 | 24 of 56 | 20 | 31.6 | 306 / 63 | 13 of 222 |
| G2H2_S1 | yes | 0 / 413 | 8 of 19 | 7 | 23.5 | 343 / 65 | 14 of 249 |
| G2H2_S2 | yes | 0 / 313 | 31 of 107 | 8 | 67.4 | 289 / 82 | 11 of 240 |
| G2H2_S3 | yes | 1 / 404 | 30 of 36 | 18 | 33.7 | 325 / 60 | 10 of 181 |
| FRESH_17 | yes | 19 / 200 | 114 of 148 | 27 | 73.7 | 4 / 1 | 0 of 4 |
| FRESH_18 | yes | 2 / 259 | 92 of 115 | 68 | 49.7 | 14 / 3 | 0 of 4 |
| FRESH_19 | yes | 0 / 372 | 16 of 18 | 16 | 41.9 | 4 / 1 | 0 of 3 |
| FRESH_20 | yes | 8 / 301 | 37 of 75 | 33 | 34.4 | 11 / 1 | 0 of 10 |
| FRESH_21 | yes | 0 / 325 | 22 of 57 | 10 | 62.8 | 5 / 3 | 1 of 3 |
| FRESH_22 | yes | 0 / 47 | 2 of 157 | 2 | 49.7 | 2 / 0 | 0 of 1 |

## 6. Reading

- Design rule 1 holds: nothing leaks into SEEN.
- The stage is NOT accurate enough to be consumed. The uncertainty radius should contain the ball nearly always;
  it does on 61 % of the frames that can be checked (anchored 51 %), and 34 inferred positions are on frames where
  the ball is out of the picture.
- The main failure, seen in the numbers (FRESH_11: 19 inferred frames, 1 inside the radius, median 362 px, plus
  28 OUT frames; FRESH_15, FRESH_17 alike): the ball is anchored to a player and then really leaves him (a kick
  the detector misses, typically a long ball), and the inference keeps following the player for up to 4 s. An
  anchored ball is only given up by time, radius or the track, never by evidence that the ball has gone. Not
  diagnosed frame by frame here; stated as the first thing to look at.
- Coverage of truly hidden frames is low (21 %): most hidden balls are in a crowd (two players equally close) or
  outlast the limits.
- The reacquisition rate (83 %) flatters: it is dominated by gaps of one to three frames.
- Nothing was tuned after measuring. The priors are those of DESIGN.md.

## 7. Label gap

Hidden positions cannot be scored on DEV: HIDDEN labels carry no position (1 of 346). To score them, HIDDEN frames
need a best-guess point (the label format already has the field) or, better, hidden-ball clips labelled on purpose
(dribbles, duels, a keeper holding the ball). Until then the only position truth is the VISIBLE frames the path
misses, which are mostly detector misses, not occlusions.
