# Detector retraining, step 2: training frames of the Game 2 TRAIN clips, selected and pre-drawn (2026-12-09)

Branch `detection/ball-retrain-frames-v1` (from `detection/ball-retrain-rules-v1`). Tool `tools/retrain_frames.py`,
settings `config/detector_retrain.yaml`, tests `tests/test_retrain_frames.py`. Rules and split: DECISIONS 2026-12-09
and `records/ball_retrain_rules_2026-12-09/RECORD.md`. Nothing was trained; no detector was run; no frozen label,
ball_path, scorer or player-detection setting was touched; no VALIDATION, MEASURE, EVAL, Game 3 or unseen-pool frame
was read.

## What was done
1. `select`: for each of the ten TRAIN clips, the frozen ball labels and the SAVED documents of the clip's scored run
   (detector v1, `ball.score_min` 0.30; found by sha256) give three kinds of frame:

   | kind | rule | why |
   |---|---|---|
   | flight | labelled VISIBLE, ball moved >= 1 diameter per video frame (rule a's definition) | the streaked ball the detector misses |
   | negative | labelled VISIBLE or OUT, and a saved ball box sits on a person and is not the labelled ball or a spare ball (rule d's false boxes) | white shorts / socks / boots taken for the ball |
   | ordinary | labelled VISIBLE, ball slower than 0.5 diameters per frame, no false box on the frame | so ordinary balls are not lost (the v2a lesson) |

   HIDDEN and UNSURE frames are never taken. Spacing inside a clip: flight 3 frames, negative 10, ordinary 20, and
   never closer than 3 frames to a frame already taken. Caps 150 / 120 / 150. No randomness.
2. `export`: the frames as JPEGs (clip checked by sha256) with pre-drawn boxes: persons = the saved detector v1 boxes
   at 0.50; ball = the frozen label's box when VISIBLE, nothing else. No ball box on a false detection or a spare
   ball.
3. `upload`: to the new private Roboflow project `spana-elite-g2-retrain` (own annotation group), split train,
   unreviewed, not added to the dataset. Any frame of a clip outside `train_clips` is refused before anything is sent.

## Result (run from an export of commit 784af47 on the Mac)

| clip | frames | flight | negative | ordinary | no ball box | person boxes |
|---|---|---|---|---|---|---|
| FRESH_03 | 49 | 3 | 13 | 33 | 0 | 533 |
| FRESH_11 | 28 | 8 | 5 | 15 | 0 | 100 |
| FRESH_12 | 31 | 10 | 7 | 14 | 4 | 494 |
| FRESH_13 | 27 | 0 | 14 | 13 | 0 | 334 |
| FRESH_16 | 19 | 0 | 11 | 8 | 7 | 258 |
| FRESH_17 | 39 | 19 | 9 | 13 | 1 | 374 |
| FRESH_18 | 51 | 30 | 9 | 14 | 0 | 559 |
| FRESH_19 | 31 | 9 | 6 | 16 | 0 | 541 |
| FRESH_20 | 36 | 10 | 13 | 15 | 0 | 356 |
| FRESH_22 | 12 | 0 | 3 | 9 | 1 | 155 |
| ALL | 323 | 89 | 90 | 150 | 13 | 3,704 |

Candidates before thinning: flight 177, negative 262, ordinary 2,416. Frames are 1920 x 1080 (the existing dataset is
1280 x 720; training resizes both to 1280). Boxes: 2,027 player, 1,540 referee, 137 goalkeeper, 310 ball.
Upload: 323 of 323 sent, 0 failed (3 as a probe, then 320).
The selection is deterministic: the same command on the same inputs gives the same frames. Files on the Mac
(`~/spana-ball-run/retrain_g2/`): `select_v1/selection.json` sha256 `4177e8f63c7f595e2b48cc06409e3e10c3212fbccb777e74ffdb079a13acf838`,
`export_v1/export.json` sha256 `d096714c93e6d6bc7f805482b69184055175ffd3b0b2c6c2c72b2344eeade011` (every frame's
image sha256), `export_v1/upload_log.json` (Roboflow id per frame). Four frames were checked by eye with their boxes
drawn (two flight, one negative, one ordinary): ball boxes sit on the ball / streak, person boxes on the persons.

## For the review (step 3)
- **Class of the person boxes.** 1,540 of 3,704 person boxes are pre-drawn as "referee": detector v1 calls the
  yellow-kit team referee (known since the DEV benchmark, DECISIONS 2026-11-16). These need the class changed to
  player (or goalkeeper); left as they are the retraining would learn the mistake. This is the bulk of the work.
- Missing or extra person boxes, as in the version 3 review.
- The ball box is Nathan's own frozen label: it should need no change. On the 13 "no ball box" frames the match
  ball is out of the picture.
- A spare ball stays unboxed (DECISIONS 2026-11-24); frames with one carry `has-spare-ball`.

## Decisions taken here (DECISIONS 2026-12-09, second row)
- The frames go to their own Roboflow project. Game 2 stays a DEV match on the licence allow-list and in the main
  project's gates (one match, one split); the clip-level use for training is DECISIONS 2026-12-09 and is enforced by
  `train_clips` in `config/detector_retrain.yaml`.
- Fewer flight frames than the plan's ~150: 89 (the draw put the two flight-richest clips in VALIDATION).
