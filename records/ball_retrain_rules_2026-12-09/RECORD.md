# Detector retraining: split drawn and verified on paper (2026-12-09)

Branch `detection/ball-retrain-rules-v1` from main b35e32b (after the records-only merge of
`detection/ball-flight-and-false-positives`, PR 16, merge commit). The pass rules, the split procedure, the seed and
the limits are in DECISIONS 2026-12-09, committed FIRST (114eb81), before the draw below. Nothing is selected,
pre-drawn, built or trained in this task. Paper check only: the Mac is not connected and nothing was run on footage.

## Nathan's decisions (2026-12-09)
- Retraining plan approved. Training source: Game 2 clips.
- Permission: Nathan has checked the signed documents for Game 2: commercial ML training and cloud upload (Modal,
  Roboflow) are covered. Game 3 stays excluded.
- `ball.score_min` 0.60 parked; fallback candidate in the final check.

## The draw of the VALIDATION clips
`random.Random(20261209).sample(sorted(pool), 3)`, pool = FRESH_03, 11-22 (13 clips), after the row was committed:
**FRESH_14, FRESH_21, FRESH_15.**

## The split (source seconds of `DEV_G2_NWS_SPIRIT_SD_RAIDERS_full_copy2.mp4`; clips 13 s, windows 5 s)

| set | clip | source s | nearest MEASURE clip / window | gap s |
|---|---|---|---|---|
| TRAIN | FRESH_03 | 2712-2725 | FRESH_34 2411-2424 | 288 |
| TRAIN | FRESH_11 | 195-208 | FRESH_24 220-233 | 12 |
| TRAIN | FRESH_12 | 247-260 | FRESH_24 220-233 | 14 |
| TRAIN | FRESH_13 | 526-539 | FRESH_25 664-677 | 125 |
| TRAIN | FRESH_16 | 2248-2261 | FRESH_33 2377-2390 | 116 |
| TRAIN | FRESH_17 | 381-394 | FRESH_24 220-233 | 148 |
| TRAIN | FRESH_18 | 1206-1219 | FRESH_29 1227-1240 | **8** (the smallest) |
| TRAIN | FRESH_19 | 1522-1535 | FRESH_31 1613-1626 | 78 |
| TRAIN | FRESH_20 | 1685-1698 | FRESH_31 1613-1626 | 59 |
| TRAIN | FRESH_22 | 2531-2544 | FRESH_34 2411-2424 | 107 |
| VALIDATION | FRESH_14 | 1497-1510 | FRESH_31 1613-1626 | 103 |
| VALIDATION | FRESH_21 | 1956-1969 | FRESH_32 1984-1997 | 15 |
| VALIDATION | FRESH_15 | 2062-2075 | FRESH_32 1984-1997 | 65 |

- Also TRAIN: Roboflow version 3's train split (938 frames, TRAIN_M002 / M003 / M004). Also VALIDATION: version 3's
  valid split (405 frames, TRAIN_M001).
- MEASURE: FRESH_23-34 (98, 220, 664, 850, 941, 1026, 1227, 1364, 1613, 1984, 2377, 2411); the G2H2 windows (4038,
  4415, 4565, 4911, 5009, 5044, 5724, 6191, 6227, 6595, 6625, 6809); FRESH_02 (Game 1); FRESH_07-10 (Game 3, local
  measurement only).
- TRAIN against VALIDATION: smallest gap 12 s (FRESH_19 / FRESH_14).
- Not used at all: FRESH_05 (5705-5718: inside the G2H2_S2 segment, 6 s before the window at 5724). It has no flight
  frame and one false box on a player; leaving it out costs nothing.

## Checks
| check | result |
|---|---|
| every TRAIN / VALIDATION clip at least 5 s from every MEASURE clip and window | PASS (smallest 8 s) |
| EVAL | PASS: no EVAL footage in any set |
| Game 3 | PASS: only in MEASURE, local; none in TRAIN / VALIDATION, none uploaded |
| unseen Game 2 minutes | PASS: every clip above was drawn, labelled and run before; nothing is taken from the unseen pool. (Training on Game 2 does end that pool's independence for the new detector: final check on a new match, as recorded.) |
| base weights against MEASURE | PASS: the frozen label snapshots of dataset versions 1-3 (`records/roboflow_version/`) name TRAIN_M001-M004 only: no DEV_G, FRESH, G2H2 or EVAL id in any. Detector v1 = version 2 (M002 / M003 train, M001 valid); v2a = version 3 (+ M004). The COCO start checkpoint holds no SPANA footage. The DEV benchmark project was never made into a training version |

## What the draw costs (said now, before anything is trained)
- FRESH_21 and FRESH_15 are the two clips richest in flight frames. Flight frames: TRAIN clips 177 (was 333 for all
  thirteen), VALIDATION clips 156. After thinning near-duplicates the training set gets roughly 80-100 streaked-ball
  frames, not the ~150 of the plan. The draw stands (no re-draw). If the first run misses rule (a), more streaked
  balls can only come from the four TRAIN matches (new labelling), not from MEASURE or VALIDATION.
- False boxes on players in the TRAIN clips: 352.

## Points written into the rules that Nathan did not spell out (say if any should differ BEFORE step 2)
1. Rule (a)'s baseline on the MEASURE files is 49 % (157 / 320), not 58 % (that is all 35 files). The target stays
   70 %: a bigger step than it looked.
2. Rule (e) is judged on the Game 1 benchmark frames and on version 3's valid split. The benchmark's Game 2 frames
   are reported only (their source times cannot be matched to the TRAIN clips from the records). Detector v1 calls
   many yellow-kit Game 2 players "referee"; as one person class that does not count against it.
3. How the threshold, checkpoint and run are chosen on VALIDATION (the formula in the DECISIONS row).
4. Rule (d) counts every false ball box on labelled frames (939) and, separately, those on a player (627).
