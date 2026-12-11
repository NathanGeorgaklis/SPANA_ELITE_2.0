# Detector retraining: run 2, the control run (2026-12-11)

Run 2 of at most 3. Nathan's go-ahead: 2026-12-11 ("Yes please" to a control run on the old dataset alone with
the new recipe, on Modal). What the run is for, what is read from it and how it is read were recorded BEFORE it
started: DECISIONS 2026-12-11. The control's weights never go to MEASURE and are never adopted.

## Result
**The control ALSO loses more than 1 point of person precision on the Game 1 benchmark frames (97.43 % ->
94.61 %, -2.8 points). By the reading fixed in advance, the training recipe is the cause, not the Game 2 frames;
the last run changes the recipe.**

## What was done
| step | result |
|---|---|
| code used | export of commit dcb9905 (`detection/ball-retrain-control-v1`) |
| recipe | `config/detector_train.yaml` and the training code compared file by file with run 1's export: identical |
| dataset | `tools.retrain_dataset build --version-only`: train 938 (ball 719, goalkeeper 365, player 9,418, referee 982), valid 405, test 2; no Game 2 frame. The valid split is file-for-file the one of run 1 (same sha256) |
| check on Modal | passed, counts equal the Mac build |
| run | `runs/v3_control_run2`, GPU A10G, Modal app ap-7903CCQxTcIGTrfTeo9tnb |
| end | early stopping after 34 epochs, about 70 min (the same library rule as run 1: mAP50:95, patience 15) |
| checkpoint | best mAP50 on version 3 valid: epoch 21, mAP50 0.8723 (run 1: epoch 27, 0.9116, same valid split) |
| weights | `weights/v3_control_run2.pth`, sha256 949e9b8cee9ac25c6ada6c8b29bf802d24b274fd145707ce31b0a27a5ad0024c |
| model record | written with `--output-classes "ball,goalkeeper,player,referee,"`; class order checked with `classmap.py` |

## 1. Rule (e), the reading that decides (method of the step 6 record, `persons.py`)
Persons as one class, confidence 0.50, IoU 0.50, raw local backend.

| frames | detector | recall | precision |
|---|---|---|---|
| Game 1 benchmark (34) | v1 | 492 / 516 = 95.35 % | 492 / 505 = 97.43 % |
| | run 1 candidate (with Game 2 frames) | 496 / 516 = 96.12 % | 496 / 528 = 93.94 % |
| | **control (version 3 alone)** | 491 / 516 = 95.16 % | **491 / 519 = 94.61 %** |
| version 3 valid (405) | v1 | 3,704 / 3,892 = 95.17 % | 3,704 / 3,942 = 93.96 % |
| | run 1 candidate | 3,716 / 3,892 = 95.48 % | 3,716 / 3,914 = 94.94 % |
| | **control** | **3,660 / 3,892 = 94.04 %** | 3,660 / 3,828 = 95.61 % |
| Game 2 benchmark (32), reported only | v1 | 93.3 % | 93.0 % |
| | run 1 candidate | 97.3 % | 93.3 % |
| | control | 290 / 299 = 96.99 % | 290 / 317 = 91.48 % |

- Game 1 precision: control -2.8 points, run 1 -3.5 points. Both over the 1-point limit. Without any Game 2 frame
  the drop is almost as large, so the Game 2 frames explain at most a small part of it (0.7 points, 9 boxes,
  which is within what two runs of the same recipe could differ by; not measured).
- The control also loses 1.1 points of recall on version 3 valid (over the limit as well); run 1 did not.
- Not measured: which boxes the control adds on the Game 1 frames (run 1's 28 extra boxes were mostly real,
  unlabelled people at the boards). The reading fixed in advance does not depend on it.

## 2. For information: the three VALIDATION clips (FRESH_14 / 15 / 21)
| detector, ball threshold | wrong SEEN | correct SEEN | flight detected | false ball boxes (on a player) |
|---|---|---|---|---|
| v1 @ 0.30 | 1 | 686 | 108 / 156 | 222 (33) |
| run 1 candidate @ 0.30 | 2 | 906 | not counted | not counted |
| run 1 candidate @ 0.45 | 0 | 877 | 132 / 156 | 54 (10) |
| control @ 0.30 | 3 | 741 | 117 / 156 | 233 (50) |
| control @ 0.45 | 0 | 716 | 106 / 156 | 172 (10) |

The gain on the ball (more correct SEEN, more flight frames found, far fewer false boxes) comes with the Game 2
frames: the control, trained without them, is close to v1 on the ball. Three clips, VALIDATION only; MEASURE
was not looked at.

## 3. For information: rule (f), speed
Same three clips, v1 and control alternating: v1 0.3980 s/frame, control 0.3977 s/frame, ratio 0.9991. Not slower.

## What this means
- The Game 2 frames help the ball and are not what breaks the person check.
- The new recipe (`rfdetr` library on Modal, as written in `config/detector_train.yaml`) gives a detector that
  boxes more people the labels do not have, on Game 1 frames, with or without the Game 2 frames.
- Not known: which part of the recipe does it (early stop on a different measure than the checkpoint rule,
  multi-scale training, augmentation, or the difference to Roboflow's hosted training in general).
- One run is left. A recipe change must be recorded in DECISIONS before it starts.

## Not done
- MEASURE: not looked at (unspent).
- Epoch files of both runs are still on the Modal volume (not pruned).
- Outputs stay on the Mac (`~/spana-ball-run/retrain_g2/run2/persons_ctl2.json`, `step6_ctl/`); not committed.
