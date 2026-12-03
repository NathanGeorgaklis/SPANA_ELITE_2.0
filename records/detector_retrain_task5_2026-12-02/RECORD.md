# Detector retraining task 5: checks on valid and regression checks (2026-12-02, in progress)

Adoption rule: DECISIONS 2026-11-24 (recorded before any mining). Nothing is tuned here: `detector.confidence` 0.50,
`detector_eval.match_iou` as configured.

## Checks A to C: both detectors on version 3's valid split (405 frames, TRAIN_M001)
`tools/detector_eval.py` scores `detector.model_id` against the labels frozen for `detector.dataset_version`. Two
measurement configs, each config/roboflow.yaml with only those two keys changed:
- `v1_on_v3.roboflow.yaml`: detector v1 (`...spana-elite-2-rfdetr-medium-t1`), dataset version 3;
- `v2a_on_v3.roboflow.yaml`: detector v2a (`...spana-elite-3-rfdetr-medium-t1`), dataset version 3.
Labels: `records/roboflow_version/labels_20261202T062521Z.json` (the snapshot of `version_3.json`).
v1's recorded figures (ball recall 8-12 px 0.81, background called ball 13, recall player 0.952 / goalkeeper 0.642 /
referee 0.929) are on version 2's 295 valid frames; the rule compares v2a with v1 on the SAME frames, so v1 is
re-scored here. Note for reading the result: version 3's valid labels follow the one-ball rule on the 110 new frames
(spare balls unboxed), which v1 was not trained for.

## Result of checks A to C (Nathan's Mac, 2026-12-02; hosted inference, confidence 0.50, IoU 0.50)

Records: `records/detector_v1/eval_..._spana-elite-2-rfdetr-medium-t1_20261202T181355Z.json` (v1) and
`..._spana-elite-3-rfdetr-medium-t1_20261202T181923Z.json` (v2a). Same 405 frames, 304 ball labels.

| | v1 | v2a | rule | verdict |
|---|---|---|---|---|
| A. ball recall, short side 0-8 px | 1 / 12 | 1 / 12 | not lower | holds |
| A. 8-12 px | 55 / 93 = 0.591 | 50 / 93 = 0.538 | HIGHER | FAILS (lower) |
| A. 12-16 px | 101 / 120 = 0.842 | 99 / 120 = 0.825 | not lower | FAILS (lower) |
| A. 16-24 px | 52 / 62 = 0.839 | 52 / 62 = 0.839 | not lower | holds |
| A. >= 24 px | 15 / 17 = 0.882 | 15 / 17 = 0.882 | not lower | holds |
| ball recall, all sizes | 224 / 304 = 0.737 | 217 / 304 = 0.714 | | |
| B. background called ball | 33 | 25 | not higher | holds |
| ball precision | 0.872 | 0.897 | | |
| ball AP50 | 0.805 | 0.809 | | |
| C. player recall | 0.946 | 0.945 | drop <= 0.01 | holds |
| C. goalkeeper recall | 0.640 | 0.820 | drop <= 0.01 | holds (+0.18) |
| C. referee recall | 0.917 | 0.911 | drop <= 0.01 | holds |
| referee precision | 0.981 | 0.892 | (not in the rule) | background called referee 4 -> 31 |
| mAP50, all classes | 0.889 | 0.913 | | |

CHECK A FAILS: v2a does not find more small balls than v1 at the configured confidence; it finds 7 fewer balls in
all (5 at 8-12 px, 2 at 12-16 px) and calls less background a ball (33 -> 25). Ball AP50 is unchanged (0.805 /
0.809): the ranking of ball detections is no better, and at 0.50 v2a is more cautious. By the adoption rule recorded
on 2026-11-24, v2a is NOT adopted on this evidence. The rule is not revisited after seeing the result.
Side effects seen: goalkeeper recall much higher; referee precision lower (more background called referee).
Not yet known: how the two differ on the version-2 valid frames against the mined ones, at the ball layer's own
threshold (`ball.score_min` 0.30), and on the reviewer's marks (check D): `tools/diagnostics/v3_valid_breakdown.py`.

## Breakdown (`tools/diagnostics/v3_valid_breakdown.py`, Nathan's Mac, 2026-12-03; cached predictions, nothing tuned)

Ball, IoU 0.5:

| frames | threshold | v1 found / labels | v1 false | v2a found / labels | v2a false |
|---|---|---|---|---|---|
| all 405 | 0.50 (the rule) | 224 / 304 = 0.737 | 33 | 217 / 304 = 0.714 | 25 |
| version-2 valid, 294 | 0.50 | 199 / 225 = 0.884 | 13 | 192 / 225 = 0.853 | 8 |
| mined valid, 111 | 0.50 | 25 / 79 = 0.316 | 20 | 25 / 79 = 0.316 | 17 |
| all 405 | 0.30 (`ball.score_min`) | 234 / 304 = 0.770 | 82 | 235 / 304 = 0.773 | 88 |
| version-2 valid, 294 | 0.30 | 203 / 225 = 0.902 | 41 | 203 / 225 = 0.902 | 40 |
| mined valid, 111 | 0.30 | 31 / 79 = 0.392 | 41 | 32 / 79 = 0.405 | 48 |

Check D, a ball prediction on the reviewer's mark, mined valid frames, at 0.50 (v1 / v2a): match ball 11 / 12 of 62;
spare ball 4 / 3 of 12; shin/sock 1 / 0 of 13; crowd/background 0 / 1 of 14; body/kit 0 / 0 of 11; boot/foot 0 / 0 of
5; glove/hand 0 / 0 of 4; head 0 / 0 of 1. At 0.30: match ball 16 / 16; spare ball 6 / 3; shin/sock 3 / 3;
crowd/background 0 / 2; body/kit 0 / 1; boot/foot 1 / 1; glove/hand 1 / 0.

Reading:
1. On the hard balls the retraining changed NOTHING: both detectors find 25 of the 79 balls of the mined valid frames
   (0.316), and 11 / 12 of the 62 marked match balls. About 300 extra hard positives in train did not move it.
2. The loss in check A is on the version-2 frames at 0.50 only (199 -> 192): seven balls now score just under 0.50.
   At the ball layer's own threshold, 0.30, the two detectors are level everywhere (203 / 203, 234 / 235).
3. Check D cannot show the hard negatives' effect here: on the full frame v1 already puts no ball on the marked
   kit / boot / crowd objects (they were mined from the TILED detector). Only spare balls move a little (6 -> 3 of 12
   at 0.30). Whether v2a fires less on look-alikes at tile scale is checks G and H (tiled runs on FRESH_02 / 08).
4. So for the ball, v2a at full-frame scale is about the same detector as v1. The misses of small balls look like a
   limit of scale (the ball is 8 to 12 px at the detector's input), not of the amount of this kind of data.

## Where this leaves the plan (for Nathan's decision; nothing started)
- v2a is not adopted (check A, rule of 2026-11-24). `detector.model_id` stays v1.
- Untested and cheap: checks G / H, v2a WITH tiling on FRESH_02 / FRESH_08, on the local backend. This is what the
  hard negatives were for; it needs v2a's weights as a local model record (as `models/rfdetr_v1.json`,
  `records/local_inference_2026-11-16`).
- v2b (scale copies, plan 3c) is the planned variant that trains at tile scale; not built (the scale-copy generator
  is on the unmerged branch `detection/dataset-v3-builder`). About 5 to 6 credits a run.
- Parked tracker-side work (STATUS): the movement rule for spare balls, the grass check.
