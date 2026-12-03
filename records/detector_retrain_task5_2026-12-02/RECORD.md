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
