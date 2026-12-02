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
