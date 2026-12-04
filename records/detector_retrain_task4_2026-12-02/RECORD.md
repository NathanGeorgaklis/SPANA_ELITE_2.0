# Detector retraining task 4: training v2a on dataset version 3 (2026-12-02)

Owner layer: player detection (the football detector). Plan: `docs/DETECTOR_BALL_RETRAINING_PLAN.md` section 5.
Adoption rule: DECISIONS 2026-11-24, recorded before any mining. Nothing here changes `detector.model_id`.

## Data
Dataset version 3 (`records/roboflow_version/version_3.json`): 1345 images, train 938 (TRAIN_M002 / M003 / M004),
valid 405 (TRAIN_M001), test 2. No DEV or EVAL frame.

## Recipe: detector v1's, unchanged
`rfdetr-medium`, COCO checkpoint, input 1280 (the version's own size, no online resize), 100 epochs with early
stopping (Roboflow defaults: patience 15), online augmentation horizontal flip p = 0.5 only. Roboflow's default recipe
for `rfdetr-medium` on version 3 (read 2026-12-02) is exactly this; it was submitted as given, with `epochs: 100`.
Detector v1 for comparison: training `9b0b72177c37bc0cd3aa` on version 2, 106 min.

## Run
Go-ahead: Nathan, 2026-12-02 ("yes, start the training"), after the estimate of 2.5 to 3 h and 5 to 6 credits.
Started from this session through the Roboflow connector: training `065c8d9b3382f94f9bfa` on
`nathans-workspace-9brdc/spana-elite/3`, status running.

## Next (task 5, not started)
Checks A to H of the plan on valid: BOTH detectors scored on version 3's valid split (405 frames), because v1's
recorded figures are on version 2's 295 frames and the new valid frames follow the one-ball rule.

## Result (read 2026-12-02 11:08 UTC): TASK 4 (v2a) DONE
Training `065c8d9b3382f94f9bfa` finished: 08:35:46 to 10:17:23 UTC = 102 min (v1: 106 min). Model id
`nathans-workspace-9brdc/spana-elite-3-rfdetr-medium-t1`. Roboflow's own figures on version 3's valid split: mAP50
90.8, precision 92.5, recall 83.3. They are NOT comparable with v1's 91.67 / 91.4 / 87.5, which are on version 2's
valid split (295 frames, without the mined hard frames). The comparison is task 5: both models on version 3's valid.
`detector.model_id` and `detector.dataset_version` in config/roboflow.yaml are unchanged (v1, 2).
