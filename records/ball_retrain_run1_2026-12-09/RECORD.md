# Detector retraining: training run 1 started (2026-12-09)

Run 1 of at most 3. Nathan's cost go-ahead: 2026-12-09 ("cost approved, go ahead and start training run 1").
Rules: DECISIONS 2026-12-09. Recipe: `config/detector_train.yaml` as committed at 36a9bf3, unchanged.

## What was done
| step | result |
|---|---|
| code used | export of commit 36a9bf3 (`detection/ball-retrain-dataset-v1`) |
| dataset upload | Mac `dataset_v1` (428 MB) -> Modal volume `spana-detector`, `datasets/g2_retrain_v1` |
| check on Modal | passed; counts equal the Mac build (train 1,247 / valid 405 / test 2; same box counts per class) |
| run started | detached, `runs/g2_retrain_v1_run1`, GPU A10G, 2026-12-09 10:07 UTC |
| Modal app | ap-CVFNR2iy2Fx4FqBAg8UcAd |

## Measured on the first epoch (was unknown before)
- GPU memory: fits on the A10G at batch 2, resolution 1280.
- Pretrained COCO weights downloaded and checked (MD5); head re-initialised from 90 to 4 classes.
- Epoch 1: about 2.6 min training + 0.75 min validation = about 3.5 min.
- Projection, not measured: 100 epochs is about 6 hours (less if early stopping fires). Cost depends on Modal's
  A10G rate; not read from the bill yet.
- Epoch 1 validation (v3 valid, EMA weights): mAP50 0.661, mAP50:95 0.511. First epoch only; says nothing about
  the pass rules.

## Noted, not changed
- The library trains with its default per-batch multi-scale: each batch is resized to one of several sizes around
  1280 (log line "scales: [1440]" is the largest, used for loading). This is the library default the recipe was
  recorded with; it was not written out in `config/detector_train.yaml`. Not changed: no rule or recipe changes
  after training starts. Validation and the later export stay at 1280.

## Not done yet
- Run not finished. Checkpoint choice (`pick`, best mAP50 on v3 valid), weights download, ONNX export, model record.
- Step 6 (threshold on the three VALIDATION clips, then MEASURE once) and step 7.

---

# Run 1 ended (2026-12-09 11:15 UTC) — stopped early at epoch 28 of 100

| item | value |
|---|---|
| wall time | 68 minutes on the A10G (about 2.4 min per epoch; the 3.5 min / 6 h figure above was the slow first epoch) |
| epochs run | 28 (numbered 0-27) |
| stop reason | library early stopping, patience 15 |
| chosen checkpoint (rule: best mAP50 on v3 valid, EMA weights) | epoch 27, the last one: mAP50 0.9116, mAP50:95 0.7079 |
| weights | Modal `weights/g2_retrain_v1_run1.pth`, sha256 `7888d6427ceb2c0c6b86d175cdab861f0961943670566d2a3bd910ccbaa93c15` |
| epoch files | all 28 kept on the volume (not pruned), so the run can be continued |

## Finding: the early stop watched a different score from the one the checkpoint rule uses
- The library's early stopping watches mAP50:95. Its best was epoch 12 (0.7093); 15 epochs without a new best
  stopped the run.
- The recorded checkpoint rule uses mAP50. That score was still setting new bests when the run stopped:
  0.9016 (epoch 12), 0.9080 (16), 0.9092 (23), 0.9116 (27, the final epoch).
- So by the rule's own score the run was cut while still improving, slowly (+0.010 over the last 15 epochs).
- `config/detector_train.yaml` says "early_stopping: true, patience 15" without naming the score. The library
  offers no setting to make it watch mAP50.
- Not changed: no rule or recipe changes after training starts. Decision needed from Nathan (see STATUS).

## Not done
- No ONNX export, no model record, no step 6. Nothing scored on the VALIDATION clips or MEASURE.
- Cost not read from the Modal bill.
