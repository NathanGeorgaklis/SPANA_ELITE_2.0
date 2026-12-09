# Detector retraining, step 4: the training tool for Modal (2026-12-09)

Branch `detection/ball-retrain-modal-v1` (from `detection/ball-retrain-frames-v1`). Nothing was trained on real
data, no GPU time was bought, nothing was uploaded to Modal. Pass rules, split, seed, limits: DECISIONS 2026-12-09.

## What was built
| file | what it does |
|---|---|
| `config/detector_train.yaml` | the recipe: RF-DETR medium at 1280 from the public COCO checkpoint (as detector v1), seed 20261209, 100 epochs with early stopping (patience 15), 2 x 8 = 16 images per step, flip + NEW motion blur |
| `tools/detector_train.py` | `check` (dataset layout), `train` (the library's training with the recipe; a stopped run continues), `pick` (the run's checkpoint) |
| `config/modal_detector.yaml`, `tools/modal_detector.py`, `tools/modal_detector_plan.py` | run those commands on a Modal A10G GPU with the dataset on a Modal volume (pattern of `tools/modal_reid.py`) |
| `tests/test_detector_train.py` | 29 tests |

- **Motion blur**: Albumentations `MotionBlur`, kernel 5-21 px, on 25 % of training pictures (untuned prior). It
  blurs the whole picture along one line, as a pan or a fast ball does. Only flip and motion blur are accepted by
  the recipe loader: anything that changes colour is refused (kit colour).
- **Checkpoint = best mAP50 on the valid split** (the recorded rule). The library's own "best" file is chosen by
  mAP50:95, so the tool keeps every epoch and `pick` takes the epoch with the highest `val/ema_mAP_50` in the run's
  `metrics.csv` (tie: the earlier epoch), then writes that epoch's averaged (EMA) weights as a plain weights file with
  a `.pick.json` (epoch, value, sha256, the whole table).
- **Fail closed**: wrong categories or order, a missing picture, a box outside its picture, a frame in two splits,
  another library version, a run directory started with another recipe or dataset: refused.

## What was verified, and how
The installed library (rfdetr 1.12.1, as on the Mac) was read and then run in the cloud sandbox on a made-up
14-picture dataset with the SMALLEST model, on CPU, without the COCO start weights (the download host is blocked in
the sandbox). This proves the plumbing, not accuracy:
- the training call accepts the recipe (seed, motion blur, every epoch kept) and writes `val/ema_mAP_50` per epoch;
- a run with its newest epoch removed continues from the epoch before and finishes;
- an epoch file's averaged weights are bit-identical to the library's own `last_ema.pth` of the same epoch;
- `pick` writes a weights file the library loads and predicts with (`pretrain_weights=`, as
  `spana/detection/rfdetr_local.py` loads detector v1);
- `tools/modal_detector.py` imports under modal 1.6.4 and registers `train`, `pick`, `check`.

## NOT verified (first real run will show)
- GPU memory: medium at 1280 with 2 pictures per step on an A10G (24 GB) is expected to fit, not measured.
- Speed and cost. Estimate only: about 1,260 training pictures, roughly 5-8 minutes per epoch, so 4-13 hours for a
  run that stops early or runs all 100 epochs; an A10G on Modal is about US$1.10 per hour: roughly US$5-15 per run.
- The COCO start weights download on Modal, and the Modal image build.
- Disk: every epoch file is about 0.5 GB (up to ~50 GB on the Modal volume until `pick --prune`).

## Still needed before training (step 5)
1. Nathan's box review in `spana-elite-g2-retrain` (step 3).
2. A dataset builder (small code task): version 3's frozen labels + the reviewed Game 2 frames -> the COCO folder
   `check` accepts (train = version 3 train + Game 2 TRAIN-clip frames; valid = version 3 valid; test = the two
   platform test frames).
3. Nathan's cost go-ahead. At most 3 runs.
After a run: ONNX export and a model record with the existing tools, then threshold and run choice on the three
VALIDATION clips, then MEASURE once.
