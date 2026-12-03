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

## Checks F, G and H for v2a: protocol (2026-12-03, recorded BEFORE any run; nothing measured yet)

Nathan's decision, 2026-12-03 (DECISIONS): run checks G / H next. v2a WITH tiling was what the hard negatives were
for. This is EVIDENCE ONLY: v2a failed check A and stays not adopted whatever these runs show; `detector.model_id`,
`detector.dataset_version` and `ball.tile_size_frac` (0) do not change. Nothing is tuned: ONE setting, the one of
`records/ball_tiling_v1_2026-11-23` (`tiling_on.config.yaml` = config/default.yaml with `ball.tile_size_frac` 1.0).
DEV clips, local backend only, on Nathan's Mac (no footage in the cloud session). No EVAL.

### What is read from the result (rules of DECISIONS 2026-11-23 / 2026-11-24, unchanged)
Same five labelled clips and labels as before: FRESH_02 / 05 / 07 v1, FRESH_08 v2, FRESH_03 v2. None is unseen, so
all three are regression checks.

| check | v1 today | rule for v2a |
|---|---|---|
| F. ball path, untiled | pooled coverage 0.687 (631 / 918); wrong SEEN 0, 0, 0, 0, 1 | pooled coverage >= 0.737; no clip with more wrong SEEN |
| G. ball path, tiled | pooled coverage 0.706; wrong SEEN 42, 0, 0, 17, 1 (60) | the tiling rule: pooled coverage >= 0.737 AND no clip with more wrong SEEN than untiled v1 (0, 0, 0, 0, 1) |
| H. the diagnosed objects, tiled, FRESH_02 / 08 | 7 accepted false stretches (6 with SEEN frames), 129 + 17 accepted false detections | none accepted |

v1's figures are the saved runs (`~/spana-ball-run/`, `~/spana-ball-run/tile/`); v1 is not re-run. The ball tracker,
the ball path, the scorer and the player tracks are the same as in those runs: only the ball detections change.
The player tracks are the EXISTING ones (made from detector v1's person view): persons are out of scope here, and
reusing them keeps the body rule's input identical.

Reading, fixed now: H with false objects still accepted on FRESH_02 / 08 means the hard negatives, shown at
full-frame scale in training, did not carry over to tile scale; v2b (scale copies) is then the variant that trains
at that scale. H clean and G within its rule would mean the new data does work at tile scale. Either way the next
step is Nathan's decision, and only an unseen clip (check I) is independent evidence.

### Step 0: detector v2a as a local model (`tools/local_model_record.py`, new; tests/test_local_model_record.py)
The local backend loads a detector from a model record with pinned sha256 (`models/rfdetr_v1.json`). For v2a:

    # a. download v2a's checkpoint from Roboflow (as for v1, records/local_inference_2026-11-16) to
    #    models/rfdetr_v2a/weights.pt   (never committed)
    # b. export, same settings as v1's 1280 export
    python tools/export_rfdetr_onnx.py --weights models/rfdetr_v2a/weights.pt --variant medium --num-classes 4 \
        --resolution 1280 --out models/rfdetr_v2a/rfdetr-medium-1280.onnx
    # c. the record (architecture, class order and licence taken from v1's record; hashes from the files)
    python -m tools.local_model_record write --like models/rfdetr_v1.json --out models/rfdetr_v2a.json \
        --weights models/rfdetr_v2a/weights.pt --onnx models/rfdetr_v2a/rfdetr-medium-1280.onnx \
        --name "SPANA detector v2a (RF-DETR medium, football: ball / goalkeeper / player / referee); NOT ADOPTED, measurement only" \
        --source "roboflow:nathans-workspace-9brdc/spana-elite-3-rfdetr-medium-t1 (training 065c8d9b3382f94f9bfa, dataset version 3); weights via the Roboflow model weights download" \
        --version spana-elite-3-rfdetr-medium-t1 \
        --validation "records/detector_retrain_task5_2026-12-02/RECORD.md: agreement with the hosted model on version 3's valid split"
    # d. local v2a against hosted v2a on the 405 valid frames (cached hosted predictions and cached images of the
    #    task-5 scoring run; TRAIN_M001; nothing is sent anywhere)
    python -m tools.local_model_record agree --model-record models/rfdetr_v2a.json --runtime torch --device mps \
        --pred runs/detector_v1/nathans-workspace-9brdc_spana-elite-3-rfdetr-medium-t1/predictions.json \
        --out runs/detector_v1/v2a_local_agreement.json

`agree` reports, at `detector.confidence` 0.50 and `detector_eval.match_iou` 0.50, how many hosted boxes the local
model also gives (same class), the median IoU and score difference, and the reverse. Reference: local v1 gave 820 of
823 hosted boxes at IoU >= 0.7, median IoU 0.953, median score difference 0.014. The figures are pasted here BEFORE
any F / G / H run. A clearly lower agreement means the export or the record is wrong: F / G / H are then not run
until it is explained. `models/rfdetr_v2a.json` is committed with the result (weights and ONNX are not).

### Runs (per clip: CLIP = the label folder's name, VIDEO = the clip, TRACKS = its existing player tracks)

    OUT=~/spana-ball-run/v2a; TILE=records/ball_tiling_v1_2026-11-23/tiling_on.config.yaml; mkdir -p $OUT/tile
    LOCAL="--backend local --dataset-config config/roboflow.yaml --model-record models/rfdetr_v2a.json --runtime torch --device mps"
    # untiled (check F; also the baseline of the diagnostic)
    python -m spana.cli detect $LOCAL --video $VIDEO --config config/default.yaml \
        --out $OUT/$CLIP.det.json --ball-out $OUT/$CLIP.balldet.json
    python -m spana.cli ball --video $VIDEO --config config/default.yaml --detections $OUT/$CLIP.balldet.json \
        --tracks $TRACKS --out $OUT/$CLIP.ball.json
    python -m spana.cli ball-path --ball $OUT/$CLIP.ball.json --config config/default.yaml --out $OUT/$CLIP.path.json
    # tiled (checks G and H)
    python -m spana.cli detect $LOCAL --video $VIDEO --config $TILE \
        --out $OUT/tile/$CLIP.det.json --ball-out $OUT/tile/$CLIP.balldet.json
    python -m spana.cli ball --video $VIDEO --config $TILE --detections $OUT/tile/$CLIP.balldet.json \
        --tracks $TRACKS --out $OUT/tile/$CLIP.ball.json
    python -m spana.cli ball-path --ball $OUT/tile/$CLIP.ball.json --config config/default.yaml \
        --out $OUT/tile/$CLIP.path.json

The person detections (`*.det.json`) are a by-product and are not used. Order: FRESH_02 and FRESH_08 first (checks G
and H are about them), then FRESH_05 / 07 / 03. About 0.44 s a frame untiled and 1.2 s tiled: about 75 min for the
five clips (2735 frames).

Scoring, once, all five clips in one call each (labels: FRESH_02 / 05 / 07 `v1`, FRESH_08 / 03 `v2`):

    python -m tools.ball_score --clip data/ball_labels/<clip>/<v> $OUT/<clip>.path.json $OUT/<clip>.ball.json \
        [--clip ... x5] --out $OUT/score_untiled.json                                   # check F
    python -m tools.ball_score --clip data/ball_labels/<clip>/<v> $OUT/tile/<clip>.path.json \
        $OUT/tile/<clip>.ball.json [--clip ... x5] --out $OUT/score_tiled.json          # check G

Check H, FRESH_02 (labels v1) and FRESH_08 (labels v2):

    python -m tools.diagnostics.ball_tiling_fp inspect --labels data/ball_labels/<clip>/<v> --video $VIDEO \
        --tiled-dir $OUT/tile --baseline-balldet $OUT/<clip>.balldet.json --config $TILE \
        --dataset-config config/roboflow.yaml --model-record models/rfdetr_v2a.json --runtime torch --device mps \
        --out $OUT/tile_fp
    python -m tools.diagnostics.ball_tiling_fp summarise --out $OUT/tile_fp

If any false object is accepted, its contact sheet (`$OUT/tile_fp/<clip>_fp_sheet_*.jpg`) is looked at by Nathan
and given a category, as on 2026-11-24, and compared with the objects of `docs/BALL_TILING_FP_FINDINGS.md`.

### Result of step 0 (Nathan's Mac, 2026-12-03, run from the cloud session attached to the Mac; code 51fcb24)
- Weights: `models/rfdetr_v2a/weights.pt`, sha256 ffbee96d... (Roboflow model weights download for
  `spana-elite-3-rfdetr-medium-t1`). ONNX export at 1280 with `tools/export_rfdetr_onnx.py`: sha256 eaeecf9b...,
  input (1, 3, 1280, 1280), outputs `dets` (1, 300, 4) and `labels` (1, 300, 5), as for v1.
- `models/rfdetr_v2a.json` written by `tools.local_model_record write` (committed; weights and ONNX are not).
- Agreement, local v2a (torch, MPS) against hosted v2a, the 405 valid frames, confidence 0.50, IoU 0.50
  (`runs/detector_v1/v2a_local_agreement.json` on the Mac; pasted from the tool's output):

| | v2a local | v1 local, for reference (2026-11-16, IoU 0.7) |
|---|---|---|
| hosted boxes also given by the local model | 4082 / 4084 = 0.9995 | 820 / 823 = 0.996 |
| median IoU | 0.9557 | 0.953 |
| median score difference | 0.0134 | 0.014 |
| player / goalkeeper / referee / ball | 3323 / 3323, 175 / 175, 344 / 344, 240 / 242 | |
| local boxes >= 0.50 with a hosted box (any score) | 4199 / 4203 = 0.999 | |

  The local model has 119 more boxes at 0.50 or above than the hosted one (4203 against 4084); all but 4 have a
  hosted twin, so their hosted score is just under 0.50: a small score offset, not other detections. Agreement is as
  good as v1's, so the F / G / H runs go ahead.

### Result of checks F, G and H (Nathan's Mac, 2026-12-03 16:50 to 18:03; code 51fcb24; scored once)
Run by `runs/v2a_fgh/run.sh` on the Mac (the commands above, one clip after another; videos
`~/Downloads/SPANA_fresh_clips/`, player tracks `~/spana-ball-run/<clip>.tracks.json`, FRESH_03's in
`~/spana-ball-run/unseen/`). Outputs in `~/spana-ball-run/v2a/` (`score_untiled.json`, `score_tiled.json`,
`tile_fp/`), not committed. Numbers pasted from the tools' output. Labels as frozen: FRESH_02 / 05 / 07 v1,
FRESH_08 v2, FRESH_03 v2. v1's columns are its saved runs.

Check F, untiled (coverage; wrong SEEN / SEEN answers):

| clip | v1 | v2a |
|---|---|---|
| FRESH_02 | 0.279; 0 / 36 | 0.279; 0 / 36 |
| FRESH_05 | 0.946; 0 / 123 | 0.915; 0 / 119 |
| FRESH_07 | 0.798; 0 / 99 | 0.790; 0 / 98 |
| FRESH_08 (v2) | 0.370; 0 / 60 | 0.500; 10 / 91 |
| FRESH_03 (v2) | 0.839; 1 / 314 | 0.885; 3 / 333 |
| pooled | 0.687; 1 / 632 | 0.723; 13 / 677 (bound 3.0 %) |

Check G, tiled:

| clip | v1 | v2a |
|---|---|---|
| FRESH_02 | 0.155; 42 / 62 | 0.364; 0 / 47 |
| FRESH_05 | 0.962; 0 / 125 | 0.977; 0 / 127 |
| FRESH_07 | 0.855; 0 / 106 | 0.774; 0 / 96 |
| FRESH_08 (v2) | 0.407; 17 / 83 | 0.531; 18 / 104 |
| FRESH_03 (v2) | 0.887; 1 / 332 | 0.925; 2 / 347 |
| pooled | 0.706; 60 / 708 | 0.764; 20 / 721 (bound 4.0 %) |

Check H (`ball_tiling_fp`, tiled v2a): FRESH_02: NO accepted false object (v1: 6 accepted false stretches, 5 with
SEEN frames, 129 accepted false detections); 20 false stretches rejected by the path (17 too short, 3 too short and
too sparse; longest 0.33 s). FRESH_08: 1 accepted false object, frames 287-320, 18 accepted detections, 1.1 s,
density 0.53, scores 0.31-0.53 (v1: 1 object, frames 313-331, 17 detections); 68 false stretches rejected. Bug
checks on the 18: all reproduced, no merge boost, no seam copy.

Verdicts by the rules recorded before the runs:
- **F FAILS.** Pooled coverage 0.723 < 0.737, and more wrong SEEN on FRESH_08 (0 -> 10) and FRESH_03 (1 -> 3).
- **G FAILS.** Pooled coverage 0.764 >= 0.737 holds, but wrong SEEN is above untiled v1 on FRESH_08 (18 against 0)
  and FRESH_03 (2 against 1).
- **H FAILS** on FRESH_08 (1 accepted false object); it holds on FRESH_02.
- Tiling stays OFF; v2a stays not adopted (check A, and now F to H).

What was looked at:
1. FRESH_02, tiled: the diagnosed body/kit object (42 wrong SEEN with v1) is no longer accepted, and the real ball's
   coverage is 0.364 (v1 tiled 0.155, v1 untiled 0.279). The hard negatives did carry over to tile scale here.
2. FRESH_08, tiled: v2a's accepted false object is NOT v1's. v1's (about x 710, y 407) is detected by v2a on 16
   frames and no longer forms an accepted stretch. The new one (about x 1306, y 422; contact sheet
   `tile_fp/..._fp_sheet_01.jpg`) is a small light spot in the structure behind the advertising boards; all 18 are
   also in v2a's untiled detections (several come from the full-frame pass alone); v1 detected it once in the clip,
   untiled and tiled. Category not assigned yet (Nathan, from the sheet).
3. FRESH_08, untiled, the 10 wrong SEEN (frames 277, 281, 283, 290-296, all WRONG_PHANTOM: the label says OUT): a
   different, moving object at the feet of a player beside the goalpost (about x 600 -> 510, y 520). Nathan first
   said of the crops that the frames were "labelled incorrectly"; this was read as the labels being wrong and a
   relabel was prepared (`tools/ball_labels_progress.py`, v2 answers preloaded as v3). CLARIFIED by Nathan the same
   day after going through the frames: there is nothing to correct, the labels v2 are right (his v3 export was
   identical to v2 on all 391 frames and was NOT frozen; there is no FRESH_08 v3). So the 10 are REAL wrong answers
   of untiled v2a: it reports a ball at a player's foot while the ball is out of the picture, steadily enough for
   the path to accept it. Untiled v1 has no wrong SEEN on this clip. Check F stands as scored. Category of the
   object not assigned yet.
4. FRESH_03: wrong SEEN at frames 288, 348, 768 untiled and 348, 768 tiled (all WRONG_POSITION; v1: 780 untiled,
   768 tiled). Not looked at.
5. Not diagnosed: FRESH_07 tiled coverage falls (0.855 -> 0.774), FRESH_05 untiled falls (0.946 -> 0.915).

Reading, by the rule fixed before the runs: H is clean where the mined hard negatives matched the failure type
(body/kit, FRESH_02) and G's coverage rule is met for the first time, so the new data does work at tile scale; but
v2a accepts a new background object on FRESH_08 that v1 did not, at full-frame scale too. None of this is
independent evidence (all five clips have been looked at). Next step: Nathan's decision.
