# Detector retraining, step 6: threshold on VALIDATION, then MEASURE once (2026-12-09)

Branch `detection/ball-retrain-step6-v1` from `detection/ball-retrain-run1-v1` (de455f7). Nathan, 2026-12-09:
"option A, go ahead with step 6": run 1 is used as it is (stopped early at epoch 28; chosen checkpoint = epoch 27 by
the recorded rule; weights sha256 7888d642...). There is one run, so there is no choice between runs.
Rules: DECISIONS 2026-12-09 (pass rules). Nothing in them is changed here.

## METHOD — written and committed BEFORE anything below is run

The rules row fixes what is judged. These are the working details it does not spell out; each follows how the
saved baseline (ball-bar-v1) was produced. Scripts and their settings live on the Mac
(`~/spana-ball-run/retrain_g2/step6/`, analysis only, like `ball_det_diag/`); nothing the product reads changes.

1. **Candidate as a local model.** `tools/export_rfdetr_onnx.py` at 1280 and `tools.local_model_record write
   --like models/rfdetr_v1.json` -> `models/rfdetr_g2r1.json` (name says: candidate, measurement only, not adopted).
   Check before any run: the weights load in the local backend and the torch (MPS) output on one VALIDATION-clip
   frame is non-empty with the four classes. No hosted copy exists, so there is no "agree" check.
2. **Pipeline per file, as the baseline runs:** `detect --backend local --runtime torch --device mps --ball-out`
   -> `track` -> `ball --tracks` -> `ball-path` -> `tools.ball_score`, code and `config/default.yaml` of this branch
   (identical to tag `ball-bar-v1` for `spana/`, `config/default.yaml`, `config/ball_score.yaml`: checked by diff).
   The player tracks are made from the CANDIDATE's person boxes (not reused from detector v1): the candidate would
   replace the whole detector, so the ball tracker must be fed what it would really get.
3. **Thresholds 0.30, 0.35, ..., 0.60:** one detector pass at `ball.score_min` 0.30; the saved ball boxes filtered
   to >= t are the detector's output at t (argument and exact-reproduction check in
   `records/ball_detector_flight_fp_2026-12-08`); then `ball`, `ball-path` and the scorer with a run-time copy of
   `config/default.yaml` in which only `ball.score_min` differs.
4. **Threshold choice, VALIDATION clips only (FRESH_14, FRESH_15, FRESH_21), rule as recorded:** among the seven
   values, those whose pooled correct SEEN is >= 98 % of detector v1 at 0.30 on the same three clips (v1 = the saved
   ball-bar-v1 documents, scored again with the same scorer); of those the fewest pooled wrong SEEN; tie = the lower
   value. If NO value reaches 98 %: stop and report; nothing goes to MEASURE.
5. **The chosen threshold is committed (this record) before any MEASURE file is run with the candidate.**
6. **MEASURE, once:** FRESH_23..34, FRESH_02, FRESH_07..10 and the whole files G2H2_S0..3 (their labelled windows
   are what is scored; the whole file is run because the path is decided over the whole file, as in the baseline).
   The four G2H2 files are about 13 minutes each: about 3 hours of Mac time each. Not a full match; the same files
   the baseline ran.
7. **Rules (a) and (d):** `ball_det_diag/diag_saved.py`'s method unchanged (scorer radius, flight = 1 diameter per
   frame or more, false box = label VISIBLE elsewhere or OUT, HIDDEN left out, spare balls not counted, "on a
   player" = inside a tracked player box of the same run), restricted to the MEASURE files, boxes >= the chosen
   threshold. First check: with detector v1's saved documents it must give 157 / 320, 939 and 627.
8. **Rules (b) and (c):** the scorer. First check: v1's saved documents give 26 wrong SEEN and 3,865 correct SEEN.
9. **Rule (e), persons as one class** (player + goalkeeper + referee; confidence 0.50, IoU 0.50): the local backend
   for BOTH detectors on the same frames (v1 is run again locally so both go through the same code), greedy matching
   by score, on (i) the Game 1 frames of the frozen DEV benchmark and (ii) version 3's valid split (405 frames).
   Recall and precision each: candidate >= v1 minus 1.0 percentage point. The benchmark's Game 2 frames: reported.
10. **Rule (f):** `detect` wall time per frame, torch on MPS, the same Mac, on the three VALIDATION clips, v1 and
    candidate alternating clip by clip, nothing else running on the GPU. Candidate <= 1.10 x v1 (sum over the clips).
11. **Fallback, detector v1 at 0.60:** the saved `ball_det_diag/thr_0.60` documents of the same MEASURE files, judged
    by the same six rules ((e) and (f) are v1 against itself: no change).
12. Nothing is re-run to get a better number. A crash is resumed, and said.

## RESULTS
(filled in below, in order)
