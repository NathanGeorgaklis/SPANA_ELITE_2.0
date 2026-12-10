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

### 0. Baselines reproduce (detector v1, saved ball-bar-v1 documents; nothing run)
| figure | recorded | got with the step 6 scripts |
|---|---|---|
| MEASURE wrong SEEN / correct SEEN (scorer) | 26 / 3,865 | 26 / 3,865 |
| MEASURE flight frames found | 157 / 320 | 157 / 320 |
| MEASURE false ball boxes / on a player | 939 / 627 | 939 / 627 |

The long files' baseline is read from the saved ball-bar-v1 score documents (`errclasses/score_both.json`,
`unseen_g2_random_v2/run/score.json`), as `analyse_threshold.py` did; their older saved path documents carry an
older schema and are not re-scored.

### 1. A mistake in the set-up, found and corrected before any result was taken
- First VALIDATION pass: 487 wrong of 488 answers. Not a result: the candidate's goalkeeper output was being read
  as the ball.
- Cause: a detector trained with the `rfdetr` library orders its outputs ball, goalkeeper, player, referee,
  (unused). Detector v1 (trained by Roboflow) has the unused slot FIRST. `local_model_record write --like` copied
  v1's order into the candidate's record.
- Shown, not assumed (`classmap.py`, 21 valid frames, raw outputs against labelled boxes): v1 index 1 = ball,
  2 = goalkeeper, 3 = player, 4 = referee; candidate index 0 = ball, 1 = goalkeeper, 2 = player, 3 = referee.
- Fix (commit 9ef0fdd): `tools.local_model_record write --output-classes` states the order (same class list as
  `--like`, refused otherwise); 1 new test, 11 pass. The candidate's record was written again
  (`models/rfdetr_g2r1.json`, order `ball, goalkeeper, player, referee, ""`).
- Everything made with the wrong order was set aside (`step6/wrong_class_order/`) and made again: the detector
  pass, the timing, the tracks, the paths. No MEASURE file had been run.

### 2. Rule (f), speed (three VALIDATION clips, 390 frames each, torch on MPS, alternating)
| | seconds per frame |
|---|---|
| detector v1 | 0.4074 |
| candidate | 0.4069 |
| ratio | 0.9986 (limit 1.10) -> **PASS** |

(The pass made with the wrong class order gave 1.0045.)

### 3. Threshold choice on the three VALIDATION clips (FRESH_14, FRESH_15, FRESH_21)
Detector v1 at 0.30 on these clips: 1 wrong SEEN, 686 correct SEEN. 98 % of 686 = 672.3.

| candidate at `ball.score_min` | wrong SEEN / answers | correct SEEN | keeps >= 672.3 | per clip wrong (14 / 15 / 21) |
|---|---|---|---|---|
| 0.30 | 2 / 908 | 906 | yes | 1 / 0 / 1 |
| 0.35 | 2 / 904 | 902 | yes | 1 / 0 / 1 |
| 0.40 | 2 / 897 | 895 | yes | 1 / 0 / 1 |
| **0.45** | **0 / 877** | **877** | yes | 0 / 0 / 0 |
| 0.50 | 0 / 712 | 712 | yes | 0 / 0 / 0 |
| 0.55 | 0 / 694 | 694 | yes | 0 / 0 / 0 |
| 0.60 | 0 / 841 | 841 | yes | 0 / 0 / 0 |

**Chosen by the rule: 0.45** (fewest wrong SEEN among the values that qualify; tie between 0.45, 0.50, 0.55 and
0.60 goes to the lower value). THE ONE CANDIDATE FOR MEASURE: weights 7888d642... at `ball.score_min` 0.45.

For information, same clips (these are VALIDATION figures, not the test):
- Detector v1 at 0.60 (the fallback): 1 wrong, 659 correct SEEN.
- Flight frames found: v1 at 0.30 108 / 156; candidate at 0.45 132 / 156.
- False ball boxes: v1 at 0.30 222 (33 on a player); candidate at 0.45 54 (10 on a player).
- Correct SEEN is not smooth in the threshold (877 -> 712 -> 694 -> 841): FRESH_14 alone goes 354 / 186 / 185 /
  340. Not looked into (it would be looking at VALIDATION beyond the rule); said so the MEASURE figure is read
  with that in mind.

### 4. Rule (e), person detection (run before MEASURE; no MEASURE file involved)
Persons as one class, confidence 0.50, IoU 0.50, both detectors through the local backend (`persons.py`).

| frames | | detector v1 | candidate | change | limit | |
|---|---|---|---|---|---|---|
| Game 1 benchmark (34) | recall | 492 / 516 = 95.3 % | 496 / 516 = 96.1 % | +0.8 | -1.0 | pass |
| Game 1 benchmark (34) | precision | 492 / 505 = 97.4 % | 496 / 528 = 93.9 % | **-3.5** | -1.0 | **FAIL** |
| version 3 valid (405) | recall | 3,704 / 3,892 = 95.2 % | 3,716 / 3,892 = 95.5 % | +0.3 | -1.0 | pass |
| version 3 valid (405) | precision | 3,704 / 3,942 = 94.0 % | 3,716 / 3,914 = 94.9 % | +1.0 | -1.0 | pass |
| Game 2 benchmark (32), reported only | recall / precision | 93.3 % / 93.0 % | 97.3 % / 93.3 % | | | |

**Rule (e) FAILS** on the Game 1 benchmark frames (precision). All six rules must pass, so by the recorded rules
this candidate does not go forward.

What the extra boxes are (diagnosis, `persons_diag.py`, `persons_sheet.py`; sheet looked at by Claude, not yet by
Nathan: `~/spana-ball-run/retrain_g2/step6/persons_fp_cand.jpg`):
- Not double boxes on one person: after the person view's merge (IoU 0.60) the precision drop is still 3.3 points
  (97.6 % -> 94.3 %).
- Boxes with no labelled person: detector v1 13, candidate 32 (28 of them nowhere near a label).
- Of the candidate's 28: about 15 are stewards in yellow vests standing at the advertising boards, all called
  "referee" (0.53-0.84); about 6 are other real people the benchmark does not label (staff in white on the pitch
  at a break, a person at the frame edge); about 4 are boxes cut by the frame edge; 2 are dark shapes on the grass
  that are not people.
- So most are real people who are not in the game, not invented ones. The benchmark's labels (and detector v1) leave
  them out; the candidate has learned to box them. The reviewed Game 2 frames are the likely source (not checked:
  whether stewards / people behind the boards were boxed in the review).
- This matters for the product whatever the rule says: a "referee" behind the boards is a person box the tracker
  would be given.

### 5. MEASURE: NOT RUN (stopped for Nathan's decision)
MEASURE may be looked at once. The candidate already fails rule (e), so spending the one look on it is Nathan's
call, not Claude's. Nothing of MEASURE has been run with the candidate.

The fallback (detector v1 at 0.60) on MEASURE, from the saved documents (no new run):

| rule | limit | detector v1 at 0.30 (baseline) | detector v1 at 0.60 (fallback) | |
|---|---|---|---|---|
| (a) flight frames found | >= 70 % | 157 / 320 = 49 % | 115 / 320 = 36 % | FAIL |
| (b) wrong SEEN, pooled | <= 26 | 26 | 3 | pass (per-file part not tabulated) |
| (c) correct SEEN | >= 3,788 | 3,865 | 3,489 | FAIL |
| (d) false ball boxes / on a player | < 939 / < 627 | 939 / 627 | 112 / 61 | pass |
| (e), (f) | | | same detector | pass |

The fallback fails (a) and (c): it does not go forward either.

### Not verified
- Why the candidate boxes stewards (the review of the Game 2 frames was not re-opened).
- The candidate on MEASURE: nothing. The VALIDATION figures of section 3 are the only ball evidence, on three
  clips of the training match.
- Rule (b)'s per-file part for the fallback.

---

## 6. Follow-up (Nathan: "option A, check my review for stewards first") — the review is NOT the source

Candidate stopped; MEASURE unspent. Checked on the Mac (`step6/review_sheet.py`, `review_top.py`, `persons_twin.py`;
sheets `review_referee.jpg`, `review_top.jpg`; looked at by Claude). Nothing trained, no label edited.

| question | answer |
|---|---|
| Are stewards or sideline people boxed in the frozen Game 2 review? | No. 48 of the 341 "referee" boxes viewed (evenly spaced): all are the referee or an assistant referee, except 3 tiles of one clip (FRESH_13) showing a person in dark clothes behind the goal. |
| The farthest person box of 48 reviewed frames (where sideline people would be) | players, assistant referees, goalkeepers; one doubtful box at a corner flag (FRESH_03 f774). No steward. |
| Does Game 2 show stewards at all? | Not in the frames viewed: a night match with empty boards. So the new frames carry no example of a steward left unboxed either. |
| Is boxing Game 1 stewards new? | No. Detector v1 has a box at the same place for 27 of the candidate's 28 unlabelled boxes; 11 of them are already at 0.50 or above in v1. The other 16 sit at 0.10-0.49 in v1 and at 0.50-0.92 in the candidate. |

Reading:
- The candidate did not learn a new kind of object from the review. It is more confident about people in general
  (recall is up on all three frame sets), and that lifts boxes detector v1 already half-made over the 0.50 line.
- Every "referee" box on a steward in the candidate was a "referee" box in v1 too (yellow vest = referee to both).
- NOT separated: whether the higher confidence comes from the 309 new frames or from the new training recipe
  (the `rfdetr` library on Modal instead of Roboflow's hosted training: multi-scale, motion blur, 28 epochs). Only a
  run on version 3 alone with the new recipe would tell them apart.
- The Game 1 benchmark labels do not include stewards and other people off the pitch, so rule (e) counts each as a
  false box. That is the rule as recorded; it is not changed.

Possible fixes for run 2 (none done; Nathan decides):
1. Negatives: add frames with stewards and sideline people from the four TRAIN matches, persons on the pitch boxed
   and the others left unboxed. Needs frame selection and a short review. Game 1 itself cannot be used: it is the
   benchmark.
2. A control run on version 3 alone with the new recipe, to learn whether the recipe or the data moved the scores.
   Uses one of the two runs left and fixes nothing by itself.
3. Three FRESH_13 frames with the person behind the goal boxed as "referee": small; could be left out of run 2 the
   same way the 14 ball frames were.

## 7. Before run 2 (Nathan 2026-12-10: steward negatives + leave out the doubtful FRESH_13 frames): the check
## that the TRAIN matches show stewards — they do NOT, in useful numbers

Checked on the Mac (`~/spana-ball-run/retrain_g2/run2/`: `train_unlabelled.py`, `probe_offpitch.py`,
`probe_check.py`, `probe_referee.py`; sheets looked at by Claude). Local detector only, sparse frames (one every
20 s) of the three TRAIN-split match videos (M002, M003, M004; M001 is the valid match). Nothing trained, selected,
uploaded or labelled.

| check | result |
|---|---|
| Unlabelled people on a third of the existing TRAIN frames (detector v1, floor 0.20) | 75 boxes on 313 frames (M004 47, M002 23, M003 5): substitutes warming up, bench staff, spectators, a few people in orange or hi-vis vests. They are already unboxed (= negatives) in the data both detectors trained on. |
| Candidate's person boxes off the grass mask, 1,031 sampled frames | M002 0, M003 11, M004 60. BUT this test cannot see the failure: on the Game 1 frames it flags 1 of the 28 unlabelled boxes (stewards stand on grass in front of the boards). Not usable as a selection rule. |
| Frames with the most "referee" boxes from the candidate, per match (9 each viewed for M002, M003) | real referees and assistants (yellow-green shirts in M002, orange in M003), the referees walking off at half time, one substitute in a yellow bib, bench staff in dark clothes. No steward in a yellow vest at the boards. M004's sheet was not produced (run ended before it). |

Reading:
- The TRAIN matches do not show the Game 1 kind of steward. In M002 the REFEREES wear yellow-green: "yellow upper
  body = referee" is what the labels teach, correctly, at those grounds.
- On the TRAIN grounds the candidate already leaves non-participants alone. Its extra boxes appear at a ground it
  has never seen. More negatives from the same three grounds are unlikely to change that.
- So the fix recommended in section 6 (steward negatives from TRAIN matches) cannot be done as described. Said to
  Nathan; no selection tool was built and no DECISIONS row written.

What is left (Nathan decides):
1. Control run: version 3 alone with the new recipe (no Game 2 frames). Tells whether the recipe or the new frames
   raised person confidence. If the control also fails rule (e) the recipe is the cause and the data is not; if it
   passes, the Game 2 frames are. About 1 hour of GPU, no labelling, MEASURE untouched. Uses run 2 of 3.
2. Steward footage from a match that is neither a benchmark, EVAL nor Game 3: none is in the project today; it
   would be a new licensed TRAIN match.
3. General non-participant negatives from the TRAIN matches (bench staff, substitutes): available, needs a
   selection tool and a review; no evidence it moves the Game 1 result.
