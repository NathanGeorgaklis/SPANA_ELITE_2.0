# Ball detector: false ball on kit, missed ball in flight — diagnosis (2026-12-08)

Owner layer: ball tracking (detector only). Branch `detection/ball-flight-and-false-positives` from main at tag
`ball-bar-v1` (7bdc6de). The task text arrived cut off at "STEP 4 —": steps 1 to 3 are followed, with the standing
rules of CLAUDE.md. Material: the 35 labelled design files (23 + FRESH_23..34). The ~32 unseen Game 2 minutes are
not touched. No EVAL.

## STEP 1 — DIAGNOSIS (analysis only; no code, config or label change)

Method (scripts on the Mac, `~/spana-ball-run/ball_det_diag/`: `diag_saved.py`, `diag_raw.py`, `params.json`):
- Part 1, nothing run: the saved ball-detection documents of the scored runs (score >= 0.30) of all 35 files, against
  the frozen labels (scorer's radius) and the saved player tracks. 13,051 labelled frames, 9,956 VISIBLE.
- Part 2, detector re-run ONLY on short ranges (200 frames in all), every query's ball score kept down to 0.02, full
  frame and on the two frame-height tiles (`ball.tile_size_frac` 1.0). Ranges: A FRESH_32 274-302; B FRESH_30 60-74,
  108-122, 316-330, FRESH_17 131-145, FRESH_21 93-104, FRESH_15 79-100, FRESH_11 312-328; C FRESH_25 30-37, 371-378,
  FRESH_26 275-282, FRESH_29 80-87, FRESH_30 27-35. The saved sightings were reproduced on every frame.
  Same ranges also with the v2a weights (trained 2026-12-02, not adopted).

### The detector today
| | |
|---|---|
| Model | RF-DETR medium, 4 classes (ball / goalkeeper / player / referee), COCO start, `models/rfdetr_v1.json` (weights sha 8e030d40…) |
| Input | the whole frame resized to 1280 x 1280 (plain resize, no letterbox). A 1920 x 1080 frame reaches it at 0.67x across, 1.19x down |
| Tiling for the ball | OFF (`ball.tile_size_frac` 0). Measured 2026-11-23: wrong SEEN 1 -> 60 on five clips, not adopted |
| Ball threshold | request floor 0.10; ball view keeps `ball.score_min` 0.30 |
| NMS | the model has none (set prediction, 300 queries); the ball view merges ball boxes at IoU `ball.nms_iou` 0.30 |
| Training data | Roboflow dataset version 2: 875 frames, ALL 1280 x 720, three TRAIN matches (578 train, 295 valid); 641 ball boxes (414 in train), short side median 13 px (5th pct 9) |
| Training recipe | 100 epochs, horizontal flip only; no blur, scale or colour augmentation |
| Blurred balls in training | not counted anywhere (no tag). Frames were sampled about one per several seconds and frames with strong whole-frame blur were EXCLUDED (`prelabel.blur`, `excluded:blur`). Ball labels came from detector pre-labels reviewed by hand, so a streak the pre-labeller missed had to be added by hand. Expected: very few streaked balls. NOT verified by viewing the 641 boxes |
| White kit / socks as negatives | none on purpose. Players in kit are in every frame as unlabelled background, but no frame was picked for kit that looks like a ball. Version 3 (v2a) added 150 look-alike training frames (body/kit 16, shin/sock 15, boot/foot 22, head 9, …): v2a was not adopted (found fewer small balls) |

### All 35 files, saved detections (score >= 0.30)
Detector recall on VISIBLE frames (a ball box within the scoring radius): **7,802 / 9,956 = 0.784**.

| labelled ball speed (ball diameters per frame) | found / VISIBLE | recall |
|---|---|---|
| under 0.5 | 6,523 / 8,009 | 0.814 |
| 0.5 to 1 | 855 / 1,148 | 0.745 |
| 1 to 2 | 309 / 498 | 0.620 |
| 2 to 4 | 58 / 134 | 0.433 |
| 4 and more | 9 / 21 | 0.429 |
| flight (1 and more) | 376 / 653 | 0.576 |

By labelled short side: under 8 px 5 / 21; 8-12 px 326 / 627 = 0.52; 12-16 px 0.72; 16-24 px 0.77; 24 px and more 0.86.

False ball boxes (label VISIBLE elsewhere, or OUT; HIDDEN frames left out): **1,811 on 1,686 of 13,051 frames**
(423 on OUT frames). Scores: real ball median 0.86 (p10 0.61, p25 0.80); false median 0.44 (p75 0.62, p90 0.75).

| where the false box sits | boxes | score median | score >= 0.50 | score >= 0.70 | size px (median) |
|---|---|---|---|---|---|
| not on a player (lines, crowd, boards, spare balls not labelled as such) | 799 | 0.56 | 467 | 228 | 22 |
| boot / foot (bottom tenth of a player box) | 370 | 0.42 | 126 | 25 | 22 |
| shorts / thigh | 349 | 0.38 | 55 | 11 | 32 |
| shin / sock | 151 | 0.40 | 44 | 8 | 22 |
| upper body | 122 | 0.40 | 25 | 1 | 20 |
| head | 20 | 0.42 | 6 | 1 | 20 |

The body part is read from the position inside the tracked player box, not by eye. "Not on a player" includes the
spare balls of FRESH_13 / 14 / 20 (long steady runs at 0.63-0.89), which are real balls, not kit.

Persistence: 657 false objects; 409 last one labelled frame, 128 last three or more, 24 last ten or more. On a
player, 29 runs of five or more frames; 13 of them move 30 px or more (the class A pattern).

What a score threshold alone would do to the detections (not yet the path):

| `ball.score_min` | real-ball boxes kept | false boxes kept |
|---|---|---|
| 0.30 (today) | 7,806 (100 %) | 1,811 (100 %) |
| 0.40 | 96.9 % | 59.0 % |
| 0.50 | 93.9 % | 39.9 % |
| 0.60 | 90.6 % | 27.1 % |
| 0.70 | 85.5 % | 15.1 % |
| 0.80 | 75.4 % | 5.8 % |

### Class A — a moving non-ball object followed as the ball (FRESH_32 282-299, 10 wrong)
- What it is (frames viewed): a walking player's white shorts, blurred by the camera pan into a soft white blob.
- Size 22-30 px, the same as the ball in that clip (18-25 px); 0.17-0.28 of the player's height.
- Score 0.38-0.80 on frames 282-291 (0.43, 0.46, 0.47, 0.53, 0.30, 0.38, 0.58, 0.80, 0.55, 0.39), then 0.12-0.25, then
  0.38 at 299. Above 0.30 on 11 of 18 frames; the path bridges the rest.
- Tiles see it too (0.50, 0.32, 0.44, 0.72, …, 0.63). v2a too (0.35-0.68 full frame, up to 0.72 on tiles).
- No real ball competes: the label is OUT.

ROOT CAUSE: the detector cannot tell a ball-sized blurred white blob from a ball; its ball evidence is "small,
round, pale", and motion blur removes the texture that separates them. One peak reaches 0.80, the real ball's median.
FAILING LAYER: detector (ball / non-ball discrimination).
FIX: training data — moving kit of ball size as negatives (the frame carries the player box, no ball box).
A threshold can thin the run (5 of 11 boxes are under 0.45) but not remove it (0.53, 0.58, 0.80, 0.55 remain).
TEST: FRESH_32 282-299 no ball box >= score_min on 3 consecutive frames; false boxes on players across the 35 files.

### Class B — ball missed in flight after a kick
45 labelled flight frames (1 diameter per frame or faster) inside the seven ranges:

| detector output at the ball | full frame | tiles | v2a full frame |
|---|---|---|---|
| nothing, or under 0.02 | 8 | 10 | 6 |
| 0.02 to 0.10 | 16 | 15 | 14 |
| 0.10 to 0.30 (under the threshold) | 8 | 8 | 7 |
| 0.30 and more | 13 | 12 | 18 |

Slow frames (under 0.5 d / frame) in the same ranges: 39 of 43 at 0.30 and more.
- So in 24 of 45 flight frames the model gives effectively no ball output; in 8 a weak one. Nothing is removed by
  NMS: no stronger ball box overlaps the ball on any of these frames.
- What the ball looks like (frames viewed, FRESH_30 113-118, FRESH_17 137-141): a pale streak 2 to 3.5 ball
  diameters long and about half a diameter wide, low contrast, 50-80 px long at 1080p; the label boxes around it are
  16-48 px on the short side. It is not small: resolution is not the limit. It no longer looks like a ball.
- The detector returns when the streak shortens (FRESH_17 142-145: 0.30, 0.53; FRESH_21 101: 0.65).
- While the ball is unseen, something else scores 0.32-0.72 (a boot or the kicker's foot at the spot the ball left:
  FRESH_30 63, 118-119, 324-325), which is what the path then answers.

ROOT CAUSE: streaked balls are outside what the detector was trained on (no streak labels to speak of, blurred
frames excluded, no blur augmentation). FAILING LAYER: detector (recall on motion-blurred balls).
FIX: training data — labelled in-flight streaks, plus motion-blur augmentation. Inference settings cannot create an
output the model does not produce: tiling changes nothing (12 vs 13), a threshold of 0.10 would add at most 8 of 45.
TEST: recall on flight frames (0.576 today on 653 frames; 0.43 at 2 d / frame and faster); the wrong SEEN of
FRESH_30 68, 118-119, 324-326 gone.

### Class C — the last one or two sightings before the ball is lost (7 wrong)
| frames | at the real ball (full frame) | on the tiles | strongest other ball box |
|---|---|---|---|
| FRESH_25 34 | 0.28 | 0.80 | 0.38, 124 px away |
| FRESH_25 375-376 | 0.23, 0.08 | 0.07, 0.02 | 0.33, 0.30 at 13-19 px (just outside the radius) |
| FRESH_26 279 | 0.27 | 0.33 | 0.36, 106 px away |
| FRESH_29 84 | 0.02 | 0.64 | 0.49, 11 px away (box off the ball as it is covered) |
| FRESH_30 31-32 | 0.28, 0.02 | 0.91, 0.74 | 0.66, 0.67 (a head) |

- The real ball's score falls under 0.30 as a player starts to cover it (0.87 -> 0.28 -> 0.19 in three frames),
  and on the same frame a nearby look-alike is at 0.30-0.67.
- Tiles keep the real ball on 4 of the 7 frames (FRESH_25 34, FRESH_29 84, FRESH_30 31-32). v2a full frame keeps
  2 (FRESH_25 34 at 0.54, FRESH_30 31 at 0.91).
- A threshold of 0.40 would drop the look-alike on 4 of 7 (0.38, 0.33, 0.30, 0.36).

ROOT CAUSE: weak score on a partly covered ball, with a look-alike above the threshold beside it.
FAILING LAYER: detector (partial occlusion + look-alikes). FIX: partly a threshold (up to 4 of 7), partly tiles
(up to 4 of 7), fully only with training data (partly covered balls; heads / boots as negatives).
TEST: the 7 frames; wrong SEEN in the last two frames of a stretch across the 35 files.

### What step 1 supports for step 2
| option | A (10) | B (6) | C (7) | verdict |
|---|---|---|---|---|
| tiles / resolution | no: the tiles see the shorts too | no: 12 vs 13 of 45 | up to 4 | supported for C only; failed its adoption rule on 2026-11-23 (1 -> 60 wrong SEEN) |
| higher ball threshold | thins it, the peak stays | no (the false box at the kick spot is 0.32-0.72) | up to 4 | worth measuring: cheap |
| lower ball threshold | worse | at most 8 of 45 frames | worse | not supported |
| NMS setting | - | - | - | not involved in any of the 23 |

## STEP 2 — plan, written before measuring
Option measured: `ball.score_min` 0.40, 0.50, 0.60 (0.30 = ball-bar-v1). Three values chosen from the table above
before any path is re-run; nothing else changes.
- How: the ball view keeps boxes >= score_min and then merges them; a box kept at 0.30 with a score >= t is kept at t
  (it can only be suppressed by a higher-scored box, which is also >= t). So the saved ball detections filtered to
  >= t ARE the detector's output at score_min t: no detector re-run is needed. Then `ball --tracks`, `ball-path`,
  the scorer, each with a run-time copy of config/default.yaml in which only `ball.score_min` differs. Player tracks
  reused. All 35 files. config/default.yaml is not changed by the measurement.
- Acceptance (the task's): wrong SEEN rises on no file by more than 1, AND pooled wrong SEEN falls. Baseline
  ball-bar-v1: 16 / 4,982 on the 23 files + 23 / 2,161 on FRESH_23..34 = 39 / 7,143.
- Reported with it: per class removed / remaining, correct SEEN, coverage, detector recall on VISIBLE and on flight
  frames, false boxes. Runtime per frame does not change with a threshold.
- Tiling is NOT re-measured in this step unless Nathan asks: step 1 supports it for class C only (at most 4 of 23),
  it costs 3 detector passes per frame (~1.2 s on the Mac; about 5 h for the 31 short files, more than a day with the
  four long second-half files), and it failed its adoption rule before.

## STEP 2 — RESULT: `ball.score_min` 0.40 / 0.50 / 0.60 against 0.30 (ball-bar-v1)

Mac, export of the tag, `measure_threshold.py` / `analyse_threshold.py`. Check first: at 0.30 the method reproduces the
saved path of FRESH_32 exactly. config/default.yaml is NOT changed: this is a measurement.

### ALL 35 FILES (final)
Baseline ball-bar-v1: 39 wrong SEEN / 7,143 answers; 7,104 correct SEEN; coverage 0.714.

| `ball.score_min` | wrong SEEN / answers (95 % bound) | correct SEEN | coverage | class A (10) removed | class B (6) removed | class C (7) removed | files up by more than 1 | acceptance |
|---|---|---|---|---|---|---|---|---|
| 0.30 (ball-bar-v1) | 39 / 7,143 | 7,104 | 0.714 | - | - | - | - | - |
| 0.40 | 19 / 6,885 (0.41 %) | 6,866 (-3.4 %) | 0.690 | 10 | 4 | 4 | **FRESH_23: 0 -> 6** | **FAILS** |
| 0.50 | 14 / 6,685 (0.33 %) | 6,671 (-6.1 %) | 0.670 | 10 | 5 | 5 | **FRESH_23: 0 -> 5** | **FAILS** |
| 0.60 | 6 / 6,457 (0.18 %) | 6,451 (-9.2 %) | 0.648 | 10 | 5 | 5 | none | MET |

- 23 design files: wrong 16 -> 8 / 6 / 3; correct SEEN 4,966 -> 4,797 / 4,682 / 4,498.
- FRESH_23..34 (the bar draw): wrong 23 -> 11 / 8 / 3; correct SEEN 2,138 -> 2,069 / 1,989 / 1,953.
- Remaining at 0.60 from the 23: FRESH_30 324 (kick), FRESH_30 31-32 (a head, 0.66-0.67).
- The four long files: wrong 2 -> 0 at every value; correct SEEN 1,378 -> 1,373 / 1,354 / 1,309.
- Adjacent: the same method at 0.30 reproduces the saved ball-bar-v1 path exactly on all 31 short files
  (frames, stretches, gaps). Not repeated on the four long files (40 min each); their 0.30 documents are the saved ones.
- Full suite at this commit: 1,012 passed, 12 skipped, the 2 known `test_botsort_compare` failures (no code changed).

### First reported on 31 of the 35 files (kept as written; the four long files were still running)
Baseline on these 31: 37 wrong SEEN / 5,763 answers; 5,726 correct SEEN of 8,358 VISIBLE.

| `ball.score_min` | wrong SEEN / answers (95 % bound) | correct SEEN | coverage | class A (10) removed | class B (6) removed | class C (7) removed | files up by more than 1 |
|---|---|---|---|---|---|---|---|
| 0.30 (ball-bar-v1) | 37 / 5,763 | 5,726 | 0.685 | - | - | - | - |
| 0.40 | 19 / 5,512 (0.51 %) | 5,493 (-4.1 %) | 0.657 | 10 | 4 | 4 | **FRESH_23: 0 -> 6** |
| 0.50 | 14 / 5,331 (0.41 %) | 5,317 (-7.1 %) | 0.636 | 10 | 5 | 5 | **FRESH_23: 0 -> 5** |
| 0.60 | 6 / 5,148 (0.23 %) | 5,142 (-10.2 %) | 0.615 | 10 | 5 | 5 | none |

FRESH_23..34 alone (the bar draw): wrong 23 -> 11 / 8 / 3; correct SEEN 2,138 -> 2,069 / 1,989 / 1,953.

What the detector itself gives at each threshold (all 35 files, saved detections):

| `ball.score_min` | recall on VISIBLE | recall on flight frames (1 d / frame and faster) | false ball boxes |
|---|---|---|---|
| 0.30 | 0.784 | 376 / 653 = 0.576 | 1,811 |
| 0.40 | 0.760 | 355 / 653 = 0.544 | 1,069 |
| 0.50 | 0.736 | 322 / 653 = 0.493 | 723 |
| 0.60 | 0.710 | 297 / 653 = 0.455 | 490 |

Runtime per frame: unchanged (a threshold on the same single detector pass).

Read with care:
- Step 1 predicted that a threshold would only thin class A. WRONG: all 10 go at 0.40 already. With the weak boxes
  gone the path no longer joins the shorts into one confident stretch.
- Class B "removed" means the wrong answer at the kick spot is gone. The ball in flight is NOT found: flight recall
  FALLS with every step (0.576 -> 0.455). The threshold trades answers for silence; it does not fix class B.
- 0.40 and 0.50 BREAK the acceptance rule: FRESH_23 goes from 0 wrong to 6 / 5 (frames 0-7, a moving object away from
  any player, scores around 0.50). At 0.30 weaker rival boxes kept the path silent there; with them removed the object
  stands alone and is answered. A higher threshold can ADD wrong answers. 0.60 removes that object too.
- One more new wrong frame at 0.40 / 0.50: FRESH_17 118 / 121 (one frame; another one, 231, removed).
- Coverage cost of 0.60: 584 correct SEEN lost on these 31 files (-10.2 %); FRESH_09 99 -> 51, FRESH_02 36 -> 15,
  FRESH_03 313 -> 243, FRESH_24 297 -> 245.
- ALL 35 files are design material and the value 0.60 is picked from three tried on them. The numbers above are
  fitted, not a test. Whether 0.60 holds needs footage never looked at.

## STEP 3 — RETRAINING PLAN (no training; for Nathan's approval)

Why it is still needed: no inference setting finds the ball in flight (step 1: the model gives no output on 24 of 45
flight frames; step 2: a threshold lowers flight recall). The threshold only buys fewer wrong answers with less
coverage.

### What happened last time (lesson)
v2a (2026-12-02) added 150 look-alike frames and 200 match-ball frames from TRAIN matches with the unchanged recipe.
It found FEWER small balls (8-12 px: 0.591 -> 0.538) and was not adopted. On the ranges of step 1 it is no better on
class A (shorts 0.35-0.68) and little better in flight (18 vs 13 of 45). More of the same data is not the fix:
the missing things are (1) streaked balls as positives and (2) blur in training.

### Data
Labelled material today (35 files; ball labels only):

| group | files | VISIBLE | flight frames (flights) | detector finds in flight today | false boxes on players |
|---|---|---|---|---|---|
| proposed TRAIN | FRESH_03, 05, 11-22 (14 files, all Game 2) | 4,371 | 333 (151) | 0.658 | 385 |
| proposed MEASURE, the bar draw | FRESH_23-34 (12 files, Game 2) | 2,931 | 240 (98) | 0.500 | 347 |
| proposed MEASURE, other | FRESH_02 (Game 1), FRESH_07-10 (Game 3), G2H2_S0-3 (Game 2, second half) | 2,654 | 80 (47) | 0.463 | 280 |

- In-flight positives: the 333 flight frames of the TRAIN group, thinned to about 150 (neighbouring frames are
  near-duplicates): one or two per flight.
- Hard negatives: frames of the TRAIN group where a ball box >= 0.30 sits on a player (385 boxes; about 120 frames
  after thinning), no ball box drawn there, the player box kept. Plus the look-alike frames of dataset version 3
  (150, TRAIN matches), already labelled.
- Ordinary positives so recall on normal balls does not fall (the v2a lesson): about 150 TRAIN-group frames with a
  slow, clearly visible ball.
- **More labelling needed, about 420 frames:** the ball labels have no player / goalkeeper / referee boxes, and the
  detector is one four-class model: a frame without them teaches it that players are background. Each chosen frame
  needs the person boxes, pre-drawn by detector v1 and checked by Nathan in Roboflow (same job as version 3: 518
  frames then). No new ball labelling.
- Recipe change, not data: motion-blur augmentation (a directional blur on a share of training frames). Roboflow's
  hosted recipe offered flip only; training on Modal with the `rfdetr` library allows it. This needs a small
  detector training tool on Modal (none exists; `tools/modal_reid.py` is the pattern). One code task.
- Not proposed now: mining streaks from the four TRAIN matches (new ball labelling). Second step if this falls short.

### Split (by clip, never by frame)
- TRAIN: Roboflow version 3's train split (938 frames, TRAIN_M002 / M003 / M004) + the ~420 new frames from the 14
  Game 2 files above.
- Model selection (valid): version 3's valid split (405 frames, TRAIN_M001), unchanged.
- MEASURE, never trained on: FRESH_23-34 (same clips as the bar: 23 / 2,161 to beat), FRESH_02, FRESH_07-10,
  G2H2_S0-3. Class A's clip (FRESH_32) and the worst kick clip (FRESH_30) are in MEASURE on purpose.
- **Limit to state plainly:** train and measure clips are mostly the SAME MATCH (Game 2: same kits, ground, camera).
  A gain there can be memorised look, not skill. Independent evidence = FRESH_02 and FRESH_07-10 (other matches,
  few flight frames), and after that a fresh draw from footage never used. Once Game 2 clips train the detector, the
  ~32 unseen Game 2 minutes are no longer an independent test of it. A match the detector never trained on would be
  better for the final check.

### Cost and time (Modal)
- Not measured: estimates from the two Roboflow runs (102-106 min for 938 frames at 1280, 100 epochs).
  About 1,360 frames: 2.5-4 h on one A10G per run. At roughly US$1-1.5 per GPU-hour that is about US$5 per run; with
  two or three runs (with / without blur augmentation) and scoring, under US$30. Modal's current price list was not
  checked in this session: confirm before starting.
- Work: Modal detector-training tool 1 task; frame selection + pre-labels 1 task; Nathan's review of ~420 frames;
  training + checks 1 task.

### Checks the new weights must pass (to be fixed in DECISIONS before training; proposal)
All with the frozen config of ball-bar-v1, on the MEASURE clips, detector + ball + path re-run:
1. FRESH_23-34: wrong SEEN <= 23 and no clip up by more than 1; correct SEEN >= 2,138.
2. Flight recall on MEASURE clips higher than today's 157 / 320 = 0.49 (target to agree, e.g. >= 0.65).
3. False ball boxes on players on MEASURE clips lower than today's 627.
4. Other matches (FRESH_02, 07-10): wrong SEEN not higher, correct SEEN not lower.
5. Version 3 valid: ball recall per size not lower than v1; player / goalkeeper / referee recall drop <= 0.01
   (the rule of 2026-11-24).
6. Speed: same model, same input, so the same time per frame; confirm.
7. Then, with Nathan's approval, a fresh unseen draw before any claim beyond the design material.

### Licence / permission
What the repository records (statements by Nathan; the signed documents themselves are not in the repository, so
this is NOT a confirmation from the documents):

| footage | recorded permission | commercial ML training | use here |
|---|---|---|---|
| TRAIN_M001-M004 | written, 2026-11-03 / 11-04 / 11-22 | expressly permitted | train / valid (already) |
| Game 2, NWS Spirit v SD Raiders (FRESH_03, 05, 11-34, G2H2) | written, 2026-10-31 and 2026-11-22 | expressly permitted, may be assigned to TRAIN or DEV (corrected statement of 2026-11-28) | TRAIN group above — needs Nathan's decision to assign these clips to training (a protocol change: Game 2 has been DEV only) |
| Game 1, Sydney United v APIA (FRESH_02) | written, 2026-10-31 | expressly permitted | measure only |
| Game 3, Sydney FC v St George City (FRESH_07-10) | NOT recorded; not on the allow-list | not confirmed | **excluded from training and from any upload**; local measurement only, as today |

Nathan to confirm against the signed permissions before any frame is uploaded or trained on.

## STEP 4 — what is and is not changed
- No code and no config value changed. `ball.score_min` is an existing key; config/default.yaml keeps 0.30
  (= ball-bar-v1, config hash unchanged). There is no new switch to add: the "setting off" state IS the release.
- 0.60 meets the task's acceptance rule on the 35 files; 0.40 and 0.50 do not. Nathan decides.
- Before 0.60 (or any value) is switched on: a fresh unseen draw, or a new match. The value was chosen among three on
  these same 35 files, costs 9 % of the correct answers, and lowers detection of the ball in flight.
- Tiling was not re-measured (step 1: class C only; 3 detector passes per frame; failed its adoption rule in November).
