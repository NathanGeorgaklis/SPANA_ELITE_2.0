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
