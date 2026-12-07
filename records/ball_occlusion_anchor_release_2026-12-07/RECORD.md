# Ball occlusion inference: release the anchor when the ball leaves, stop inferring off-picture

CODE TASK of 2026-12-07 (Nathan). Owner: ball tracking, the `ball-state` stage only. Branch
`ball/occlusion-anchor-release` from `ball/occlusion-inference` at 5bc0b49.

## Acceptance bar (Nathan; written here BEFORE any diagnosis or measurement; not to be changed afterwards)

On the 23 DEV files (all design material), `ball_occlusion.enabled` on:

1. Checkable inferred frames with the label inside the uncertainty region: >= 90 %, for anchored and for free
   separately; each must pass on its own.
2. Wrong anchor: <= 2 % of anchored occlusions.
3. Inferred positions on frames labelled OUT: 0.
4. SEEN frames, positions and path score identical off vs on.

Coverage is not a bar: fewer inferred frames with more UNKNOWN / LOST is acceptable, confidently wrong is not.

Definitions, fixed with the bar, exactly those of `records/ball_occlusion_inference_2026-12-07/RECORD.md`:
- Checkable frame: the label is VISIBLE, the path does not answer SEEN, the stage gives an inferred position.
  Inside = the distance from the inferred centre to the label box centre is at most the frame's `radius`.
  Baseline: anchored 198 / 389 = 51 %, free 195 / 255 = 76 %.
- Wrong anchor: `wrong_anchor` true over the ANCHORED occlusions where the ball was SEEN again (the only ones
  where it can be told). Baseline 50 / 954 = 5.2 %.
- OUT: an inferred position on a frame labelled OUT. Baseline 34.

If the bar is not met: reported item by item, and the task stops there.

## Step 1: diagnosis (analysis only, saved documents; nothing re-run)

Scripts on the Mac, not in git: `runs/unseen_g2/occl_diag.py` (docs / split / worst / out / frames) and
`occl_diag2.py` (sim / wrong / left), on the state documents of 5bc0b49.

### What the saved documents hold

- Raw ball detections (`*.balldet.json`) exist for all 23 files, at score >= 0.30 only (the detector's
  `score_min`). **No sub-threshold detections are saved.** The detector was not re-run.
- The ball document (`spana.ball`) lists, per frame, every sighting the ball tracker attached to a hypothesis,
  including those the path did not accept. This is the only saved evidence of a ball the path does not answer.

### Split by gap length (unseen run of 1-3 frames = short)

| case | gap | occlusions | checkable inside / all | reacquired | wrong anchor | OUT | inferred frames |
|---|---|---|---|---|---|---|---|
| ANCHORED | short | 606 | 53 / 64 = 82.8 % | 459 / 591 | 10 / 606 | 0 | 936 |
| ANCHORED | long | 353 | 145 / 325 = 44.6 % | 163 / 263 | 40 / 348 | 34 | 5,601 |
| FREE | short | 662 | 77 / 78 = 98.7 % | 630 / 657 | - | 0 | 1,041 |
| FREE | long | 260 | 118 / 177 = 66.7 % | 114 / 143 | - | 0 | 1,823 |
| UNKNOWN | short / long | 432 / 294 | - | - | - | - | 0 |

### FRESH_11 (from frame 316) and the worst other anchored occlusions, frame by frame

80 anchored occlusions have checkable frames, 191 of them outside the radius; the 12 worst hold 161.

| occlusion | what happened | evidence that existed, and when |
|---|---|---|
| FRESH_11 from 316 (18 / 18 outside, 28 OUT frames) | goal kick; the ball leaves at frame 317 | frames 318-323: six detections at score 0.76-0.84, the SAME tracker hypothesis, 0.38 -> 2.2 box heights from the kicker, straight line. The path holds them as a non-confident 8-frame stretch and answers NO_BALL. The kicker runs on in the same direction (no stop, no turn) |
| FRESH_17 from 136 (18 / 18, 6 OUT frames) | long kick | no detection at all for 6 frames (137-142); one at 143 (4 heights away), then 149-154 every frame, same hypothesis |
| FRESH_21 from 98 (10 / 10) | pass | no detection 99-100; same hypothesis at 101, 102, 104 (0.6 -> 1.5 heights), another at 107-108; the path SEES it again at 109, 2.9 heights away |
| FRESH_17 from 42 (9 / 9) | the "ball" was the class-A false object at the picture bottom | the real ball is 1,100 px away; a third still object is sighted every frame |
| FRESH_17 from 335 (42 / 54, median 45 px) | NOT a release case: the ball lies still at the player's feet for 54 frames | none needed; the label is 16-46 px from the anchor point, the radius 21-40 px (box 60-90 px high): anchor point on the box centre line, ball at the box side |
| FRESH_08 from 97 (18 / 35, median 38 px) | held ball (HIGH_ON_PLAYER), 293 frames | same kind: right player, region slightly too small |
| G2H2_S2 6608, 6786; FRESH_18 89; FRESH_12 269; G2H2_S3 13538; FRESH_15 85 | kicks / passes | sightings elsewhere in most; FRESH_15 from 85: none at all (the detector never sees the kicked ball; the anchor is lost after 6 frames) |

The anchor player's own motion and the nearby players' motion gave no generally valid sign: the kicker runs on
(FRESH_11), stands (FRESH_21) or turns (FRESH_17), exactly as a dribbler does. Not used.

### The 34 OUT-frame inferences

Two anchored AT_FEET occlusions: FRESH_11 from 316 (frames 339-366, 28) and FRESH_17 from 136 (155-160, 6). The
inferred point was 43-441 px and 30-263 px INSIDE the picture: the ball left the picture, the player did not. A
picture-edge rule cannot remove them; releasing the anchor does (both have sightings elsewhere 2-13 frames after
the kick).

### Wrong anchors (50)

| ended | short | long |
|---|---|---|
| inference already given up (LOST) before the ball was seen again | 1 | 22 |
| REACQUISITION_MISS (seen again outside the region) | 9 | 17 |
| REACQUIRED (inside the region, yet nearer another player) | 0 | 1 |

In 49 of 50 the anchor was right when the ball vanished and the ball was then played to another player while
unseen. `wrong_anchor` is set from the anchor decided at the vanish, whatever the inference did afterwards.

### Paper test of release rules (old inferred positions, sightings of the ball document)

| rule | anchored | free |
|---|---|---|
| baseline | 198 / 389 = 50.9 % | 195 / 255 = 76.5 % |
| stop from the release frame on; same hypothesis on 2 frames in 0.2 s | 187 / 329 = 56.8 % | 184 / 232 = 79.3 % |
| stop from the release frame on; ANY hypothesis | 160 / 241 = 66.4 % | 169 / 193 = 87.6 % |
| take the whole inference back; same hypothesis | 162 / 247 = 65.6 % | 172 / 215 = 80.0 % |
| take the whole inference back; any hypothesis | 124 / 149 = 83.2 % | 148 / 158 = 93.7 % |
| ... and also when the ball is SEEN again outside the region | 92 / 98 = 93.9 % | 142 / 143 = 99.3 % |
| the same with 3 frames / with 1 frame | 92 / 100 / 87 / 93 | 155 / 166 / 114 / 114 |

A release that only stops the inference from the evidence on cannot reach 90 %: the frames between the kick and
the first evidence (2 to 13) stay asserted at the kicker's feet.

### ROOT CAUSE / FAILING LAYER / FIX / TEST

| failure | root cause | first failing layer | fix | test |
|---|---|---|---|---|
| A. The ball stays "at the kicker's feet" after a kick (most of the 191 frames, all 34 OUT frames) | the blurred ball is missed for 1-6 frames at the kick; the stage's anchor had no way to end but time or the anchor track | 1) DETECTOR: the ball in the first frames of a kick is not detected at >= 0.30 (reported, not fixed here). 2) PATH: real flight sightings of the same hypothesis are kept as non-confident stretches (FRESH_11 318-325, FRESH_21 101-104; reported, not fixed here). 3) ball-state: ignores those sightings | ball-state only: rule 5 (seen elsewhere) and rule 6 (reappeared elsewhere), with withdrawal | `Release.test_a_kick_the_path_misses...`, `...one_frame_alone...`, `...reappearing_outside...` |
| B. Short anchored gaps 82.8 % | all 11 wrong frames are kicks whose ball is SEEN again outside the region within 3 frames | as A | rule 6; short gaps otherwise unchanged, tagged SHORT_GAP | `Release.test_a_short_gap_is_tagged...` |
| C. Long free gaps 66.7 % | the ball is deflected, bounces or is taken while unseen; the line is kept | ball-state (the ball tracker sees it elsewhere) | rules 5 and 6 apply to FREE too | `Release.test_a_free_ball_seen_off_its_line...` |
| D. OUT frames | as A; not an edge problem | as A | rule 5. Rule 7 (edge margin) added as the task orders; on DEV it is not what removes the 34 | `Release.test_an_anchor_running_off...`, `Free.test_longer_than_the_maximum_or_out...` |
| E. Region slightly too small around a ball that really is at the player (FRESH_17 from 335, FRESH_08 from 97) | anchor point on the box centre line; a ball at the side of a wide box is > 0.35 heights away | ball-state (anchor geometry) | NOT changed here (it would change every anchored frame, short gaps included). Open | - |
| F. Wrong anchor 5.2 % | the ball is passed on while unseen; the count is by the anchor at the vanish | none of the stage's decisions at the vanish is wrong in 49 of 50 | rules 5 and 6 take the inference back; the count as defined cannot move | reported both ways below |
| G. Kick never detected at all (FRESH_15 from 85) | no sighting anywhere | DETECTOR | none here | - |

## Step 2: the rules (ball-state stage only; `spana.ball_state` 1.1.0; config 2.31.0; switch stays OFF)

Written and committed before the measurement of step 3. The module text of `spana/ball/occlusion.py` (rules 5-8)
is the definition.

- New read-only input: the `spana.ball` document the path was made from (`ball-state --ball`; its hash must be the
  path's `ball_sha256`). Its sightings can only take an inference back; they never place the ball and the stage
  never follows them.
- Rule 5, SEEN ELSEWHERE: a sighting (any hypothesis) farther from the inferred centre than the radius, on
  `release_min_frames` (2) frames within `release_window_s` (0.2): LOST / SEEN_ELSEWHERE, and every frame inferred
  in this occlusion is withdrawn. Any hypothesis, because the stage cannot tell which candidate is the ball: a
  second candidate is a doubt, and doubt fails closed. Never one frame alone (config refuses < 2).
- Rule 6, REAPPEARED ELSEWHERE: REACQUISITION_MISS withdraws every inferred frame of the occlusion.
- Rule 7, OFF THE PICTURE: anchored: anchor point outside, or within `edge_margin_h` (0.35 = the starting radius:
  the region reaches the edge) of an edge and nearer to it than at the last SEEN frame. Free: outside, or within
  `edge_margin_d` (2.0 = the starting radius) of an edge with the velocity pointing out. LOST / OUT_OF_PICTURE.
- Rule 8, SHORT GAP: seen again at most `short_gap_s` (0.1 = 3 frames at 30 fps; seconds, not frames, so that it
  holds at any frame rate) after the last SEEN frame: `short_gap` in the log, frame reason SHORT_GAP, placed as
  before.
- Not done: no switch to FREE along the sightings (the stage would be following a candidate the path refused);
  no change of the anchor geometry (E); nothing from player motion.

Honest limits, stated before measuring:
- Rules 5 and 6 read frames AFTER the ball vanished, to take back, never to place. The "decided once from the
  frames before" property of v1 holds for every position the document carries.
- With rule 6 the reacquisition rate is no longer a test of the frames kept (a miss removes them). It stays in
  the log.
- The rule variant (any hypothesis, 2 frames, withdrawal) was chosen with the paper test above on the same 23 DEV
  files. The measurement of step 3 is therefore a check of the implementation on design material, not an
  independent test.
- Wrong anchor is reported by the fixed definition, AND as "anchored inference still standing when the ball is
  seen again and the anchor is wrong" (information only; it is not the bar).

## Step 3: measurement protocol (written before measuring)

23 DEV files, saved path (both path switches off), ball and track documents; only `ball-state` runs, from an
export of this branch next to the data. Old (5bc0b49 documents) vs new, switch on; plus switch off. Per file and
pooled, by the bar; anchored / free; short / long; coverage given up (checkable frames, HIDDEN-label frames).
