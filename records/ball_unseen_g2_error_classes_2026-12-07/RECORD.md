# Ball: the two error classes of the Game 2 random run

CODE TASK of 2026-12-07 (Nathan). Owner layer: ball tracking (`ball_path`). Branch `ball/unseen-g2-error-classes`
from `evaluation/ball-unseen-g2-random-v1` at fb3818f.

## Status of the six random clips: DEV / DESIGN MATERIAL from here on

FRESH_17..22 (`records/ball_unseen_g2_random_2026-12-06`) were unseen for exactly one run, the bar result of
fb3818f (29 / 1504 wrong SEEN, bound 2.62 %, not met). This task opens their frames, detections and paths for
diagnosis. From 2026-12-07 they are design material like the other 17 labelled files and must never again be
presented as unseen. Every number below on them is a regression result on design material.

## Step 1: diagnosis (analysis only, saved documents of the run of fb3818f, nothing re-run)

Script on the Mac: `runs/unseen_g2/diag_classes.py` (per frame: label, detections, tracker sightings, path answer,
scorer outcome). Clips are 30 fps.

### Class A: 16 wrong, FRESH_17 frames 35-60

| layer | what happened |
|---|---|
| detector | From frame 33 the real ball (in the goalkeeper's hands, far left) is not detected, bar one frame (54). Instead a round object cut by the bottom edge of the picture is detected on 16 of 26 frames, score 0.32-0.59, 32-37 px wide (the ball: 18-20 px). First wrong layer. |
| tracker | Makes it hypothesis B000002. Correct for a tracker: a persistent detection. |
| path | Stretch S000002, frames 35-60: confident (0.83 s, density 0.615), never moved (`move_d` 0.49), a player box at it (`player_gap_d` 0.0), so the player guard keeps it. It has no rival: the only other stretch in those frames (a still object at the left edge) is far from players and already removed as a spare ball. The path answers with it. |
| scorer | Correct: the answers are 1,116-1,137 px from the label. |

- ROOT CAUSE: the path accepts a never-moved stretch near a player as the ball although the ball had been tracked,
  moving, 1,100 px away 0.1 s earlier (S000001 ends at frame 32). The path already computes this for gaps
  (kind IMPLAUSIBLE) but does not act on it.
- FAILING LAYER: the detector is first wrong (a false object, the real ball missed); the path is the layer that
  holds the evidence to refuse it and is the owner here.
- WHAT SEPARATES IT from a real ball resting near a player: not stillness, duration or the player distance (a ball
  placed for a free kick has all three). The history does: a real ball is somewhere it can have got to. This object
  appears, never having moved, where the ball seen moving 0.1 s before cannot be.
- FIX (rule "still jump", switch `ball_path.still_jump_silent`, built OFF): a confident stretch that is not `moved`
  is a still jump when the confident moved stretch that ended last before it began (no CUT / UNKNOWN camera frame
  between) ended farther from where it begins than `ball.gate_base_d + ball.max_speed_d_per_s x wait` ball
  diameters (the tracker's own bound, the same as for an IMPLAUSIBLE gap; no new threshold). With the switch on it
  answers on none of its frames (UNKNOWN / CONFLICT). Mark `still_jump` written for every stretch, rule on or off.
- NOT FIRED ON (unit tests): a ball that rolled and came to rest (linked, so `moved`); a still ball within the
  moving ball's reach; a still ball after a wait long enough to get there; a still ball with no moving ball before
  it or only after it; across a camera break; a slowly rolling ball.
- LIMIT, stated: the rule looks at the birth of the stretch only. The same object found again after a hole longer
  than `max_hole_s` is a new stretch with a longer wait and may answer.

### Class B: 13 wrong, three different things

| # | clip, frames | px off | what happened | first wrong layer |
|---|---|---|---|---|
| B1 | FRESH_17 118, 121; FRESH_18 336 | 90, 117, 106 | The ball is not detected on that one frame, another object is; the tracker gives the ball's hypothesis that detection for one frame and returns to the ball on the next. The frames before and after lie on one smooth line. | detector, then tracker; the path can see both sides and reject it |
| B2 | FRESH_18 208; FRESH_20 217 | 405, 672 | THE LABEL IS WRONG. On that one frame the frozen label jumps to a boot / a player and is back on the ball on the next frame; the answer is on the ball (pictures `diag/B_*`). | labels (model-assisted, a slip in the check) |
| B3 | FRESH_20 254, 255, 256 | - | Label HIDDEN (ball behind a player's legs), the detector still finds it and the answers continue the labelled line of 253 and 257 within a few px. A labelling judgement, not a wrong position. | labels / scoring policy |
| B4 | FRESH_17 231; FRESH_20 307, 322 | 19.7, 19.0, 14.0 | The right ball, the box is off: a fast, blurred ball (231: box 27 px wide for a 20 px ball), a touch (307), jitter (322: tolerance 10.8). Outside the labelled box as well, so not a scorer artefact. | detector (localisation) |
| B5 | FRESH_20 224, 243 | 35, 25 | A lone sighting between holes (224) and the last sighting of a stretch (243), both on a nearby object while the ball is not detected. Only one side of history exists. | detector, then tracker |

- Scorer artefacts (answer inside the labelled box but outside the tolerance): none of the 13.
- ROOT CAUSE B1: a path jump for one frame that the motion on both sides contradicts.
- FAILING LAYER B1: detector first, tracker second (it cannot see the next frame); the path is offline and can.
- FIX B1 (rule "outlier sighting", switch `ball_path.outlier_silent`, built OFF): a sighting of an answering
  stretch with two sightings of the same stretch before it and two after it, all within `outlier_window_s` of it,
  is an outlier when it lies more than `outlier_min_d` ball diameters from where the two before it point (constant
  velocity) AND more than that from where the two after it point back, WHILE those two predictions agree within
  `outlier_agree_d`. Such a frame is UNKNOWN / OUTLIER, never a position. Camera motion removed.
- NOT FIRED ON: a kick, a bounce, a deflection or a stop (the ball's motion changes at one instant, so the
  sighting agrees with one side); a slow roll; the ends of a stretch and sightings next to holes (not enough
  history: the rule is silent, B5 stays).
- Priors, stated BEFORE measuring, after looking at these six clips (design material): `outlier_window_s` 0.2,
  `outlier_min_d` 2.0, `outlier_agree_d` 1.0. Not fitted further.
- B2, B3, B4, B5 are NOT fixed here (other layers): see "Handed on".

## Step 3: measurement protocol (written BEFORE any measurement)

- Files: the 17 labelled files of `records/ball_still_rivals_2026-12-06` and the six random clips. Saved `ball`
  documents; only `ball-path` and `tools.ball_score` are re-run. No detector, tracker or full-match run.
- Four configurations: both off (= default), `still_jump_silent` on, `outlier_silent` on, both on.
- Reported per file and pooled: wrong / SEEN answers, correct SEEN, UNKNOWN frames; correct SEEN lost shown as
  plainly as wrong answers removed.
- Adjacent check: with both switches off, every path's frames and gaps and every score must equal those of fb3818f
  (the stretches gain the new mark keys only).
- No pass bar: Nathan decides on the switches after the numbers. Both stay OFF by default.
- The scorer and the frozen labels are not changed.

## Results (2026-12-07, Mac, code of 5c95a29 exported next to the data, `runs/unseen_g2/measure_errclasses.py`)

Saved `ball` documents; `ball-path` and `tools.ball_score` only. Outputs: `~/spana-ball-run/errclasses/`.

ADJACENT CHECK: with both switches off, the frames and gaps of every path, every stretch (bar the two new keys)
and every scored frame equal those of fb3818f on all 23 files.

Wrong / SEEN answers, then correct SEEN, off -> on:

| file | still jump on | outlier on | both on | correct SEEN (off -> both on) |
|---|---|---|---|---|
| FRESH_17 | 19 / 200 -> 3 / 184 | 17 / 198 | 1 / 182 | 181 -> 181 |
| FRESH_18 | 2 / 259 -> 2 / 259 | 1 / 258 | 1 / 258 | 257 -> 257 |
| FRESH_19 | 0 / 372 | 0 / 372 | 0 / 372 | 372 -> 372 |
| FRESH_20 | 8 / 301 | 8 / 301 | 8 / 301 | 293 -> 293 |
| FRESH_21 | 0 / 325 | 0 / 325 | 0 / 325 | 325 -> 325 |
| FRESH_22 | 0 / 47 | 0 / 47 | 0 / 47 | 47 -> 47 |
| **six random clips** | **29 / 1504 -> 13 / 1488** | **26 / 1501** | **10 / 1485** | **1475 -> 1475** |
| each of the 17 earlier files | unchanged | unchanged | unchanged | unchanged |
| **17 earlier files** | **6 / 3497 -> 6 / 3497** | **6 / 3497** | **6 / 3497** | **3491 -> 3491** |
| **all 23** | **35 / 5001 -> 19 / 4985** | **32 / 4998** | **16 / 4982** | **4966 -> 4966** |

- Correct SEEN lost: 0 on every file, in every configuration. Wrong answers added: 0.
- Wrong answers removed: still jump 16 (FRESH_17 35-60, all of class A); outlier 3 (FRESH_17 118, 121; FRESH_18 336).
- UNKNOWN frames, six clips (2,340 frames): 836 -> 855 with both on (+16 jump, +3 outlier): exactly the 19 wrong ones.
- UNKNOWN frames, the four second-half windows (94,563 frames, labelled on few): still jump +0 (three stretches
  carry the mark, at G2H2_S0 1242-1300, S2 30768-31068, S3 8862-8908, all already silent or removed by the earlier
  rules); outlier +14 (S0 2, S1 5, S2 4, S3 3 frames; none is a labelled frame, so right or wrong is not known).
- Six clips with both on: 10 / 1485 = 0.67 %, 95 % bound 1.14 %. THIS IS NOT A BAR RESULT: the clips are design
  material and both rules were written after looking at exactly these errors.
- Wrong frames left with both on: the six single frames of the 17 files known since 2026-12-06 (FRESH_03 780,
  FRESH_10 212, FRESH_12 117, FRESH_14 291, G2H2_S0 32298, G2H2_S3 13374) and, on the six clips, B2-B5 above
  (FRESH_17 231; FRESH_18 208; FRESH_20 217, 224, 243, 254-256, 307, 322).

## Handed on (not fixed here: other layers)

| what | frames | layer | proposal |
|---|---|---|---|
| Two frozen labels point at a boot / a player for one frame (B2) | FRESH_18 208, FRESH_20 217 | labels (QA) | Nathan looks at the two frames; if he agrees, a corrected label version v2 (frozen labels are never edited). A check for one-frame label jumps before freezing would catch this class. |
| Label HIDDEN, ball found on the labelled line (B3) | FRESH_20 254-256 | labels / scoring policy | Nathan decides: is a ball half covered by legs VISIBLE? No scorer change without that decision. |
| Right ball, box off by 14-20 px (B4) | FRESH_17 231, FRESH_20 307, 322 | detector | Localisation of fast / blurred balls: detector data, not a path rule. The scorer is not loosened. |
| Lone or last sighting on a nearby object (B5) | FRESH_20 224, 243 | detector, then tracker | One-sided history only; a path rule there would also silence real kicks. |
| The false object of class A itself, and the real ball missed in a keeper's hands | FRESH_17 33-60 | detector | Hard negatives at the picture edge; ball in hands. |
| An outlier sighting still counts in `move_d`, so one swap can make a still stretch `moved` | - | ball path | Seen in the code, not measured. Separate task. |

## Step 4: unseen budget for the bar (counted from the protocol of 2026-12-06 only; no footage opened)

- Pool (first half, stream 96-2700 s): 2,604 s. Excluded spans as listed there: 384 s. The six random clips: 78 s.
  Never drawn, viewed or labelled: 2,142 s = 35.7 min (2,082 s = 34.7 min keeping 5 s either side of the six
  clips). No detector, tracker or ball pass has run on it. The second half is all design material (run and counted).
- A fresh random draw of six 13 s clips (2,340 frames): the last draw gave 1,504 SEEN answers (64 % of frames;
  1,485 with both rules on). Expect about 1,500, but per clip it ran from 47 to 372, so 1,000-1,900 is plausible.
- SEEN answers needed for the 95 % upper bound to clear 2 % when the true wrong rate is 1 % (exact binomial):

  | SEEN answers | wrong answers allowed | chance to meet the bar at a true 1 % |
  |---|---|---|
  | 500 | 4 | 44 % |
  | 1,000 | 12 | 79 % |
  | 1,300 | 16 | 90 % |
  | 1,500 | 20 | 92 % |
  | 2,000 | 29 | 98 % |

  About 520 is the least for which the expected count just passes; about 1,300 for a 90 % chance. One draw of six
  clips is enough on paper. CAUTION: this treats answers as independent, and they are not (class A was 16 wrong
  answers from one object): one such run uses most of the allowance of 20. Ten or twelve clips (~3,000 answers,
  47 allowed) would make the result much less hostage to one clip, and the pool has room for it.
- Nothing was drawn, cut, viewed or labelled for this count.
