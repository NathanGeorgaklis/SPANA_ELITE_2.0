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

## Results

(added after the measurement)
