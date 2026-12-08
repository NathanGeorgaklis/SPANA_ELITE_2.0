# Ball occlusion inference v1: design, written before any measurement

CODE TASK of 2026-12-07 (Nathan): keep a position for the ball while it is hidden. Owner: ball tracking (a new
inference stage). Branch `ball/occlusion-inference` from `ball/unseen-g2-error-classes` at c08e8a9.

## Step 1: what was inspected (analysis only; `runs/unseen_g2/occl_inspect.py` on the Mac, nothing re-run)

### Placement: no conflict with DECISIONS

```
detect --ball-out ─> ball (--tracks) ─> ball-path ──┐
detect ─> track ────────────────────────────────────┴─> ball-state  (NEW, spana.ball_state)
```

- DECISIONS 2026-11-23, ball path v1: "no predicted position is ever an answer". That is about the path's own
  answer and stays true: the path is not changed and does not read this stage. Inferred positions live in a
  separate document under separate states.
- DECISIONS 2026-11-23: "the ball layer may read the player tracks" (reverses "independent", 2026-11-19). The
  detector and the ball tracker still do not read this stage; it reads the tracks, read only.
- DECISIONS 2026-11-22: "touches use OBSERVED only, but PREDICTED positions are shown". Consistent: nothing
  consumes the new states yet.
- Known risk from the same decision: 22 of 24 wrong answers on FRESH_08 were forward predictions. Hence the
  separate state, the uncertainty radius, short limits and fail-closed cases below.

### How the DEV labels mark a hidden ball

`spana.ball_labels` 1.0.0: one answer per frame, VISIBLE (box) / HIDDEN (optional best-guess `point`) / OUT /
UNSURE. Over the 17 labelled files with saved tracks plus the six Game 2 clips: 307 HIDDEN frames in 61 runs, and
ONE of them carries a point. So an inferred position on a HIDDEN frame cannot be scored against the labels
(DECISIONS 2026-11-22 also says HIDDEN points are never scored as positions). What CAN be scored:

1. Reacquisition: when the ball is SEEN again, was it inside the uncertainty region? Needs no labels.
2. Frames the path misses although the label is VISIBLE (the detector lost a visible ball: far more frames than
   HIDDEN ones). There the label box is truth, and an inferred position has an error in pixels.
3. Coverage of HIDDEN frames (inferred vs UNKNOWN / LOST), and inferred positions on OUT frames (wrong: the ball
   is not in the picture).

### Occlusion events on DEV (labels, and what the stage will actually meet)

| | events | median | 90 % | longest |
|---|---|---|---|---|
| Labelled HIDDEN runs (23 files) | 61 | 0.07 s | 0.30 s | 1.43 s |
| Path disappearances (a SEEN frame followed by unseen frames; 17 files with saved tracks) | 2,522 | 0.03-0.05 s | 0.27-0.40 s | 21.5 s |

Rough split of the 2,522 by the players near the last SEEN position (0.15 box heights): one player 1,248
("anchored"), none 692 ("free"), two or more 539 ("ambiguous"), path conflict 43. 84-89 % last at most 0.2 s,
95 % at most 1 s; 33 last longer than 3 s. Most of them are in the four second-half windows (60 fps, ~94,000
frames), which are labelled on few frames. Labelled frames inside them: VISIBLE 1,210, HIDDEN 283, OUT 382.
Note: most disappearances are the detector missing a visible ball for a frame or two, not true occlusions; the
stage cannot tell the two apart and treats them alike.

(FRESH_02 / 03 / 05 / 07 / 08 / 09 have saved player tracks in other folders; they are included in the measurement
when the track document's hash equals the `tracks_sha256` of the saved ball document.)

## Interface

`spana.cli ball-state --path PATH.json --tracks TRACKS.json --config C --out STATE.json` writes
`spana.ball_state` 1.0.0 (`spana/ball/occlusion.py`, `validate_ball_state`).

- Frame, one per path frame: `{frame, t, state, reason, center, radius, anchor_track, since_seen_frames, stretch}`.

| state | meaning | position |
|---|---|---|
| SEEN | the path's SEEN frame, copied; nothing else is ever SEEN | the path's |
| OCCLUDED_ANCHORED | inferred at the player who had it (`anchor_track`) | centre + radius |
| OCCLUDED_FREE | inferred along its own line | centre + radius |
| LOST | an inference was running and was given up | none |
| UNKNOWN | no inference | none |

- Occlusion log, one per disappearance: last SEEN frame / position / stretch, case and reason, anchor track,
  inferred frames, how it ended (REACQUIRED / REACQUISITION_MISS / LOST / UNKNOWN / END_OF_CLIP + reason), the
  reappearance (frame, stretch, distance to the inferred point, radius), `joined`, `wrong_anchor`.
- The rules are the module text of `spana/ball/occlusion.py` (cases, limits, ends). Decided once, at the first
  unseen frame, from the frames BEFORE it only, so the reacquisition test is a fair test.
- No role, kit, team, clip or frame logic. A held ball is a ball anchored high on whoever has it.

## Config (`ball_occlusion`, config 2.30.0): STATED PRIORS, set before any measurement, not fitted

`_h` = player box heights, `_d` = ball diameters, `_s` = seconds.

| key | value | why |
|---|---|---|
| `enabled` | false | Nathan decides after the numbers |
| `evidence_window_s`, `min_evidence_frames` | 0.2, 3 | enough frames for a velocity at 30 fps |
| `anchor_max_gap_h` | 0.15 | ~0.25 m: the ball is at a player |
| `anchor_margin_h` | 0.10 | two players this alike in distance: do not pick one |
| `anchor_max_rel_speed_h_per_s` | 3.0 | ~5 m/s: a dribble touch is below, a pass or shot above |
| `anchor_high_min_h`, `anchor_feet_y_h`, `anchor_upper_y_h` | 0.45, 0.05, 0.60 | last seen above knee-to-hip height: upper anchor |
| `anchored_radius0_h`, `anchored_growth_h_per_s`, `anchored_max_radius_h`, `anchored_max_s` | 0.35, 0.10, 0.75, 4.0 | ~0.6 m around the anchor, slow growth |
| `free_radius0_d`, `free_growth_d_per_s`, `free_max_radius_d`, `free_max_s` | 2.0, 20.0, 12.0, 0.5 | a ball slows, bounces, is deflected: the line is trusted briefly |

Choices made here, for Nathan to overrule:
- "The anchor's track switches ID": the track id is gone from the frame, the track is LOST, or a NEW identity
  doubt begins on it (`uncertain_episodes` rises). A doubt that was already there does not block anchoring: the
  ball follows the box in the picture, not a name.
- A close player who moves differently from the ball makes the case FREE (the ball is leaving or passing him),
  not UNKNOWN.
- A path CONFLICT (two ball candidates) is never inferred across.

## Measurement protocol (written before measuring)

- Files: the 17 + 6 labelled DEV files, saved path documents (both new path switches off) and saved player tracks.
  Only `ball-state` runs. No detector, tracker, path or full-match run.
- Switch off vs on, per file and pooled:
  1. SEEN: frames, positions, wrong / answers and correct SEEN of the path score. Must be identical.
  2. HIDDEN-label frames: share with an inferred position, UNKNOWN, LOST.
  3. Reacquisition: of the occlusions with a running inference at the reappearance, the share inside the radius;
     by case; plus how the others ended.
  4. VISIBLE-label frames the path misses: inferred centre vs the label centre: inside the radius, inside the
     scorer's tolerance, median error.
  5. OUT-label frames given a position (wrong).
  6. Wrong-anchor count.
- No pass bar. The switch stays OFF; nothing consumes the states.
