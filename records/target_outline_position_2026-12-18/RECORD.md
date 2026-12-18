# Target in crowds: his outline as the answer, and what a position could separate, 2026-12-18

Branch `evaluation/target-outline-and-position` (owner layer: evaluation), from `identity/target-rivals-refind-carry`
60125eb. Measurement only: nothing in `spana/`, `config/default.yaml` or `docs/INTERFACES.md` changes.

## Priors and definitions, written before any run (commit 1 of this branch)

All numbers live in `config/target_outline.yaml`. Nothing is tuned after a result.

### Part A

**Cases.** All 81 gaps of today's stage on DEV (30 bridged = the control, 18 NO_LANDING, 9 BACKWARD_NOT_CLEAR, 24
OUT_OF_PICTURE), taken from the stored jobs. The out-of-picture gaps are run too, because a rule that accepts an
outline would run on every gap and its wrong answers there count. The 19 in-picture expiries are reported as a
subset of these gaps. The 31 carries of the 12-17 run that are not the same SAM 2 input as one of the 81 are run
as well and reported in their own table (they come from another chain), never added to the result.

**Passes.** No mask was stored by any earlier run, so everything is run again. Forward: exactly the stored job (same
frames, same box prompts for him and the 3 rivals, same checkpoint), in the crop the stored result ended on. Its
box IoUs are compared with the stored ones to show it is the same pass. Backward: from the last grid frame on
which his forward outline is not empty, prompted with the forward outlines themselves on that frame (his and every
rival's that is not empty), back to S. No detected box is used after S.

**Labelled frames.** A labelled frame on the grid is judged with that frame's outline. A labelled frame between two
grid frames (60 fps clip, odd start) is judged with the outline of the grid frame just before it (1/60 s).

**1. Where the outline is, by the labelled boxes only.** share(q) = part of the outline's pixels inside q's box.
- ON HIM: his share >= 0.5 (`truth_most`) and at least 0.10 (`truth_clear`) above every other labelled person's.
- ON ANOTHER PERSON: another person's share >= 0.5 and at least 0.10 above his. Also when he is not labelled and
  another person's share is >= 0.5.
- SHARED: his share and another's both >= 0.30 (`truth_large`), neither rule above holding.
- NOTHING: no outline. HE IS NOT LABELLED: no label for him and the outline is on no labelled person.
- UNCLEAR (a sixth class, needed because the five do not cover everything): none of the above.
- "Not on him" = ON ANOTHER PERSON, SHARED or UNCLEAR. HE IS NOT LABELLED is not checkable and is reported.
- Labelled boxes overlap in a crowd, so a perfect outline of a half-hidden player can come out SHARED. That is
  counted against the outline (fail closed) and such frames are listed with the two labelled boxes' overlap.

**2. Checks with no box and no label**, per grid frame:
- a) IoU of the forward and backward outline >= 0.5.
- b) no rival's forward outline covers more than 0.10 of his forward outline.
- c) against the grid frame before: area changes by at most a factor 1.5, centroid moves at most 0.25 of the
  earlier outline's height.
- Stated sets: a, b, c, a+b, a+c, b+c, a+b+c, and a+b+c kept only up to the frame before its first failure
  ("prefix"). An empty outline is never accepted.

**3. Result.** Fill only: an outline answers a labelled frame only where today's document (re-find ON, 2,366
correct) is not TARGET. Where two gaps of one player cover the same frame, the gap with the later start answers.
- New correct = accepted, ON HIM, on such a frame. Wrong = accepted and not on him on such a frame.
- Also reported: the box round the outline judged by the scorer's own match rule; and, on frames today has right,
  what would happen if the outline replaced the tracker box (nothing is lost by fill-only).
- Crowd size as in the last record (labelled people within 2 of his labelled box heights: alone, 2-3, 4-6, 7+,
  not in the picture).
- Not simulated: a later gap of the same player starting from an outline answer (the stage is a chain).

**4. Cost.** Same formula as the last records: GPU-seconds on DEV / followed minutes on DEV x 90 x US$0.000306.
Total = today's stage (US$19.86) + the extra passes.

**Bar A** (also in `docs/DECISIONS.md`): GO only if one of the 8 stated sets gives 0 accepted frames not on him in
every crowd size, at least 100 new correct labelled frames on top of 2,366, and a total under US$20 per 90 min.

### Part B

- Cases: the OUT_OF_PICTURE gaps where he is labelled again in the clip, and the 19 in-picture expiries.
- His last position = the centre of his TARGET box at S, carried by the stored per-frame camera transforms (as
  `spana.identity.reid._position_fit` does). Heights are his box height at S, carried the same way.
- "Back" frame R = the first labelled frame after S, and after any labelled frame without him, on which a tracker
  box is on him by the scorer's attribution (so there is something to re-find). The first labelled frame with him,
  box or not, is reported beside it.
- Reach = 0.35 + 2.0 x gap seconds, in body heights (`reentry_position_base_h`, `reentry_position_speed_h_per_s`).
  The 3.0 s limit and the pan limit of the product rule are NOT applied: this is an upper bound.
- Other people = every labelled person on R (position = box centre). Same side = same entry in `sides.json`.
- Separated = he is within reach AND (nobody else is, OR he is the nearest to the carried point and the next
  person in reach is at least 0.35 body heights further).
- Drift of the camera estimate: the chained per-frame transforms over 1, 3 and 10 s against a direct picture-to-
  picture match (ORB features outside person boxes, RANSAC, at least 30 inliers), at five picture points, in body
  heights (median labelled height of the clip). It is a disagreement between two estimates, not a ground truth.
- Needed accuracy = half the distance between him and the nearest other person on R, over the separated cases.

**Bar B:** the pitch reference is "worth building next for the target" only if a perfect position separates, alone
or with the team label, at least half of the cases.
