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

---

# Results (after the priors above; nothing was changed after seeing a number)

Two things were corrected in the measuring tools, neither a threshold:
- Part B: a followed track that was never TARGET has no "last TARGET frame"; its last observed box stands in (4 of
  the 16 measured expiries; at least these have no window in Part A).
- Drift tool: the first run matched the broadcast graphics (about 1,000 "inliers" at zero motion). Matches that
  stay in place while the chain says the picture moved are now left out before RANSAC.

## Part A: his outline as the answer. VERDICT: NO-GO

**What was run.** 85 SAM 2 jobs (the 81 gaps of today's stage, plus 4 carries of the 12-17 run with other inputs;
the other 27 carries are the same forward input as one of the 81), 16,625 grid frames, forward and backward, all
masks kept. All of it had to be run again: no earlier run stored an outline. The re-run forward pass is the
stored one to within GPU noise: the largest box-IoU difference is 0.14, the median of the per-job maxima is 0.00,
and the per-frame "clear" verdict differs on 5 of 16,625 frames (3 jobs).

**1. Where the forward outline is, by the labelled boxes** (2,105 labelled frames inside the 81 windows; 115 of them
on the 60 fps clip are judged with the grid frame 1/60 s before):

| | ON HIM | ON ANOTHER PERSON | SHARED | UNCLEAR | NOTHING | he is not labelled |
|---|---|---|---|---|---|---|
| all | 973 | 321 | 71 | 1 | 715 | 24 |
| bridged today (control, 30 gaps) | 539 | 6 | 26 | 1 | 52 | 1 |
| NO_LANDING (18) | 176 | 41 | 11 | 0 | 11 | 3 |
| BACKWARD_NOT_CLEAR (9) | 150 | 61 | 23 | 0 | 47 | 0 |
| OUT_OF_PICTURE (24) | 108 | 213 | 11 | 0 | 605 | 20 |
| crowd alone / 2-3 / 4-6 / 7+ (ON HIM : ON ANOTHER) | 62:15 / 405:69 / 394:66 / 112:15 | | | | | |
| he is not in the picture | 0 | 156 | 0 | 0 | 562 | 24 |
| outfield / goalkeeper / referee (ON HIM : ON ANOTHER) | 871:321 / 35:0 / 67:0 | | | | | |

- On the 1,446 labelled frames today's document does not answer: ON HIM 460, ON ANOTHER PERSON 270, SHARED 70,
  UNCLEAR 1, NOTHING 621, not labelled 24.
- The outline moves to another person in 14 gaps while he is still labelled, and after he leaves the picture it
  usually does not stop: it is on someone else on 156 labelled frames.
- **FRESH_07 player 14, frame 66:** the outline was on him, not on player 15; it also took in the leg of player 15
  behind him, and the two labelled boxes overlap (IoU 0.52), so the label rule calls the frame SHARED (his share
  0.80, player 15's 0.71). The wrong answer of the 12-17 carry was the choice of box, not the outline. Picture:
  `sheets/f07_p14_frame66.jpg` (yellow forward, magenta backward, green his label, red player 15's).

**2 and 3. The checks, fill only** (frames today's document does not answer; "not on him" = wrong answers):

| check set | accepted | ON HIM (new correct) | not on him | of which ON ANOTHER | not labelled | 95 % bound on the wrong rate | wrong by crowd alone / 2-3 / 4-6 / 7+ / not in picture |
|---|---|---|---|---|---|---|---|
| a | 791 | 436 | 335 | 268 | 20 | 46 % | 1 / 60 / 82 / 37 / 155 |
| b | 506 | 278 | 204 | 173 | 24 | 46 % | 1 / 13 / 40 / 32 / 118 |
| c | 799 | 456 | 325 | 256 | 18 | 45 % | 1 / 63 / 80 / 37 / 144 |
| a+b | 481 | 258 | 203 | 172 | 20 | 48 % | 1 / 13 / 40 / 32 / 117 |
| a+c | 772 | 434 | 321 | 255 | 17 | 46 % | 1 / 59 / 80 / 37 / 144 |
| b+c | 488 | 274 | 196 | 165 | 18 | 46 % | 1 / 13 / 39 / 32 / 111 |
| a+b+c | 469 | 256 | 196 | 165 | 17 | 47 % | 1 / 13 / 39 / 32 / 111 |
| a+b+c up to the first failure | 90 | **80** | **9** | 0 | 1 | 17 % | 0 / 6 / 2 / 1 / 0 |

- No set reaches 0 wrong. The checks barely filter: forward and backward agree with each other when both are on
  the wrong person (the backward pass starts from the forward outline), a rival's outline does not overlap an
  outline that has jumped to an unprompted person, and a jump between two players standing together is small.
- The prefix set is the only careful one: 80 new correct (72 of them also right by the scorer's box rule), 9 not
  on him, all SHARED with overlapping labelled boxes (IoU 0.42 to 0.90; frame 66 above is one of them, on him by
  eye). 80 is below the 100 the bar asks for, and 15 players gain.
- By group, a+b+c: outfield 224 on him / 191 not; goalkeeper 7 / 0; referee 25 / 5. Prefix: outfield 59 / 4;
  goalkeeper 2 / 0; referee 19 / 5. DEV has two goalkeepers, so the goalkeeper column is thin.
- The 19 in-picture expiries: 14 have a window with labelled frames after the track end (the others were never TARGET, so there is no S, or have no labelled frame left). On their 280
  labelled frames after the track end the outline is ON HIM 165, ON ANOTHER 31, SHARED 6, NOTHING 78. a+b+c
  accepts 83 (67 on him, 16 not); the prefix accepts 12, all on him.
- Frames right today: nothing is lost by fill-only. If the outline replaced the tracker box on the 653 labelled
  frames today has right inside the windows, a+b+c would keep 486, lose 130 and turn 37 wrong; the prefix would
  keep 189 and lose 464.

**4. Cost.** DEV has 14.39 followed minutes (the figure behind US$19.86). The extra backward pass took 2,295
GPU-seconds over the 81 gaps = US$4.39 per 90 minutes, so US$24.25 in total. Forward and backward outline passes
alone, without the bridge's own passes: 5,295 GPU-seconds = US$10.13.

**Against the bar:** 0 wrong: missed by every set. 100 new correct: met by the 7 loose sets (256 to 456) at a
wrong rate near 45 %, missed by the prefix (80). Under US$20: missed (US$24.25). **NO-GO.**

**What a later layer would lose with an outline answer.** A box drawn round an outline is not a tracker box:
- Touches: the ball layer asks which tracked box the ball is at. An outline box has no track id, no Kalman
  prediction and no observed/coasted state, so a touch would have to be decided on geometry alone.
- Team: the team label is evidence gathered along a track. An outline answer carries none, only the target's own
  team, which is known anyway.
- Clips: fine, even better (a tighter crop).
- Review: today every automatic answer names a track a person can check; an outline answer would need its own
  evidence view.

## Part B: what a perfect position could separate. VERDICT: yes by the stated bar, with a caveat

The 24 out-of-picture gaps and the 19 expiries are 40 distinct cases (3 are in both lists).

| | cases |
|---|---|
| not labelled again in the clip (out of picture for good) | 12 |
| labelled again but no tracker box on him again | 1 |
| measured | 27 (26 outfield, 1 referee, 0 goalkeeper) |

On the 27 (reach = 0.35 + 2.0 x gap body heights; he was inside the reach on all 27):

| | cases | separated by position alone | with the team label | others in reach: none / 1 / 2-3 / 6+ |
|---|---|---|---|---|
| all | 27 | **13** | **25** (12 only with the team) | 7 / 7 / 5 / 8 |
| gap under 1 s | 15 | 6 | 13 | |
| 1 to 3 s | 4 | 1 | 4 | |
| 3 to 10 s | 7 | 5 | 7 | |
| over 10 s | 1 | 1 | 1 | |
| crowd alone / 2-3 / 4-6 / 7+ | 2 / 9 / 11 / 5 | 2 / 5 / 6 / 0 | 2 / 7 / 11 / 5 | |
| expiry in the picture | 15 | 5 | 13 | |
| out of picture, back | 9 | 7 | 9 | |
| both | 3 | 1 | 3 | |

- Two of the 27 are already TARGET again today at that frame (re-find after exit).
- **Needed accuracy** (half the distance to the nearest other person, separated cases): position alone median
  0.53 body heights (about 1.0 m), tenth percentile 0.26 (0.5 m), smallest 0.18 (0.3 m); with the team label
  median 0.82 (1.5 m), tenth percentile 0.33 (0.6 m).
- **Drift of today's camera estimate** (chain against a direct picture match, body heights; median / 90th
  percentile): 1 s 0.07 / 0.63 (50 of 52 measurable); 3 s 0.12 / 1.82 (38 of 44); 10 s 0.31 / 1.04 (12 of 16).
  It is a disagreement between two estimates, and the direct match fails exactly on the big pans.
- So for gaps under 1 s (15 of the 27) the camera estimate that already exists is typically accurate enough; a
  pitch reference adds nothing there. For gaps over 1 s (12 cases) the tail of the drift is larger than the room
  there is, and that is where a pitch reference would have to earn its place.
- Can one moving camera give 0.3 to 0.6 m on these grounds? Not measured here. Pitch registration from one
  broadcast-style camera is usually quoted at around half a metre to a metre where lines are in view and worse in
  midfield with no lines; these pictures often show no lines. I would not count on better than 1 m, which keeps
  roughly the median case and loses the tight ones. That is my judgement, not a result.
- This is an upper bound three times over: labelled boxes stand in for positions of every person, every person is
  assumed detected, and the team label is assumed known and right for everyone in reach.

**Against the bar** (at least half of the cases, alone or with the team label): 25 of 40 = 63 %. **Yes.** The
number that decides it is 25 of 40; the number that tempers it is that 13 of the 25 are gaps under 1 s that need
no pitch reference, leaving 12 cases, all outfield, for the pitch reference itself.

**What 13-second clips cannot show.** Absences longer than about 10 s (1 case). A player who leaves and comes back
after play has moved on. Keeper slots (they need 60 s). Goalkeepers at all (0 of the 27). A camera cut. Material
that would: unbroken pieces of 3 to 5 minutes, 3 or 4 of them from different matches, each with one followed
target labelled every 6 frames for the whole piece (box, in / out of picture), a goalkeeper among the targets,
and the other people's boxes with side labels on the frames where the target comes back.

## Demo, looking only (nothing fitted)

One forward pass from the gap's start (frame 7979, 2:13) to frame 9499, whole picture, same prompts as the stored
job, 152 GPU-seconds. Clip: `runs/ball_demo/demo_outline_look_2026-12-18.mp4` (4.9 MB, half size). Sheet:
`sheets/demo_outline_look.jpg`.
- By eye the outline stays on the purple goalkeeper through the crowd at 2:13.
- It is on him on the first return (the stretch tracker T000613 holds, frames 8137 to 8995) and on the second
  (T000674, 9127 to 9459), and it is on him in between as well: he never left, only his tracks did.
- It ends at frame 9461, when he leaves the picture, and does not jump to anyone.
- This decides nothing. He wears a kit nobody else on the pitch wears; the DEV failures are outfield players
  among team-mates in the same kit.

## Tests and adjacent check

- Targeted: `tests/test_target_outline_plan.py`, 17 tests on made-up cases (the outline classes, the checks, the
  prefix rule, the camera carry, the reach count), all pass. No full suite: no shared code changed.
- Adjacent: tracks, team and keeper documents hash the same as the 12-17 run's stored hashes
  (`~/spana-target-carry/score/inputs_before.sha256`). The 72 target documents of today's run were only read; none
  is newer than that run. Nothing in `spana/` or `config/default.yaml` changed.

## Modal

Volume `spana-target-outline` (the four DEV clips and the demo piece): deleted. Spend by Modal's billing report:
US$2.22 (5,700 GPU-seconds).

## Files

`build_cases.py`, `outline_modal.py`, `outline_eval.py` (`outline_eval.json`), `position_bound.py`
(`position_bound.json`), `frame_sheet.py`, `demo_look.py`, `manifest.json`, `sheets/`. Masks are outside the
repository (`~/spana-target-outline/masks`, 85 jobs).
