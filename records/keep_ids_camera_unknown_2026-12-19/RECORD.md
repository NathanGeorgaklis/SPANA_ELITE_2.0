# Keep each player's track through camera UNKNOWN (2026-12-19)

CODE TASK "Stop the box numbers changing. Keep each player's track through fast camera moves." Owner layer: tracking.
Branch `tracking/keep-ids-through-camera-unknown` from `evaluation/broadcast-ceiling-look` (b87e4fe).
**Switch `tracking.camera_unknown_carry`: built, OFF.** DEV bar met; the BROADCAST_LOOK bar waits for Nathan's answers
on the review page (30 joins). Nothing was fitted on BROADCAST_LOOK: every value was set on DEV before the one run.

## The finding

On a frame whose camera-motion estimate is UNKNOWN the tracker ended every track and started new ones (new epoch),
the same as on a cut. On the as-broadcast piece that is 1,545 of 2,623 tracks. The estimate goes UNKNOWN when too few
background features survive (fast pan, blur, a picture full of people); the players are still in nearly the same
places one frame later.

## What was built

`MultiPlayerTracker._carry` (spana/tracking/tracker.py), config 2.51.0, `spana.tracks` 2.5.0.

On an UNKNOWN frame (never a CUT) the tracker matches the boxes before and after directly: it votes over every
size- and colour-compatible track / box pair for the one shift (a translation) most tracks agree on. Under a shift a
box is a track's CLEAR fit when it lies within `carry_gate_h` (0.35 body heights) of where the shift puts the track,
its height is within `carry_max_height_ratio` (1.3), torso colour does not veto, and the next nearest box / track of
a comparable size is farther by `carry_clear_margin_h` (0.25). The frame stays a break, exactly as today
(decision `carry_refused`), unless the boxes support ONE shift:

| guard | refusal | what it stops |
|---|---|---|
| at least `carry_min_tracks` (4) tracks seen on the previous frame and 4 high-score boxes | TOO_FEW_BOXES | close-ups; nothing to vote with |
| at least 4 clear fits | TOO_FEW_CLEAR | a crowd where nobody fits clearly |
| clear fits >= `carry_min_share` (0.6) of the previous frame's tracks AND of the boxes now | MOST_BOXES_DO_NOT_MATCH | **a cut the cut detector missed** |
| no second, different shift fitting more than `carry_max_alt_share` (0.5) of the best one's tracks | TWO_SHIFTS | a line of evenly spaced players |
| the clear pairs agree with the shift to a median of `carry_max_scatter_h` (0.08) body heights | BOXES_DISAGREE | a jump in time on the same view (each player moved his own way) |

Accepted, the shift IS that frame's camera motion: status **`CARRIED`**, no track is ended for the camera, no epoch
starts, and the frame is then associated by the ordinary rules, unchanged. So exactly one box that fits keeps the
number; two that fit are contested / IDENTITY_UNCERTAIN as on any frame; a hidden track stays hidden and may recover.
No appearance and no re-ID reference is learned on a carried frame. Downstream (no code changed): the follower does
not treat CARRIED as a break, the team layer takes no colour evidence on it.

The first version took the clearly fitting box directly and skipped the ordinary rules. Under DEV stress it made
silent swaps where two players crossed (the crossing rule did not run): replaced by the version above.

## DEV

The four labelled clips have no UNKNOWN frame, so UNKNOWN was forced (`tools/dev/carry_probe.py`, `run_dev.sh`).

**Bar: no new identity swaps, 0 wrong target frames, target correct >= 2,366 of 3,449. MET.**
- Switch ON, camera as it is: the four tracks documents are identical, frame for frame and tracklet for tracklet, to
  those of the 2,366 score (`~/spana-settle-fix/ov0.2_s0.5`). Fragments 106, transfers 11, silent 0, target 2,366 of
  3,449 correct, 0 wrong: unchanged by construction.
- Forced UNKNOWN (PERIOD,LENGTH in frames), totals over the four clips, benchmark NESTED_V2:

| run | forced frames, carried | tracks | ended by camera UNKNOWN | fragments | silent transfers | wrong target time |
|---|---|---|---|---|---|---|
| today, nothing forced | 0 | 257 | 0 | 106 | 0 | 0 |
| 10,3 switch OFF | 577, - | 6,879 | 6,786 | 2,534 | 0 | - |
| 10,3 switch ON | 577, 548 | 509 | 311 | 280 | 3 | 0 |
| 2,1 ON | 975, 935 | 573 | 399 | 337 | 4 | 0 |
| 30,25 ON | 1,529, 1,465 | 777 | 580 | 403 | 5 | 0 |
| 5,4 ON (4 of every 5 frames) | 1,548, 1,486 | 717 | 532 | 381 | 3 | 0 |
| 5,4 OFF | 1,548, - | 17,998 | 17,939 | 3,066 | 0 | - |
| 131,1 OFF (one forced frame every 131) | 11, - | 372 | 140 | 208 | 3 | - |

  **Every silent transfer (15 rows, 3 places) is on a track that was BORN on a refused frame, a break as today; none
  is on a track the carry kept.** It is today's behaviour after any break: the new tracks start CERTAIN with no
  history, also inside a crowd, and can swap there. The last row shows it with the switch off (a single forced frame at a time:
  the same three). With the switch off and many forced frames it only looks like 0 because no track lives long enough
  to be scored. Not fixed here: it changes how every track starts and so every DEV track.
- One frame pair at a time, against the real run (`carry_probe`, every 5th frame): 359 of 390 sampled frames carried,
  4,275 tracks continued, 4,274 on the same box as the real tracker, 1 differs (an uncertain row; the real tracker had
  refused that track's own box). Two / three frames apart: 6 / 20 differ of 4,206 / 3,908 (0 / 3 on a certain row).
- Simulated missed cut to the same view (jump of 0.5 / 1 / 2 / 5 s, 1,321 samples): carried 22 / 0 / 0 / 0 times.
  The 22 are 0.5 s jumps in a quiet scene; 6 of 214 kept tracks differ (3 certain). **Residual risk, stated:** an
  unflagged cut that returns to the same view within about half a second with most players almost where they were.
- Natural pans, DEV Game 2 first-half pieces (`~/spana-half-run`, 60 fps, no labels): G2_H1_00030 tracks 2,894 ->
  2,346, ended by camera UNKNOWN 1,813 -> 1,131 (91 of 268 UNKNOWN frames carried); G2_H1_02010 2,704 -> 2,286,
  1,648 -> 1,174 (78 of 297). Most refusals there are a close shot of nine people about 550 px tall standing side
  by side: the neighbour is within the 0.25 margin, so under 60 % fit clearly. Left refused (fail closed).

## The other common ending: LOST_EXPIRED

Studied on the four DEV clips (`lost_expired_study.py`): 50 tracks end LOST_EXPIRED, 43 confirmed with a labelled
player. It is **not** "hidden for a moment, came back too late". In 37 of 43 the player is under a NEW track; in 19
that track starts on the very next frame and in 14 more within 0.5 s. The tracker saw his box and refused it:

| why the old track did not take the box | cases |
|---|---|
| torso colour veto on his own box (another player in front changes the colour) | 15 |
| another track also fits: RIVAL_TRACK 5, CONTESTED_NEIGHBOUR 4 | 9 |
| gap past the recovery window (NOT_ELIGIBLE_GAP) | 5 |
| appearance unknown | 3 |
| motion gate | 3 |
| other | 2 |

**Not fixed, and why.** The largest cause already has a fix in the code: the appearance doubt link
(`tracking.appearance_doubt_link`, 2026-11-18) continues exactly these tracks, marked uncertain. It was measured
(fragments 120 -> 108, 0 silent) and left OFF by decision (DECISIONS 2026-11-18): the doubt almost never resolves
and the follower abstains on an uncertain track, so target time fell. Switching it on is that decision, not this
task. The second cause is two tracks fitting one box: the task's own rule says never guess.

## BROADCAST_LOOK: the one run

`run_broadcast.sh`, `carry_on.config.yaml` (default with the one switch on), the detections of the earlier run. Local
only; no upload, so **the SAM 2 bridge stage was not run** and the target is followed without bridges. The same
selections: the same piece frame, the track now under the box the selected track had. One start stopped at the re-ID
step (model folder not linked into this worktree); it was finished from there, the tracks documents untouched
(hashes checked). No change after the run. Numbers: `broadcast_numbers.json` (`measure.py`).

| piece | tracks | ended by camera UNKNOWN | median track length, all (confirmed) | UNKNOWN frames carried |
|---|---|---|---|---|
| P1_goalmouth | 960 -> 655 | 334 -> 24 | 0.24 -> 0.76 s (3.32 -> 3.50) | 20 of 21 |
| P2_free_kick | 411 -> 411 | 0 -> 0 | 2.24 -> 2.24 s (3.36 -> 3.36) | none in the piece |
| P3_corner | 187 -> 154 | 38 -> 0 | 0.60 -> 1.26 s (2.80 -> 2.94) | 2 of 2 |
| P4_broadcast | 2,623 -> 1,897 | 1,545 -> 776 | 0.08 -> 0.24 s (2.24 -> 2.32) | 97 of 499 |
| all | 4,181 -> 3,117 (-25 %) | 1,917 -> 800 | | 119 of 522 |

- Player boxes with no team: **19.2 % -> 18.6 %** (29,367 of 153,165 -> 28,468 of 153,175). P1 14.7 -> 14.2, P2 14.6
  -> 14.6, P3 25.6 -> 24.3, P4 25.2 -> 24.3.
- Target: **33.8 s -> 33.7 s of 278.8 s. No new target stretch.** Before was 33.84 s with one SAM 2 bridge (0.16 s,
  P3) and 33.68 s without; after, without bridges, 33.68 s: P1 6.16, P2 5.64, P3 3.44, P4 18.44, the same frames.
  The target is not lost at a camera-UNKNOWN frame on three pieces (P1 occluded, P2 identity uncertain in the free-kick
  line, P3 lost in the corner crowd). On P4 his last loss IS an UNKNOWN frame, and it is a real cut the cut detector
  missed (17 people -> 2, picture distance 0.515 against the 0.55 cut line): the carry refused it, as built.
- P4's 402 refused frames: 383 TOO_FEW_BOXES (close-ups and replays inside the as-broadcast piece), 15 TOO_FEW_CLEAR,
  2 NO_COMPATIBLE_PAIR, 1 MOST_BOXES_DO_NOT_MATCH, 1 BOXES_DISAGREE.

**Review page** (private footage: local files, nothing uploaded): `~/spana-keep-ids/review/page/index.html`
(`review_build.py`, counts in `review_summary.json`). New target stretches: 0, so no such item. 30 kept-number joins
drawn with a fixed seed from 339 (P1 10 of 83, P3 10 of 32, P4 10 of 224): the frame before a carried run and the
frame after it, "Same player, before and after?". Export gives `keep_ids_review_<id>.json`.

**Bar: none marked wrong, and far fewer tracks.** Fewer tracks: yes (4,181 -> 3,117; on the three main-camera pieces
tracks ended by camera UNKNOWN 372 -> 24). None marked wrong: **open, Nathan's 30 answers.** The switch stays OFF
until then.

Renders with the new tracks: `runs/broadcast_look/P{1..4}_*.target.keep_ids.mp4` (git-ignored, not committed; the
earlier renders are beside them).

## What still breaks a track (P4 after: 1,897 tracks)

Camera UNKNOWN 776 (close-ups / replays with under four people, and real cuts the cut detector missed); LEFT_FRAME
345; UNCONFIRMED_MISSED 319 (one- or two-frame boxes that never became a track); CAMERA_CUT 201; LOST_EXPIRED 199
(colour veto or a rival on his own box, see above); IDENTITY_SETTLED 41.

## Tests

- Targeted: `tests/test_camera_unknown_carry.py`, 18 tests: switch off = today; a pan keeps every number; a run of
  UNKNOWN frames; a CUT is never carried; each refusal (most boxes do not match, more boxes than tracks, too few, two
  shifts, boxes disagree, neighbour too close); two tracks on one box become uncertain; nothing learned on a carried
  frame; a hidden track comes back under its number; the document rules (2.5.0 only, translation, UNKNOWN still means
  every track ended); config values checked.
- Adjacent: the four DEV tracks documents identical with the switch on; forced runs above.
- Full suite: see STATUS.

## Files

`run_dev.sh`, `lost_expired_study.py`, `run_broadcast.sh`, `carry_on.config.yaml`, `measure.py`,
`broadcast_numbers.json`, `review_build.py`, `review_page.html`, `review_summary.json`. Tool: `tools/dev/carry_probe.py`.
