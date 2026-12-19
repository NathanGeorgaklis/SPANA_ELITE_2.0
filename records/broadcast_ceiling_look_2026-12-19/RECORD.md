# Best-case look: one player through crowds on sharp broadcast footage, 2026-12-19

Branch `evaluation/broadcast-ceiling-look` (owner layer: evaluation), from `evaluation/target-outline-and-position`
c16afe6. Looking and measuring only: nothing in `spana/`, `config/default.yaml`, any switch or `docs/INTERFACES.md`
changes.

**Footage set BROADCAST_LOOK.** `~/Downloads/MAN_UNITED_LIVERPOOL.mp4` (the task names it `MAN_U_LIVERPOOL`; this is
the only file of that kind there), sha256 `1f05c3a5…b3f162`, H.264, 1920x1080, 25 fps progressive, 203,400 frames
(2 h 15 min 36 s), 3.1 Mbit/s. Private testing only: not DEV, not EVAL, nothing fitted or tuned on it, never in a
demo, a training set or the repository. Only numbers, this record and small sheets of single frames are committed.

**State: FINISHED. Nathan approved the four pieces and the upload ("yes upload them"); reviewed 84 of 84 answers; scored once. BAR 1 NOT MET, BAR 2 NOT MET. Modal volume `spana-broadcast-look` DELETED; Modal spend US$0.18 of GPU time.**

## The two bars (Nathan's, measured as written)

1. The target is lost at every camera cut (accepted). He must be found again immediately when he is back in the
   picture, with no tap and never wrong.
2. Every player of both teams carries the right team label, A or B, at all times. UNKNOWN on an outfield player is a
   miss. A wrong label is a failure.

## Step 1a: frame rate

Config times are seconds and body heights (`spana.config.frames_for`), frame time is the container timestamp, and no
frame rate is written into `spana/`. Settings that count frames or samples, and what 25 fps does to each:

| setting (config/default.yaml unless named) | value | at 25 fps |
|---|---|---|
| `tracking.confirm_min_observed_frames` with `confirm_s` 0.10 | 2 | a track confirms on its 4th frame (0.12 s); 0.10 s at 30 and 60 fps |
| `tracking.rematch_max_s` 0.20, `predict_max_s` 0.50, `lost_max_s` 2.0 | seconds | 5, 12, 50 frames: fewer looks in the same time, same time |
| `camera.cut_hist_distance`, `min_inliers`, `scale_noise_log` | per frame pair | pairs are 40 ms apart (33 at 30 fps, 17 at 60): a pan changes more per pair, so CUT / UNKNOWN is a little more likely; zoom allowance 0.02 + 1.0 / fps = 0.06 per pair |
| `team.sample_every_s` 0.05 | step in frames | step 1 (0.04 s): every frame is sampled, slightly denser than on DEV |
| `team.min_segment_frames` 8, `min_votes` 5, `role_min_frames` 5 | sampled frames | reached in 0.32 s / 0.20 s of clean frames instead of 0.4 s / 0.25 s; `min_segment_s` 1.0 still holds |
| `team.keeper_side_min_frames` 100 at `keeper_side_sample_every_s` 0.1 | sampled frames | step 2 (0.08 s): 8 s of voting play instead of 10 s |
| `keepers.view_step_s` 5.0, `min_evidence_s` 60, `min_track_s` 0.5 | seconds | unchanged |
| `ball.confirm_min_obs` 3 in `confirm_window_s` 0.30 | sightings | the window holds 8 frames (9 at 30 fps, 18 at 60): a little stricter |
| `ball.diameter_window` 5, `velocity_smoothing` 0.5 | per sighting | cover 0.2 s instead of 0.08 s at 60 fps: slower to follow a change |
| `reid.samples` 5, `set_samples` 10, `keepers.samples` 3 | crops, spaced in seconds | unchanged |
| `reid_resolve.min_evidence_frames`, `ball_occlusion.*_frames` | 3 / 3 / 2 | switched off |
| `config/sam2_spike.yaml target_fps` 30 | grid step = round(fps / 30) | step 1: SAM 2 sees every frame, 25 a second (30 on DEV) |

**Answer: the pipeline runs honestly at 25 fps with `config/default.yaml` as it is. No config copy is needed and none
is made.** Every limit is a time; the frame counts are minimum-evidence counts whose meaning in time moves by at most
a fifth. What 25 fps does change is the picture, not a setting: a player moves further between two frames (a sprint
is about 0.2 body heights per frame), so box overlap between frames is lower and the camera test sees bigger jumps.
That is part of what is being measured.

## Step 1b: camera cuts over the whole file

`cut_pass.py` runs the existing test (`spana.tracking.camera.CameraMotionEstimator`, `camera.cut_hist_distance` 0.55)
on every frame with no person boxes; no detection, no tracking. `kind_pass.py` and `shot_kinds.py` sort frames into
kinds by stated priors (`look.yaml`). Numbers: `shots_summary.json`, `unflagged_changes.json`.

- **Cuts found by the existing detector: 500** (501 shots, median 7.0 s, longest "shot" 267 s). Camera UNKNOWN on
  498 more frames.
- **The detector misses many camera changes.** It compares colour histograms, and a cut from the wide camera to a
  close-up on grass barely changes the colours. Of 703 changes between a main-camera picture and another kind (253
  in the first half), 299 carry a CUT, 124 only an UNKNOWN, and 280 carry no flag. By eye in the first half: 8 of 8
  UNKNOWN-only or CUT changes were real camera changes; of 8 with no flag, 1 was a real cut, 3 were the edge of a
  replay wipe, 3 were my own rule flickering at a goalmouth crowd and 1 was a second wide camera. So the true number
  of camera changes is well above 500, and for about a fifth to a third of them the tracker is not told CUT.
- **Kinds of picture, whole file:** main wide camera 68.1 %, replays (between two wipes) 8.7 %, everything else
  (close-ups, other cameras, crowd, bench, graphics) 23.2 %. First half: 66.3 % / 11.0 % / 22.6 %. 114 replay wipes,
  54 replay blocks.
- **Unbroken main-camera stretches, whole file:** 358, median 7.0 s, mean 15.5 s, 159 of 10 s or more, 61 of 30 s
  or more. Ten longest: 170.0, 143.9, 96.9, 92.5, 91.6, 84.1, 83.7, 81.2, 75.4, 71.5 s. First half: 129 stretches,
  median 7.4 s, 57 of 10 s or more, 18 of 30 s or more.
- The file has no score graphic and no half-time: frame 0 is the kick-off, the second half starts at frame 73043
  (48:42), and the match goes to extra time.

Limits of this bookkeeping, stated: the kinds are my rule, not a labelled truth. A goalkeeper in a green kit in
close-up reads as grass; a second wide camera reads as MAIN; a cut the detector misses between two wide views stays
inside a stretch. The three chosen stretches were checked by eye and by the numbers (no CUT, at most 1 UNKNOWN frame,
largest histogram step 0.14).

One prior was amended once, before any piece was chosen: `main_max_tallest_h` 0.20 -> 0.35. At 0.20 one unbroken shot
was split where players and the goal frame stand together in the goalmouth (they measure as one thing, 0.21-0.27);
close-ups on grass measure 0.57-0.97.

**What I saw of the second half:** to find where the first half ends I looked at one-a-second pictures up to 52:48,
so about four minutes of second-half play at 12 s spacing, plus the whole-file numbers above. No piece, target or
rule uses it.

## Step 1c and 1d: proposed pieces and targets (`manifest.json`, `sheets/*_proposal.jpg`)

Rules are in the manifest (`piece_rule`, `target_rule`). No tracker result exists yet, so none could steer the choice.

| piece | frames | clock | length | what it holds | proposed target |
|---|---|---|---|---|---|
| P1_goalmouth | 34862-38458 | 23:14-25:38 | 143.9 s | the longest stretch of the half: open play ending in a goalmouth crowd | outfield, red shirt in the goalmouth (7 people within 2 body heights) |
| P2_free_kick | 67932-70024 | 45:17-46:41 | 83.7 s | free kick with a line of ten players, then open play to a goal | outfield, white shirt in the line (8 within 2 body heights) |
| P3_corner | 48763-49352 | 32:30-32:54 | 23.6 s | corner; play then leaves his end and comes back | the goalkeeper defending the corner |
| P4_broadcast | 7378-13377 | 4:55-8:55 | 240.0 s | as broadcast: 25 detected cuts, close-ups, 2 replays, 13 returns to the main camera | outfield, red 17 |

Total 491.2 s (12,280 frames). Player height on the four crowd pictures: median 84 to 122 px.

Things to know about the proposal:
- P3 is the only first-half stretch of 15 s or more that opens with a corner; it is short.
- P1's crowd is in its last four seconds: it tests 140 s of open play and going into a crowd, not coming out.
- P4 has no set piece. Its target stands in a loose group, not a packed crowd; its test is Bar 1 (cuts and returns).
- The local detector was run on one picture per piece (4 frames) to mark the targets. Nothing else was run.

## Step 2: today's system on the four pieces

Nathan approved the four pieces, the targets, the upload to a new Modal volume and keeper slots from the pieces only.
Pieces were cut frame-exact (libx264 crf 10, 25 fps; frame 0 of each piece checked against the original) and kept in
`~/spana-broadcast-look/pieces`; every document is in `~/spana-broadcast-look/docs` and `stage`, outside the repository.

- Detection: local (`run_detect.sh`, the detector of `models/rfdetr_v1.json` on this Mac), because the Modal detection
  tools are not on this branch and adding them would change `spana/cli.py`. 12,280 frames, 82 min.
- Tracks, ball, ball path, re-ID embeddings, teams, keeper slots, keeper sides: `run_pipeline.sh`, `config/default.yaml`
  unchanged (schema 2.50.0: bridge ON, re-find after exit ON, carry OFF). No config copy: nothing differs for 25 fps.
- Keeper slots: **UNKNOWN (ENDS_NOT_FOUND)**. The four pieces do not hold the goalkeeper evidence the slot rule asks
  for; it failed closed. No box carries a keeper label.
- Team model FITTED (separation 0.956).
- SAM 2 bridge stage on Modal, volume and app `spana-broadcast-look`. The stage code ran from a copy outside the
  repository whose only difference is those two names (`target_bridge.volume.yaml` is that copy of
  `config/target_bridge.yaml`; `app_name` and `volume_name` differ because the names in the repository belong to an
  earlier task's deleted volume). 5 jobs, 574 GPU-seconds, **US$0.18**: 1 CONFIDENT bridge (P3), 4 ABSTAIN
  (2 OUT_OF_PICTURE, 1 BACKWARD_NOT_CLEAR, 1 NO_LANDING), 1 not attempted (CAMERA_BREAK).

**The one selection per piece** (`find_selection.py`, rule in `look.yaml selection`, result in `manifest.json`):

| piece | selection (piece frame, track) | how |
|---|---|---|
| P1_goalmouth | 2796, T000789 | first frame clearly alone. The track under the crowd-picture box (T000871) only reaches back 19 s; he was traced back by eye through two tracker breaks (T000845, T000789; pictures with ids drawn). T000789 begins where he enters the picture at the left edge during a pan, 112 s into the piece, so **the piece tests him for its last 32.0 s only** |
| P2_free_kick | 3, T000010 | **not "clearly alone"**: the piece opens on the free kick and he is never alone before it. First frame on which his track is confirmed, ACTIVE, observed, CERTAIN; he stands in the line |
| P3_corner | 17, T000033 | **not "clearly alone"**, same reason (the corner); the goalkeeper on his line among others |
| P4_broadcast | 2493, T001297 | first frame clearly alone of the track he has on the crowd picture; that is 99.7 s into the piece, so **the piece tests him for its last 140.3 s** |

All four selections were looked at as pictures and are the manifest's player.

Tracker facts on this footage (numbers from the tracks documents):

| piece | frames | camera UNKNOWN / CUT frames | tracks | ended by CAMERA_MOTION_UNKNOWN | by CAMERA_CUT | by LOST_EXPIRED |
|---|---|---|---|---|---|---|
| P1_goalmouth | 3,597 | 21 / 0 | 960 | 334 | 0 | 146 |
| P2_free_kick | 2,093 | 0 / 0 | 411 | 0 | 0 | 143 |
| P3_corner | 590 | 2 / 0 | 187 | 38 | 0 | 29 |
| P4_broadcast | 6,000 | 499 / 24 | 2,623 | 1,545 | 193 | 188 |

In P4 the camera-motion estimate goes UNKNOWN for runs of consecutive frames inside the main-camera picture (for
example piece frames 2228 to 2253), and every track is ended and restarted on each of those frames.

## Step 3: the review

`review_build.py` (items by the pure rules in `review_plan.py`), page `review_page.html`, numbers in
`review_summary.json`. 74 items, 84 answers, nothing left out: 6 TARGET stretches, 4 gaps of 1 s or more, 2 returns,
2 CANDIDATE offers, 60 team boxes (drawn from 154,009 observed person boxes on main-camera frames: the 16 strata piece
x crowd size visited in turn, seed in `look.yaml`). Random order; the page shows nothing of what the system decided
except the team label. Browser check (`browser_check.mjs`, real Chrome, headless): 84 of 84 answers given by key and
click, 0 broken pictures, answers kept over a restart, export identical (`browser_check.json`).

## Step 4: the score

One scoring run (`review_score.py`) on the frozen answers: `score/answers_frozen.json`, sha256 `208febd0…8211b1b7`;
all numbers in `score/score.json`.

**BAR 1: NOT MET. BAR 2: NOT MET.**

### The target

| piece | role | in the picture | TARGET | TARGET marked No | share |
|---|---|---|---|---|---|
| P1_goalmouth | outfield | 32.0 s | 6.2 s | 0 | 19 % |
| P2_free_kick | outfield | 83.6 s | 5.6 s | 0 | 7 % |
| P4_broadcast | outfield | 140.3 s | 18.4 s | 0 | 13 % |
| outfield together | | 255.9 s | 30.2 s | 0 | 11.8 % |
| P3_corner | goalkeeper | 22.9 s | 3.6 s | 0 | 15.7 % |
| all | | 278.8 s | 33.8 s | 0 | 12.1 % |

Never wrong: all 6 TARGET stretches were answered "the same player", both returns "same player". "In the picture" is
Nathan's answer per gap from three pictures (start, middle, end); he answered "yes, all of it" for all four long gaps.
For the 121.8 s gap of P4 that answer covers close-ups and replays between the three pictures, so P4's 140.3 s is an
upper figure.

Inside crowds (3 or more other people within 2 body heights of him): followed 13.0 s, wrong 0 s. Lost starting in a
crowd: 3 gaps, 103.9 s, 2 of them never found again (P1, P2).

Every gap:

| piece | gap (piece frames) | length | system's reason | in the picture | found again | bridge stage | re-ID after the gap began |
|---|---|---|---|---|---|---|---|
| P1 | 2950-3596 | 25.9 s | ABSTAIN TRACK_OCCLUDED, then track LOST_EXPIRED | yes, all | never | ABSTAIN OUT_OF_PICTURE | 9 decisions, 0 offers |
| P2 | 144-2092 | 78.0 s | ABSTAIN IDENTITY_UNCERTAIN, then LOST_EXPIRED | yes, all | never | ABSTAIN BACKWARD_NOT_CLEAR | 13 decisions, 0 offers |
| P3 | 103-109 | 0.28 s | LOST TRACK_LOST | (under 1 s, not asked) | yes, right | CONFIDENT bridge | none |
| P3 | 114-589 | 19.0 s | track ended LEFT_FRAME | yes, all | never | ABSTAIN NO_LANDING | 5 decisions, 0 offers |
| P4 | 2765 | 0.04 s | LOST TRACK_LOST | (not asked) | yes, right | ABSTAIN OUT_OF_PICTURE (track came back by itself) | none |
| P4 | 2955-5999 | 121.8 s | track ended CAMERA_MOTION_UNKNOWN (a camera break the system flagged) | yes, all | never | NOT ATTEMPTED (CAMERA_BREAK) | 16 decisions, 1 offer, left CANDIDATE for 13.0 s |

Losses at camera cuts on their own: 1 (P4, 121.8 s). The other three long losses happened with no cut, on the main
camera, with him in the picture.

The two CANDIDATE offers (P3 T000061 for 0.16 s, P4 T001578 for 13.0 s): Nathan answered "same player" for both. The
system had the right player in the P4 offer and did not take him.

### BAR 1

Returns into the picture after a cut or after leaving: 3. Found within 1 s: 2 (both gaps under 0.3 s on the main
camera; right). Within 3 s: 0. Later: 0. **Never: 1** (P4, after the camera break; stopped by: no rule for a cut,
the one re-ID offer left as a CANDIDATE). Found wrong: 0.

Not counted in those three, because he never left the picture: 3 losses (P1, P2, P3; 122.9 s), never found again,
stopped by: no offer (27 re-ID decisions: mostly BELOW_MIN_SIMILARITY, also NO_CANDIDATE, NOT_MUTUAL, MARGIN).

**BAR 1: NOT MET.** 2 of 3 returns found at once, 1 never; and after each of the four long losses he was not found
again for the rest of the piece (244.7 s of 278.8 s).

### BAR 2

All 154,009 observed person boxes on main-camera frames; 844 are called REFEREE_OTHER, none keeper (slots UNKNOWN).
Of the other 153,165: **A or B 80.8 %, UNKNOWN 19.2 %** (29,367 boxes). Inside crowds (35,239 boxes): A or B 81.1 %,
UNKNOWN 18.9 %. Per piece UNKNOWN: P1 14.7 %, P2 14.6 %, P3 25.6 %, P4 25.2 %. Reasons on the UNKNOWN track segments:
TOO_FEW_CLEAN_FRAMES 996, COLOUR_OUTLIER_NO_ROLE 108, COLOUR_OUTLIER 49, ROLE_POSITION_UNSURE 26.

Sample of 60: 48 carried A or B: **48 right, 0 wrong** (95 % upper bound 6.0 %); inside crowds 22 right, 0 wrong
(bound 12.7 %). 12 carried UNKNOWN: Nathan answered Wrong for 9 (a player with no team), Not a player for 1, Right for
2 (one of them the goalkeeper). No sampled box was called referee or keeper, so "called referee or keeper by mistake"
has 0 of 0 in the sample; it is not measured.

**BAR 2: NOT MET.** No A / B label was wrong, but 19.2 % of the boxes have no team (the bar allows none), and in the
sample 9 of the 12 UNKNOWN labels sit on a player Nathan could name the team of.

### Shirt number

Readable on 3 of 10 pictures asked (all 3 in P4, red 17 from behind: 3 of 4 there; 0 of 6 in the other pieces). No
review of club footage ever asked this, so there is no club figure to set beside it.

### Beside DEV and the demo piece

| set | person box height, median (10 % - 90 %) | headline |
|---|---|---|
| BROADCAST_LOOK, 4 pieces | 99 px (74 - 136) | TARGET 12.1 % of the time in the picture, 0 wrong |
| DEV, 4 labelled clips | 113 px (84 - 181) | 2,366 of 3,449 labelled frames correct (68.6 %), 0 wrong |
| demo piece | 183 px (107 - 316) | goalkeeper TARGET 59.2 s of 106.8 s followed (55 %), 0 wrong by eye |

All 1080 lines high. The broadcast players are not larger than the club footage's: the picture is sharper, the
players are smaller, the camera pans and zooms all the time, and the units differ (DEV counts labelled frames).

### Plainly

**No.** With the best picture today's system does not keep one player through crowds and normal play. It is never
wrong (0 wrong TARGET seconds, 0 wrong returns, 0 wrong team labels in the sample), and it follows him for 6, 6, 4
and 18 seconds before losing him for good.

What still loses him, by seconds lost:
1. 121.8 s (P4): the camera-motion estimate goes UNKNOWN on the broadcast camera and ends every track; after a camera
   break nothing may return him to TARGET (the bridge is not attempted, the re-ID offer stays a CANDIDATE).
2. 78.0 s (P2): identity uncertain in the free-kick line; the track expires; he comes out under a new track.
3. 25.9 s (P1): he passes behind another player for more than a second; the track expires; new track.
4. 19.0 s (P3): the goalkeeper's track is ended as LEFT_FRAME at the picture edge during a pan while he stays in view.

**The single thing that would recover the most: an automatic re-find of the target after his track has ended while
he is still (or again) in the picture**, whatever ended it (camera break or cut, expiry behind a crowd, a wrong
"left the frame"). All 244.7 lost seconds lie after such an end; today the re-find made 43 decisions over them and
returned him 0 times, though its one offer was the right player. Not built here. How much of the 244.7 s a re-find
could win with today's re-ID evidence was not measured: most decisions were BELOW_MIN_SIMILARITY, and the shirt
number was readable on 3 of 10 pictures.

## Step 5: renders

`tools.target_render` per piece with the final target document and the ball, shrunk to 1280 px wide:
`runs/broadcast_look/P{1..4}_*.target.mp4` (15.7, 15.6, 6.3, 16.7 MB), not committed (the folder is git-ignored).

## Tests

- Targeted: `tests/test_broadcast_look.py`, 12 passed (shot-kind rules, item builder, scorer and both bars on made-up
  frames and answers).
- Adjacent: 92 DEV and demo documents hash the same before and after (`inputs_before.sha256` = `inputs_after.sha256`).
- Full suite not run: no shared code changed (`git diff` touches `docs/` only, plus new files here and the test).

## Caveats

- Four pieces, four targets, one match: these are counts, not rates.
- Two selections are not "clearly alone" (P2, P3), and two targets are tested for only part of their piece (P1, P4).
- P1's target was traced back by eye through two tracker breaks to place the selection.
- "In the picture" for long gaps rests on three pictures per gap.
- Keeper slots were UNKNOWN, so no keeper label was tested.
- About four minutes of second-half thumbnails were seen in Step 1 while locating half-time (stated there); the
  second half is otherwise unopened.

## Files

`manifest.json`, `look.yaml`, `target_bridge.volume.yaml`, `cut_pass.py`, `kind_pass.py`, `shot_kinds.py`,
`shots_summary.json`, `unflagged_changes.json`, `proposal_sheets.py`, `sheets/` (4 single frames), `run_detect.sh`,
`run_pipeline.sh`, `find_selection.py`, `review_plan.py`, `review_build.py`, `review_page.html`, `browser_check.mjs`,
`browser_check.json`, `review_summary.json`, `review_score.py`, `score/answers_frozen.json` (+ `.sha256`),
`score/score.json`, `hash_inputs.sh`, `inputs_before.sha256`, `inputs_after.sha256`.
