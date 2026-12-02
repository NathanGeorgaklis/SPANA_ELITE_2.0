# Detector retraining task 3: dataset version 3 (2026-11-29, in progress)

## Selection (Nathan's Mac, `tools.detector_select`, rules of DECISIONS 2026-11-29)

Seven reviewed runs: the three 10-minute clips (clip reviews re-applied with the body/kit correction) and the four
full broadcasts. Output `Downloads/SPANA_v3_selection/selection.json`.

| split | bucket | reviewed pictures | objects | objects used | frames selected | cap |
|---|---|---|---|---|---|---|
| train | body/kit | 20 | 7 | 7 | 16 | 60 |
| train | boot/foot | 30 | 10 | 10 | 22 | 60 |
| train | crowd/background | 176 | 31 | 31 | 60 | 60 |
| train | equipment/cone | 18 | 3 | 3 | 12 | 60 |
| train | glove/hand | 18 | 3 | 3 | 12 | 60 |
| train | head | 13 | 3 | 3 | 9 | 60 |
| train | match ball | 535 | 165 | 165 | 200 | 200 |
| train | pitch marking | 6 | 1 | 1 | 4 | 60 |
| train | shin/sock | 19 | 9 | 9 | 15 | 60 |
| train | spare ball | 527 | 88 | 65 | 60 | 60 |
| valid | body/kit | 33 | 9 | 9 | 15 | 15 |
| valid | boot/foot | 5 | 5 | 5 | 5 | 15 |
| valid | crowd/background | 141 | 28 | 15 | 15 | 15 |
| valid | glove/hand | 6 | 1 | 1 | 4 | 15 |
| valid | head | 1 | 1 | 1 | 1 | 15 |
| valid | match ball | 167 | 64 | 64 | 60 | 60 |
| valid | shin/sock | 76 | 15 | 15 | 15 | 15 |
| valid | spare ball | 83 | 14 | 13 | 13 | 20 |

Sum of the bucket counts: train 410, valid 128 (a frame marked by two objects is in two buckets, so the number of
distinct frames is at most 538). Training look-alikes 150 frames from 67 objects; body/kit 16.

## Export (Nathan's Mac, `tools.detector_frames export`, 2026-11-30)

527 distinct frames (train 404, valid 123) written to `Downloads/SPANA_v3_export/` with proposed boxes from detector v1
(6453 boxes in all). Per source video: M001 clip 72, M002 clip 67, M003 clip 68, M001 full 51, M002 full 87, M003 full
37, M004 full 145. A ball box is proposed on 404 frames (54 of them an interpolated position, tagged
`mined:hint-ball`) and on none of 123 (tagged `mined:no-ball-proposed`). Nothing uploaded yet.

## Upload (Nathan's Mac, `tools.detector_frames upload`, 2026-11-30)

Trial of 5 frames checked by Nathan in the project (classes ball / player / goalkeeper / referee, boxes present), then
the rest. Upload log: 527 frames, 0 errors. 518 are new images with their proposed boxes saved (not added to the
dataset, not tagged reviewed). 9 were reported by the project as duplicates of images it already holds and already
annotated: byte-identical to frames of dataset version 2 (the clips are the footage version 2 was sampled from), so
they keep their existing reviewed labels and get no new tags. New frames for Nathan to review: 518.
Still to do in the project by hand: remove the spare-ball box of TRAIN_M001_MORETON_CITY_f0020508 (version 2) and tag
that frame `has-spare-ball`.

## Review and sign-off (2026-11-30 to 2026-12-01)

- Nathan reviewed the 518 new frames in the project and added them to the Dataset (all 518 in the Dataset, read
  2026-11-30). He removed the spare-ball box of TRAIN_M001_MORETON_CITY_f0020508 (now one ball box, [911, 422, 938,
  447] kept) and tagged it `has-spare-ball`. A stray class `a` (0 boxes) seen in the project on 2026-11-30 is gone.
- Sign-off (DECISIONS 2026-11-30): `tools.detector_frames sign-off --reviewer Nathan --confirm "I checked every
  frame"` on Nathan's Mac tagged 491 frames, then the project's API answered HTTP 429 with a Retry-After of about 11
  hours. The last 27 frames (all TRAIN_M004; 9 with a spare-ball mark) were tagged from this session through the
  Roboflow connector, on the same instruction, with the same tags. `signoff.json` on the Mac therefore lists 491.
- Project state read afterwards: `reviewed` on 1393 images (875 of version 2 + 518), no `dataset:v3-new` image
  without `reviewed`, `has-spare-ball` on 74 (73 mined frames with a spare-ball mark + f0020508).
- Next: `roboflow_progress`, `roboflow_preflight`, `detector_frames check` once the API limit has lifted.

## Progress read (Nathan's Mac, `tools.roboflow_progress`, 2026-12-01)

| match | frames | excluded | annotated | reviewed | pre-labelled, not reviewed | in Dataset | splits |
|---|---|---|---|---|---|---|---|
| TRAIN_M001_MORETON_CITY | 419 | 3 | 416 | 416 | 0 | 419 | test 2, valid 417 |
| TRAIN_M002_EASTERN_SUBURBS | 452 | 21 | 431 | 431 | 0 | 452 | train 452 |
| TRAIN_M003_SYDNEY_OLYMPIC | 402 | 1 | 401 | 401 | 0 | 402 | train 402 |
| TRAIN_M004_MACARTHUR_RAMS | 145 | 0 | 145 | 145 | 0 | 145 | train 145 |

1418 frames, 25 excluded, 1393 annotated and reviewed (875 of version 2 + 518 new). Ball boxes: M001 297, M002 299,
M003 307, M004 111 (1014). Licence-gate rejections: none. Every match is in its one split.

## Preflight and ball check, first run (Nathan's Mac, 2026-12-01)

- `tools.roboflow_preflight`: PASSED, no problems, 1418 project images; `labels_20261201T064010Z.json` and
  `preflight_20261201T064010Z.json` (on the Mac, not yet pushed).
- `tools.detector_frames check` against those labels: NOT OK. 518 mined frames checked, 371 with a ball box, 9
  already in the project, 0 missing from the labels.
  - PROBLEM, a ball box on a marked spare ball / look-alike: 14 frames (boot/foot 6, body/kit 4, shin/sock 2,
    crowd/background 1, spare ball 1). The pre-labels never put a ball box on such a mark, so these boxes were drawn
    or moved in the review; a ball right next to a boot can also trip this check.
  - PROBLEM, two ball boxes on one frame: 3 frames (TRAIN_M002).
  - Note, a marked match ball but no ball box in the labels: 52 frames. Nathan called the mark a match ball in the
    mining review, so a visible unboxed ball is likely on some of them; an unboxed real ball teaches the detector that
    balls are background (plan 3b), so these are looked at again too.
- Next: Nathan re-checks these 69 frames in the project; then preflight and check again. No version until OK.

## Cause of the ball-check failures (2026-12-01): Auto Label replaced the uploaded pre-labels

`tools.diagnostics.v3_ball_check_detail` on the 69 reported frames: all 52 "match ball, no ball box" frames had a ball
box in the export, placed at Nathan's match-ball mark, and have none in the labels; all 14 "ball box on a marked
object" frames had no ball box in the export and now have one on the marked boot / kit / crowd object / spare ball;
each of the 3 two-ball frames gained a second ball. Asked, Nathan confirmed: "yes i used auto label" (Roboflow Auto
Label on the new batches, as for version 2). Auto Label wrote detector v1's own predictions over the uploaded boxes,
so the labels repeat v1's errors on the frames mined to correct them: the balls it misses are unboxed, the
look-alikes it fires on are boxed.
Lesson for the tooling: the uploaded mark-based ball boxes must not be regenerated by a model in the project; the
upload guide must say so, and the check after labelling is what caught it.
Repair (to build): ball labels of the mined frames are rebuilt from Nathan's mining-review marks; person boxes stay
as reviewed. Frames whose ball box would be an interpolated position, or where a match-ball mark and a look-alike
mark coincide, go back to Nathan with a tag.

## Labels against the export, all 518 mined frames (`tools.diagnostics.v3_prelabel_vs_labels`, 2026-12-01)

Ball, frames with a match-ball mark (249): the labels have a ball at the mark on 168 (64 unchanged, 104 adjusted),
NONE on 52, a ball ELSEWHERE (more than 12 px away) on 29. So 81 of 249 match-ball frames do not box the ball
Nathan marked; the check only reported the 52.
Ball, frames without a match-ball mark (269): none proposed and none in labels 68; none proposed, a ball in labels 54
(14 of them on a marked object); the detector's on-no-mark ball of the export unchanged 85, adjusted 22, elsewhere 13,
gone 27.
Persons: 5961 boxes proposed, 6058 in labels, 2589 unchanged; 512 of 518 frames differ: Auto Label regenerated them.

## Repair rule (`tools.detector_frames repair`, config tags `fix:*`; built 2026-12-01, not yet applied)

Ball labels only; person boxes stay as they are in the labels.
- Match-ball mark: keep the label's ball at the mark (nearest), remove every other ball box. No ball at the mark:
  put back the export's box there. If that box is an interpolated position, or the label still holds the untouched
  interpolated box: tag `fix:ball-position`.
- No match-ball mark: remove ball boxes on a marked spare ball / look-alike. If more than one ball box remains, or
  the export's on-no-mark detector ball has no counterpart in the labels: tag `fix:ball-check` (nothing is added).
- A match-ball mark coinciding with another mark, or two match-ball marks that disagree: left alone, tagged
  `fix:ball-ambiguous`.
The marks are Nathan's own answers from the mining review; a model's label does not override them.

## Repair, dry run (Nathan's Mac, 2026-12-01, against `labels_20261201T064010Z.json`)

156 of the 518 mined frames change: 91 get their ball label rewritten (77 ball box restored at the match-ball mark,
11 ball boxes removed from a marked spare ball / look-alike, 3 extra ball boxes removed), 86 are tagged for Nathan
(`fix:ball-position` 38, `fix:ball-check` 40, `fix:ball-ambiguous` 8). Nothing sent yet.

## Repair applied (Nathan's Mac, 2026-12-01)

Trial on one frame (TRAIN_M001_MORETON_CITY_m2475f26c_f0000084) read back from the project: the 10 person boxes
unchanged, the ball box restored at the mark, frame still in the Dataset (valid). Then the rest: 156 of 156 frames
applied, 0 failed. Project read afterwards: `fix:ball-position` 38, `fix:ball-check` 40, `fix:ball-ambiguous` 8, all
518 new frames still in the Dataset. Next: Nathan settles the 86 tagged frames by hand (no Auto Label), then
preflight, `check`, and a second `repair` dry run that must propose no rewrite.

## Second check after Nathan's pass over the tagged frames (2026-12-01)

Nathan removed all `fix:*` tags in the project (read: 0 / 0 / 0). Preflight PASSED (`labels_20261201T091904Z.json`).
`check`: 411 of 518 mined frames with a ball box; PROBLEM 3 frames, all with a boot / kit mark and a match-ball mark
on top of each other (f0027228, f0021740, f0000928: the tagged-ambiguous case); note 1 (f0025260: two match-ball
marks that disagree, no ball box).
`v3_fix_frames_after`: of the 86 tagged frames the ball label changed on ONE (a `fix:ball-position` box moved); 37
position, 40 check and 8 ambiguous frames are exactly as the repair left them. The 70 automatic rewrites hold.
`repair` dry run on the new labels: 0 rewrites; 98 frames would be tagged again (position 50, check 40, ambiguous 8).
So the tags were removed without the ball labels being settled. The interpolated boxes in particular are estimates
that nobody has placed on the ball.
Change of method: these frames are settled on contact sheets, as in the mining review, not in the project's editor.
`detector_frames fix-sheet` writes one numbered crop per candidate ball position (the label's ball boxes, the export's
detector ball where the labels have none, an unboxed match-ball mark); `fix-apply` takes one answer per crop (match
ball / spare ball / not a ball / off / unsure) and writes the ball label; off / unsure frames are listed with links
for a fix by hand.

## Contact sheets for the tagged frames (Nathan, 2026-12-01)

`fix-sheet` on `labels_20261201T091904Z.json`: 118 crops on 98 frames, four sheets. Nathan's answers, one per crop:
`fix_answers_raw.txt` (as typed), `fix_answers_v1.txt` (the same without the sheet headings). Match ball 70, spare
ball 44, unsure 2, not a ball 1, off 1. The 44 "spare ball" answers are ball boxes that Auto Label put on balls not in
play: under the one-ball rule they come off.

`fix-apply` dry run on v1: 11 rewrites, 81 confirmed, 6 by hand: #17 (unsure) and five frames where two rings far
apart were both called match ball. Asked which ring is on the ball, Nathan answered: "#41 spare ball, #42 match ball,
#51 match ball, #53 background, #54 match ball, #56 background, #63 match ball, #64 spare ball, #109 boot, #110 match
ball". `fix_answers_v2.txt` = v1 with these ten (background and boot recorded as `not a ball`): match ball 65, spare
ball 46, not a ball 4, unsure 2, off 1. #17 stays unsure: its frame (image 7TMSZMSZykJY1ViVrIbF) is to be removed
from the project by Nathan rather than guessed.
Looking at the full frame of #17 in the project, Nathan: "theres no ball in that frame". `fix_answers_v3.txt` = v2
with #17 `not a ball` (match ball 65, spare ball 46, not a ball 5, unsure 1, off 1); the frame stays in the dataset
with no ball box. Each answers file has its own apply log, so a later version is applied in full.

## Fix-sheet answers applied (Nathan's Mac, 2026-12-01)

`fix-apply --answers fix_answers_v3.txt --apply`: 98 frames, 13 ball labels rewritten, 85 confirmed as they are, 0 by
hand; 13 of 13 applied, 0 failed. Read back from the project: the #17 frame (image 7TMSZMSZykJY1ViVrIbF) has no ball
box and is still in the Dataset; one leftover `fix:ball-position` tag on it (from the earlier v2 apply) removed from
this session; all 518 new frames in the Dataset. Next: preflight, `check`, `repair` dry run.

## Third check, and one ball labelled two ways (2026-12-01)

Preflight PASSED (`labels_20261201T100505Z.json`); `check` RESULT OK (65 ball boxes confirmed on a sheet; 406 of 518
mined frames with a ball box). Note: six TRAIN_M002 clip frames (f0025312 to f0025544) carry a match-ball mark and no
ball box: one object moving across the picture, called match ball in the mining review and rejected on the fix sheet.
Asked, Nathan: "that is the spare ball". `v3_object_consistency` also shows mined objects 104 and 107 of the M002
full broadcast: the mark is rejected on the sheeted frame (#53, #56 "not a ball") and still boxed as the ball on the
object's other frame (f0104496, f0104696). So some "match ball" answers of the mining review do not hold, and frames
next to a rejected mark may still box the rejected object.
Second round of sheets (`fix-sheet --round fix2 --siblings-of fix`, `sibling_window_s` 2.0): every frame not yet on a
sheet whose match-ball mark is the same mined object as a rejected mark, or within 2 s of one in the same video.
`fix-apply` now also tags a frame `has-spare-ball` when a crop on it is answered spare ball; `fix_answers_v4.txt`
(= v3) is applied once more to set that tag on the first round's frames.

Round 1 re-applied with `fix_answers_v4.txt`: 48 of 48 frames (13 rewrites again, `has-spare-ball` on the frames with
a spare-ball answer), 0 failed. Round 2 (`fix2`, siblings of rejected marks, on `labels_20261201T100505Z.json`): 3
crops on 3 frames. Nathan: "#1 match ball, #2 not a ball, #3 not a ball" (`fix2_answers_v1.txt`).

## Final label check (Nathan's Mac, 2026-12-01 / 02)

Round 2 applied (`fix2_answers_v1.txt`): 3 frames, 2 ball labels rewritten (the boxes on mined objects 104 and 107 at
f0104496 / f0104696 removed), 1 confirmed, 0 failed.
Preflight PASSED: `labels_20261201T181005Z.json`, `preflight_20261201T181005Z.json`.
`check`: RESULT OK. 518 mined frames, 404 with a ball box, 66 ball boxes confirmed as the match ball on a sheet, no
ball box on a marked spare ball / look-alike, no frame with two ball boxes. Note, 8 frames with a mining-review
match-ball mark and no ball box: the six frames of the ball Nathan identified as a spare ball (TRAIN_M002 clip
f0025312 to f0025544) and the two frames of objects 104 / 107 (not a ball). All eight are his later, closer answers
overriding the mining review.
`v3_object_consistency`: 0 objects boxed on some frames and not on others.
The ball labels of the mined frames are settled. Remaining before version 3: the near-duplicate audit named in the
plan, then `roboflow_version --generate` / `--record`.

How the ball labels of the 518 mined frames were arrived at (for whoever reads version 3 later): uploaded with
mark-based pre-labels; overwritten by Roboflow Auto Label (detector v1); ball labels rebuilt from the mining-review
marks (`repair`, 91 frames); 121 crops on 101 frames judged by Nathan on contact sheets (`fix`, `fix2`) and applied
(15 frames rewritten). Person boxes are Auto Label's (detector v1), looked over by Nathan in the project, not checked
box by box.

## Near-duplicate audit (Nathan's Mac, `tools.roboflow_audit`, 2026-12-02; `audit_20261202T045626Z.json`)

1418 images, no licence-gate rejection. 81 near-duplicate groups (pHash Hamming <= 2), 138 frames the audit would
exclude; 24 of them are the exclusions of version 2. The other 114 pairs, compared on their ball labels
(`labels_20261201T181005Z.json`): neither frame has a ball box 24; both have it within 3 px 12; the ball moved 3 to
15 px 22, more than 15 px 32; only one of the two frames has a ball box 24.
The audit compares whole pictures; a still camera makes frames a second apart "identical" while the ball has moved.
Proposal (to Nathan): set aside only what is redundant for the ball (no ball on either, or the same place: 36
frames), keep the 54 where the ball moved, and judge the 24 one-sided pairs on a sheet (`fix-sheet --pairs`): a
near-identical picture with a ball box on one frame and none on the other is either a ball that left the picture or a
label that disagrees with its twin.

Nathan, 2026-12-02: "yes, set aside the 36 and keep the 54" (DECISIONS). Third round of sheets (`fix3`, the one-sided
near-duplicate pairs, `fix-sheet --pairs`): Nathan's answers for crops #1 to #36 in `fix3_answers_v1.txt` (match ball
17, not a ball 14, spare ball 4, off 1).
`fix-apply --round fix3` dry run: 36 crops on 34 frames, 10 ball labels rewritten, 23 confirmed, 1 by hand (#28 off:
image jHAxuow7sdKU97aiYn13, TRAIN_M002 full f0104496, the match ball visible but unboxed). Applied by Nathan; he then
drew that one ball box by hand in the project. Read back 2026-12-02: one ball box, 7.9 x 8.3 px at (1182, 342), no
`fix:*` tag left in the project; `has-spare-ball` on 94 images.

## Fourth check and fourth sheet round (2026-12-02)

Preflight PASSED (`labels_20261202T053359Z.json`); `check` OK (76 ball boxes confirmed on a sheet; 405 of 518 mined
frames with a ball box). Duplicate preview on these labels: none 27, same 17 (44 to set aside), moved 52, one-sided 18.
`v3_object_consistency`: one object, TRAIN_M002 clip object 52: f0023516 boxed, f0023552 unboxed by a third-round
answer. `fix-sheet --round fix4 --siblings-of fix3`: 15 crops on 13 frames. Nathan's answers (`fix4_answers_v1.txt`):
spare ball 9, match ball 3, not a ball 3. Most of that stretch is the spare ball he identified earlier.

## Fifth check (Nathan's Mac, 2026-12-02): labels consistent

`fix-apply --round fix4`: 13 frames, 7 ball labels rewritten, 6 confirmed, 0 by hand, 0 failed.
Preflight PASSED (`labels_20261202T055936Z.json`). `check` RESULT OK: 518 mined frames, 398 with a ball box, 74 ball
boxes confirmed on a sheet. Note, 15 frames with a mining-review match-ball mark and no ball box: 12 frames of the
spare ball rolling along one line in the TRAIN_M002 clip (f0023516 to f0023656, f0025284 to f0025544) and 3 frames of
the full broadcast (f0104528, f0104564, f0104696); all are Nathan's sheet answers overriding the mining review.
`v3_object_consistency`: 0 objects boxed on some frames and not on others.
Duplicate preview on these labels: none 31, same 17 (48 to set aside), moved 50 (kept), one-sided 16 (judged).
Mining-review "match ball" answers overturned on sheets in total: 15 frames of 249. Sheet rounds: fix (118 crops),
fix2 (3), fix3 (36), fix4 (15).
One version-2 frame is in the path of that spare ball and has a ball box on the same line, 1.2 s before the first
rejected mark: TRAIN_M002_EASTERN_SUBURBS_f0023400, box [1000, 275, 1013, 288]. Not on any sheet (outside the 2 s
sibling window); Nathan is asked to look at it in the project.
Nathan looked at TRAIN_M002_EASTERN_SUBURBS_f0023400 in the project (2026-12-02): "in this frame it's the match ball";
its box stays, no spare-ball tag.

## Near-duplicates set aside (Nathan's Mac, 2026-12-02)

`exclude-duplicates --allow-one-sided --apply` on `labels_20261202T055936Z.json`: pairs none 31, same 17, moved 50,
one-sided 16. 48 frames tagged `excluded:near-duplicate` (48 of 48, 0 failed); the 50 moved-ball pairs and the 16
judged one-sided pairs are kept. Next: a preflight on the project as it now is, then `roboflow_version`.

## Ready for version 3 (Nathan's Mac, 2026-12-02)

Preflight PASSED on the project after the exclusions: `labels_20261202T062521Z.json`,
`preflight_20261202T062521Z.json`. Frames that enter the version: 1345 (train 938, valid 405, test 2); version 2 had
875 (578 / 295 / 2). Ball boxes: train 719, valid 304, test 2; no frame with two ball boxes. `check`: OK; 476 mined
frames in the version (383 with a ball box), 42 mined frames left out as near-duplicates (the other 6 exclusions are
version-2 frames), 9 were version-2 frames already.
`roboflow_version --preflight` (check only): ready, 1345 images, TRAIN_M001 valid, TRAIN_M002 / M003 / M004 train;
settings auto-orient, resize Fit (black edges) 1280 x 1280, excluded tags filtered, no augmentation: as version 2.

## Dataset version 3 generated and recorded (2026-12-02): TASK 3 DONE

`roboflow_version --generate --preflight preflight_20261202T062521Z.json`: version 3 initialised; `--record 3`:
`records/roboflow_version/version_3.json` written (the tool writes it only when the server's split sizes and
settings equal what was asked for). `nathans-workspace-9brdc/spana-elite/3`: 1345 images, train 938 (TRAIN_M002,
M003, M004), valid 405 (TRAIN_M001), test 2; auto-orient, Fit (black edges) 1280 x 1280, excluded tags filtered, no
augmentation; labels `labels_20261202T062521Z.json` (sha256 05004ef1...). Boxes: train ball 719, goalkeeper 365,
player 9418, referee 982; valid ball 304, goalkeeper 189, player 3366, referee 337. Read back from the project:
version ready, no training on it yet.
Against version 2 (875 images: 578 / 295 / 2): +360 train, +110 valid.

What version 3 is, in one paragraph: version 2 with its one spare-ball box removed, plus 476 frames mined from the
four TRAIN matches where detector v1 (untiled or tiled) missed the match ball or fired on something else, labelled
with ONLY THE MATCH BALL boxed. Ball labels of the mined frames: Nathan's mining-review marks, corrected by his
answers on 172 contact-sheet crops (four rounds) after Roboflow Auto Label had overwritten the uploaded boxes.
Person boxes of the mined frames: Auto Label (detector v1), looked over, not checked box by box. Thin look-alike
categories were accepted as they are (DECISIONS 2026-11-29). 48 near-duplicates redundant for the ball set aside.
`detector.dataset_version` in config/roboflow.yaml still points at version 2 (detector v1's data) until a model
trained on version 3 is evaluated.
