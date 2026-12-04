# Detector retraining task 2: mining run (2026-11-25, in progress)

Footage: the three TRAIN clips only, each the 3000-3600 s window of its match (10 minutes), H.264 transcodes, on
Nathan's Mac under `Downloads/SPANA_reid/TRAIN_M00x/`. The full source broadcasts are no longer on the Mac.
Config: `records/ball_tiling_v1_2026-11-23/tiling_on.config.yaml`, detector `models/rfdetr_v1.json`, torch / mps.

## Run 1: `window_every_s: 120.0` (5 windows of 6 s per clip, 450 analysed frames per clip)

| Match | SEEN untiled | SEEN tiled | missed_ball | tiled_only | tiled_extends |
|---|---|---|---|---|---|
| TRAIN_M001_MORETON_CITY | 264 | 297 | 20 | 4 | 9 |
| TRAIN_M002_EASTERN_SUBURBS | 278 | 290 | 12 | 0 | 3 |
| TRAIN_M003_SYDNEY_OLYMPIC | 260 | 251 | 8 | 1 | 4 |
| Total | 802 of 1350 | 838 of 1350 | 40 | 5 | 16 |

61 candidate objects, not yet reviewed. That is far below the plan's budget (about 520 frames, at least
`min_per_category` 40 per look-alike category): at most 80 missed-ball frames and 21 possible look-alike objects.
Only 5 % of each clip was sampled (6 s in every 120 s), a spacing chosen for 90-minute matches.

## Change: `window_every_s: 30.0`

Samples 20 % of each clip (20 windows). Finished windows are reused, since every old window start is also a new one.
Decided before any candidate was reviewed. The plan's STOP point (more TRAIN footage) is judged after this run.

## Run 2: `window_every_s: 30.0` (20 windows per clip, 1800 analysed frames per clip)

| Match | SEEN untiled | SEEN tiled | missed_ball | tiled_only | tiled_extends |
|---|---|---|---|---|---|
| TRAIN_M001_MORETON_CITY | 1199 | 1255 | 57 | 8 | 19 |
| TRAIN_M002_EASTERN_SUBURBS | 1011 | 1079 | 56 | 4 | 18 |
| TRAIN_M003_SYDNEY_OLYMPIC | 1029 | 1062 | 47 | 3 | 20 |
| Total | 3239 of 5400 | 3396 of 5400 | 160 | 15 | 57 |

232 candidate objects, awaiting Nathan's review. Missed balls: up to 320 frames (`frames_per_gap` 2). Possible
look-alikes: 15 tiled-only objects plus whatever part of the 57 tiled-extends objects is not the match ball.

## Review (Nathan, 2026-11-26 to 2026-11-28)

Nathan answered per picture, in sheet order: `review_M001_raw.txt`, `review_M002_raw.txt`, `review_M003_raw.txt`, as
typed (short forms are mapped by `review_aliases` in `config/detector_mine.yaml`; "legs" is read as shin/sock,
"second ball" as spare ball, "unsure" as unclear). Every object of every match is answered, under its own kind, with no
more answers than the per-object picture limits. The exact per-picture count check needs each match's `.mine.json`
(on the Mac): `python -m tools.detector_mine review-apply --review FILE --match-id ID --out DIR`.

| choice | missed_ball | tiled_only | tiled_extends | pictures | note |
|---|---|---|---|---|---|
| match ball | 158 | 41 | 147 | 346 |  |
| spare ball | 0 | 6 | 0 | 6 |  |
| nothing there | 49 | 0 | 0 | 49 |  |
| boot/foot | 10 | 0 | 1 | 11 | THIN: under 40 |
| head | 2 | 0 | 0 | 2 | THIN: under 40 |
| glove/hand | 0 | 0 | 0 | 0 | THIN: under 40 |
| shin/sock | 9 | 6 | 4 | 19 | THIN: under 40 |
| pitch marking | 0 | 0 | 0 | 0 | THIN: under 40 |
| crowd/background | 8 | 29 | 6 | 43 |  |
| other ball | 0 | 0 | 0 | 0 | THIN: under 40 |
| equipment/cone | 7 | 7 | 0 | 14 | THIN: under 40 |
| unclear | 1 | 0 | 0 | 1 | excluded |

491 pictures, 232 objects. Per match, look-alike pictures: M001 68, M002 14, M003 8.

Reading:
- Small-ball positives: 346 pictures where the match ball was missed or only found with tiling. Enough for the plan.
- Hard negatives: 90 look-alike pictures in all, 43 of them crowd/background (the FRESH_08 failure type) and nearly
  all from M001. Equipment/cone (the FRESH_02 failure type) has 14. Every category but crowd/background is THIN.
- The plan's STOP point applies: more TRAIN footage is needed for the look-alike side before labelling.

## Check against the mined pictures (Nathan's Mac, 2026-11-28)

`review-apply`: M002 matches all 153 mined pictures, M003 all 149. M001 was one answer short on two objects, #28 and
#29 (tiled_extends, 6 pictures each, 5 answers each, all match ball). Nathan looked again: "#28 and #29 all match
ball". `review_M001_v2.txt` is the raw file with those two answers added; the raw file is kept as typed. Use v2.

Corrected totals: 493 pictures, 232 objects; match ball 348 (tiled_extends 149). Every other count is unchanged.

## Split of the clip yield (train = M002 + M003, valid = M001)

Mined frames stay in their match's split. Of the 90 look-alike pictures, 68 are from M001 (valid) and only 22 from
M002 + M003 (train): shin/sock 7, boot/foot 6, equipment/cone 4, crowd/background 3, head 1, unclear 1. So the
training side has almost no hard negatives from the clips; crowd/background reaches 40 only on the valid side.

## Full broadcasts (re-downloaded by Nathan, 2026-11-28)

The original downloads (1280 x 720) are gone; these are new downloads of the same matches as named by Nathan, at
1920 x 1080 and with different lengths, so they are different files from the ones the clips were cut from.

| Match | File (`Downloads/SPANA_reid/TRAIN_M00x/`) | Codec | Size | fps | Length | sha256 |
|---|---|---|---|---|---|---|
| TRAIN_M001_MORETON_CITY | `TRAIN_M001_MORETON_CITY_full.mp4` | av1 | 1920 x 1080 | 60 | 7054 s | `f4de17daf8a322ace13770bae28746bfdec19d1589a944bea239f7fa9bfd3023` |
| TRAIN_M002_EASTERN_SUBURBS | `TRAIN_M002_EASTERN_SUBURBS_full.mp4` | av1 | 1920 x 1080 | 60 | 6798 s (the first download: 188 min) | `0f6dbf0dd6435258ead32ca0b63fea56b90b5d4a1b7969529245685b7e5178ae` |
| TRAIN_M003_SYDNEY_OLYMPIC | `TRAIN_M003_SYDNEY_OLYMPIC_full.mp4` | h264 | 1920 x 1080 | 30 | 6941 s (the first download: 142 min) | `038b24491d04de01d38a27909a1a4c0c67f288717db98fa9d130b6290ca0aa74` |

Plan for them:
- Transcode to 1280 x 720 H.264 (the recipe of the clips plus `scale=1280:720`), so mined frames have the frame size
  and ball scale of dataset version 2 (all 1280 x 720) and OpenCV can read them.
- Mine at `window_every_s: 60.0`. Windows that overlap the already-labelled 3000-3600 s clip cannot be located by
  time (different files); near-duplicates of labelled frames are left to the dataset audit's pHash check in task 3.
- Nathan confirmed 2026-11-28: the same three matches at a larger size; he cut unused minutes from the start of each,
  which is why they are shorter than the first downloads.

## Run 3: the full broadcasts, 720p transcodes, `window_every_s: 60.0` (2026-11-28 to 29)

| Match (split) | Windows | Frames analysed | SEEN untiled | SEEN tiled | missed_ball | tiled_only | tiled_extends |
|---|---|---|---|---|---|---|---|
| TRAIN_M002_EASTERN_SUBURBS (train) | 114 | 10260 | 6346 | 6350 | 262 | 82 | 104 |
| TRAIN_M003_SYDNEY_OLYMPIC (train) | 116 | 10440 | 5920 | 6114 | 255 | 30 | 107 |
| TRAIN_M001_MORETON_CITY (valid) | 118 | 10620 | 5538 | 5425 | 253 | 81 | 114 |
| Total | 348 | 31320 | 17804 | 17889 | 770 | 193 | 325 |

1288 candidate objects (output under `Downloads/SPANA_mine_full/`), roughly 3000 pictures: too many to review in
full. Review order, decided before any of them was looked at:
1. `tiled_only` first (193 objects), one answer per object (`review-apply --kinds tiled_only --per-object`), train
   matches before the valid match. In the clips this kind held most of the look-alikes.
2. `missed_ball` and `tiled_extends` of the full broadcasts only if a category is still THIN after that. The clips
   already gave 348 match-ball pictures (241 train, 107 valid).

## Correction 2026-11-29: "equipment" in the clip reviews was a player's jersey

While reviewing the full-broadcast sheets Nathan said that the pictures he had called equipment showed a player's
jersey marked as the ball; there was no category for that. Asked which ones: "they were all jerseys". `body/kit`
(torso, back, shirt, shorts) was added to the look-alike categories (`config/ball_fp_diag.yaml`). The clip reviews are
re-issued with every "equipment" answer as `body/kit`, nothing else changed: `review_M001_v3.txt` (from v2),
`review_M002_v2.txt`, `review_M003_v2.txt`. Use these; the earlier files are kept as typed.

Corrected clip totals (493 pictures): equipment/cone 0, body/kit 14 (M001 10, M002 3, M003 1). Other counts unchanged.
The same correction applies to the FRESH_02 diagnostic (`docs/BALL_TILING_FP_FINDINGS.md`).

## Full-broadcast review, tiled_only, TRAIN_M002 (Nathan, 2026-11-29)

`full_review_M002_tiled_only_raw.txt` is as typed; `full_review_M002_tiled_only_v1.txt` is the same in the tool's form
(one answer per object; sheets 06 to 12, which Nathan said are half-time or pre-match warm-up with balls marked
correctly, as `rest not live play`). Nathan's follow-up: #395 is the match ball throughout; #413 has two pictures,
the first crowd/background and the second a boot. 82 objects: match ball 28, not live play 35, crowd/background 6
(+1 picture), spare ball 5, head 2, equipment/cone (water bottle) 1, shin/sock 1, body/kit 1, glove/hand 1,
boot/foot 1 (+1 picture). To be checked against the mined pictures with
`review-apply --kinds tiled_only --per-object`.

## Full-broadcast review, tiled_only, TRAIN_M003 (Nathan, 2026-11-29)

`full_review_M003_tiled_only_raw.txt` as typed, `full_review_M003_tiled_only_v1.txt` in the tool's form ("arm" is read
as body/kit; the second "sheet_05" as sheet 06). 30 objects (#32 spare ball added by Nathan in a follow-up): spare ball 15, match ball 6,
not live play 5, body/kit (arm) 2, crowd/background 2. To be checked with `review-apply` on the Mac.

## Full-broadcast review, tiled_only, TRAIN_M001 (Nathan, 2026-11-29)

`full_review_M001_tiled_only_raw.txt` as typed, `full_review_M001_tiled_only_v1.txt` in the tool's form. 62 objects
named of 81; the other 19 are on sheets 04 to 07 and are answered as `rest not live play`: sheets 05 to 07 are
half-time advertising, and sheet 04 was "too small to correctly identify but none of them were the match ball"
(strictly unclear; excluded either way, and its object numbers were not given). Readings: coach and bench as
crowd/background (people and furniture off the pitch), shoulder and back / jersey as body/kit. Three objects had two
different answers without a picture split (#108 coach / match ball, #146 coach / sock, #405 crowd / spare ball):
recorded as unclear, which excludes them.
Named objects: crowd/background 17, spare ball 14, shin/sock 11, match ball 10, body/kit 4, unclear 3,
not live play 2, glove/hand 1.

## Check of the tiled_only reviews against the mined pictures (Nathan's Mac, 2026-11-29)

`review-apply --kinds tiled_only --per-object`: M003 matches all 178 pictures (30 objects), M001 all 481 (81 objects).
M002 #413 has 6 pictures and two answers (crowd/background, boot) with no split given: recorded as unclear (excluded)
in `full_review_M002_tiled_only_v1.txt`, like the three mixed objects of M001.

| choice (tiled_only pictures) | M003 (train) | M001 (valid) |
|---|---|---|
| match ball | 36 | 60 |
| spare ball | 90 | 83 |
| not live play | 30 | 126 |
| crowd/background | 12 | 101 |
| shin/sock | 0 | 64 |
| body/kit | 10 | 23 |
| glove/hand | 0 | 6 |
| unclear | 0 | 18 |

M002 re-run with #413 unclear: matches all 490 pictures (82 objects): match ball 168, not live play 210, crowd/background
35, spare ball 29, head 12, boot/foot 6, glove/hand 6, shin/sock 6, body/kit 6, equipment/cone 6, unclear 6.

## Yield at the STOP point (2026-11-29): reviewed pictures, clips + full-broadcast tiled_only, by split

| | train (M002 + M003) | valid (M001) | plan (3d) |
|---|---|---|---|
| match ball (small-ball positives) | 445 (clips 241, full tiled_only 204) | 167 (107 + 60) | about 200 / about 60 |
| crowd/background | 50 (3 + 47) | 141 (40 + 101) | at least 40 per category |
| body/kit | 20 (4 + 16) | 33 (10 + 23) | |
| head | 13 (1 + 12) | 1 | |
| shin/sock | 13 (7 + 6) | 76 (12 + 64) | |
| boot/foot | 12 (6 + 6) | 5 | |
| glove/hand | 6 | 6 | |
| equipment/cone | 6 | 0 | |
| all look-alikes | 120 | 262 | about 200 / about 60 |
| spare ball (unboxed under decision 2) | 125 (6 + 119) | 83 | not planned for |

Reading:
- Positives and the whole valid side meet the plan.
- Training-side hard negatives do not: 120 pictures against about 200, from only about 25 distinct objects (up to six
  pictures of one object within 6 s), and only crowd/background reaches 40. body/kit, the FRESH_02 failure type, has 20.
- Not yet reviewed: `missed_ball` (770 objects) and `tiled_extends` (325) of the full broadcasts. In the clips about
  12 % of missed_ball pictures were look-alikes, mostly one or two pictures per object.
- Decision for Nathan (plan section 8, task 2 STOP point): more TRAIN footage (the unassigned Macarthur Rams v
  Western Rangers match), more review of what is mined, or proceed with what there is.

## Run 4: TRAIN_M004_MACARTHUR_RAMS (train; assigned 2026-11-29), full broadcast

Source `Downloads/SPANA_reid/TRAIN_M004/TRAIN_M004_MACARTHUR_RAMS_full.mp4`: av1, 1920 x 1080, 60 fps, 6888 s, sha256
`65ebe3f0def3b501ae9f0d65cd6d33f476241fb86c074f86802c1f40bdad2acd`. Transcoded to 1280 x 720 H.264 like the others
and mined at `window_every_s: 60.0`: 115 windows, 10350 frames analysed, ball SEEN on 5939 (untiled) / 5628 (tiled).
Candidate objects: missed_ball 261, tiled_only 122, tiled_extends 118 (501). The detector has never trained on this
match. Review: `tiled_only` first, one answer per object.

## Full-broadcast review, tiled_only, TRAIN_M004 (Nathan, 2026-11-29)

`full_review_M004_tiled_only_raw.txt` as typed, `full_review_M004_tiled_only_v1.txt` one line per sheet ("penalty
spot" is read as pitch marking, "play not live" as not live play). All 122 objects answered, one answer each:
spare ball 67, crowd/background 21, match ball 15, not live play 10, boot/foot 3, glove/hand 2, equipment/cone 2,
shin/sock 1, pitch marking 1. No body/kit.
Check on the Mac: "#243" on sheet 10 is a missed_ball object and tiled_only #234 had no answer. #243 is read as a
slip for #234 (it sits between #211 and #235 on the sheets); v1 corrected, the raw file kept as typed.
Re-run: M004 matches all 732 tiled_only pictures (122 objects): spare ball 402, crowd/background 126, match ball 90,
not live play 60, boot/foot 18, glove/hand 12, equipment/cone 12, shin/sock 6, pitch marking 6. Nathan confirmed #234.

## Final yield of task 2 (2026-11-29): reviewed pictures by split

Clips (per picture) + full-broadcast `tiled_only` (per object), all checked against the mined pictures.

| | train (M002 + M003 + M004) | valid (M001) | plan (3d) |
|---|---|---|---|
| match ball | 535 | 167 | about 200 / about 60 |
| crowd/background | 176 | 141 | at least 40 per category found |
| boot/foot | 30 | 5 | |
| body/kit | 20 | 33 | |
| shin/sock | 19 | 76 | |
| glove/hand | 18 | 6 | |
| equipment/cone | 18 | 0 | |
| head | 13 | 1 | |
| pitch marking | 6 | 0 | |
| all look-alikes | 300 | 262 | about 200 / about 60 |
| spare ball | 527 | 83 | not planned for |
| excluded (not live play, unclear, nothing there) | 300 + 33 clip "nothing there" | 144 + 16 | |

- Totals meet the plan on both sides. Per category, only crowd/background reaches 40 on the training side; the
  player-body categories together (boot, body/kit, sock, glove, head) are 100.
- body/kit, the FRESH_02 failure type, is 20 training pictures from four matches: a steady detection on a jersey is
  rare in this footage. M004, never trained on, produced none.
- The commonest thing the tiled detector adds that is not the match ball is a SPARE BALL: 527 training pictures
  (402 from M004), about 100 distinct objects. Under decision 2 these are unboxed. Risk recorded: a spare ball looks
  identical to the match ball, so many such frames may cost match-ball recall near the touchline; the adoption rule's
  recall checks guard against adopting that. Proposal for task 3: cap spare-ball frames and near-duplicate pictures
  per object in the selection.
- Not reviewed: `missed_ball` and `tiled_extends` of the four full broadcasts (1031 and 443 objects).
