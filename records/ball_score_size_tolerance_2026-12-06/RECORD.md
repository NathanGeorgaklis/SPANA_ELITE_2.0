# Ball scorer: match tolerance scales with the labelled ball's size

Owner layer: QA / regression (`tools/ball_score.py`). No ball-tracking code or setting changes. Task by Nathan,
2026-12-06; `ball_path.spare_moving_rival` stays OFF (his answer the same day: keep it off until these numbers).

## Step 1 - analysis, before any code (Mac, `runs/unseen_g2/size_step1.py`, saved scores of `spare_v2`)

The 8 answers of FRESH_13 that failed pass-bar item a of `records/ball_spare_ball_v2_2026-12-06`:

| frame | labelled box w x h px | labelled radius max(w,h)/2 | answer's distance from the label centre | inside the labelled ball |
|---|---|---|---|---|
| 151 | 51.3 x 49.7 | 25.6 | 11.32 | yes |
| 155 | 51.3 x 49.7 | 25.6 | 11.85 | yes |
| 168 | 51.3 x 49.7 | 25.6 | 10.85 | yes |
| 172 | 51.3 x 49.7 | 25.7 | 14.03 | yes |
| 178 | 51.3 x 49.7 | 25.6 | 12.08 | yes |
| 196 | 51.3 x 49.7 | 25.6 | 14.79 | yes |
| 284 | 51.3 x 49.7 | 25.7 | 11.26 | yes |
| 285 | 51.3 x 49.7 | 25.7 | 14.58 | yes |

Labelled radius per clip (VISIBLE labels; px at 1080p; min / median / p90 / max; labels above the 10.8 px radius):

| clip | labels | min | median | p90 | max | above 10.8 | label box / tracker's diameter (median, at hits) |
|---|---|---|---|---|---|---|---|
| FRESH_02 | 129 | 6.3 | 8.6 | 10.1 | 11.2 | 11 | 1.74 |
| FRESH_05 | 130 | 11.3 | 16.2 | 17.8 | 21.0 | 130 | 1.71 |
| FRESH_07 | 124 | 7.2 | 13.6 | 16.2 | 16.9 | 111 | 1.66 |
| FRESH_08 (v2) | 162 | 8.1 | 12.5 | 13.7 | 19.3 | 137 | 1.44 |
| FRESH_03 (v2) | 373 | 9.3 | 11.0 | 14.4 | 17.3 | 221 | 1.62 |
| FRESH_09 | 265 | 6.0 | 10.8 | 11.8 | 15.1 | 139 | 1.83 |
| FRESH_10 | 376 | 10.3 | 11.1 | 13.4 | 14.3 | 302 | 1.36 |
| FRESH_11 | 335 | 10.4 | 12.9 | 14.5 | 20.9 | 281 | 1.40 |
| FRESH_12 | 339 | 10.4 | 16.0 | 16.1 | 20.9 | 338 | 1.35 |
| FRESH_13 | 320 | 15.2 | 25.6 | 25.7 | 41.7 | 320 | 1.37 |
| FRESH_14 | 383 | 12.1 | 15.3 | 20.0 | 23.2 | 383 | 1.37 |
| FRESH_15 | 291 | 9.6 | 14.4 | 20.1 | 27.3 | 263 | 1.31 |
| FRESH_16 | 129 | 15.2 | 20.9 | 25.6 | 30.5 | 129 | 1.16 |
| G2H2_S0 (assisted) | 306 | 8.0 | 10.8 | 16.1 | 22.6 | 156 | 1.01 |
| G2H2_S1 (assisted) | 432 | 7.7 | 12.0 | 16.6 | 20.1 | 349 | 1.05 |
| G2H2_S2 (assisted) | 420 | 7.8 | 13.7 | 17.2 | 25.9 | 368 | 1.14 |
| G2H2_S3 (assisted) | 440 | 7.4 | 11.5 | 14.9 | 20.7 | 344 | 1.01 |
| all | 4954 | 6.0 | 13.2 | 20.0 | 41.7 | 3982 | |

- ROOT CAUSE: the hit radius is one fixed length (0.01 x frame height = 10.8 px), set when the labelled balls were
  11-20 px wide. A close-up ball is wider than the radius, so an answer on the ball can be counted wrong.
- FAILING LAYER: QA / regression, the scorer. Not the ball path: all 8 answers are on the match ball.
- CAVEAT that decides k: the hand-drawn boxes are WIDER than the ball. Against the tracker's own diameter on the
  same frames they are 1.16-1.83 times as wide (median of the hand-labelled clips about 1.4; the model-assisted
  windows 1.0-1.1). This is the reason of DECISIONS 2026-11-22 ("label box size is not used as ball-size truth").
  With k = 1.0 an answer up to 0.8 ball radii OUTSIDE the ball would be a hit on the loosest clips, and 80 % of all
  labels would get a larger tolerance.
- FIX: tolerance = max(floor, k x labelled radius), labelled radius = max(w, h) / 2.
- TEST: unit tests of the rule; rescoring of the saved paths with the old and the new scorer.

## Rule and protocol, recorded BEFORE the scorer was changed or anything rescored

- Nathan chose k = 0.7 (asked with the caveat above; 1 / 1.4 = 0.71: the tolerance is about the real ball's radius
  for a typical hand-drawn box). Not the task's default 1.0, for the reason above.
- Floor = 0.01 x frame height, unchanged (10.8 px at 1080p). So the tolerance rises only for labels whose radius is
  above floor / k = 15.43 px, and never falls: a result can only change from wrong to hit, and only on such a label.
- A VISIBLE label without a usable box (none, or not wider and higher than 0) gets the floor.
- The same rule gives the tolerance of each `other_balls` box (wrong position vs wrong other ball; both wrong).
- HIDDEN and OUT labels are judged as before. Both values in `config/ball_score.yaml` (schema 1.1.0);
  `hit_radius_box_scale: 0` is the old scorer (`fixed_radius.config.yaml` here).
- Rescore the saved `~/spana-ball-run/spare_v2/*.path_off.json` / `*.path_on.json` (13 clips + 4 window files),
  nothing re-run; new files `score_off_v2.json` / `score_on_v2.json`; old scorer = the saved `score_off.json` /
  `score_on.json`, and the new code with scale 0 must reproduce them exactly.
- REGRESSION (any one = the fix is wrong): with the rule off, a result that differs between old and new scorer on
  a label whose radius is <= 15.43 px (which includes every label <= 10.8 px, the task's wording), or any change
  other than wrong -> hit.
- Pass-bar item a of `records/ball_spare_ball_v2_2026-12-06/DESIGN.md` is then read again, as written.

## Result (2026-12-06, Mac; scorer of commit 8acca2f exported next to the data, checkout untouched at a74e5e3)

Script `runs/unseen_g2/rescore_v2.py` (Mac, not in git). Saved paths and ball documents only. New files in
`~/spana-ball-run/spare_v2/`: `score_off_v2.json`, `score_on_v2.json` (new scorer), `score_off_v2_fixed.json`,
`score_on_v2_fixed.json` (new code, scale 0). The originals are untouched. Protocol followed without deviation.

- The new code with scale 0 reproduces the saved `score_off.json` / `score_on.json` exactly (every frame's outcome
  and distance, all 17).
- Tolerance above the floor: 1457 of 4954 VISIBLE labels (29 %).

wrong SEEN / SEEN answers, correct SEEN; "old" = fixed 10.8 px, "new" = max(10.8, 0.7 x labelled radius):

| clip / file | rule off, old | rule off, new | rule on, old | rule on, new | labels raised / VISIBLE |
|---|---|---|---|---|---|
| FRESH_02 | 0 / 36, 36 | 0 / 36, 36 | 0 / 36, 36 | 0 / 36, 36 | 0 / 129 |
| FRESH_05 | 0 / 123, 123 | 0 / 123, 123 | 0 / 123, 123 | 0 / 123, 123 | 77 / 130 |
| FRESH_07 | 0 / 99, 99 | 0 / 99, 99 | 0 / 99, 99 | 0 / 99, 99 | 44 / 124 |
| FRESH_08 (v2) | 0 / 60, 60 | 0 / 60, 60 | 0 / 60, 60 | 0 / 60, 60 | 5 / 162 |
| FRESH_03 (v2) | 1 / 314, 313 | 1 / 314, 313 | 1 / 314, 313 | 1 / 314, 313 | 14 / 373 |
| FRESH_09 | 0 / 99, 99 | 0 / 99, 99 | 0 / 99, 99 | 0 / 99, 99 | 0 / 265 |
| FRESH_10 | 1 / 56, 55 | 1 / 56, 55 | 1 / 56, 55 | 1 / 56, 55 | 0 / 376 |
| FRESH_11 | 0 / 316, 316 | 0 / 316, 316 | 0 / 316, 316 | 0 / 316, 316 | 17 / 335 |
| FRESH_12 | 1 / 297, 296 | 1 / 297, 296 | 1 / 297, 296 | 1 / 297, 296 | 215 / 339 |
| FRESH_13 | 24 / 94, 70 | 24 / 94, 70 | 8 / 293, 285 | 0 / 293, 293 | 312 / 320 |
| FRESH_14 | 11 / 192, 181 | 11 / 192, 181 | 11 / 192, 181 | 11 / 192, 181 | 184 / 383 |
| FRESH_15 | 0 / 180, 180 | 0 / 180, 180 | 0 / 180, 180 | 0 / 180, 180 | 106 / 291 |
| FRESH_16 | 1 / 62, 61 | 0 / 62, 62 | 1 / 62, 61 | 0 / 62, 62 | 128 / 129 |
| G2H2_S0 windows | 29 / 278, 249 | 29 / 278, 249 | 1 / 250, 249 | 1 / 250, 249 | 40 / 306 |
| G2H2_S1 windows | 0 / 413, 413 | 0 / 413, 413 | 0 / 413, 413 | 0 / 413, 413 | 111 / 432 |
| G2H2_S2 windows | 38 / 331, 293 | 38 / 331, 293 | 0 / 313, 313 | 0 / 313, 313 | 178 / 420 |
| G2H2_S3 windows | 3 / 393, 390 | 3 / 393, 390 | 1 / 404, 403 | 1 / 404, 403 | 26 / 440 |
| pooled | 109 / 3343, 3234 | 108 / 3343, 3235 | 25 / 3507, 3482 | 16 / 3507, 3491 | 1457 / 4954 |
| hand pool (FRESH_10 + six) | 38 / 1197 | 37 / 1197 | 22 / 1396 | 13 / 1396 | |
| twelve windows | 70 / 1415 | 70 / 1415 | 2 / 1380 | 2 / 1380 | |

Every result that changes between old and new scorer (all wrong position -> correct SEEN):

| rule | clip | frame | distance px | labelled radius px | tolerance px |
|---|---|---|---|---|---|
| off and on | FRESH_16 | 5 | 10.91 | 22.45 | 15.72 |
| on | FRESH_13 | 151, 155, 168, 172, 178, 196, 284, 285 | 10.85-14.79 | 25.65 | 17.95 |

- ADJACENT CHECK: REGRESSIONS 0. With the rule off one result changes (FRESH_16 frame 5), on a ball of labelled
  radius 22.45 px. Nothing changes on a label of radius <= 15.43 px, so nothing on one <= 10.8 px.
- PASS-BAR ITEM a of `records/ball_spare_ball_v2_2026-12-06/DESIGN.md`, AS WRITTEN: MET with the new scorer. All
  four named stretches are `spare_ball` and no wrong SEEN is left on their frames. Items b and c also hold with the
  new scorer (0 correct SEEN lost, no clip with more wrong); d does not depend on the scorer. With the scorer of
  that day (fixed radius) item a stays not met; that record is not rewritten.
- Wrong SEEN left, rule on, new scorer (16): FRESH_14 170-179 (ball behind the fence) and 291, and single frames
  FRESH_03 780, FRESH_10 212, FRESH_12 117, G2H2_S0 32298, G2H2_S3 13374.
- Not a test of the 2 % ball bar: all of this is design material. `ball_path.spare_moving_rival` is OFF.
- Tests: full suite 938 passed in the cloud container (2 failures in `tests/test_botsort_compare.py`, package
  `supervision` not installed there, same before the change); on the Mac, from the export, 937 passed (1 failure,
  a git-ignore check that needs a git checkout, which an export is not). Six mutations of the rule each caught.
- Not changed: `tools/detector_mine.py` uses the floor alone for "the same ball".
