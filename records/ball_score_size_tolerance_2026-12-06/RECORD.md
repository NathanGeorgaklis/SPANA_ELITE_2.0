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
