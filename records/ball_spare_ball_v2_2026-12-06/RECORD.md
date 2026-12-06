# Ball path "moving rival" — measurement record

Design and pass bar: `DESIGN.md` in this folder (written before code). Measured 2026-12-06 (Mac time) on the Mac,
checkout a74e5e3 (merged there on Nathan's "Yes"), script `runs/unseen_g2/measure_v2.py` (Mac, not in git), output
`~/spana-ball-run/spare_v2/`. Saved ball documents of the adopted configuration; `ball-path` with
`config/default.yaml` (rule off) and `rule_on.config.yaml` (rule on); `tools.ball_score`. Nothing re-detected or
re-tracked. Protocol followed without deviation.

| clip / file | wrong / SEEN answers, off -> on | correct SEEN off -> on | lost | gained | stretches removed |
|---|---|---|---|---|---|
| FRESH_02 | 0 / 36 -> 0 / 36 | 36 -> 36 | 0 | 0 | 0 |
| FRESH_05 | 0 / 123 -> 0 / 123 | 123 -> 123 | 0 | 0 | 0 |
| FRESH_07 | 0 / 99 -> 0 / 99 | 99 -> 99 | 0 | 0 | 0 |
| FRESH_08 (v2) | 0 / 60 -> 0 / 60 | 60 -> 60 | 0 | 0 | 0 |
| FRESH_03 (v2) | 1 / 314 -> 1 / 314 | 313 -> 313 | 0 | 0 | 0 |
| FRESH_09 | 0 / 99 -> 0 / 99 | 99 -> 99 | 0 | 0 | 0 |
| FRESH_10 | 1 / 56 -> 1 / 56 | 55 -> 55 | 0 | 0 | 0 |
| FRESH_11 | 0 / 316 -> 0 / 316 | 316 -> 316 | 0 | 0 | 0 |
| FRESH_12 | 1 / 297 -> 1 / 297 | 296 -> 296 | 0 | 0 | 0 |
| FRESH_13 | 24 / 94 -> 8 / 293 | 70 -> 285 | 0 | 215 | 1 (5-314) |
| FRESH_14 | 11 / 192 -> 11 / 192 | 181 -> 181 | 0 | 0 | 0 |
| FRESH_15 | 0 / 180 -> 0 / 180 | 180 -> 180 | 0 | 0 | 0 |
| FRESH_16 | 1 / 62 -> 1 / 62 | 61 -> 61 | 0 | 0 | 0 |
| G2H2_S0 windows | 29 / 278 -> 1 / 250 | 249 -> 249 | 0 | 0 | 18 in the file |
| G2H2_S1 windows | 0 / 413 -> 0 / 413 | 413 -> 413 | 0 | 0 | 13 |
| G2H2_S2 windows | 38 / 331 -> 0 / 313 | 293 -> 313 | 0 | 20 | 13 |
| G2H2_S3 windows | 3 / 393 -> 1 / 404 | 390 -> 403 | 0 | 13 | 20 |
| pooled | 109 / 3343 -> 25 / 3507 | 3234 -> 3482 | 0 | 248 | |

Pass bar:
- b MET: no correct SEEN lost in any of the 17.
- c MET: wrong SEEN not higher in any of the 17.
- d MET: rule off, frames and gaps equal the saved paths in all 17.
- a NOT MET AS WRITTEN, on one of the four: all four named stretches are `spare_ball` with the rule on, and
  G2H2_S0 / S2 / S3 have no wrong SEEN left on their frames. FRESH_13: the spare-ball stretch (5-314) is removed and
  none of its 24 wrong answers remains, but 8 wrong SEEN are scored inside that frame range (151, 155, 168, 172,
  178, 196, 284, 285). They are answers on the REAL ball (stretch S000005, the ball in the thrower's hands, 31-40 px
  wide in the picture), 10.9-14.8 px from the label's centre, i.e. inside the ball, counted wrong by the scorer's
  fixed radius of 10.8 px (0.01 x frame height). These frames were CONFLICT (no answer) before. The same clip
  gains 215 correct answers. The scorer and the radius are not changed here; the bar is reported as written.

Read plainly: the rule removes what it was built to remove and costs no correct answer on any labelled material.
On the material of 2026-12-04: hand-labelled pool (FRESH_10 + six clips) 38 / 1197 -> 22 / 1396 wrong (1.6 %);
twelve windows 70 / 1415 -> 2 / 1380. THIS IS A REGRESSION RESULT ON DESIGN MATERIAL, not a test of the 2 % bar.
Left: FRESH_14's ball behind the fence (10 wrong, no moving rival), six near misses of the radius on single
frames, and the 8 on FRESH_13 above.
Whole half, unlabelled: 64 still stretches removed (9,098 frames spanned); frames SEEN 58,905 -> 60,618 of 94,563
(62.3 % -> 64.1 %), because frames that were CONFLICT now have one confident stretch. What those 64 objects are is
not known beyond the three inside labelled windows (all FALSE).
`ball_path.spare_moving_rival` stays OFF in config/default.yaml until Nathan decides.
