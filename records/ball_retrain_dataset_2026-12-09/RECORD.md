# Detector retraining: reviewed Game 2 labels pulled; dataset NOT built yet (2026-12-09)

Branch `detection/ball-retrain-dataset-v1` (from `detection/ball-retrain-modal-v1`). Tool `tools/retrain_dataset.py`
(`pull`, `build`), tests `tests/test_retrain_dataset.py` (11). Nothing trained, nothing uploaded.

## Pull (run from an export of commit 5e1c2c6 on the Mac)
All 323 frames are approved into the Dataset of `spana-elite-g2-retrain` with readable annotations. Frozen as read:
`~/spana-ball-run/retrain_g2/labels/g2_labels_20261209T091042Z.json`, sha256
`6154802b4ddfe505652f96fe3c525b558ca1fd3d4114af8cdde1939ad7d7efe2` (on the Mac; not yet committed).

| | pre-drawn | after the review |
|---|---|---|
| player | 2,027 | 3,294 |
| referee | 1,540 | 341 |
| goalkeeper | 137 | 130 |
| ball | 310 | 306 |

The yellow-kit "referee" boxes were corrected, as asked.

## Why the dataset is not built: the ball boxes of 14 frames disagree with the frozen ball labels
The pre-drawn ball box was Nathan's own frozen ball label. After the review, of the 310:

| | frames |
|---|---|
| same place (centre within 3 px) | 211 |
| same ball, box tightened / shifted (inside the scorer's radius) | 87 |
| ball box REMOVED | 6: FRESH_12 f334, FRESH_16 f297, f327, f348, FRESH_18 f209, f262 |
| ball box at a DIFFERENT PLACE (beyond the scorer's radius) | 6: FRESH_13 f068, FRESH_18 f158, f165, f361, FRESH_20 f173, f217 |
| a SECOND ball box added | 2: FRESH_16 f335 (on the ball drawing in the league logo), FRESH_17 f052 (a ball at the bottom edge) |

- In 3 of the 6 "different place" frames (FRESH_18 f158, FRESH_20 f173, f217) the reviewed box is exactly a ball box
  of detector v1 that the frozen label calls false: the very box those frames were chosen to teach against.
- Some removed boxes are flight frames where no ball can be made out in the single picture (against trees, on an
  advertising board): for a detector, removing them may be right; for rule (a) they stay labelled flight frames.
- Person boxes: 2,816 of the 3,765 reviewed person boxes are not at a pre-drawn position (949 of 3,704 pre-drawn
  ones unchanged). If the project's label-assist / auto-label redrew them (as on 2026-12-01), the three v1 ball boxes
  above have the same origin.
- Sheet of the 14 frames (red = frozen label, green = review): `~/spana-ball-run/retrain_g2/review_diff.jpg`.

The frozen ball labels are not edited whatever is decided; this is only about what the TRAINING frames carry.
Waiting for Nathan's decision on the 14 frames before `build`.
