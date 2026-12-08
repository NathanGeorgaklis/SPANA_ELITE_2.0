# Decision sheet before the frozen unseen draw

TASK of 2026-12-07 (Nathan). Owner: Lead Engineer. Analysis and records only, no code, nothing re-run except
reading the saved measurement outputs. Branch `evaluation/freeze-sheet-v1` from `ball/occlusion-anchor-release`
at 7a1fbab. Sources: `records/ball_still_rivals_2026-12-06`, `ball_unseen_g2_error_classes_2026-12-07`,
`ball_occlusion_inference_2026-12-07`, `ball_occlusion_anchor_release_2026-12-07`.

EVERY NUMBER HERE IS ON DESIGN FILES, NOT INDEPENDENT: the 23 labelled DEV files, on which every rule below was
written or chosen.

## 1. Bar item 2: correction of a definition error (not a relaxed threshold)

Definition as corrected by Nathan (DECISIONS 2026-12-07):

> Wrong anchor = an anchored occlusion where the ball is next seen at a different player AND the stage still
> asserts one or more inferred positions for that occlusion (not withdrawn). Threshold unchanged: <= 2 %.

The error in the first definition: it counted by the anchor chosen when the ball vanished, whatever the stage did
afterwards, so a correct anchor followed by a pass the stage itself took back still counted as wrong.

Recomputed on the 23 DEV files from the saved state documents of cce3863 (`~/spana-ball-run/occl_release/`,
`pooled.json`; `wrong_anchor` true and `inferred_frames` > 0; denominator = anchored occlusions where the ball
was seen again, as before):

| | before the release rules (5bc0b49) | with them (cce3863) |
|---|---|---|
| first definition | 50 / 954 = 5.2 % | 50 / 954 = 5.2 % |
| **corrected definition** | 49 / 954 = 5.1 % | **9 / 954 = 0.94 %** (design files, not independent) |

The 9: the inference had been given up before the ball came back (ANCHOR_UNCERTAIN, OUT_OF_PICTURE, ANCHOR_LOST,
MAX_DURATION) and its earlier frames stand. With the corrected item 2 all four items of the acceptance bar read
MET on the design files: 92.9 % / 99.3 %, 0.94 %, 0 OUT, SEEN identical. That is still not an independent result.

## 2. Switch sheet

| switch | default now | wrong removed | correct SEEN lost | UNKNOWN added | adjacent concern | recommendation |
|---|---|---|---|---|---|---|
| `ball_path.still_rivals_silent` | **ON** (since 2026-12-07) | 10 (FRESH_14 170-179); 17 files 16 / 3507 -> 6 / 3497 | 0 | 10 on labelled frames; 1,577 unlabelled second-half frames (SEEN 64.1 % -> 62.4 %), right or wrong not known | coverage cost measured, benefit off the labels not | keep ON |
| `ball_path.still_jump_silent` | OFF | 16 (FRESH_17 35-60); six clips 29 / 1504 -> 13 / 1488 | 0 on all 23 | 16; second half +0 | one object in one clip; looks at the birth of a stretch only, the same object refound after a long hole may answer | turn ON before the draw |
| `ball_path.outlier_silent` | OFF | 3 (FRESH_17 118, 121; FRESH_18 336) | 0 on all 23 | 3; second half +14 unlabelled frames, right or wrong not known | an outlier still counts in `move_d` (seen in code, not measured) | turn ON before the draw |
| `ball_occlusion.enabled` | OFF | not a SEEN rule: inferred frames wrong 251 -> 8, OUT 34 -> 0 (v2 against v1) | 0 (SEEN identical, 23 of 23) | inferred frames taken back: 2,026; correct inferred frames given up 159 | nothing reads it; variant chosen on these files; coverage 11.9 % of missed-visible, 8.2 % of HIDDEN frames; anchor geometry open | keep OFF by default; score it on the fresh draw as a side measurement (it cannot change the ball bar) |

Both path switches on, all 23 files: 35 / 5001 -> 16 / 4982 wrong SEEN, correct SEEN 4966 -> 4966.

Whatever is decided must be in `config/default.yaml` and committed BEFORE the draw; the commit is the freeze.

## 3. Draw plan (from the unseen-budget count of `ball_unseen_g2_error_classes_2026-12-07`; no footage opened)

- Never drawn, viewed or labelled Game 2 footage: 2,142 s = 35.7 min (2,082 s = 34.7 min keeping 5 s either side
  of the six used clips). That is at most 160 clips of 13 s, about 40,000 SEEN answers at the last draw's yield
  (1,504 SEEN from six clips, about 250 a clip; per clip it ran from 47 to 372).
- The bar: one-sided 95 % upper bound (exact binomial) on wrong SEEN <= 2 %.

| wrong rate assumed | where it comes from | SEEN needed for the expected count to pass | for a 90 % chance | clips (about 250 SEEN each) |
|---|---|---|---|---|
| 0.32 % | all 23 files, both path switches on (16 / 4982) | 150 | 400 | 2 |
| 0.67 % | the six clips, both switches on (10 / 1485); fitted to them | 350 | 750 | 3 |
| 0.70 % | all 23 files, default (35 / 5001) | 350 | 750 | 3 |
| 1.00 % | planning figure of the budget record | 520 | 1,300 | 6 |
| 1.93 % | the six clips as drawn, the only once-unseen result (29 / 1504) | 104,000 | 321,000 | 1,300 |

- At the DEV rate with the switches on (0.3-0.7 %) the remaining minutes supply it many times over.
- At the rate of the only unseen run (1.93 %, switches off) they CANNOT: 104,000 SEEN answers against about
  40,000 available. The draw only makes sense with the two path switches on.
- The DEV rates flatter: the rules were written on these files. And wrong answers come in runs (class A: 16 from
  one object), so the binomial count is optimistic; one such run uses most of a six-clip allowance (20 of 1,500).
- Proposal: 12 random clips of 13 s (156 s, 7 % of the pool), about 3,000 SEEN answers, 47 wrong allowed. Leaves
  about 32 min unseen for a later draw. Six clips (about 1,500, 20 allowed) is the minimum.
- Nothing was drawn, cut, viewed or labelled for this sheet.

## 4. Waiting for Nathan

1. `still_jump_silent`: ON / OFF. 2. `outlier_silent`: ON / OFF. 3. `still_rivals_silent`: stays ON?
4. `ball_occlusion.enabled`: stays OFF; side measurement on the draw, yes / no. 5. Number of clips (12 proposed).
