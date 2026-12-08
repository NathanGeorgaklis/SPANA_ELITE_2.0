# Ball path "still rivals" - measurement record

Design and pass bar: `DESIGN.md` in this folder (written before code). Measured 2026-12-06 on the Mac with the code
of commit 824f0f8 exported next to the data (the checkout itself untouched), script
`runs/unseen_g2/measure_stillrivals.py` (Mac, not in git), output `~/spana-ball-run/stillrivals/`. Saved ball
documents; `ball-path` with `config/default.yaml` (rule off) and `rule_on.config.yaml`; scorer of 2026-12-06.
Nothing re-detected or re-tracked. Protocol followed without deviation.

RESULT: PASS BAR MET on all four items. The switch stays OFF until Nathan decides.

| clip / file | wrong / SEEN answers, off -> on | correct SEEN off -> on | lost | still rivals |
|---|---|---|---|---|
| FRESH_14 | 11 / 192 -> 1 / 182 | 181 -> 181 | 0 | 2 (0-169, 0-179) |
| the other 12 clips | unchanged | unchanged | 0 | 0 |
| G2H2_S0 windows | 1 / 250 -> 1 / 250 | 249 -> 249 | 0 | 4 in the file |
| G2H2_S1 windows | 0 / 413 -> 0 / 413 | 413 -> 413 | 0 | 6 |
| G2H2_S2 windows | 0 / 313 -> 0 / 313 | 313 -> 313 | 0 | 2 |
| G2H2_S3 windows | 1 / 404 -> 1 / 404 | 403 -> 403 | 0 | 0 |
| pooled | 16 / 3507 -> 6 / 3497 | 3491 -> 3491 | 0 | |
| hand pool (FRESH_10 + six) | 13 / 1396 -> 3 / 1386 | 1383 -> 1383 | 0 | |
| twelve windows | 2 / 1380 -> 2 / 1380 | 1378 -> 1378 | 0 | |

- a MET: FRESH_14 has no wrong SEEN left on frames 170-179 (10 wrong answers become no answer).
- b MET: no correct SEEN lost on any of the 17.
- c MET: wrong SEEN not higher on any of the 17.
- d MET: rule off, frames, gaps, stretches (the new key aside) and scores equal those before the change, all 17;
  rule on, every frame is either unchanged or UNKNOWN (the rule only ever silences).
- Wrong SEEN left (6), single frames: FRESH_03 780, FRESH_10 212, FRESH_12 117, FRESH_14 291, G2H2_S0 32298,
  G2H2_S3 13374.

Unlabelled half (four files): 12 stretches are still rivals; 1,577 frames turn from SEEN to UNKNOWN (frames SEEN
60,618 -> 59,041 of 94,563, 64.1 % -> 62.4 %). None of these frames lies in a labelled window, so whether those
answers were right or wrong is NOT known: the cost of the rule in coverage is measured, its benefit there is not.

A REGRESSION RESULT ON DESIGN MATERIAL, not a test of the 2 % bar.
