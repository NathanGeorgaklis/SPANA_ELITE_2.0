# Keeper slots by end of pitch: the one scoring run (2026-12-13)

Rule: `spana/identity/keepers.py` + `spana/identity/views.py`, `spana.keepers` 1.1.0, config 2.40.0
(`keepers.by_end: true`, `keepers.enabled: false`). Pass bar and priors: `docs/DECISIONS.md` rows of 2026-12-13.
Scored once per half on halves nobody had looked at; labels frozen and committed before each run
(`data/labels/DEV_G3_H2/keepers_v1`, `data/labels/DEV_G2_H2/keepers_v1`); no rule or config change between or after.

| Half | Status | Wrong frames (bar 0) | Slot 1 | Slot 2 |
|---|---|---|---|---|
| DEV Game 3, second half | ESTABLISHED `TWO_ENDS` | 0 | pink keeper: 45 of 87 labelled tracks, 17,199 of 21,005 labelled frames (82 %), HELD 573.3 s, 52 runs, longest not-held 139.9 s | purple keeper: 31 of 65 tracks, 10,713 of 15,683 frames (68 %), HELD 357.1 s, 38 runs, longest not-held 151.3 s |
| DEV Game 2, second half | UNKNOWN `ENDS_NOT_FOUND` | 0 | nothing held | nothing held |

Game 2 second half: goalkeeper-class candidate seconds per view group 237.3 / 307.2 / 137.9 / 218.4 (576 sampled
frames, 56 / 201 / 51 / 268 per group). The third group holds 0.92 of the second (`max_third_ratio` 0.5), so the two
ends are not told apart and the half is UNKNOWN: 69 green-keeper, 73 purple-keeper and 17 not-a-keeper candidate
tracks unplaced (`NO_SLOTS`). See the diagnosis below.

Bar: (1) 0 wrong frames on both halves: met. (2) validator: met. (3) ends not told apart -> UNKNOWN, nothing held:
exercised on Game 2. (4) existing artifacts unchanged, full suite 1,050 passed, 14 skipped. (5) reported above.
The bar is met, but only one of the two halves gets keeper boxes. The rule stays default OFF until Nathan has looked.

Disclosures: Game 3's result was opened before Game 2's labels existed; nothing changed in between. The Game 2 label
file's header (note, piece hashes) was corrected in a second commit before the run; the 189 labels were not touched.
Detections of both halves are cloud (cuda) detections; the DEV benchmark of the cuda detector is still owed.
First-half design checks (seen, not scores) are in DECISIONS.

Files: `run_half.sh`, `score.py`, `keeper_sheets.py`, `G3_H2.*`, `G2_H2.*`, `sheet_G3_H2_gk_*.jpg`, `sheet_G2_H2_gk_*.jpg`.

## Diagnosis of the Game 2 second half (2026-12-13, looking only, nothing changed)

View groups recomputed with the committed code and config (script and sheets outside the repo,
`~/spana-keeper-slots/by_end/diag_g2h2`). Labelled keeper seconds per view group 0 / 1 / 2 / 3:
green keeper 0.0 / 354.4 / 162.9 / 4.3, purple keeper 193.1 / 3.8 / 0.0 / 264.2, not-a-keeper 87.3 / 0 / 0 / 7.9.
So the views DO separate the two keepers (green only in groups 1 + 2, purple only in 0 + 3; about 4 s each on the
wrong side), but each side of the pitch came out as TWO groups: one with the spectators' stand in the foreground
(groups 0 and 2) and one without (groups 1 and 3, which also contain the midfield views). The rule assumes exactly
two end groups and two middle groups, sees four groups with keeper time and fails closed. On Game 3 second half the
split was two ends and two middles (candidate seconds 575.2 / 348.6 at the ends, 90.5 / 98.9 in the middle groups).
First failing step: `find_ends` (the "two groups are the ends" assumption), not the features and not re-ID.
Not tried, would need fresh unseen footage to score: pairing view groups into two sides before picking the ends.
