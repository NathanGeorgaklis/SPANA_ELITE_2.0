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
tracks unplaced (`NO_SLOTS`). Why the view groups did not separate into two ends on this half is NOT diagnosed.

Bar: (1) 0 wrong frames on both halves: met. (2) validator: met. (3) ends not told apart -> UNKNOWN, nothing held:
exercised on Game 2. (4) existing artifacts unchanged, full suite 1,050 passed, 14 skipped. (5) reported above.
The bar is met, but only one of the two halves gets keeper boxes. The rule stays default OFF until Nathan has looked.

Disclosures: Game 3's result was opened before Game 2's labels existed; nothing changed in between. The Game 2 label
file's header (note, piece hashes) was corrected in a second commit before the run; the 189 labels were not touched.
Detections of both halves are cloud (cuda) detections; the DEV benchmark of the cuda detector is still owed.
First-half design checks (seen, not scores) are in DECISIONS.

Files: `run_half.sh`, `score.py`, `keeper_sheets.py`, `G3_H2.*`, `G2_H2.*`, `sheet_G3_H2_gk_*.jpg`, `sheet_G2_H2_gk_*.jpg`.
