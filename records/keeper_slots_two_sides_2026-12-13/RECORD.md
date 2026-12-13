# Keeper slots by two sides of the pitch: the one scoring run (2026-12-13)

Rule: `spana/identity/keepers.py` (`find_ends`), `spana.keepers` 1.2.0, config 2.41.0 (`keepers.enabled: false`),
commit ecd1dbf. Pass bar and priors: `docs/DECISIONS.md` rows of 2026-12-13, written before the code.
Scored once on a half nobody had run the rule on: DEV Game 1, second half. Labels frozen and committed first
(`data/labels/DEV_G1_H2/keepers_v1`, commit 7f712e7); no rule or config change before or after the run.

| Half | Status | Wrong frames (bar 0) | Held |
|---|---|---|---|
| DEV Game 1, second half (the scoring run) | UNKNOWN `ENDS_NOT_FOUND` | 0 | nothing held |

Goalkeeper-class candidate seconds per view group: 1.8 / 3.9 / 14.9 / 71.8 (576 sampled frames). No second side
reaches `min_evidence_s` 60, so the half is UNKNOWN and nobody is held. 24 candidate tracks unplaced (`NO_SLOTS`):
1 pink keeper, 3 dark-kit keeper, 19 not a keeper, 1 unlabelled. The contact sheet shows why: of 56 goalkeeper-class
tracks only 15 are a keeper (pink 5, dark kit 10), 34 are bystanders and 7 could not be called. The keepers are
hardly on camera in this half; the rule has nothing to establish from and fails closed. This was the known limit
written in the pass bar.

Bar item (4), the committed rule run on the four halves already seen (not scores, these halves informed the design):

| Half | Status | Sides (view groups) | Wrong frames | Keeper 1 held | Keeper 2 held |
|---|---|---|---|---|---|
| DEV Game 2, first half | ESTABLISHED | [3] / [2] | 0 | 28 of 63 tracks, 18,183 of 24,659 frames (74 %) | 37 of 73 tracks, 24,366 of 29,943 frames (81 %) |
| DEV Game 2, second half | ESTABLISHED | [0,3] / [1,2] | 0 | green: 56 of 83 tracks, 25,073 of 31,292 frames (80 %) | purple: 41 of 84 tracks, 18,867 of 27,666 frames (68 %) |
| DEV Game 3, first half | ESTABLISHED | [1,2] / [0,3] | 0 | 60 of 84 tracks, 14,088 of 16,507 frames (85 %) | 22 of 48 tracks, 7,670 of 11,744 frames (65 %) |
| DEV Game 3, second half | ESTABLISHED | [0,3] / [1,2] | 0 | pink: 52 of 87 tracks, 17,612 of 21,021 frames (84 %) | purple: 42 of 65 tracks, 12,031 of 15,721 frames (77 %) |

Game 3 second half under the by-end rule (1.1.0) was ESTABLISHED with 82 % / 68 %; it stays ESTABLISHED, no step back.
Three slots on Game 3 first half hold tracks with no label (1 and 2 tracks); they are listed in the score files, not scored.

Bar: (1) 0 wrong frames on the scoring half: met. (2) validator: met (documents written by the CLI). (3) fail closed
when the sides are not found: exercised on Game 1. (4) no step backwards on the seen halves, Game 3 second half
stays ESTABLISHED: met. (5) coverage reported above. The bar is met. On the one unseen half the rule gave no boxes,
so its coverage on unseen footage is still unproven; the four ESTABLISHED halves were all seen while designing.
The rule stays default OFF until Nathan has looked.

Disclosures: 12 frames of Game 1 were looked at to find the second-half clock before the run. The Game 1 sheet was
read by Claude and corrected by Nathan ("16-21 and 40 is keeper in dark kit. everything else is correct"); tiles
14, 32, 34, 37, 42, 44, 48 are left out. Detections are cloud (cuda) detections; the DEV benchmark of the cuda
detector is still owed. Files: `<HALF>.keepers.json`, `<HALF>.score.json`, `sheet_G1_H2_gk_1.jpg`, `run_half.sh`, `score.py`.
