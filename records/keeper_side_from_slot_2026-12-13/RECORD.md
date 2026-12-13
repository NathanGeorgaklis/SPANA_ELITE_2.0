# Keeper side from slot: the one scoring run (2026-12-13)

Rule: `spana/teams/keeper_side.py`, `spana.teams` 1.6.0, CLI `keeper-sides`, config 2.42.0
(`team.keeper_from_slots: false`), commit 123ac0b. Pass bar, priors and truth: `docs/DECISIONS.md` rows of 2026-12-13,
written before the code and before the run. Inputs per half: the half's teams document (existing team layer, one
model per half), the keepers document of `records/keeper_slots_two_sides_2026-12-13`, and the half's tracks.
DEV Game 2 first half was the design look (seen); the other three halves were scored once, nothing changed after.

| Half | Team order votes (low : other) | Slot ends (votes) | Answer | Truth | Wrong |
|---|---|---|---|---|---|
| DEV Game 2 H1 (seen) | TEAM_B 4,685 : 1,065 (0.81) | S1 HIGH 853 : 41, S2 LOW 855 : 89 | purple keeper GK_A (yellow), green keeper GK_B (dark) | purple = yellow, green = dark | 0 |
| DEV Game 2 H2 | TEAM_A 4,908 : 1,389 (0.78) | S1 LOW 697 : 82, S2 HIGH 511 : 167 (0.75) | purple GK_A (yellow), green GK_B (dark) | same | 0 |
| DEV Game 3 H1 | TEAM_A 17,169 : 1,603 (0.91) | S1 LOW 2,689 : 20, S2 HIGH 874 : 10 | pink GK_A (light blue), purple GK_B (red) | pink = light blue, purple = red | 0 |
| DEV Game 3 H2 | TEAM_B 12,917 : 1,736 (0.88) | S1 HIGH 1,433 : 89, S2 LOW 1,333 : 0 | pink GK_A (light blue), purple GK_B (red) | same | 0 |

Kits of TEAM_A / TEAM_B and of each GK label per half: `sheet_labels_per_half.jpg` (rows: half; blocks: TEAM_A, TEAM_B,
GK_A, GK_B). In each game the same keeper gets the same team in both halves, with the ends swapped.

Against the frozen keeper labels (GK-labelled segments / frames by labelled person):
G2 H1 GK_A 33 / 18,910 all K1, GK_B 55 / 25,564 all K2; G2 H2 GK_A 54 / 20,586 all purple, GK_B 92 / 25,825 all green;
G3 H1 GK_A 102 / 14,177 all pink (+1 unlabelled, 17 frames), GK_B 27 / 8,231 all purple (+2 unlabelled, 112 frames);
G3 H2 GK_A 85 / 17,697 all pink, GK_B 48 / 12,135 all purple. No GK label on a NOT_KEEPER or other-keeper track.

Segments whose label changed (`<HALF>.changes.json`): G2 H1 85 (78 UNKNOWN -> keeper, 1 TEAM_B -> GK_B, 6 per-track
keeper answers withdrawn); G2 H2 142 (121 UNKNOWN -> keeper, 13 TEAM_B -> GK_B, 5 withdrawn, 3 side corrected);
G3 H1 125 (117 UNKNOWN -> keeper, 6 withdrawn, 2 corrected); G3 H2 128 (118 UNKNOWN -> keeper, 9 withdrawn, 1 corrected).
The 14 TEAM_B -> GK_B are green-keeper segments the kit vote had given to the dark team.

Bar: (1) no wrong keeper answer against truth and keeper labels: met; the classifier is untouched and the rule is off
by default, so the DEV team-label score is unchanged by construction (not re-run). (2) opposite sides or neither:
met, enforced by the validator. (3) same keeper, same team in both halves; agrees with the truth read beforehand:
met. (4) fail closed: unit-tested (NO_SLOTS, SLOT_END_UNSURE, SLOTS_SAME_END, TEAM_ORDER_UNSURE); no real half
exercised it. (5) changes reported. (6) full suite 1,056 passed, 14 skipped. The bar is met.

Limits: four halves of two games, one of them seen; the weakest margin is 0.75 (prior 0.7) on Game 2, which has a
second camera angle. Truth was read by Claude, not labelled by Nathan. The half teams documents were made outside
the repo by a script that calls the team layer clip by clip (memory); they are not committed (6 to 8 MB each).
Default OFF until Nathan has looked.
