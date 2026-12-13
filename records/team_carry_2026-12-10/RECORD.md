# Carrying a track's team answer through crowds: DEV simulation, 2026-12-10 (NOT built)

Read-only. Question (Nathan, 2026-12-10): if a track kept showing its team answer where the team layer says
UNKNOWN today, how often would the colour be wrong? Input: the DEV teams documents of
`records/team_kit_in_crowds_2026-12-10` (partial evidence on) and the settle-on tracks. Tool `simulate.py`,
output `sim.json` (every wrong case with frame, track, player). Units and truth as in `tools/team_score.py`.

Today: 2,516 answered of 3,236 units, 0 wrong.

| variant | new answers | wrong | wrong share |
|---|---|---|---|
| forward: the track's last decided team answer | 79 | 7 | 8.9 % |
| backward only: before a track's first decided answer, that first answer | 149 | 1 | 0.7 % |
| forward + backward | 228 | 8 | 3.5 % |
| between: only where the answers before and after agree | 6 | 0 | |

- Forward is not safe. The 7 wrong units are 3 tracks (FRESH_02 T000033 and T000028, FRESH_07 T000034) that are
  IDENTITY_UNCERTAIN and really did move to an opponent inside a crowd, 16 to 60 frames after their last answer.
  The tracker's flag was right, and the team layer's cut at uncertainty is what keeps today's 0.
- Backward is nearly clean: the one wrong unit is FRESH_02 T000048, the crowd-born track that sat on an opponent
  for its first labelled frame (known from `records/team_uncertain_2026-12-10`).
- "Between" is safe but worth 6 units.

No rule was built. Decision is Nathan's.
