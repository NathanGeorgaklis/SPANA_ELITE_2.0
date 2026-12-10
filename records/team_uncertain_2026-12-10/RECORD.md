# Team answers on IDENTITY_UNCERTAIN tracks, 2026-12-10

Branch `team/uncertain-track-answers` (based on `tracking/identity-uncertainty`, settle rule on). Decision and pass
bar: `docs/DECISIONS.md` 2026-12-10, committed (da01b82) before any code or config change. Versions: config 2.34.0,
`spana.teams` 1.3.0. `team.uncertain_segments: true` (Nathan, 2026-12-10).

## Why

On the demo every grey box Nathan pointed at (a frame with 7 of 12 boxes unanswered) had no team answer for one
reason: the team layer only looked at CERTAIN rows. The tracker doubts which player a track holds, not which
shirt it wears.

## Rule

A confirmed IDENTITY_UNCERTAIN stretch gives kit evidence under the same clean-frame rules as a CERTAIN one. Guards:
1. cut at every change of the uncertainty (episode count, rival set) and at every clean frame that votes for the
   other team than the run before it; a run covers only its first to last voting clean frame, so no answer reaches
   into the crowd before, between or after;
2. its evidence never enters the two-team model fit, and it is sampled apart from the CERTAIN rows, so the model
   and every CERTAIN answer are bit-identical;
3. TEAM_A / TEAM_B or UNKNOWN only, never a role.

DISCLOSED: a throwaway version without guards was scored first on the rule-off tracks: 1 wrong answer (FRESH_02
T000048, born in a crowd, on an opponent for its first labelled frame at overlap 0.49, then on its player).
Guard 1 was designed from that case, so DEV is not independent evidence for it. No value was tuned; the team
thresholds are the existing ones.

## DEV result (`run_dev.sh`, tracks of `~/spana-track-settle-run/on_final`)

| | CERTAIN only (`certain_only.config.yaml`) | uncertain stretches on (default) |
|---|---|---|
| wrong team / wrong role answers | 0 / 0 | **0 / 0** |
| fitted model, answers on CERTAIN stretches | | **identical** |
| FRESH_02 answered / coverage | 690 / 0.733 | 753 / 0.800 |
| FRESH_05 | 376 / 0.841 | 376 / 0.841 (no uncertain stretch on this clip) |
| FRESH_07 | 842 / 0.732 | 875 / 0.760 |
| FRESH_08 | 352 / 0.505 | 375 / 0.538 |
| 95 % bound on wrong answers DEV_G1 / G2 / G3 | 0.0043 / 0.0079 / 0.0025 | 0.0040 / 0.0079 / 0.0024 |
| role answers | 56 referee frames (FRESH_02), no keeper | unchanged |

Pass bar: (a) MET. (c) MET. (b) holds for DEV_G1 and DEV_G3; DEV_G2 stays at 0.0079 with identical answers: it
was above 0.005 before this change too (376 answers are too few for the bound), so (b) as written is not met for
that match and this change did not move it.

Size of the gain, honestly: 12 of 148 uncertain stretches on DEV get an answer (+119 answered track-frames, 2,260
to 2,379). The rest stay UNKNOWN mostly because a crowd gives no clean kit frame (TOO_FEW_CLEAN_FRAMES: boxes that
overlap another detection are never read) or because the frame lies outside a run.

## Keepers re-measured (no code change)

With more team-answered players the goalkeeper position rule answers the same as before on DEV: FRESH_05 keeper
9 of 17 judged frames for GK_A, 8 undecided (share 0.53 < 0.60, ROLE_POSITION_UNSURE); FRESH_08 keeper 0 of 109
judged frames decided. The limit is the position rule itself (end-most + nearer team), not team coverage. DEV has
2 keeper ids; the rule was not touched.

## Demo look (not a measurement)

Same settle-on tracks: observed track-frames with a team or role answer 48.6 % -> 60.2 % (TEAM_A 21,713 -> 29,280,
TEAM_B 20,061 -> 23,409, GK_A 592 -> 767). Still unanswered: uncertain stretches without enough clean kit frames
12.1 %, uncertain frames outside a run 9.1 %, keeper candidates with undecided position 5.4 %, unconfirmed 3.7 %.

## Remaining

- Crowds: no clean kit frame. A kit reading from the part of a box that no other box covers would be the next
  lever; it needs its own DEV measurement.
- Goalkeeper position rule and more keeper / referee labels.

## Tests

`tests/test_teams.py` (19): + uncertain stretch answered from the kit with the model and CERTAIN answers unchanged;
an opponent swap inside a stretch is cut and never carried over; never a role; the validator holds UNCERTAIN
segments to one episode and one kit.
