# Unconfirmed-start fill (`team.start_fill`), 2026-12-14

Branch `team/unconfirmed-start-fill` (worktree `runs/wt_unknown_v2`), based on `team/kit-foreground-reading`
b264b10 (itself on `team/unknown-coverage-v2`; neither is merged into main). Decision, rule, priors and pass bar:
`docs/DECISIONS.md` 2026-12-14, committed 3f54f35 before any code or config change.

## Contract check

The tracks contract exposes a track's unconfirmed rows to the teams layer: every row carries `confirmed`,
`identity`, `uncertain_episodes`, `identity_rivals`, and the frame its camera status; `confirmed` never goes back from
true to false (tracks validator). Unconfirmed rows can already be IDENTITY_UNCERTAIN (a track born in a crowd): the
rule refuses those. No tracks-layer change.

## Rule (as written before the run)

The rows of a track before its FIRST segment take that segment's label when (1) the first segment is TEAM_A / TEAM_B
by rule 4 with identity CERTAIN (not a short-evidence answer, not a role); (2) the fill covers every row from the
track's first row, with no missing frame; (3) every one of those rows is unconfirmed, identity CERTAIN,
`uncertain_episodes` 0, no rivals, camera OK / FIRST. The filled rows are a segment of their own, `start_fill: true`,
no evidence: never in the fit, never a role, not positional context for the goalkeeper vote or the keeper-side
vote; `keeper-sides` drops the fill of a track a keeper slot holds anywhere in the half. No new threshold.

Code: `track_heads` / `attach_heads` (from the tracks rows only; `segments_of_clip` calls `attach_heads`),
`_fill_starts` in `classify`; keeper-sides skips and drops fills; validator (alone and against the tracks rows);
config 2.44.0 `team.start_fill`; `spana.teams` 1.9.0 / 1.10.0.

## DEV result: one run (`run_dev.sh`, tracks `~/spana-unknown-v2/base`; `before/`, `after/`, `compare.json`)

| | before (rule off = round 1 after) | after |
|---|---|---|
| wrong team / wrong role answers | 0 / 0 | **0 / 0** |
| team answers on labelled referees / keepers (role units answered as a team) | 0 | **0** |
| fitted model, 3 matches | | **identical** (and identical to round 1) |
| segments other than the fills | | **identical** (before also identical to round 1's documents) |
| target records (`tools/target_score`) | | identical apart from the hashes (every `*sha256` carries the config hash) |
| FRESH_02 answered / coverage | 818 / 0.869 | 833 / **0.885** |
| FRESH_05 answered / coverage | 376 / 0.841 | 388 / **0.868** |
| FRESH_07 answered / coverage | 926 / 0.805 | 942 / **0.818** |
| FRESH_08 answered / coverage | 476 / 0.683 | 492 / **0.706** |
| answered, all clips | 2,596 | 2,655 (+59; 72 fills, 264 frames) |

**Pass bar MET.** `team.start_fill: true` by default. 59 new labelled answers, 0 wrong: one-sided 95 % bound about
5 % on the new answers alone. The +59 equals round 1's cue 3b (59 / 0) although the rule is stricter (first segment,
not first team answer; camera condition; no short-evidence source): on DEV the extra conditions removed nothing.
After a refactor (the head moved into `track_heads`, a pure function of the tracks) the after documents were
re-made and are byte-identical apart from provenance; scores byte-identical.

## Demo half (looking only, nothing fitted; `demo_fill.sh`, cached round-1 segments + `attach_heads`)

| | before (round 1 after) | after |
|---|---|---|
| keeper_slots block (vote counts included), fitted model, keeper-sides changes | | **identical** |
| segments other than the fills | | identical; 1,232 fills on the half, none dropped (no fill on a slot's track) |
| answered share of observed track-frames, demo piece | 68.4 % | **68.9 %** |
| UNKNOWN box-seconds (all people) | 503.8 s | **497.3 s** |
| UNKNOWN box-seconds, proxy non-players left out | 417.4 s | **413.6 s** |
| group (a) unconfirmed | 2,620 track-frames (43.7 s) | 2,391 (39.9 s) |

Why most of (a) on the demo stays UNKNOWN (rows of the demo piece, after): the track's start is not clean (born
inside a crowd: uncertain / rival / cut / gap at birth) 922 (15.4 s); the track never gets a segment at all 879
(14.7 s); the first segment is not a rule-4 team answer 590 (9.8 s: TOO_FEW 376, colour outlier 116, short evidence
86, low vote share 12). The first is correct by the decision (never across uncertainty).

Biggest group still left on the demo (after): (e) colour outliers 8,899 (148.3 s, 29.8 % of UNKNOWN); then (c) crowd
frames outside a voting run 7,613 (126.9 s); (g) proxy 5,021; (d) 3,424; (a) 2,391.

## Tests

`tests/test_team_start_fill.py` (10): a clean unconfirmed start takes the first segment's team and nothing else
changes (model, every other segment); no fill across an uncertain row, a rival, a camera cut or a missing frame (4);
no fill from a colour outlier, a short-evidence answer or an uncertain first segment; never forward (a later
uncertain stretch gets nothing); fills are not context for the keeper-side vote; keeper-sides drops the fill of a
slot track and writes 1.10.0; validator (alone and against the tracks) and config fail closed. Mutation check:
removing the head guard fails the 4 trigger tests, removing the short-evidence guard fails its test.
`tests/test_teams.py`, `tests/test_team_short_segments.py`: version pins 1.9.0. `tests/test_ball_path.py`: the
measurement configs predate the rule. Full suite: 1,078 passed, 14 skipped.
