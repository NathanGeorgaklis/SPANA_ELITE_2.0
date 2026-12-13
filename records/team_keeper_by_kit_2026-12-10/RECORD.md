# Keeper side decided once per kit, 2026-12-10

Branch `team/keeper-by-kit` (on `team/kit-in-crowds`). Pass bar: `docs/DECISIONS.md` 2026-12-10, committed
(4482256) before any code or config change. Config 2.38.0, `spana.teams` 1.5.0 (+ segment key `role_kit`).

## Finding

A goalkeeper candidate (kit matches neither team, detector keeper hint) had to prove its side alone, from its own
position votes. Most keeper tracks never see both teams arranged clearly enough, so they stay UNKNOWN
ROLE_POSITION_UNSURE (demo: 5 % of observed track-frames).

## Rule (`team.keeper_by_kit`, default false, no new threshold)

An undecided candidate takes the side of the candidates of the SAME KIT in the match (Hellinger distance at most
`team.outlier_distance`) whose votes did decide, when every such candidate has the same side, its own votes for
the other side stay under `role_conflict_share`, and it is never in the same frame as one of them on another
track. Otherwise unchanged (UNKNOWN).

## DEV result (`run_dev.sh`; before = `records/team_kit_in_crowds_2026-12-10/after`)

Wrong team / role answers 0 / 0, fitted model identical, every segment identical: **the rule did not fire on DEV**
(0 segments with `role_kit`), as disclosed in the pass bar: no DEV keeper candidate is decided by position.
The bar is met, but **DEV shows only that the rule does no harm. Its correctness is NOT measured.**

## Demo look (not a measurement): the rule is LEFT OFF

On the demo segment (`runs/keeper_demo`, tracks `runs/crowd_demo`) the rule fired on 6 segments and the picture
showed a wrong answer, so `team.keeper_by_kit` ships **false**:
- The demo has two keepers, one in purple and one in green. The EXISTING position rule (`goalkeeper_side`,
  spana.teams 1.2.0) had already decided BOTH as GK_A: T000586 (purple, frames 8405-9132, votes 20 of 23) and
  T000689 (green, frames 9708-9882, votes 22 of 34). Two keepers cannot be on one side; by the picture the green
  one (an attack by team A runs at him at frame 9800) is the wrong one. This wrong answer exists without the new
  rule.
- The kit rule then spread both: five purple segments to GK_A (T000001, T000280, T000301, T000342, T000638) and
  the green T000048 (frames 429-528) to GK_A from T000689.
- So the kit rule multiplies whatever the position rule says, and the position rule is not reliable enough to
  be multiplied. DEV could not show this (no keeper decided by position there).

## Read with caution

- OPEN, upstream of this rule: the position rule's nearer-team vote fails when the other team attacks a keeper
  (the attackers are the nearer team). It is ON since the roles decision of 2026-12-10 with 0 wrong on DEV, where
  it never fired on a keeper. Nathan to decide (turn GK_A / GK_B off until measured, or keep).
- A check the kit grouping makes possible, not built: two different keeper kits decided for the same side is a
  contradiction, so both should abstain.
- Needed to measure any keeper rule: labelled clips with keepers at both ends.

## Tests

`tests/test_teams.py` (25, 2 new). Full suite 1,038 passed, 14 skipped.
