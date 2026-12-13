# Team roles on (GK_A / GK_B / REFEREE_OTHER) and the UNKNOWN diagnosis, 2026-12-10

Branch `team/roles-and-unknown-coverage`. Decision and pass bar: `docs/DECISIONS.md` 2026-12-10 (committed in
43201a4 before any code or config change). Versions: config 2.32.0, `spana.teams` 1.2.0.

## 1. Diagnosis of UNKNOWN on the demo segment (looking only, nothing changed, roles still off)

Demo = 3 minutes of DEV Game 2 from 2730 s (`DEV_G2_2730_180s`), 777 tracks, 95,804 observed track-frames.
Contact sheets per group: `tools/team_review_sheet.py` (output outside the repo, `runs/team_roles/diag_demo_before/`).

| group | observed track-frames | share |
|---|---|---|
| answered TEAM_A / TEAM_B | 13,457 / 15,668 | 30.4 % |
| (a) no segment at all (OUTSIDE_SEGMENT) | 51,513 | 53.8 % |
| ... of which confirmed but IDENTITY_UNCERTAIN | 48,032 | 50.1 % |
| ... of which unconfirmed | 3,481 | 3.6 % |
| (b) TOO_FEW_CLEAN_FRAMES | 3,311 | 3.5 % |
| ... segment shorter than 1 s | 1,839 | |
| ... 1 s or longer, too few clean (non-overlapped) samples | 1,472 | |
| (c) + (d) COLOUR_OUTLIER, 26 segments | 11,387 | 11.9 % |
| (e) LOW_VOTE_SHARE, 4 segments | 468 | 0.5 % |

COLOUR_OUTLIER by eye (26 segments): (c) lighting: none. (d) goalkeepers 6 segments (purple and lime kits),
referees / assistant referees 8 segments (orange). The other 12: team players in an odd pose or blur (kneeling,
lying, shorts filling the torso crop) 7, people off the pitch (spectators, staff) 5.

**Group (a) is the biggest by far, and it is a tracking matter:** half of all observed track-frames belong to
confirmed tracks the tracker itself marks IDENTITY_UNCERTAIN (contested matches, crossings, ambiguous spawns).
The team layer only answers on CERTAIN rows, by design (no answer on an uncertain identity). Per the task, no team
rule was loosened; the finding is in section 4 and in `records/target_reentry_demo_2026-12-10/RECORD.md`.

## 2. Roles: the rule (generic, no kits, players, venues or clips)

- Only a colour outlier from BOTH kit clusters (`team.outlier_distance`) can get a role. Team answers are untouched.
- REFEREE_OTHER: the detector's referee hint holds the majority of the segment's evidence frames
  (`role_min_share` 0.60, `role_min_frames` 5, no rival hint at `role_conflict_share` 0.30 or more).
- GK_A / GK_B: the goalkeeper hint holds the same majority AND position agrees. Per evidence frame, among the
  observed players with a team answer in that frame (at least `role_gk_min_players` 4, at least
  `role_gk_min_team_players` 2 per team): the candidate must be the end-most person along the pitch
  (`role_gk_side_share` 0.90 of the others on one side of him), and one team must be nearer to him on average than
  the other by `role_gk_team_margin_h` 2.0 of his own box heights. That frame votes GK of the nearer team. The
  segment answers GK_X on the same vote rule as the hints. No memory of which end a team defends, so the half-time
  switch needs no special case (unit test swaps the ends).
- Anything else stays UNKNOWN: `ROLE_POSITION_UNSURE` (keeper hint, position not decided), `COLOUR_OUTLIER_NO_ROLE`,
  `ROLE_HINT_CONFLICT`. Every segment carries `role_position {frames, GK_A, GK_B, none}`.
- All four new values are stated priors, set before the first DEV score and not changed after it. One DEV run.

## 3. DEV result (held out; `run_dev.sh`, same tracks / detections / labels as `records/team_score_v11_2026-11-22`)

| match | answered before -> after | wrong team | wrong role | role answer on a team player |
|---|---|---|---|---|
| G1 FRESH_02 | 626 -> 682 | 0 | 0 | 0 |
| G2 FRESH_05 | 376 -> 376 | 0 | 0 | 0 |
| G3 FRESH_07 + 08 | 1,050 -> 1,050 | 0 | 0 | 0 |
| pooled | 2,052 -> 2,108 | **0** | **0** | **0** |

**Pass bar MET:** 0 wrong role answers, 0 wrong team answers, and no TEAM_A / TEAM_B answer of the v1.1 run
changed (segment-by-segment comparison: the only changed segments are two of FRESH_02 T000007, UNKNOWN ->
REFEREE_OTHER). One-sided 95 % bound on 0 / 2,108: 0.142 %.

Role coverage per clip (labelled role units answered):

| clip | role ids | before | after | why not more |
|---|---|---|---|---|
| FRESH_02 | REF 26 | 0 / 61 | 56 / 61 (0.918) | |
| FRESH_05 | GK_A 11 | 0 / 24 | 0 / 24 | ROLE_POSITION_UNSURE: 17 frames judged, 9 vote GK_A (0.53 < 0.60), 0 GK_B |
| FRESH_07 | REF 23, 24 | 0 / 114 | 0 / 114 | COLOUR_OUTLIER_NO_ROLE: the detector calls both "player" |
| FRESH_08 | GK_B 20, REF 25, 26 | 0 / 84 | 0 / 84 | keeper ROLE_POSITION_UNSURE (0 votes of 20 and of 40); REF 25 mostly outside a segment |

The wrong GOALKEEPER answer of v1 (FRESH_08 T000049, a red outfield player the detector calls goalkeeper) is now
refused by the position check (0 frames judged).

**Honest reading:** the bar is met and the referee is found where the detector sees one, but NO goalkeeper is
answered on DEV. The rule is safe, not yet useful for keepers. The role ground truth is thin: 7 ids (2 keepers,
5 referees), so 0 wrong on it is weak evidence.

## Demo look (not a measurement, nothing fitted on it)

Roles on, same demo inputs: 8 REFEREE_OTHER segments (3,953 observed track-frames), all referees or assistant
referees by eye. 0 GK_A / GK_B: every keeper segment is ROLE_POSITION_UNSURE. For T000353 (team A's keeper)
only 23 of about 1,188 frames could be judged, because too few of the players around him carry a team answer
in the same frame (group (a) again). No team answer changed.

## 4. What is needed next (not built here)

1. **Tracking finding (group (a)).** 777 tracks in 3 minutes; 401 confirmed; 167 of those start uncertain and
   only 10 ever clear; 52 % of observed confirmed track-frames are IDENTITY_UNCERTAIN. Until the tracker leaves
   fewer rows uncertain (or the uncertainty is cleared with evidence), team coverage cannot rise and the keeper
   position check has too few team-answered players to work with. Separate tracking task; no team rule loosened.
2. **Part 3 (fix for the biggest outfield group) was not built**, because the biggest group is (a). The next
   team-owned groups are small: TOO_FEW_CLEAN_FRAMES 3.5 %, odd-pose outliers about 12 segments.
3. **Pitch context.** "Near his goal" in picture x is a crude proxy on a panning camera. A pitch-side estimate
   would make the keeper rule direct.
4. **Labels needed to tune or trust the keeper rule:** more role ids on DEV. Now 2 keeper ids and 5 referee ids.
   Wanted: for each labelled DEV clip the keeper(s) in view marked GK_A / GK_B and every referee / assistant
   marked REF, plus a few clips with a keeper in open play and at a set piece, ideally one from a second half.
5. **Detector.** The referees of FRESH_07 are boxed as "player", so no referee answer is possible there.

## Tests

`tests/test_teams.py`, `tests/test_team_score.py`, `tests/test_team_labels.py`: 25 passed. Rest of the suite: 991
passed, 14 skipped.
