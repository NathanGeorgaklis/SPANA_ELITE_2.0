# Each team's look learned from its own decided players (Task 2), 2026-12-15

Branch `team/kit-looks-from-decided` (worktree `runs/wt_kit_looks`), on main 7776f4a with `tracking/settle-split-fix`
merged in (the adopted tracks: rule A on, settle 0.2 / 0.5). Decision: Nathan 2026-12-15 (3). Continues
`records/team_unknown_coverage_v2_2026-12-14` (groups) and `records/team_kit_foreground_2026-12-14` (causes of (e)).

## Part A: diagnosis (nothing in `spana/` or `config/` changed)

Scripts here:
- `read.py`: re-reads every evidence crop once (clean and partial) in three spaces.
- `evaluate.py`: variants, scores, leave one match out, the named cases.
- `blocking.py`: which test stops each candidate.
- `sheets.py`: contact sheets.

Inputs: DEV FRESH_02 / 05 / 07 / 08 tracked with the adopted config (`~/spana-settle-fix/ov0.2_s0.5`); units and
groups from `records/team_unknown_coverage_v2_2026-12-14/diagnose.py`; the demo piece of the adopted demo half
(`~/spana-settle-fix/demo_ov0.2_s0.5`; looking only, nothing fitted on it is used anywhere else). The same
measurement on the 0.0 / 1.0 tracks is kept as `dev_eval_settle_1.0.json`. Today's reading reproduces the stored
evidence (max difference 2e-8 on DEV and the demo).

### What was measured

**Data sets, per match** (nothing learned on one match is used for another; no label is used to fit anything):
- **Decided:** CERTAIN segments that rule 4 answered TEAM_X (no short-evidence, start-fill or crowd key). Each is
  one player, so every evidence frame of it shows team X's kit.
- **Hard looks:** frames of decided segments farther than `outlier_distance` from today's centre of their own team.
- **Not a player:** segments that today have a role, a detector referee / keeper hint on at least `role_min_share`
  of their rows, or (demo) a keeper slot. One look each. Labelled non-players are NOT used: they are what is scored.
- **Candidates:** segments that today are UNKNOWN colour outliers (group e) and not themselves "not a player".

**Spaces:**
- **today:** the stored 16 hue x 8 saturation histogram of the torso band.
- **hue:** chroma only, today's histogram summed over saturation, so the saturation that light washes out is left
  out.
- **grass:** colour relative to the grass of the same frame. The band's BGR is scaled per channel by the match's
  median grass colour over this frame's grass colour (grass = the ball_grass mask outside every box).

**Variants:**
- **(a)** `a_today`: several looks per team in today's space.
- **(b)** `b_hue`, `b_grass`: the lighting-normalised space with one centre per team.
- **(c)** `c_hue`, `c_grass`: several looks in the normalised space.

**Looks:** `K_LOOKS` = 3 k-means centres of the team's decided frames, seeded with the team centre and then the
farthest frames. A look needs `min_segment_frames` (8) frames from at least 2 tracks.

**Rule:** a candidate is TEAM_X when its median reading is within `outlier_distance` (0.45) of an X look, and farther
from every other-team look and every not-a-player look by at least `short_min_margin` (0.15). Its frames must also
vote X (the same test per frame) at least `min_votes` times with share >= `min_vote_share`, and no frame may vote
the other team.

**Priors:** existing values except K_LOOKS = 3 and 2 tracks, both stated before the first score.

### Hard looks

| match | TEAM_A frames / hard (tracks) | TEAM_B frames / hard (tracks) |
|---|---|---|
| DEV_G1 | 903 / 41 (6) | 1,257 / 135 (11) |
| DEV_G2 | 845 / 111 (8) | 661 / 5 (2) |
| DEV_G3 | 1,979 / 443 (16) | 1,944 / 364 (20) |
| demo piece | 9,854 / 680 (62) | 5,504 / 1,497 (44) |

`sheets/*_hard_looks.jpg`: up to 36 crops per team (every 8th decided frame that is hard). Magenta = pixels the
2026-12-14 background model would remove; not used here.
- **DEV:** motion blur, light-blue shirts washed out by light, side-on players.
- **Demo:** the dark-green kit on green grass and heavy blur. Many hard looks are partial (half-covered) frames.

### Results on DEV (right / wrong / team answers on labelled non-players, in scorer units)

(e) units on the adopted tracks: FRESH_02 34, FRESH_05 29, FRESH_07 + FRESH_08 68 = **131** (155 on the 0.0 / 1.0
tracks).

| variant | DEV_G1 | DEV_G2 | DEV_G3 | all | same on the 0.0 / 1.0 tracks |
|---|---|---|---|---|---|
| a_today | 0 / 0 / 0 | 0 / 0 / 0 | 18 / 0 / 0 | 18 / 0 / 0 | 8 / 0 / 0 |
| b_hue | 0 / 0 / 0 | 0 / 0 / 0 | 23 / 0 / 0 | 23 / 0 / 0 | 13 / **6** / 0 |
| b_grass | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| **c_hue** | 0 / 0 / 0 | 0 / 0 / 0 | **23 / 0 / 0** | **23 / 0 / 0** | 23 / 0 / 0 |
| c_grass | 0 / 0 / 0 | 0 / 0 / 0 | 18 / 0 / 0 | 18 / 0 / 0 | 8 / 0 / 0 |

- **The answered segments:** FRESH_07 T000018 (A, 10 units), FRESH_07 T000032 (B, 5) and FRESH_08 T000006 (A, 8).
  All are today COLOUR_OUTLIER / COLOUR_OUTLIER_NO_ROLE, and all are in the "unexplained" cause (blur and light,
  which the heuristics do not separate on FRESH_07 / 08). `sheets/DEV_G3_new_answers.jpg`.
- **b_hue's wrong answer** on the 0.0 / 1.0 tracks: FRESH_02 T000056, a team-A player in front of blue boards, came
  out B with 15 votes to 0. With saturation left out, one centre per team cannot hold the light-blue kit apart. Not
  safe.
- **Leave one DEV match out:** DEV_G1 and G2 give 0 right to every variant, so the choice made on two matches is a
  tie for the held-out third. The held-out results are 0 / 0 / 0 on G1 and G2, and 18 / 0 / 0 on G3 (a_today, first
  in the tie). Honest reading: everything rests on 3 segments of one match.

**Per cause of (e)** (the cause heuristics of the kit-foreground record), DEV units:

| cause | units | answered by c_hue |
|---|---|---|
| background (FRESH_02 boards behind a light-blue shirt; FRESH_05 pale kit on washed-out grass; 9 on FRESH_07 / 08) | 66 (28 + 29 + 9) | 0 |
| blur | 9 | 0 |
| unexplained (blur and strong light on FRESH_07 / 08) | 56 (6 + 50) | 23 |
| pose | 0 on these tracks | |

What stops the rest under c_hue (`blocking.json`, units, per match):
- **DEV_G1 and DEV_G2:** every candidate unit stops at "the other team's look is within the margin" (34 and 29). In
  hue alone, the several looks of the two kits crowd each other there.
- **DEV_G3:** not-a-player look within the margin 27, frame votes 18.

So blur, light and pose are reached only in part, and the background cause not at all.

**The named cases** (followed by their labelled player; track ids differ between trackings):
- **Keepers FRESH_05 T000014 and FRESH_08 T000041, referee FRESH_08 T000072:** no variant gives them a team. Most
  of their segments are in the not-a-player set (role hint). The referee's one candidate segment (now T000010,
  COLOUR_OUTLIER) is answered by no variant.
- **The B player voting A (FRESH_02 T000022):** UNKNOWN in every variant (segments T000022 and T000059); never A.

### Results on the demo piece (looking only)

- **Candidates:** 45 segments, 157.5 s of observed rows (178 s of segment span).
- **Answers:** b_hue, c_hue and c_grass answer one segment (2.0 s: DEV_G2_2730_180s T000447, TEAM_B; by eye a
  dark-green-kit player from behind, `sheets/demo_new_answers.jpg`). a_today and b_grass answer nothing.
- **What stops the rest** (c_hue, seconds): a not-a-player look within the margin **75.5**, other team's look 36.5,
  far from every team look 32.8, frame votes 10.7.
  - The demo has **135 not-a-player looks**: the detector calls yellow-kit outfield players "referee" (record of
    2026-12-14). A not-a-player set built from detector hints therefore contains the yellow team itself and blocks
    its players.

### Recommendation

1. **Variant:** c_hue (several looks per team, chroma only) is the only variant with 0 wrong and 0 answers on
   non-players in both trackings that answers the most (23 DEV units, 2 s of the demo's 157.5 s). The stop rule
   (nothing with 0 wrong and 0 on non-players) is not met, so Part B builds it, as the task says. **Its yield is
   small:** 18 % of DEV (e) units, all on one match, and about 1 % of the demo's (e) seconds.
2. **What would reach more (not built, Nathan's decision):** a cleaner not-a-player set. Keeper slots, plus role-hinted
   segments that are themselves outside every team look, not every hinted segment. On the demo that is the biggest
   blocker (75 s). It removes protection that the named keeper / referee cases rely on today, so it needs its own
   bar, and more labelled keepers and referees than DEV has.
3. **Background on FRESH_02 / 05:** not reached by any colour space. A shape mask (person segmentation) remains the
   only candidate (kit-foreground record; needs a model download, Nathan's OK).

## Part B: `team.kit_looks` (built, one run, bar met: ON)

Rule, priors and bar: DECISIONS 2026-12-15, committed 35c7852 before any code. Built as Part A's c_hue.
- **Looks:** per match from that match only. `kit_looks_k` 3 k-means centres of the chroma readings of every evidence
  frame of each team's CERTAIN rule-4 segments; a look needs `min_segment_frames` frames from `kit_looks_min_tracks`
  (2) tracks.
- **Not-a-player looks:** role answers and role-hinted segments.
- **Applied last**, only to segments that are UNKNOWN COLOUR_OUTLIER / COLOUR_OUTLIER_NO_ROLE after every other rule.
- **Never a role;** never context for any rule, for the goalkeeper vote or for keeper sides. Keeper-sides withdraws it
  on a track a keeper slot holds.
- **Schema:** segment key `kit_looks` {reason_before, look_distance, other_team_distance, not_a_player_distance, votes,
  frames}. The model gets `kit_looks` (the looks summary) beside the clusters, which do not change.
- **Versions:** spana.teams 1.13.0 (1.14.0 after keeper-sides); config 2.47.0.
- **Not from Part A:** the not-a-player set has no keeper-slot segments here (slots are known only at keeper-sides),
  and k-means runs up to `max_kmeans_iter`.

Run: `run_partb.sh` (rule off = `config/default.yaml` before the switch, on = `rule_on.config.yaml`) on the adopted
tracks; `compare_partb.py` -> `partb_compare.json`.

| bar point | result |
|---|---|
| wrong team / wrong role on DEV | 0 / 0 (off 0 / 0) |
| team answers on labelled non-players | 0 |
| kit-looks answer on a keeper slot's track (demo half) | none |
| segments decided with the rule off that change | 0 (DEV 247 decided segments unchanged; demo half 8,753) |
| changed segments | DEV 3, demo half 1; every one a kit-looks answer on a former COLOUR_OUTLIER(_NO_ROLE) |
| fitted model block | identical apart from the new looks key (DEV and demo half) |
| keeper slots / keeper sides / target records | identical (keeper_slots apart from the hash; sides log identical; target apart from hashes) |

**Met. `team.kit_looks: true`.**

| coverage per DEV clip | off | on |
|---|---|---|
| FRESH_02 | 0.916 | 0.916 |
| FRESH_05 | 0.868 | 0.868 |
| FRESH_07 | 0.855 | **0.868** (+15 units) |
| FRESH_08 | 0.700 | **0.712** (+8 units) |

**DEV:**
- The 3 segments are Part A's (FRESH_07 T000018 A, T000032 B; FRESH_08 T000006 A).
- 0 wrong on 23 new labelled answers: the one-sided 95 % bound on these alone is about 13 % (3 / 23). This is thin.

**Demo half:**
- One new answer: G2_H1_02550 T000150, 74 frames (1.2 s), TEAM_B. By eye, a dark-green #6 with white shorts, the
  TEAM_B kit.
- **None on the 3-minute demo piece:** its UNKNOWN box-seconds do not move. Part A's one demo answer came from looks
  fitted on the demo piece alone; fitted on the whole half (as the rule does), the looks no longer take it.

**What it does not do:** it barely reaches group (e). The (e) group of the demo stays where it was. Part A's
recommendation 2 (a cleaner not-a-player set) and 3 (a shape mask) are what is left, both Nathan's decisions.

Tests:
- **`tests/test_team_kit_looks.py`:** 18 tests.
  - Mutation check: removing each of 19 guards fails a test (reasons, not-a-player margin, other-team margin,
    radius, min_votes, share, other-team votes, uncertain run, certain / short / start-fill / crowd exclusions,
    partial frames, min tracks, role hint, keeper-sides context and withdrawal, validator role check, hue_bins
    needed).
  - One guard was redundant and removed: a role-hinted candidate is its own not-a-player look at distance 0.
- **Version pins:** 1.11.0 -> 1.13.0 in the team tests.
- **`hue_bins` passed:** in the test helpers and `tools/team_score.py`.
- **Partial-evidence model test:** compares the fit without the looks summary.
- **`records/team_crowd_answers_2026-12-14/demo_crowd.py`:** passes `hue_bins`.
- **`tests/test_ball_path.py`:** the frozen measurement configs predate the rule.
- **Full suite:** 1,118 passed, 14 skipped.
