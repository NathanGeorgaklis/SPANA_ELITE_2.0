# Team A / team B on players in crowds (Task 1), 2026-12-14

Branch `team/crowd-answers` (worktree `runs/wt_unknown_v2`), based on `team/unconfirmed-start-fill` 4476330 (not
merged into main). Continues `records/team_unknown_coverage_v2_2026-12-14`, `records/team_kit_foreground_2026-12-14`
(section 6), `records/team_unconfirmed_start_fill_2026-12-14`, `records/track_settle_2026-12-10`,
`records/team_carry_2026-12-10`. Tracks are read only.

# Part A: diagnosis (nothing in `spana/` or `config/` changes)

Scripts: `crowd.py` (everything below), `summarise.py` (tables, `summary.json`), `sheets.py` (contact sheets in
`sheets/`). Inputs: today's DEV tracks and decisions logs (`~/spana-unknown-v2/base`), today's DEV team documents
(start fill on, `~/spana-unknown-v2/fill_after`), the round-1 raw segments (kit votes against today's centres), the
frozen DEV labels (`tools/team_score.py` units: labelled frame x observed track with one GT id). Demo (looking only):
the demo half after the start fill (`~/spana-unknown-v2/demo_fill`), keeper slots, the demo decisions log. Outputs:
`~/spana-crowd-answers/`.

Definitions. A STRETCH is a maximal run of a track's confirmed rows that are not identity CERTAIN. The CANDIDATES of a
stretch row are: the track itself when it has a CERTAIN past (its decided team before the stretch), every
`possible_predecessor` and every rival named on the stretch's rows up to that row. A candidate's decided team is the
one TEAM label of its segments in today's document (two labels = MIXED, a role or a keeper slot = ROLE, none =
undecided). "Overlapped" = another detection of the frame has IoU > 0 with the box.

## 1. UNKNOWN rows in or within 1 s of an uncertain stretch

DEV units (UNKNOWN today, in or near a stretch): FRESH_02 66 (62 outfield), FRESH_05 0 (no stretch), FRESH_07 51 (51),
FRESH_08 117 (74 outfield, 43 referee / keeper). 179 of the 234 lie in a stretch:

| | FRESH_02 | FRESH_07 | FRESH_08 |
|---|---|---|---|
| episode rule: AMBIGUOUS_SPAWN / CROSSING / CONTESTED_MATCH / rival side | 47 / 2 / 5 / 6 | 14 / 2 / 4 / 9 | 56 / 13 / 3 / 18 |
| kit evidence on the row: clean / partial | 10 / 50 | 4 / 25 | 27 / 63 |
| overlapped by another box / alone or unobserved | 52 / 8 | 25 / 4 | 69 / 21 |
| candidates: all agree / both teams / one undecided / a role | 7 / 13 / 36 / 4 | 1 / 11 / 17 / 0 | 2 / 4 / 84 / 0 |

Demo (seconds of observed track-frames, 60 fps): UNKNOWN 497.3 s in total, **327.1 s on overlapped boxes**, 268.6 s in
a stretch. In-stretch UNKNOWN: AMBIGUOUS_SPAWN 207.8 s, CROSSING 33.5 s, rival side 14.9 s, CONTESTED_MATCH 12.5 s;
kit evidence partial 215.4 s, clean 53.3 s; candidates **one undecided 217.1 s**, a role 19.2 s, both teams 16.3 s,
all agree 16.0 s.

## 2. Cues on DEV (right / wrong against the labels; answers on labelled referees / keepers = NP, must be 0)

Each cue only fills units that are UNKNOWN today.

| cue | right | wrong | NP | note |
|---|---|---|---|---|
| (i) candidate agreement | 5 | **5** | 0 | the 5 wrong: FRESH_02 T000048, the crowd-born track on an opponent the tracker never named (its stretch votes 29 for the other team) |
| (i) + no kit frame of the stretch votes the other team | 4 | 0 | 0 | |
| (i) ending at the first new rival or other-team vote | 4 | 1 | 0 | |
| (i) + no other-team vote, candidates that never had a segment (never-confirmed fragments) left out | 17 | 0 | 0 | 3 of the 17 on rows with an incomplete candidate list (right anyway) |
| **(i_B)** = previous + ends at the first new rival (as Part B would build it) | **16** | **0** | **0** | |
| (i) + one round of propagation | 4 | 0 | 0 | adds nothing |
| (ii) candidate choice, >= 1 / 2 votes | 13 | 1 | 0 | the wrong one has 2 votes (FRESH_02 T000010) |
| (ii) >= 3 / >= 5 votes | 12 / 11 | 0 | 0 | |
| **(ii) >= 5 votes (`min_votes`) + the stretch median within `outlier_distance` of the team** | **11** | **0** | **0** | |
| (iii) unambiguous-body rows, run votes >= 1 / 2-5 | 21 / 14-18 | 0 | **5 / 2** | a referee track and a FRESH_08 non-player: their frames vote one team |
| (iii) + no role among candidates + run median within `outlier_distance` | 3 / 2 | 0 | 0 | |
| (v) one player, one team | 0 | 0 | 0 | nothing to answer: a CERTAIN track without a break is ONE segment, already decided or not |
| (vi) settle successor | 0 | 0 | 0 | the two DEV splits have no agreeing rivals; demo 1.4 s |

(iv) Incomplete candidate lists: of 431 labelled units in a stretch, **45 (10 %)** carry a player who is none of the
candidates' labelled players (2 of them referees / keepers). This is the risk of (i): its 5 wrong answers are all such
rows; the condition "no kit frame of the stretch votes the other team" removes them.

The 7 wrong units of the rejected forward carry (2026-12-10; FRESH_02 T000033, T000028, FRESH_07 T000034): **no cue
answers any of them.** T000033's candidates are on both teams (the opponent it moved to is a rival) and its own votes
do not decide; the others have an undecided candidate. 4 of the 7 are already answered right today (TEAM_B) by the
team layer's existing rules; 3 stay UNKNOWN.

Contact sheets (`sheets/dev_cue_<cue>.jpg`, label under each crop, red = wrong or NP): `i`, `i_novote`, `i_B`, `ii_K1`,
`ii_out_K5`, `iii_K1`, `iii_out_K1`.

Demo (looking only): `i_B` 15.2 s, `ii` (>= 5, colour) 9.6 s, together **24.9 s** (21.5 s of it on overlapped boxes);
no row on a track a keeper slot holds. 13 tracks the detector calls referee / goalkeeper get an answer: by eye
(`sheets/demo_proxy_np_answered.jpg`) all 13 are yellow-kit players given the yellow team (one crop looks like a
green player; the box is on the yellow player behind him, checked on three frames).

## 3. Drops from a team answer to UNKNOWN on a player who is alone

Definition: an observed row with a TEAM answer, the next row of the same track UNKNOWN, observed and overlapped by no
other detection; or a track that ends answered and whose box (IoU >= 0.3) is taken within 0.5 s by a new track whose
first row is UNKNOWN and alone. Duration = rows until the track is answered again or ends.

| cause | DEV n / s | demo n / s (detector-hint non-players left out) |
|---|---|---|
| track ended LEFT_FRAME, new id on the same box | 10 / 1.6 | 19 / 3.3 |
| track ended LOST_EXPIRED, new id | 3 / 13.2 | 4 / 1.9 |
| track ended CAMERA_MOTION_UNKNOWN, new id | 0 | 2 / 0.2 |
| uncertainty episode AMBIGUOUS_SPAWN | 7 / 0.5 | 12 / 8.2 |
| uncertainty episode CROSSING (after a pass-by) | 1 / 0.0 | 15 / 3.2 |
| uncertainty episode CONTESTED_MATCH / rival side | 1 / 2.0 | 10 / 0.8 |
| settle split, successor has no answer yet | 0 | 1 / 0.7 |
| next segment TOO_FEW_CLEAN_FRAMES | 2 / 1.2 | 0 |
| camera status blocks kit evidence | 0 | 0 |
| **all** | **24 / 18.6 s** (median 0.13 s, longest 7.7 s) | **63 / 18.2 s** (median 0.10 s, longest 3.0 s) |

Most drops are short flickers. The track-end drops (DEV 13, demo 25) go to Task 2 (tracking) as counts per cause.
LEFT_FRAME on a player still in the picture is a box at the picture edge (the tracker ends it, a new id starts on the
next frames). (v) and (vi) answer none of the drops on DEV.

## 4. Rows nothing answers (demo, in a stretch, detector-hint non-players left out)

| reason | seconds |
|---|---|
| a candidate has no decided team (mostly other crowd-born tracks, or tracks that ended without an answer) | 180.6 |
| a candidate is a referee / keeper | 9.1 |
| both teams among candidates, kit votes split, too few or outside the kit | 6.0 |
| candidates agree, but a kit frame of the stretch votes the other team | 4.4 |
| both teams among candidates, no kit frame | 0.7 |
| answered by the recommended cues | 19.8 |

The rest of UNKNOWN (outside stretches) is groups e / d / a / g of the earlier records.

## 5. Recommendation

Build two answers, both from the set of players the box can be or from the box's own shirt, never from the track's
own past alone:
1. **Candidate agreement (`i_B`)**: every candidate that had at least one segment is decided and they all have team X
   (no role, no keeper slot), no kit frame of the stretch votes the other team; the answer starts on the stretch's
   first row and ends at the first row that names a new rival. DEV 16 / 0 / 0.
2. **Candidate choice (`ii`)**: all candidates decided and on both teams (no role), the stretch's kit votes (clean and
   partial) all go to X with at least `team.min_votes`, and their median within `team.outlier_distance` of X.
   DEV 11 / 0 / 0.
No new threshold: `min_votes` and `outlier_distance` are reused. Not recommended: (iii) (non-player answers, or 2-3
units once made safe), (v) (nothing to answer), (vi) (nothing on DEV). Honest size: 27 DEV units (about +0.8 % of the
3,236), about 25 s of the demo's 497 s. 27 answers with 0 wrong bound the wrong rate only at about 11 %. The big
blocker (180 s) is undecided candidates; the drops are mostly track ends and short episode starts: both are tracking
questions (Task 2).

# Part B: `team.crowd_answers` (2026-12-14)

Rule, priors and pass bar: `docs/DECISIONS.md` 2026-12-14, committed fc2bbaa before any code or config change.

## Rule as built

`crowd_stretches` (tracks rows only; `spana.cli teams` passes them to `classify`) and `_crowd_answers` in
`spana/teams/classifier.py`. AGREEMENT and CHOICE exactly as in DECISIONS, with these refinements, all made BEFORE the
DEV run and all stricter than Part A measured:
- "no segment of the stretch is a colour outlier" is checked by reason AND by rule 4's definition (median beyond
  `outlier_distance` of both kits): a synthetic test showed a short run, half yellow half red, that votes red on every
  frame, reads as an outlier by distance and is labelled TOO_FEW_CLEAN_FRAMES; it is not answered;
- AGREEMENT ends before the first row naming any new candidate (rival or predecessor), not only a new rival;
- relabelled: only UNKNOWN TOO_FEW_CLEAN_FRAMES uncertain segments wholly inside the covered rows.
After the run, one more guard: crowd answers need `team.uncertain_segments` (on by default). Without it the stretch's
kit frames are never read and the "no vote for the other team" guard would be blind (a test with uncertain segments
off answered TEAM_A over a player who had switched to blue). The DEV documents re-made with this guard are
byte-identical apart from provenance.

Segment key `crowd` {rule, candidates}; config 2.45.0; `spana.teams` 1.11.0 / 1.12.0. `keeper-sides` skips crowd answers
in its votes and turns a crowd answer back to UNKNOWN (TOO_FEW_CLEAN_FRAMES) on a track a keeper slot holds or whose
candidates include one. The validator checks the candidates' teams in the document.

## DEV result: one run (`run_dev.sh`, `before/`, `after/`, `compare.json`)

| | before (= start fill) | after |
|---|---|---|
| wrong team / wrong role | 0 / 0 | **0 / 0** |
| team answers on labelled referees / keepers (role units answered, role wrong) | 56 / 0 | **56 / 0** (unchanged) |
| fitted model | | **identical** |
| decided segments | | **all unchanged**; no crowd segment on a row answered before |
| target records | | identical apart from hashes |
| FRESH_02 answered / coverage | 833 / 0.885 | 853 / **0.907** |
| FRESH_05 | 388 / 0.868 | 388 / 0.868 (no stretches) |
| FRESH_07 | 942 / 0.818 | 946 / **0.822** |
| FRESH_08 | 492 / 0.706 | 498 / **0.715** |
| answered, all clips | 2,655 | 2,685 (+30; 33 crowd segments: 12 AGREEMENT, 21 CHOICE) |

**Pass bar MET.** `team.crowd_answers: true`. 30 new labelled answers, 0 wrong: bound about 10 % on the new answers
alone. The 7 wrong units of the rejected forward carry: none answered (unchanged from Part A).

## Demo half (looking only; `demo_crowd.sh`, `demo_measure.py`, `demo_measure.json`)

| | before (start fill) | after |
|---|---|---|
| keeper_slots block, fitted model, keeper-sides changes | | **identical**; 0 crowd answers withdrawn, 0 on a slot's track |
| answered share of observed track-frames | 68.85 % | **69.70 %** |
| UNKNOWN box-seconds, total | 497.3 s | **483.7 s** |
| UNKNOWN box-seconds on rows where two or more boxes overlap | 327.1 s | **314.1 s** |
| drops to UNKNOWN on a player who is alone (all / detector-hint non-players left out) | 83 / 63 | **68 / 53** |
| ... their seconds (non-players left out) | 18.2 s | 17.7 s |

1,216 crowd segments on the half. Smaller than Part A's 24.9 s on the demo because of the stricter guards.

Groups after (demo piece): (e) colour outliers 8,899 track-frames (148.3 s, 30.7 % of UNKNOWN); (c) crowd frames
outside a voting run 7,009 (116.8 s, was 126.9 s); (g) proxy 4,894; (d) 3,389; (a) 2,391; (b) 1,245; (f) 1,195.

## Tests

`tests/test_team_crowd_answers.py` (9): AGREEMENT fills a stretch and nothing else changes; CHOICE lets the stretch's
votes choose between candidates of both teams (and nothing without votes); an undecided or role candidate blocks;
never-confirmed fragments are not candidates; a vote for the other team blocks AGREEMENT and a new rival ends it; a
colour outlier (by reason or by distance) blocks; keeper-sides withdraws next to a slot and writes 1.12.0; crowd
answers are not keeper-side context; validator, config and uncertain-segments dependence fail closed. Mutation
checks: removing the other-team-vote guard or the distance-outlier guard fails its test. Version pins 1.11.0 in
`tests/test_teams.py`, `test_team_short_segments.py`, `test_team_start_fill.py`; synthetic tracks rows now carry
`possible_predecessors` (real tracks always do); every `classify` caller passes the stretches (`tools/team_score.py`
TRAIN mode too). `tests/test_ball_path.py`: the measurement configs predate the rule. Full suite: 1,087 passed,
14 skipped.
