# Fewer UNKNOWN boxes: diagnosis (Part A), 2026-12-14

Branch `team/unknown-coverage-v2` (worktree `runs/wt_unknown_v2`), based on main ace44b6 (keeper slots merged).
Part A changes nothing in `spana/` or `config/`. Scripts in this folder: `diagnose.py` (groups), `cues.py`
(candidate cues on DEV), `sheets.py` (contact sheets in `sheets/`). Outputs outside the repo: `~/spana-unknown-v2/`.

## 0. Inputs, re-measured

- DEV: the four clips re-tracked with today's `config/default.yaml`: frames byte-identical to the settle-on tracks of
  `records/track_settle_2026-12-10` (`~/spana-track-settle-run/on_final`). Team run with today's main
  (`records/team_uncertain_2026-12-10/run_dev.sh`): score files byte-identical to
  `records/team_kit_in_crowds_2026-12-10/after` (sha256 cb7b8fcc / 67100fb3 / 177da80c). Coverage FRESH_02 0.860,
  FRESH_05 0.841, FRESH_07 0.773, FRESH_08 0.633; wrong team / role 0 / 0. STATUS numbers confirmed.
- DEV team documents come from `spana.cli teams` (1.5.0): the keeper-side step needs a keepers document of a
  half and does not run on the FRESH clips. Keeper slots are measured on halves, not here.

### FINDING (pipeline, not team, not render): the 2026-12-13 demo did not show today's defaults

The 3 rendered minutes (`DEV_G2_2730_180s`) were tracked on 2026-12-03, before the settle rule: `spana.tracks`
2.3.0, no `IDENTITY_SETTLED`, config sha 5fd24573. The other 16 pieces of the half are settle-on (2.4.0). For this
task the demo piece was re-tracked with today's config (the 3-minute piece only, same detections, sha 952ca7a0),
and the half's teams, keepers and keeper sides were recomputed (`~/spana-unknown-v2/demo`, script
`~/spana-unknown-v2/demo_before.sh`). Keepers: ESTABLISHED TWO_ENDS as before; keeper sides DECIDED, S1 HIGH GK_A,
S2 LOW GK_B. Note: TEAM_A / TEAM_B swap names against the 12-13 render (TEAM_A = the kit of the earliest segment
key, which now comes from the re-tracked piece); the colours on the video swap, the teams do not.

## 1. Groups of UNKNOWN (first reason)

a: unconfirmed track. b: uncertain stretch with no clean or partial kit frame. c: uncertain stretch with kit frames,
frame outside every first..last voting run (start / between / end). d: TOO_FEW_CLEAN_FRAMES (CERTAIN segment or
uncertain run). e: colour outlier of both kits (COLOUR_OUTLIER*, ROLE_*, KEEPER_*). f: LOW_VOTE_SHARE. g: not a
player. Demo seconds = player-seconds at 60 fps.

### Demo, all 95,795 observed track-frames, today's defaults (looking only)

(g) on the demo is a PROXY (no labels): a keeper slot holds the track (drawn as GK, counted answered), or the
detector calls the track referee / goalkeeper on >= `team.role_min_share` of its rows. The off-grass proxy never
fired.

| group | track-frames | seconds | of all | of UNKNOWN |
|---|---|---|---|---|
| answered (incl. 6,208 keeper-slot frames) | 61,514 | 1025.2 | 64.2 % | |
| a unconfirmed | 2,620 | 43.7 | 2.7 % | 7.6 % |
| b uncertain, no kit frame | 1,294 | 21.6 | 1.4 % | 3.8 % |
| c start | 4,556 | 75.9 | 4.8 % | 13.3 % |
| c between | 440 | 7.3 | 0.5 % | 1.3 % |
| c end | 2,617 | 43.6 | 2.7 % | 7.6 % |
| d CERTAIN | 1,784 | 29.7 | 1.9 % | 5.2 % |
| d uncertain run | 4,636 | 77.3 | 4.8 % | 13.5 % |
| **e CERTAIN** | **6,758** | **112.6** | **7.0 %** | **19.7 %** |
| e uncertain run | 2,141 | 35.7 | 2.2 % | 6.2 % |
| f low vote share | 1,195 | 19.9 | 1.2 % | 3.5 % |
| g not a player (proxy) | 6,240 | 104.0 | 6.5 % | 18.2 % |

Groups: e 8,899 (26.0 %), c 7,613 (22.2 %), d 6,420 (18.7 %), g 6,240, a 2,620, b 1,294, f 1,195.
The 12-13 render's own documents (old demo tracks) give 61.9 % answered and the same order (e 9,290, c 8,684,
d 5,957): `~/spana-unknown-v2/diag/demo_groups_1213render.json`.

By eye on `sheets/demo_e_certain.jpg` (one crop per track, 28 tracks): about 22 outfield players (mostly the
green / white kit; blur, floodlight vs sun, a player on the ground), 3 broadcast close-ups of heads, 1 off-pitch
person. Group (e) on the demo is mostly outfield players: the proxy does not remove them.

### DEV, the scorer's units (labelled frame x observed track with one GT id), (g) from the frozen side labels

Seconds = units x 6 frames / 30 fps.

| clip | units | answered | a | b | c start / between / end | d CERTAIN / uncertain | e CERTAIN / uncertain | f | g |
|---|---|---|---|---|---|---|---|---|---|
| FRESH_02 | 941 | 809 | 26 | 7 | 27 / 5 / 11 | 6 / 11 | 34 / 0 | 0 | 5 |
| FRESH_05 | 447 | 376 | 13 | 0 | 0 / 0 / 0 | 5 / 0 | 29 / 0 | 0 | 24 |
| FRESH_07 | 1,151 | 890 | 27 | 2 | 6 / 0 / 4 | 11 / 45 | 47 / 5 | 0 | 114 |
| FRESH_08 | 697 | 441 | 40 | 8 | 13 / 1 / 16 | 24 / 30 | 24 / 16 | 0 | 84 |
| all | 3,236 | 2,516 | 106 | 17 | 83 | 132 | 155 | 0 | 227 |

UNKNOWN outfield units on DEV: e 155 (31 %), d 132 (27 %), a 106 (22 %), c 83 (17 %), b 17. Seconds: e 31.0,
d 26.4, a 21.2, c 16.6, b 3.4 player-seconds.

**The biggest group on both DEV and the demo is (e): outfield players whose torso colour is a colour outlier
of both kits.** On DEV they are players in front of the advertising boards (board pixels in the torso band,
`sheets/dev_F07_e_certain.jpg`) and one dark-kit player on FRESH_05. Their votes are usually unanimous for their
own team (e.g. 97 / 0) with the segment median just past `team.outlier_distance` 0.45 (0.46 to 0.56). It is a
team-layer group, not a tracking one.

## 2. Renderer check (read only)

`tools/demo_layers_render.py` `TeamLookup.label` against the teams document on all 95,804 observed rows of the
12-13 demo: 0 rows where the video draws UNKNOWN and the document has an answer, 0 the other way. Segment edges
and the 0.05 s sampling do not lose answers in the renderer (an uncertain run is cut at its first / last voting
frame by the team rule, group c, not by the renderer). The 12-13 demo tracks have no `IDENTITY_SETTLED` at all
(2.3.0, section 0), so the successor question did not arise there. **No render finding.** The only demo-assembly
finding is the old tracks (section 0).

## 3. Candidate cues on DEV (right / wrong against the labels, nothing built)

Pooled over the three DEV matches. "wrong on (g)" = a team answer on a labelled referee / keeper / other, which
the task forbids. Script `cues.py`, output `~/spana-unknown-v2/diag/cues.json`.

| cue | setting | right (outfield) | wrong (outfield) | answers on (g) | groups it answers |
|---|---|---|---|---|---|
| 1 shorts + socks band, uncovered pixels | margin 0.05 | 216 | 2 | 16 | a, c, d, e |
| | margin 0.20 | 188 | 0 | **7** | e 42, d 69, a 42 |
| 2 re-ID nearest centroid (fit on decided CERTAIN crops) | M 0.10 F 0.5 | 319 | 16 | 73 | all |
| | M 0.30 F 0.7 | 89 | 2 | **29** | |
| 3a backward fill of a track's start | | 148 | **1** | 0 | a 74, c 35, d 26, e 10 |
| 3b backward fill, no uncertain row crossed | | 59 | 0 | 0 | a 59 |
| 3c join, successor with exactly one predecessor | | 19 | 0 | 0 | e 16, a 3 |
| 3d = 3c, no uncertain row on either side | | 17 | 0 | 0 | e 16, a 1 |
| 4 short evidence, all votes one team, not an outlier, margin W | K 3-5, W 0.05-0.3 | 78-87 | 0 | 0 | d 78-87 (uncertain 61-68) |

Notes:
- Cue 2 is unsafe at every setting: the embedding places keepers and referees next to one team (it was trained to
  tell people apart, not kits from roles). Fit crops 575 / 438 / 930 per match.
- Cue 1 is right on outfield players, but referees and keepers wear shorts near a team's shorts colour: 7 to 16
  team answers on non-players. Unsafe as a per-frame vote.
- Colour itself cannot answer (e): keepers (FRESH_05 T000014 93 / 0, FRESH_08 T000041 60 / 0) and a referee
  (FRESH_08 T000072 19 / 0) also vote one team unanimously, and one B player votes A 58 / 5 (FRESH_02 T000022).
- 3a reproduces the carry simulation (1 wrong). 3b is safe but only fills unconfirmed track starts (group a).
- 3c / 3d: IDENTITY_SETTLED successors name the old track AND its rivals, so they almost never have exactly one
  predecessor (9 / 7 / 35 successors with one, 21 / 0 / 64 with more). Their 16 (e) units are one track.
  Tracklet links do not exist in the default pipeline (`spana.cli link` is not run).
- Cue 4 never answered a non-player and never a wrong team at any setting measured.

## 4. Recommendation

1. (e), the biggest group, has NO safe cue among the four: colour, shorts, re-ID and joins either answer
   non-players or barely reach it. It is NOT loosened here. What would answer it is a better kit reading that
   leaves out background pixels (a person mask instead of the box band), not a looser threshold: proposed as a
   separate task.
2. Build cue 4 as the one rule of Part B: it answers group (d), the largest group a cue answers safely (DEV
   second, demo third, 18.7 % of the demo's UNKNOWN). Rule `team.short_segments`: a segment that today is UNKNOWN
   TOO_FEW_CLEAN_FRAMES gets TEAM_X when it has at least `team.min_votes` (existing, 5) evidence frames, EVERY one
   votes X (no abstain, none for the other team), its median is within `team.outlier_distance` (existing) of X
   and farther from the other centre by at least `team.short_min_margin` (new stated prior 0.15 = half of
   `team.min_cluster_separation`). Never a role, never in the model fit (eligibility is unchanged), and these
   answers are not used as positional context for keeper answers (so keeper answers stay identical).
   DISCLOSED: Part A measured this cue on DEV over K 2-6 and W 0.05-0.3 before the priors were set; the priors
   reuse an existing value (K) and a derived round value (W) inside a flat region, and are not tuned after.
3. Next after that, not built here: 3b (unconfirmed starts, 59 / 0 on DEV), and a tracking task for group (c)
   (crowd frames outside a voting run; the decision of 2026-12-10 forbids carrying a kit answer into them).

## Contact sheets (for Nathan's eye)

`sheets/demo_<group>.jpg` (one crop per track, up to 30 tracks per group) and `sheets/dev_<clip>_<group>.jpg`
(labelled side under each crop).
