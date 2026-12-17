# Team near the ball, 2026-12-17: Part A (diagnosis, nothing built)

Branch `team/near-ball` (owner layer teams) on `team/kit-looks-from-decided` 4256d1f + `evaluation/sam2-big-crowds`
fd0cfda. Method, priors and pass bar: `docs/DECISIONS.md` 2026-12-17, committed in 9d9c0ca before any code. Priors:
`config/near_ball.yaml` (`nearest_n` 3, `near_radius_h` 2.0, `event_window_s` 1.0, `link_min_iou` 0.5); `min_votes`,
`outlier_distance`, `vote_margin`, the clean limit and the partial reading are today's, unchanged. Nothing in `spana/`
or `config/default.yaml` changed. Inputs: the adopted DEV tracks (`~/spana-settle-fix/ov0.2_s0.5`), today's team
documents made from them (`~/spana-kit-looks/partb/on`, `team.kit_looks` on = `config/default.yaml`), the frozen DEV
labels (player boxes, side labels) and the frozen DEV ball labels (latest version per clip: FRESH_02 / 05 / 07 v1,
FRESH_08 v2). Scripts in this folder: `near_ball.py` (measure), `candidates.py` ((a), (b)), `candidate_c.py` ((c)),
`sheets.py`. Outputs: `~/spana-near-ball/partA`.

**A MOMENT** is a labelled frame where the ball is labelled VISIBLE (FRESH_02 65, FRESH_05 66, FRESH_07 63,
FRESH_08 27). Its people are the labelled persons, ranked by the distance from the ball to the person's labelled
box (0 inside), in that person's box heights. The nearest, second and third are scored.

## 1. Today, DEV (221 moments, the three people nearest the ball)

| | people | team / role answer | wrong | team answer on a labelled non-player |
|---|---|---|---|---|
| nearest | 221 | 164 (74.2 %) | **0** | **0** |
| second | 221 | 185 (83.7 %) | 0 | 0 |
| third | 220 | 194 (88.2 %) | 0 | 0 |

**Per clip** (answered / people; wrong 0 everywhere):

| | nearest | second | third |
|---|---|---|---|
| FRESH_02 | **31 / 65** | 58 / 65 | 59 / 65 |
| FRESH_05 | 54 / 66 | 51 / 66 | 61 / 65 |
| FRESH_07 | 55 / 63 | 54 / 63 | 59 / 63 |
| FRESH_08 | 24 / 27 | 22 / 27 | 15 / 27 |

**By people within two body heights of the ball:**

| | 0 | 1 | 2–3 | 4+ |
|---|---|---|---|---|
| nearest | 9 / 9 | 3 / 6 | 93 / 94 | **59 / 112** |
| second | 8 / 9 | 5 / 6 | 77 / 94 | 95 / 112 |
| third | 9 / 9 | 3 / 6 | 82 / 93 | 100 / 112 |

**Why UNKNOWN** (first reason; groups of `records/team_unknown_coverage_v2_2026-12-14`, plus h):

| group | nearest | second | third |
|---|---|---|---|
| e colour outlier (CERTAIN) | **27** | 3 | 2 |
| h no box at all (no observed track on the person) | **15** | 3 | 5 |
| h the box holds two labelled people | 3 | 6 | 3 |
| d too few clean frames (uncertain run) | 4 | 4 | 3 |
| a unconfirmed track | 3 | 3 | 1 |
| c uncertain stretch outside a voting run | 4 | 1 | 0 |
| b uncertain, no kit frame | 0 | 1 | 1 |
| g not a player (right to leave out) | 1 | 15 | 11 |

**Reading:**
- The nearest person is the one that matters for "who touches the ball next", and it is the worst served: 74 %.
- Two causes give 42 of its 57 UNKNOWN:
  - 27 are colour outliers, almost all on two players: FRESH_02 player 4 (19 units, tracks T000022 / T000059)
    and FRESH_05 player 4 (11 units, T000007). Their shirts read outside both kits.
  - 15 have no box at all: the detector or tracker has no observed box on the person at the moment, mostly on
    FRESH_02 (13).
- Neither is a crowd-vote problem.

## 2. Today, demo (looking only, no labels)

- **Frames used:** the ball path's SEEN frames (`spana.ball_path` 1.7.0, `~/spana-ball-run/demo/DEV_G2_2730_180s.path_main.json`), 6,979 frames.
- **Boxes:** the three observed track boxes nearest the ball.
- **Keeper rows:** a keeper slot's HELD rows count as answered.
- **Non-player proxy (g):** the detector calls the track referee or goalkeeper on at least `role_min_share` of its
  rows. The grass proxy of the earlier record is not used.

| | boxes | answered | UNKNOWN seconds (60 fps) |
|---|---|---|---|
| nearest | 6,967 | **68.9 %** | 36.2 s |
| second | 6,955 | 84.1 % | 18.4 s |
| third | 6,623 | 81.7 % | 20.2 s |

- **Nearest, by people within two body heights:**
  - 0: 77.7 %
  - 1: 80.4 %
  - 2–3: 80.6 %
  - **4+: 51.4 %** (2,782 boxes)
- **Nearest UNKNOWN, by group (frames):**
  - **e colour outlier: 1,508 (25.1 s)**
  - g proxy: 184
  - d: 137
  - c: 180
  - f: 95
  - a: 41

  The same blocker as on DEV: shirts that read outside both kits (on the demo mostly the green kit, blur and
  light).

## 3. Candidates (DEV; only near-ball people UNKNOWN today with a box: 84 of the 663)

| candidate | answered | right | wrong | on labelled non-players | why the rest are not answered |
|---|---|---|---|---|---|
| (a) event-local kit vote, clean frames, cut at overlap | **0** | 0 | 0 | 0 | median outside the kit 46, no vote 23, too few votes 15 |
| (b) (a) + partial evidence of overlapped frames | **8** | 8 | **0** | **0** | median outside the kit 57, too few votes 16, no vote 3 |
| (c) kit from the SAM 2 outline (near-ball boxes only) | **15** | 15 | **0** | **0** | median outside the kit 50, too few votes 17, no vote 2 |

- **(a) answers nothing.** People near the ball are overlapped on almost every frame of the window, so the cut at
  the clean limit leaves too few frames.
- **(b) and (c) agree.** Every (b) answer is also a (c) answer, with the same team: 8 of 8, 0 disagree.
- **Where the answers fall:**
  - by group: (c) 8 d, 4 a, 2 c, 1 b; (b) 2 d, 4 a, 1 c, 1 b;
  - by clip: FRESH_02 2, FRESH_07 8 (b 5), FRESH_08 5 (b 1), FRESH_05 0;
  - by rank: (c) nearest 5, second 6, third 4.
- **What neither touches:** the colour outliers (e), which are the big group.
  - Near the ball, both readings put those shirts outside both kits ("median outside the kit").
  - The SAM 2 outline did not bring FRESH_02 / FRESH_05 player 4 inside their kit. This agrees with the 2026-12-15
    colour side test: the outline helped on DEV_G3 only.
- **Centres:** today's, refitted with the team layer's own fit. They reproduce every match's model block exactly
  (clusters, radii, separation) on DEV_G1, G2 and G3.
- **Contact sheets** of every new answer: `sheets/dev_new_answers_b.jpg` (8) and `sheets/dev_new_answers_c.jpg`
  (15). Each crop shows the box and the ball, captioned with the side label and RIGHT. Checked by eye: each box is
  on the labelled person.

**Coverage reached** (answered / people, the three ranks):

| | nearest | second | third |
|---|---|---|---|
| today | 164 / 221 (74.2 %) | 185 / 221 (83.7 %) | 194 / 220 (88.2 %) |
| with (b) | 167 (75.6 %) | 188 (85.1 %) | 196 (89.1 %) |
| with (c) | 169 (76.5 %) | 191 (86.4 %) | 198 (90.0 %) |

- **Nearest per clip with (b):** FRESH_02 32 / 65, FRESH_05 54 / 66, FRESH_07 57 / 63, FRESH_08 24 / 27.
- **With (c):** the same, except FRESH_08 26 / 27.

**Cost of (c):**
- 1,828 masks for 84 people, 166 GPU-seconds (0.091 GPU-s per mask, A10G), about US$0.05.
- **For 90 minutes** (estimate): at the demo's rate of UNKNOWN near-ball box-frames (4,487 in 3 minutes), one mask
  per sampled frame (every `team.sample_every_s`) gives about 45,000 masks, about 4,100 GPU-seconds, about US$1.25,
  about 1.1 h on 1 GPU.

## 4. Recommendation for Part B: build (b)

- **(b) adds no new answer type or model, and it is safe on DEV.** It uses today's readings (the clean reading,
  and the partial reading the team layer already makes) on the box followed by overlap alone. 8 right, 0 wrong,
  0 on non-players.
- **(c) gives 7 more right answers on DEV, but costs a GPU and a SAM 2 run per match.** Nathan's direction of
  2026-12-17 spends SAM 2 on the target only. Its extra yield is too small (7 units) to argue against that.
- **The honest size is small.** On the nearest person:
  - (b) moves 74.2 % to 75.6 % on DEV. 8 answers with 0 wrong bound the wrong rate only at about 31 % (95 %).
  - The real gap near the ball is the colour outliers (27 of 57 nearest UNKNOWN on DEV, 25 s on the demo) and "no
    box at all" (15). No candidate here answers them.
  - The colour outliers are a team-reading question (a cleaner kit read: a shape mask, or the not-a-player set).
  - "No box" is a detection / tracking question.

**An event whose next toucher is UNKNOWN must be left out of the stats.** With today's numbers, about one nearest
person in four near the ball is UNKNOWN on DEV, and about one in three on the demo.

# Part B: `team.near_ball_answers`, built and measured, **left OFF**

Rule, priors and bar: `docs/DECISIONS.md` 2026-12-17. The rule was committed in 662a23b before any code; the bar was
committed in 9d9c0ca.

**Versions:**
- config 2.48.0, rule OFF;
- `spana.teams` 1.15.0, and 1.16.0 after keeper-sides.

**Code:**
- `spana/teams/near_ball.py` (new).
- `classifier.match_centres`: the model fit moved into `_fit_model`, with no change in behaviour.
- `spana.cli teams --ball-path`.
- The validator for `near_ball`.
- keeper-sides drops near-ball answers on a slot's track.

**The one run:** `run_partb.sh`, then `compare_partb.py`, giving `partb_compare.json`.
- Inputs: the adopted tracks, and DEV ball paths made with today's config from the current `spana.ball` 1.5.0
  documents (`~/spana-near-ball/dev_paths`; SEEN frames F02 114 / 391, F05 737 / 781, F07 303 / 391, F08 60 / 391).
- Outputs: `~/spana-near-ball/partb/<off|on>`.

## The bar

| point | result |
|---|---|
| 0 wrong team and role answers on the DEV team labels | segments **0 / 0** (identical off / on); near-ball answers on labelled frames **5 right, 0 wrong**, 2 on boxes with no clear label |
| 0 team answers on labelled non-players | **0** |
| none on a keeper slot's track (demo half) | **0** after keeper-sides (61 of 1,418 dropped, logged as changes) |
| no answer decided today changes | **met**: DEV and demo-half segments identical off / on |
| fitted centres identical | **met**: model blocks identical (the same fit, `_fit_model`) |
| keeper slots, keeper sides, target records identical | **met**: demo keeper_slots block identical; DEV target records identical apart from the documents' hashes (the config hash is in their provenance) |
| near-ball coverage per DEV clip, before → after | FRESH_07 nearest 55 → **57** / 63, second 54 → **57**; FRESH_02, 05 and 08 unchanged |
| whole-picture coverage, for reference | unchanged: FRESH_02 0.916, FRESH_05 0.868, FRESH_07 0.868, FRESH_08 0.712. Near-ball answers on labelled frames: F05 1, F07 6 |

**By the letter, the bar is met. The rule is still left OFF**, because of what the demo shows:

- **DEV sample:** 50 near-ball answers on DEV (DEV_G1 4, G2 6, G3 40); only 7 fall on labelled frames and 5 can be
  judged. 5 right and 0 wrong bounds nothing (95 % upper bound about 45 %).
- **Demo (looking only)** (`sheets/demo_near_ball_tracks.jpg`: one crop per answered track, the box outlined; TEAM_A
  = yellow, TEAM_B = green on this match):
  - 1,357 near-ball answers on 56 tracks after keeper-sides.
  - The nearest person's coverage would go from 68.9 % to 80.2 % (UNKNOWN 36.2 s → 23.0 s).
  - **By eye, at least 5 of the 56 tracks carry wrong answers:**
    - T000729 (15 frames), T000743 (29) and T000192 (10) are green-kit players answered TEAM_A.
    - T000678 (3) is a green player with a yellow one behind him, answered TEAM_A.
    - T000722 is answered TEAM_B on most frames but TEAM_A at frame 9752, where a yellow player passes in front.

    Checked on three frames each (start, middle, end of their answers).
  - **Cause:** the wrong ones sit just inside the kit limit (distance 0.40–0.44 against `outlier_distance` 0.45) on
    dark, floodlit or blurred frames. One is a partial reading while another player crosses the box.
- **Decision:** a wrong team is worse than no answer (DIRECTION 2026-12-17), so I do not switch on a rule seen to
  give wrong answers. `team.near_ball_answers` stays **false**. It is Nathan's call whether to keep it off, re-run it
  with a stricter stated prior on new numbers, or measure it on labelled near-ball frames of more footage. No prior
  was changed after seeing these numbers.

**What stays UNKNOWN near the ball, and why** (today, DEV, nearest person):
- 27 of 57 are colour outliers (two players' shirts read outside both kits);
- 15 have no box at all;
- 3 are a box holding two people;
- the rest are short or uncertain runs.

"At all times" is not reachable with today's readings: about one nearest person in four on DEV, and one in three on
the demo, has no team. **An event whose next toucher is UNKNOWN must be left out of the stats.**

## Tests

`tests/test_team_near_ball.py` (9) covers:
- the rule answers an UNKNOWN box near the ball, per frame, and nothing else changes; OFF gives nothing;
- only UNKNOWN boxes of tracks without a role are tried;
- the box is followed by overlap alone, and two overlapping boxes end the chain;
- a vote for the other team cuts the window;
- a median outside the kit is not answered;
- the validator refuses an answer that replaces a segment answer, is a role, comes twice, appears with the rule off,
  or is not the track's box;
- keeper-sides drops them on a slot's track and writes 1.16.0;
- they are not keeper-side context;
- the config fails closed.

**Mutation checks**, run with no bytecode cache: removing each of these guards makes its test fail:
- the other-team cut;
- the median-outside test;
- the role guard;
- the "exactly one box" link;
- the validator's "replaces a segment" check;
- keeper-sides' drop;
- the OFF switch.

**Other test changes:** the team tests' version pins moved to 1.15.0 / 1.16.0, and their synthetic documents carry
`near_ball`. The measurement configs in `records/` moved to 2.48.0 with the rule off.
