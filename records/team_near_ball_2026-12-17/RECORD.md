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
