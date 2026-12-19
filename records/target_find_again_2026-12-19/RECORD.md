# Find the target again with the per-match appearance head, 2026-12-19

Layer: target identity. Branch `identity/target-find-again-match-head` from `identity/appearance-same-kit` (c782caa).
Switch `target.find_again`, **built, default OFF: the DEV bar holds, the BROADCAST_LOOK bar does not.**

## What was built

`spana/identity/find_again.py` (the module docstring is the rule), config 2.52.0, spana.target 2.14.0.

After a loss, the rest of the unbroken shot is searched up to his next TARGET answer:

- **Clean crops only, on both sides.** His side: the last 20 clean crops of his own TARGET answers before the loss.
  A track's side: its first 20 clean crops in the search window. Crops at least 0.2 s apart; each side split
  alternately into two separate crop sets; at least 3 crops per set.
- **Ruled out before comparing:** tracks seen beside a TARGET answer of his as a separate box (`SEEN_WITH_TARGET`),
  the other team and referee roles by the teams document (`OTHER_TEAM`, `REFEREE`), tracks another identity holds
  (`HELD`: a keeper slot that is not his, other followed players).
- **Accepted:** one winner, best on both crop sets and ahead of every other candidate by the pinned margin 0.284 on
  each. Anything else is no answer.
- **Answer:** TARGET `FIND_AGAIN` from where that track starts while its identity is CERTAIN. Only frames that had
  no TARGET answer are answered; with the finds taken out, the document is today's, frame for frame.
- **Keep checking:** every 6 further clean crops of the found track are compared again; when they no longer lead by
  the margin the answer ends at the last crop that did (`DROPPED`).
- **Camera cut:** the frames after a CUT / UNKNOWN camera frame are searched the same way, logged with
  `across_cut`, and answered only with `target.find_again_across_cut` (default false).

Three guards were added while building, each from a DEV case (decided here, DECISIONS 2026-12-19):

1. **A box on top of his own is not a second person** (`find_again_separate_max_iou` 0.3). A track born as a
   duplicate box on him was ruled out as "seen with him"; it is his next track (FRESH_02 player 14, 36 labelled
   frames, one shared frame at overlap 0.59).
2. **Beside his still-observed old track, only tracks the tracker links to it** (`OLD_TRACK_SEEN`). While the track
   he was followed on is still observed (uncertain), a new track beside it with no predecessor / rival link to it
   is not him. Without this guard DEV has one wrong find (FRESH_08 player 19: a team-mate, 0.41 / 0.31 against
   nothing else in view).
3. **A lone candidate is not accepted.** After ruling out, one candidate left has nobody to be clear of; the
   margin is not an absolute level. This costs one right DEV find (FRESH_05 player 5, 15 labelled frames).

New commands: `spana.cli head-crops`, `spana.cli find-again`, `spana.cli target --finds`; stage for many players
`tools/target_find_again.py`; `tools/target_score.py --finds`.

## DEV (four labelled clips, 72 followed players, 3,449 labelled frames)

`run_dev.sh` (heads of `records/reid_match_head_2026-12-19`), numbers in `dev_compare.json`,
`dev_margin_sweep.json`.

| | today | find again |
|---|---|---|
| correct | 2,366 | **2,430** |
| wrong | 0 | **0** |
| unverified | 30 | 30 |
| right today, no longer right | | 0 |
| outfield correct / wrong | 2,296 / 0 | 2,360 / 0 |
| goalkeeper correct / wrong | 70 / 0 | 70 / 0 |
| seconds followed (of 862.4) | 479.0 | 491.6 |

Three finds, all outfield, all right on every labelled frame (36 + 13 + 15), none dropped. No goalkeeper find: of the
two DEV goalkeepers' three searches, two have no candidate with clean crops and one has a lone candidate (refused).
Tracks and teams documents hash the same before and after.

83 searches: FOUND 3, NO_CANDIDATE 47, NO_REFERENCE 15, NOT_CLEAR 9, SETS_DISAGREE 5, LONE_CANDIDATE 4.
Ruled out: seen with him 354, other team 56, old track seen 13, referee 6.

**Why not more.** The margin cannot be lowered: at 0.20 DEV gives 2,470 correct and **11 wrong** (6 finds), at
0.15 and 0.10 2,477 and 11 wrong, at 0.05 2,477 and 20 wrong. The first wrong find enters between 0.284 and 0.20.

## BROADCAST_LOOK (one run, nothing changed after it)

`run_broadcast.sh`, local, numbers only in `broadcast_numbers.json`. Head: the one fitted in
`records/reid_match_head_2026-12-19`. Today's documents were only read; tracks, teams, keepers and today's target
documents hash the same before and after.

| piece | TARGET today | with find again | search of the long loss |
|---|---|---|---|
| P1 goalmouth (32.0 s) | 6.2 s | 6.2 s | 15 candidates left of 44 (29 ruled out); best 0.761 / 0.800, next 0.756 / 0.792: NOT_CLEAR |
| P2 free kick (83.6 s) | 5.6 s | 5.6 s | 49 of 109 left; best 0.670 / 0.654, next 0.624 / 0.557: NOT_CLEAR |
| P3 corner (22.9 s) | 3.6 s | 3.6 s | no candidate inside the shot (it breaks 11 frames after the loss); after the break 23 candidates, best 0.732 / 0.699, next 0.532 / 0.528: NOT_CLEAR |
| P4 broadcast (140.3 s) | 18.4 s | 18.4 s | after the cut, 87 of 145 left; best 0.758 / 0.755, next 0.704 / 0.574: NOT_CLEAR |
| **all** (278.8 s) | **33.8 s** | **33.8 s** | no find |

**Bar: none marked wrong, TARGET time well above 33.8 s. NOT MET:** there is no new TARGET stretch, so nothing can
be wrong and nothing was gained. The switch stays OFF.

Review page (yes / no, outside the repository: `~/spana-find-again/review/page/index.html`, built by
`review_build.py`, counts and scores in `review_summary.json`): 0 new-stretch items; 9 "is this him?" items, the
head's top three later tracks after ruling out for P1 (T000871, T000845, T000916), P2 (T000251, T000077, T000352)
and P3 (after the break: T000151, T000183, T000106). Export gives `find_again_review_<id>.json`.

Time on this Mac: head crops of the four pieces 579 s for 278.8 s of footage (every clean crop of every frame,
117,363 crops, about 200 a second); the search itself under 5 s a piece.

## Demo (DEV, looking only)

`run_demo.sh`: head fitted on the demo piece itself (197 tracks). Goalkeeper followed 59.2 s of 106.8 s before and
after: no find. Search after the loss at frame 7979: 36 candidates left, best T000674 0.581 / 0.607, next T000613
0.565 / 0.586, third 0.085 / 0.098: NOT_CLEAR. T000613 and T000674 are both his own later tracks
(`records/target_carry_2026-12-17`: he returns on them, the keeper slot holds them). Render:
`runs/ball_demo/demo_find_again_2026-12-19.mp4` (small copy `demo_find_again_small_2026-12-19.mp4`), identical
answers to the 12-17 render. The four pieces: `runs/broadcast_look/P{1..4}_*.target.find_again.mp4` (git-ignored).

## What still loses him

1. **His own next tracks compete with each other.** After a loss he usually comes back as two or more tracks one
   after the other. Each is compared with all the others, so his second track is the runner-up of his first and
   neither is clear. Measured: the demo (0.58 and 0.56 for his two tracks, 0.09 for the best other person) and three
   DEV players. P1's top two (0.761, 0.756, third 0.36) have the same shape; the review page will say if both are
   him. A rule that lets tracks never seen in one frame together stand as one player is the next step; it was not
   built after the broadcast run (no changes after it).
2. **No clean crop to search with.** 47 of 83 DEV searches have no candidate and 15 no reference: he is in a crowd,
   or his later track never has 6 clean crops. Appearance on clean crops cannot reach these.
3. **Look-alikes inside the margin on broadcast.** P2 and P4: the best later track leads the next by 0.05 to 0.18,
   under the 0.284 that DEV needs for 0 wrong.
4. **The shot breaks.** P3 and P4 lose him at a camera cut or a fast camera move; across it the head is tried and
   reported, not answered (the head did not carry across the one cut tested in the head record).

## Tests

26 targeted (`tests/test_find_again.py`: each guard, the switch, the document and its validator), adjacent target /
re-ID / config tests, adjacent 418 passed / 3 skipped; full suite once: 1,266 passed, 14 skipped.

## Files

`find_again_on.config.yaml` (the default with the switch on), `run_dev.sh`, `compare.py`, `dev_compare.json`,
`dev_margin_sweep.json`, `run_broadcast.sh`, `broadcast_numbers.py`, `broadcast_numbers.json`,
`broadcast_timing.txt`, `review_build.py`, `review_page.html`, `review_summary.json`, `run_demo.sh`.
