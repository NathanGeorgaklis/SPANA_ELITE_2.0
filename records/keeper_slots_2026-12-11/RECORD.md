# Keeper slots, Part B: the rule and its one scoring run (2026-12-11 / 13)

Branch `identity/keeper-slots`. Rule: `spana/identity/keepers.py`, document `spana.keepers` 1.0.0, config section
`keepers` (2.39.0), **`keepers.enabled: false`**. Pass bar and priors: DECISIONS 2026-12-11 (commit ac94dcf), before
any code. Labels: `data/labels/DEV_G2_H1/keepers_v1` (f4424d1), `data/labels/DEV_G3_H1/keepers_v1` (d34fe62, frozen
before the Game 3 result was opened). Run: `run_half.sh`, config `run.config.yaml`; score: `score.py`.
Outputs: `G{1,2,3}_H1.keepers.json`, `G2.score.json`, `G3.score.json`. No EVAL data.

## Result: pass bar NOT met. The rule stays off.

| half | status | wrong frames | what the slots hold |
|---|---|---|---|
| DEV Game 2 half 1 (seen in Part A) | ESTABLISHED | **338** (2 tracks of an outfield player at the post, in K2's slot) | K1: 58 of his 63 labelled tracks, 23,580 frames HELD, 0 wrong. K2: 70 of 73, 28,969 frames HELD + the 338 wrong |
| DEV Game 3 half 1 (unseen) | UNKNOWN, `SLOTS_NOT_DISTINCT` | 0 | nothing: the two keepers' re-ID centres are at least 0.6 alike, so no slot is established |
| DEV Game 1 half 1 (no labels possible) | UNKNOWN, `THIRD_GROUP_TOO_LARGE` | 0 | nothing, as expected on that footage |

Bar (1), 0 wrong frames on Game 2 and Game 3: FAILED on Game 2 (338 frames = 5.6 s of 494 s held in that slot).
Bar (2), slots never the same track / two tracks in a frame: held (validator). Bar (3), Game 1: held (no slot).
Bar (4), existing artifacts: untouched, the rule writes its own document only; full suite 1,045 passed, 14 skipped.
Bar (5), before / after on Game 2: team layer today answers GK on 1,513 frames of K1's tracks and 5,050 of K2's;
the slots hold 23,580 and 28,969. Held runs 69 and 83; the longest not-held stretch inside a piece is a whole piece
(180 s, camera at the other end).

## What it shows

- Game 2: the bystander behind the goal (15 tracks) was kept out by similarity. 6 true keeper tracks were left out
  as `OVERLAPS_SLOT_TRACK` (a second box on the keeper while his slot track is there) and 1 below the similarity.
  The 2 wrong tracks are an outfield player standing at the post whom the detector calls goalkeeper and whose
  re-ID embedding is close to the keeper next to him.
- Game 3: the detector's goalkeeper class is clean (132 of 149 goalkeeper-class tracks are a keeper) and the greedy
  groups are the two keepers (89 and 65 tracks), but the pinned re-ID model puts the two keepers' centres within
  0.6 of each other. The rule refuses, correctly by its own terms. It is a failure of coverage, not of safety.
- Game 1: goalkeeper class unreliable at 45 px; nothing established.

So one re-ID threshold cannot serve both matches: at 0.6 Game 2's keepers separate and Game 3's do not. Not tuned.

## Not done

Task 2 (`team/keeper-side-from-slot`) and the demo re-render depend on established slots and were not started.
