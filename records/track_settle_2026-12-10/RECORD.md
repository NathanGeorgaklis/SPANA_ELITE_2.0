# Tracker uncertainty: diagnosis and the settle rule, 2026-12-10

Branch `tracking/identity-uncertainty` (based on `team/roles-and-unknown-coverage`). Decision row and pass bar:
`docs/DECISIONS.md` 2026-12-10, committed (fddb8b9) before any code or config change. Versions: config 2.33.0,
`spana.tracks` 2.4.0. `tracking.settle_uncertain` was built OFF; Nathan turned it ON by default on 2026-12-10 after the DEV result
(rule-off copy: `settle_off.config.yaml`).

## 1. Diagnosis (stored tracks, nothing changed)

Uncertain share of confirmed observed track-frames: DEV FRESH_02 0.217, FRESH_05 0.000, FRESH_07 0.155,
FRESH_08 0.386 (pooled 3,995 / 22,752 = 0.176); demo segment (3 min of DEV Game 2, looking only) 48,032 / 92,323
= 0.520.

| episodes by first rule | DEV episodes / frames | demo episodes / frames |
|---|---|---|
| AMBIGUOUS_SPAWN (born naming >= 2 hidden players) | 83 / 2,607 (65 %) | 287 / 37,112 (77 %) |
| CROSSING | 7 / 357 | 30 / 5,422 |
| CONTESTED_MATCH | 13 / 402 | 21 / 2,869 |
| rival's side of another track's trigger | 23 / 629 | 52 / 2,629 |

- **Episodes almost never clear.** DEV: 112 of 126 last until the track or clip ends (14 cleared by colour).
  Demo: 362 of 390 (28 cleared). Colour cannot separate same-kit rivals, and re-ID v2 cannot either
  (DECISIONS 2026-11-20 / 22), so "uncertain" is in practice permanent.
- **The uncertainty is mostly not about a swap.** Against the DEV identity labels: of 54 labelled AMBIGUOUS_SPAWN
  episodes, 51 hold one player throughout (2,234 frames) and 3 change player, each time in a crowd with another
  box over the track (overlap IoU 0.42 - 0.62 at the change). Of the labelled CROSSING / CONTESTED episodes, 13
  keep their player and 2 change.
- So two different questions share one flag: "which earlier track is this?" (a link question, already carried by
  `possible_predecessors`) and "is this track one player?" (the integrity question every consumer needs).

## 2. The rule (`tracking.settle_uncertain`, `settle_s` 1.0, `settle_max_overlap_iou` 0.0)

An IDENTITY_UNCERTAIN track with rivals that is observed, uncontested, named by no new uncertainty trigger, and
overlapped by no other live track's box (observed or predicted), continuously for `settle_s`, is one player
from then on. It never says the track is who it was before:
- a track that was never CERTAIN (born uncertain) becomes CERTAIN in place, `resolved_by: SETTLED`; its
  `possible_predecessors` still say who it may have been;
- a track with a CERTAIN past ends (`IDENTITY_SETTLED`) and a new confirmed, CERTAIN track continues on the same
  box, naming the old track and its rivals as `possible_predecessors`. No track id joins the two sides of a
  possible swap, so "no identity switching on uncertainty" holds for every consumer without changes there.
An appearance doubt without a rival is not settled. Both values are stated priors. DISCLOSED: an offline
simulation on the stored DEV tracks over settle 0.5 / 1 / 2 s x overlap 0 / 0.1 / 0.2 / 0.3 was seen before the
values were stated (0 mixed-player runs in every cell); the most conservative overlap was chosen. The first run
with the rule on stopped at FRESH_08 on the validator (a split track starts confirmed); the validator was
extended, no value changed, and the full run was repeated once more after a defensive code change with identical
frames and scores.

## 3. DEV result (`run_dev.sh`; rule off = `config/default.yaml`, rule on = `settle_on.config.yaml`)

| | off | on |
|---|---|---|
| identity transfers / silent (unflagged) | 7 / 0 | 7 / **0** |
| wrong-player frames, unaided / simulated reviewer | 0 / 0 | **0 / 0** |
| tracks whose CERTAIN labelled frames hold two players | 0 | **0** |
| wrong team / wrong role answers | 0 / 0 | **0 / 0** |
| uncertain share (pooled) | 3,995 / 22,752 = 0.176 | 3,146 / 22,749 = 0.138 |
| ... FRESH_02 / 05 / 07 / 08 | 0.217 / 0 / 0.155 / 0.386 | 0.200 / 0 / 0.118 / 0.269 |
| fragments / ID switches | 101 / 103 | 104 / 106 |
| splits (IDENTITY_SETTLED) | 0 | 2 (both FRESH_08) |
| target correct frames, unaided / reviewer | 1,753 / 2,346 | 1,753 / 2,348 |
| target ABSTAIN -> LOST (unaided) | 513 / 1,107 | 412 / 1,208 |
| team coverage FRESH_02 / 05 / 07 / 08 | 0.725 / 0.841 / 0.687 / 0.372 | 0.733 / 0.841 / 0.732 / 0.505 |
| team answers (pooled) | 2,108 | 2,260 |

**Pass bar MET** (a) to (d). Honest size of the gain: the uncertain share falls by about a fifth on DEV, team
coverage rises on the two crowded clips, and the target layer is unchanged (a followed track that was
uncertain stays tainted or ends; the user must tap again, which the reviewer simulation does not do more often).

## Demo look (not a measurement, nothing fitted on it)

Rule on, same detections: uncertain share 0.520 -> 0.359; tracks 777 -> 799 (10 splits). Team layer on the new
tracks: observed track-frames with a team or role answer 34.5 % -> 48.6 % (TEAM_A 13,457 -> 21,713, TEAM_B
15,668 -> 20,061), no segment 53.8 % -> 38.2 %. The first goalkeeper answer appears: T000608 (frames
8405 - 9116, the purple keeper after the crowd) is GK_A, 15 of 15 position votes, correct by eye. The target
answer for the same tap is unchanged (TARGET 3,585 / ABSTAIN 129 / LOST 2,691): the keeper's track still ends in
the crowd at about frame 7990, and the follower does not move to another track on its own.

## 4. What remains (not built)

1. 36 % of demo track-frames are still uncertain: tracks that never stand alone for a second (crowds). A looser
   overlap bound recovers more in the offline simulation (overlap 0.2: about 45 % of uncertain frames instead of
   28 %, still 0 mixed-player runs on DEV), but DEV holds only 5 real mid-episode player changes, so that is a
   decision for Nathan, not a tuning step.
2. The root cause upstream is the number of ambiguous spawns: tracks break in crowds (motion-gate refusals,
   merged boxes) and are reborn next to several hidden players (demo: 287 such births in 3 minutes).
3. The target layer could offer the settled track that names the lost player as a possible predecessor
   (a suggestion for the user to confirm). Separate target task.

## Tests

`tests/test_track_settle.py` (8): off by default; split after standing alone, never earlier than `settle_s`;
an overlapping neighbour blocks it; a new trigger restarts the run; born-uncertain clears in place as SETTLED
with predecessors kept; documents validate only as 2.4.0; a confirmed start needs a settled split.
