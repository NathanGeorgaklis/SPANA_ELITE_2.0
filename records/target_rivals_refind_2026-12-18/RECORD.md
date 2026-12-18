# Target: false rivals, re-find in the picture, carry checked on every frame, 2026-12-18

Branch `identity/target-rivals-refind-carry` (owner layer: target identity), from
`identity/target-carry-through-uncertain` 238fd80. Tracks, team and keeper documents are read only.

**State: STOPPED after Step 1, before the pass bar and before any code or config change.** Step 1a met the task's own
stop rule (untracked overlapping boxes are sometimes a real other person), and Step 1b shows that Switch 2 has almost
nothing to be measured on in DEV. Both are for Nathan to decide.

## Step 1: diagnosis (no code or config change)

"Today" = `config/default.yaml` at 238fd80: bridge ON, re-find after exit ON, carry OFF (2,366 of 3,449 correct, 0
wrong).

Inputs:
- the adopted DEV tracks `~/spana-settle-fix/ov0.2_s0.5`, the DEV re-ID embeddings `~/spana-target-carry/emb`;
- today's stage, replayed from the stored SAM 2 results (`~/spana-target-crowds/partA`, `partB`,
  `~/spana-target-carry/stage_reacquire`): every job was found in the cache, nothing was run for a to c;
- today's unaided target documents `~/spana-target-carry/score/C/docs` (72 players);
- the frozen DEV labels and Nathan's side labels (`teams_v1/sides.json`: 66 outfield, 2 goalkeepers, 5 referees
  among the labelled ids).

Scripts: `diagnose.py` (a to c) gives `diagnosis_dev.json`; `carry_diag_modal.py` and `carry_diag.py` (d) give
`carry_diag.json`. Sheet: `sheets/untracked_overlapping_rivals.jpg`.

**A number in the task that does not match:** today's stage has **51** abstains on DEV (81 gaps tried, 30 bridged),
not 48. The 48 belongs to the stage before the re-find was switched on (33 bridges); with the re-find on, some
players are TARGET again later and open new gaps. All counts below are on the 51.

### a) Rivals

360 rivals were prompted over the 81 gaps: 243 at S, 117 at E (the 39 gaps where the bridge landed).

How the label classes are read (frame not labelled: labels interpolated between the two neighbouring labelled
frames). cov(q) = share of player q's labelled box inside the rival box.
- DUPLICATE: holds him (cov >= 0.5), nobody else.
- MERGED: holds him and another labelled person.
- OTHER PERSON: holds another labelled person, not him.
- PART OF HIM / PART OF OTHER: holds nobody, but at least half of the rival box lies inside that person's box.
- NO LABEL: none of these. HE IS NOT LABELLED: he has no label there and the box holds no labelled person.

| prompted rival | all | duplicate | merged | part of him | other person | part of other | no label | he is not labelled |
|---|---|---|---|---|---|---|---|---|
| S, untracked, overlaps him (IoU >= 0.30) | **7** | 1 | 1 | 2 | **2** | 0 | 0 | 1 |
| S, untracked, no overlap | 22 | 0 | 0 | 1 | 5 | 6 | 9 | 1 |
| S, tracked, overlaps him | **23** | 1 | 13 | 0 | 8 | 1 | 0 | 0 |
| S, tracked, no overlap | 191 | 0 | 7 | 1 | 173 | 5 | 2 | 3 |
| E, untracked, overlaps him | **2** | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| E, untracked, no overlap | 11 | 0 | 0 | 0 | 4 | 0 | 7 | 0 |
| E, tracked, overlaps him | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| E, tracked, no overlap | 103 | 1 | 1 | 0 | 98 | 2 | 1 | 0 |

So 42 of the 360 prompted rivals are detections no track holds (29 at S, 13 at E), and **9** of those overlap the
target's own box (7 at S, 2 at E). These 9 are the boxes Switch 1 would stop prompting. One by one
(`sheets/untracked_overlapping_rivals.jpg`: red = the rival box, green = his label, blue = other labels):

| clip, player | frame | IoU with his box | by the labels | by eye on the sheet | today's result for the gap |
|---|---|---|---|---|---|
| F02 13 | S 245 | 0.52 | **OTHER PERSON** (player 12, who also has a box of his own) | a second player crossing him | CONFIDENT (bridged, right) |
| F02 15 | S 174 | 0.47 | part of him | his upper body | CONFIDENT (bridged, right) |
| F02 9 | S 256 | 0.32 | part of him | a head-and-shoulders box in a group of three | NO_LANDING |
| F05 8 | S 470 | 0.43 | he is not labelled there | a sliver of himself at the picture edge | BACKWARD_NOT_CLEAR |
| F05 8 | E 518 | 0.44 | he is not labelled there | **another player** (7) cut by the picture edge | (same gap) |
| F05 10 | E 518 | 0.44 | he is not labelled there | **another player** (7) cut by the picture edge | BACKWARD_NOT_CLEAR |
| F07 5 | S 280 | 0.56 | duplicate of him | a second box on him | NO_LANDING |
| F07 7 | S 280 | 0.32 | **OTHER PERSON** (player 5, who also has a box of his own) | the same box as the row above: player 5, standing against him | NO_LANDING |
| F08 19 | S 251 | 0.55 | merged (him and player 18) | one box over two players | NO_LANDING |

**Answer to the task's question: yes, an untracked overlapping box is sometimes a real other person.** By the labels
2 of the 9 (F02 player 13, F07 player 7); by eye 2 more (the edge box at F05 frame 518, prompted for two players).
Only 4 of the 9 are a duplicate, a part or a merged box over the target. In both labelled cases the other person
also has a second detection of his own, so he may still be prompted through that box, but that is not guaranteed
by the rule as written. **This is the stop rule of Switch 1: nothing is built.**

**How many of today's abstains have such a box: 6 of 51** (NO_LANDING 4 of 18, BACKWARD_NOT_CLEAR 2 of 9), all
outfield players; plus 2 gaps that are bridged today anyway. The 12-17 record's "5 NO_LANDING and 7 of 9
BACKWARD_NOT_CLEAR look like this" does not hold under the stated definition: there, most overlapping rivals are
**tracked** boxes (23 at S: 13 of them one box over him and a neighbour, 8 a real other person). 11 more abstains
(BACKWARD_NOT_CLEAR 6, OUT_OF_PICTURE 3, NO_LANDING 2) have only a tracked overlapping rival, which Switch 1 leaves a
rival by design.

So Switch 1 as written can touch at most 6 of the 51 abstains, and in 2 of those 6 (F07 player 7, F05 player 10) plus
F05 player 8's E box, the box it would drop is a real other person.

### b) Tracks that end while the player stays in the picture

| DEV, today's 72 target documents | all | outfield | goalkeeper | referee |
|---|---|---|---|---|
| ends of a followed track | 52 | | | |
| of those LEFT_FRAME | 29 | | | |
| not LEFT_FRAME, not a cut (LOST_EXPIRED 16, IDENTITY_SETTLED 5, UNCONFIRMED_MISSED 2) | 23 | 22 | **0** | 1 |
| of those, he is still labelled when the track ends | 23 | 22 | 0 | 1 |
| of those, TARGET again today (a SAM 2 bridge) | 4 | 4 | 0 | 0 |
| of those, **a re-ID re-entry offer is made** | **1** | 1 | 0 | 0 |
| offers right / wrong / undecided by the labels | 1 / 0 / 0 | 1 / 0 / 0 | – | – |

- The one offer: F02 player 8, T000036 to T000048, gap 0.77 s (the "< 1 s" bin; none in 1–3 s or 3–10 s), right.
- Why the other 22 get no offer (the re-ID rule's last decision): the best candidate is below the similarity floor
  0.65 (13), no decision logged (5: the loss was closed or never searched), the margin (3), no signature (1).
- Neither DEV goalkeeper has such an end.

### c) The second piece, for that one offer

| piece | available | agrees | would have agreed with a wrong offer |
|---|---|---|---|
| margin 0.10 over the next candidate (already part of the rule) | 1 of 1 | 1 | no wrong offer exists |
| position | 1 of 1 | **0**: his own candidate is well within reach (0.23 box heights of 1.88), but 7 other tracks born in the gap are within reach too | no wrong offer exists |
| role slot | **0 of 1** | – | – |
| ball | 0 of 1 (not seen on those frames) | – | – |

- **The role slot cannot be measured on DEV at all.** No keeper-slot document exists for the four DEV clips (a slot
  needs 60 s of evidence over a half; the clips are 13 s), and the 2 DEV goalkeepers have no in-picture expiry
  anyway.
- **Position, as specified, does not fire on the one DEV case** because of "no other track born in the gap within
  the same reach": in a crowd, new short tracks are born around him all the time.

So on DEV, Switch 2 would make **0 automatic answers**: its bar ("correct above 2,366") cannot be met by it, and
there is no DEV frame on which either piece could be shown right or wrong. If it reached the demo goalkeeper, it
would be through the role slot alone, on evidence from the demo only.

### d) The carry, forward against backward on every frame

The backward pass of each of the 31 DEV carries was run again from the carry's last frame, in the same crop with the
same checkpoint, and read on every carried grid frame (`carry_diag_modal.py`, `carry_diag.py`, `carry_diag.json`).
The backward answer at S was reproduced for 31 of 31.

| | grid frames | labelled frames |
|---|---|---|
| forward and backward on the same single box | 1,122 | 189 (178 correct, 1 wrong, 10 not checkable) |
| backward not clear (no single box) | 8 | 3 (all not checkable) |
| forward and backward on different boxes | 0 | 0 |

- On no carried frame do the two outlines sit on different boxes. The only disagreement is "backward not clear",
  on 8 grid frames in 6 carries.
- FRESH_07's wrong frame (player 14, frame 66) is NOT one of them: forward and backward sit on the same box there
  (backward 0.35 on it, next box 0.24). That carry's first unclear frame is 170, long after.
- Cutting each carry at its first unclear frame keeps 165 correct, 1 wrong and 6 not checkable labelled frames, and
  cuts 13 correct and 7 not checkable ones.
- So the per-frame check of Switch 3, as written, leaves the 1 wrong frame in and would miss the 0-wrong bar.
- GPU time of this run: 237 s over 31 jobs, 0 errors.

## Questions for Nathan (nothing is built until answered)

1. Switch 1. Untracked boxes that overlap the target are sometimes a real other person (2 of 9 by labels, 2 more
   by eye). The stop rule is met. The switch also reaches at most 6 of 51 abstains; most overlapping rivals are
   boxes a track holds (24). Build it as written, drop it, or change the rule?
2. Baseline. Today's stage has 51 abstains, not 48 (48 was the stage before re-find after exit). Use 51?
3. Switch 2. DEV has 1 re-ID offer after an in-picture expiry, and position disagrees on it (7 other tracks born
   in the gap within reach). The switch would give 0 automatic answers on DEV. The role slot cannot be measured on
   DEV (no keeper-slot documents for 13 s clips) and DEV has 0 goalkeeper cases. Build it with no DEV evidence, or
   leave it out?
4. Switch 3. The per-frame check does not catch the swap-and-return frame; forward and backward agree on the wrong
   box. "Carry only fills what the bridge leaves" still fixes the 63 lost frames. Build Switch 3 knowing it will
   likely show 1 wrong frame and stay OFF, or stop here?

## Nathan's answers (2026-12-18)

"Go with your recommendations": use 51 as today's abstain count; Switch 1 not built; Switch 2 left out until DEV has
material with keeper slots; Switch 3 not built until a check catches FRESH_07 player 14 frame 66. Nothing was built.
The Modal volume `spana-target-rivals` is deleted.

## What is left, measured against the goal (the target followed, never wrong, no taps)

What DEV loses today, by size:

| what | how many | what this diagnosis says about it |
|---|---|---|
| Bridge abstains, OUT_OF_PICTURE | 24 gaps | he is truly gone; only a re-find can answer |
| Bridge abstains, NO_LANDING | 18 gaps | 4 have an untracked overlapping rival, 2 a tracked one, 12 neither |
| Bridge abstains, BACKWARD_NOT_CLEAR | 9 gaps | 2 untracked overlapping, 6 tracked overlapping, 1 neither |
| Tracks that expire with him in the picture, never TARGET again | 19 | 13 have no re-ID offer because similarity is below the floor; 1 offer in all |

- The rival problem is real but it is mostly track-held boxes merged with him (13 of 24), which is the crowd itself,
  not a stray detection. No rule about which detections to prompt removes that.
- The in-picture expiries are not waiting on a second piece: there is no first piece. The appearance match does not
  make an offer in a crowd.
- Would a pitch position (decided 2026-12-13, not built) have closed these? Not measured here, so not claimed. Where
  it could plausibly help: the 24 OUT_OF_PICTURE gaps and the 19 expiries, because "where on the pitch he was and
  how far he can have run" is independent of appearance and of the picture's edge. Where it would not help: a box
  shared by two people stays shared on the pitch too (most of NO_LANDING and BACKWARD_NOT_CLEAR).
- The swap-and-return needs a check that is independent of SAM 2 itself: forward and backward make the same mistake.
