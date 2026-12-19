# An appearance signal that tells same-kit team-mates apart: the per-match head (2026-12-19)

Branch `identity/appearance-same-kit` (from `tracking/keep-ids-through-camera-unknown` 83a2e19). Owner layer:
identity (re-ID). DEV only for building and measuring; no EVAL; BROADCAST_LOOK run once, local, after the settings
were fixed, nothing changed after it. No upload, no model download.

## What was built

1. **General features** (no football training): the pinned DINOv2 ViT-S/14 already used for keeper views
   (`models/dinov2_small.json`, Apache-2.0). Per player crop (bare box, 224 x 112): the patch tokens of hidden
   layer 7 of 12, averaged in 8 horizontal stripes (head to feet), each stripe L2-normalised.
2. **Learn the match** (`spana/identity/match_head.py`, no labels): from the match's own tracks,
   - crops of one clean track (observed, confirmed, CERTAIN, uncontested, not overlapping) = one player;
   - two tracks observed in the same frame = two players; any other pair of tracks is never called different.
   Fit: centre on the match, keep 256 principal directions, whiten what changes inside a track (closed form),
   then 5 small linear maps (5 seeds, 250 steps each) trained with a contrastive loss whose negatives are
   co-visible tracks only. The 5 maps are used side by side (score = mean of their cosines). Fail closed: fewer
   than 50 usable tracks gives no head.
3. **A re-ID option, default OFF** (`config/reid_match_head.yaml`, `enabled: false`; model record
   `models/spana_match_head_v1.json`): `spana.cli match-head` fits a match's head from its pieces;
   `spana.cli embed --match-head HEAD --head-config ...` writes an ordinary `spana.track_embeddings` document with
   it. Nothing in the tracker or the target follower reads it (the next task).

Training material on DEV: per clip, 9 minutes of the same half around it (three 180 s pieces already cut, detected
and tracked for the half-match runs, the clip inside the middle one; `manifest.json`, `clip_locations.json`),
sampled every 0.2 s: 12,841 to 25,283 clean crops, 630 to 722 usable tracks per match (`timing.json`).

## How it was measured

Exactly the rival tests of re-ID v2 (`tools/dev/appearance_cue_eval.py`: query crop of A, the latest reference of A
and of B at least 1 s earlier; 5,782 tests, 1,917 clean), the existing held-out rule (`tools/dev/reid_calibrate.py`,
`config/reid_calibration.yaml`: leave one clip out, exact one-sided 95 % bound <= 0.5 % wrong, clean subset floored
by the all-tests margin), and the same-look proxy of `records/reid_episode_resolution_2026-11-20` (pair's mean
torso-colour similarity >= 0.70). The harness reproduces re-ID v2's stored tables and its 62 of 427.
"Margin" below = the most conservative held-out margin (the value that is pinned, as 0.517 was for v2).
Recipe: `run_dev.sh`; numbers: `report.json` / `report.txt`.

**Seen again later** (`tools/dev/samekit_seen_again.py`, labelled re-entries as `tools/dev/reid_reentry_eval.py`): a
player's consecutive tracks A then B, gap >= 1 s, both with >= 3 clean crops; candidates = every track born within
10 s after A's last observation with >= 3 clean crops (8 to 20 per case); score = mean of A's last 5 clean crops
against the mean of the candidate's first 5. 14 cases on DEV (9 with a gap >= 3 s).

## Result on DEV (bar lines)

| | re-ID v2 | general features only | **per-match head** |
|---|---|---|---|
| pinned margin | 0.517 | 0.400 | **0.284** |
| **same-look clean tests right / wrong, of 427** | 62 / 0 | 31 / 0 | **167 / 0** |
| all rival tests: best of two | 0.915 | 0.932 | **0.961** |
| held out, all 5,782 tests: resolved / wrong / bound | 1,323 / 1 / 0.36 % PASS | 3,010 / 13 / 0.69 % FAIL | **4,209 / 10 / 0.40 % PASS** |
| held out, clean 1,917 (floored): resolved / wrong / bound | 644 / 0 / 0.46 % | 640 / 2 / 0.98 % | **1,517 / 1 / 0.31 %** |
| **seen again later: his track first, of 14** | 9 | 9 | **14** |
| ... gap >= 3 s, of 9 | 4 | 4 | **9** |
| ... worst (his score - best other) | -0.213 | -0.350 | **+0.058** |
| ... lost to another player by the margin | 0 | 0 | **0** |
| ... first AND clear by the margin | 0 | 2 | 5 |
| ... his own score / best other player, median | 0.588 / 0.509 | 0.511 / 0.400 | 0.534 / 0.224 |

Re-ID v2's "same player later" scores here are 0.38 to 0.84 against other players up to 0.76 (the problem as
stated); with the head the best other player never exceeds 0.375.

At each model's pinned margin, right / wrong (tests):

| | re-ID v2, all | re-ID v2, clean | head, all | head, clean |
|---|---|---|---|---|
| all rival tests | 1,215 / 0 (5,782) | 594 / 0 (1,917) | 3,909 / 6 (5,782) | 1,440 / 0 (1,917) |
| same kit by the team labels | 195 / 0 (2,205) | 92 / 0 (752) | 983 / 4 (2,205) | 380 / 0 (752) |
| nobody within 2 body heights | 28 / 0 (141) | 24 / 0 (90) | 96 / 0 (141) | 55 / 0 (90) |
| 1-2 others near | 578 / 0 (2,174) | 379 / 0 (1,049) | 1,549 / 2 (2,174) | 811 / 0 (1,049) |
| 3-5 others near | 476 / 0 (2,709) | 181 / 0 (733) | 1,723 / 4 (2,709) | 535 / 0 (733) |
| 6 or more near | 133 / 0 (758) | 10 / 0 (45) | 541 / 0 (758) | 39 / 0 (45) |
| outfield | 1,050 / 0 (5,363) | 522 / 0 (1,803) | 3,545 / 5 (5,363) | 1,336 / 0 (1,803) |
| goalkeeper (2 keepers on DEV) | 16 / 0 (102) | 16 / 0 (38) | 75 / 1 (102) | 30 / 0 (38) |

The head's 6 wrong answers at its margin are all on crops labelled occluded or overlapping another player (0 wrong
on the 1,440 clean ones). The tracker uses clean crops only as re-ID evidence; a mixed crop that mostly shows the
other player cannot be fixed by any appearance model. Held out per clip (margin, resolved, wrong): F05 0.235 / 49 /
0, F07 0.284 / 1,556 / 1, F02 0.255 / 963 / 1, F08 0.225 / 1,641 / 8 (the set-piece crowd).

**DEV bar: MET.** Same-look 167 of 427 against 62, 0 wrong. Seen again 14 of 14 (bar 8 of 10), never lost by the
margin.

## What did not work, and what the numbers depend on

- **General features alone do not meet the bar** (31 of 427, held-out bound 0.69 %, seen again 9 of 14). Which
  layer matters: the last layers (the usual choice) are worst; no held-out margin exists at all for the CLS token or
  the last layer without centring. Exploratory layer scan (stripes, centred per clip; same-look held out per clip):
  layer 5 94 / 0, layer 7 125 / 0, layer 8 123 / 1, layer 9 41 / 3, layer 11 15 / 2. A 448 x 224 input was no better.
- **One contrastive map is a lottery under the existing rule.** The rule's margin scan stops at the first confident
  mistake, and the few confident mistakes (all on mixed crops) move with the seed: single maps gave 14 to 180
  same-look tests right at the pinned margin (always 0 wrong). Five maps side by side: 144 and 158 on two disjoint
  seed sets (cached features), 167 through the product code. Longer training (1,000 to 2,000 steps) makes the
  mistakes on mixed crops more confident and the pinned margin higher.
- Closed-form whitening alone (no contrastive step): 75 to 91 of 427, seen again 12 to 13 of 14.
- Tried and dropped: recognising mixed crops from synthetic feature mixes (AUC 0.31 on real labelled crops), a
  per-match score unit (no gain), 64-d maps (80 to 91 of 427), a closed-form discriminant instead of training.
- F02's match footage is 1280 x 720 while its labelled clip is 1920 x 1080 (the only source of DEV G1 on this Mac).
- The larger DINOv2 was not downloaded (needs approval); not needed for the DEV bar.

## BROADCAST_LOOK: one run, nothing changed after it (`run_broadcast.sh`, `broadcast_numbers.json`)

One head fitted from the four approved pieces themselves, without labels (23,449 crops, 728 tracks; that is the
method, it learns the match it is run on; the head and all crops stay on this Mac). For each of the four long
losses: the target's last track against every track first seen during the gap that has clean crops. "Him" is only
what the stored review says (`review_key.json` + `answers_frozen.json`): the review asked whether he is in the
picture during each gap, not which box is his, so only the one candidate track he confirmed (P4 T001578) is known.

| piece | loss | later tracks with clean crops | top track: score, margin over the next | his later track first? |
|---|---|---|---|---|
| P1 | 25.9 s, crowd | 39 | 0.542, +0.237 | not answerable from the stored review |
| P2 | 78.0 s, crowd | 120 | 0.453, +0.047 | not answerable from the stored review |
| P3 | 19.0 s | 42 | not scorable: his track before the loss has no clean crop | not answerable |
| P4 | 121.8 s, after a camera cut | 222 | 0.632, +0.015 | **NO: T001578 scores 0.191, rank 34 of 222 (5 of 21 within 10 s)** |

**Answer: 0 of the 1 loss the stored review can answer; 3 cannot be answered without a new review.** In no piece
does the top track clear the margin 0.284, so the head would not have named anybody (0 wrong, 0 found). The P4
return is on a different camera after a cut: the head learns what changes inside a track, and no track crosses a
cut, so a change of view is exactly what it has not seen. P1's top track (+0.237, born 6.2 s after the loss) is the
one worth a look in the next review.

## Time and cost (this Mac: Apple M3, 8 cores, MPS)

| step | measured | per 90 minutes |
|---|---|---|
| fit the head: decode, sample every 0.2 s, features, fit (`spana.cli match-head`) | 142 s for 9 min of footage (fit itself 16 s) | about 1,300 s (22 min) |
| embed the track signatures with the head (`spana.cli embed --match-head`) | 57 s for a 180 s piece | about 1,700 s (28 min) |
| re-ID v2 embed, same piece, for comparison | 170 s | about 5,100 s (85 min) |

Per match on this Mac: about 3,000 s, cost 0. **Modal: not measured**, it needs an upload (DEV pieces and the
backbone weights), which needs Nathan's yes. The embeddings document is 5 times larger than v2's (1,280 numbers
per embedding against 256; 65 MB against 13 MB for a 180 s piece).

## Go / no-go

- **GO** for pinning it as a re-ID option, default OFF: the DEV bar is met on both lines, fail closed.
- **NO-GO** as the answer to finding the target again after a camera cut: the one broadcast case the review can
  answer ranks his track 34th. Before the tracker or the target reads it, the next task needs (a) a review that
  says which later track is his in P1 to P3, (b) a way to learn across cuts (the same player seen by two cameras).

## Files

`manifest.json` (clips, pieces, test settings), `clip_locations.json`, `head_on.yaml` (the shipped config with
`enabled: true`), `run_dev.sh`, `run_broadcast.sh`, `broadcast_check.py`, `report.json`, `report.txt`,
`again_*.json` (the 14 cases per model), `timing.json`, `broadcast_numbers.json`. Tools: `tools/dev/samekit_eval.py`,
`samekit_run.py`, `samekit_seen_again.py`, `samekit_report.py`. Outside the repository: `~/spana-samekit/`.
