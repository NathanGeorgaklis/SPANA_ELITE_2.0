# Target carry through unsure stretches, and re-finding him after he leaves, 2026-12-17

Branch `identity/target-carry-through-uncertain` (owner layer: target identity), from `identity/target-through-crowds`
518a0ad. Tracks, team and keeper documents are read only.

## Step 1: diagnosis (no code or config change)

Inputs:
- the adopted tracks: DEV `~/spana-settle-fix/ov0.2_s0.5`, demo `~/spana-settle-fix/demo_ov0.2_s0.5`;
- the target-through-crowds stage: `stage_log.json`, its SAM 2 rounds in `~/spana-target-crowds/partB/rounds`, and
  Part A's results;
- the demo keeper slots (`keepers.json`) and the demo ball path (`path_main.json`).

Script `diagnose.py`, outputs `diagnosis_dev.json` and `abstain_detail.json`.
Sheets:
- `sheets/demo_gap_7979.jpg` (goalkeeper-class boxes and the ball, 20 frames 7979–10400);
- `sheets/demo_edge_8990_9140.jpg` (the right picture edge, every 12 frames);
- `sheets/demo_after_9440.jpg` (every 90 frames to the end).

### a) The demo gap from the episode at frame 7979 (2:13) to the end of the piece (10799)

The target is the purple goalkeeper. Times are seconds into the piece (60 fps).

| frames | what the footage and the documents show |
|---|---|
| 7900–7979 | TARGET (SAM2_BRIDGE) on T000373, CERTAIN, goalkeeper class, ball on him (distance 0.0 box heights). Keeper slot S1 HOLDS T000373. |
| 7980–7988 (133.0 s) | T000373 turns IDENTITY_UNCERTAIN (2 rivals: players crowd him at the goalmouth). **He is holding the ball** (distance 0.0). Target: ABSTAIN IDENTITY_UNCERTAIN. |
| 7989–8135 (2.4 s) | In the picture, in the crowd, catching and holding the ball. T000373 is OCCLUDED (7989–8048), then LOST, and ends LOST_EXPIRED at 8109. The tracker re-spawns him on a chain of short, uncertain, mostly unconfirmed tracks: T000575 (7989–8055), T000595 (8067–8095), T000603 (8101–8115). His SAM 2 outline sits on these boxes; its longest run off any box is 0.2 s. Keeper slot S1: UNCERTAIN (UNPLACED_GOALKEEPER_CLASS_TRACK) with two short OFF_SCREEN runs. Target: LOST TRACK_ENDED from 8109. |
| 8136–8996 (14.3 s) | In the picture on **T000613** (born 8136 with 5 possible predecessors; IDENTITY_UNCERTAIN until 8215; **CERTAIN from 8216**, 4.0 s after his last TARGET frame). Keeper slot S1 HOLDS T000613 from 8136. The ball is with him (distance 0.0–0.2) on 8342–8996. Target: LOST. |
| 8997–9125 (2.1 s) | At the top-right edge of the picture, partly cut off. T000613 is LOST / OCCLUDED and expires at 9117. From 9056 he is boxed again on unconfirmed, uncertain goalkeeper-class tracks T000669 and T000673. Keeper slot: OFF_SCREEN, then UNCERTAIN. Ball 1.5–6.4 box heights away. |
| 9126–9459 (5.6 s) | **Back, on T000674** (born 9126 with 3 possible predecessors; uncertain until 9275, **CERTAIN from 9276**). Keeper slot S1 HOLDS T000674. The ball comes back to him (distance 0.1). |
| 9460–10799 (22.3 s) | T000674 ends LEFT_FRAME: **he leaves the picture**, and the camera stays on the other half for the rest of the piece. The goalkeeper-class tracks boxed there (T000727, T000735…) are the other team's green keeper at the far goal (slot S2). By eye, he is not seen again in the piece. |

**The rule that stopped the target:** the SAM 2 bridge from his last TARGET frame (7979) abstained. His outline is
clear on his box nearly all the way, and does land on T000613's CERTAIN box from 8217. But the nearest "rival"
detection prompted at 7979 lay over the goalkeeper himself (box IoU with his own about 0.6), so that rival's outline
followed him too. Every landing box was "claimed by a rival" (the no-shared-box guard).

The 2026-12-17 record's wording "no CERTAIN box within 10 s" for this NO_LANDING was **wrong**: the box became
CERTAIN after 4.0 s, and the shared-box guard blocked it. The same guard then had no TARGET frame to restart from,
so he stays LOST through his return on T000613 and on T000674.

### b) DEV abstains of today's bridge (the Part B stage, 48 on DEV)

The frames the bridge looks at: after his last TARGET frame, up to 10 s.
- "On a box" means at least half of those labelled frames have him labelled with a person detection at IoU >= 0.5.
- "Out" means at least half have him not labelled (out of the picture).

| reason | abstains | him mostly on a detected box | truly out of the picture | other |
|---|---|---|---|---|
| OUT_OF_PICTURE | 24 | 6 | **18** | 0 |
| NO_LANDING | 15 | **14** | 1 | 0 |
| BACKWARD_NOT_CLEAR | 9 | **8** | 0 | 1 mixed |
| all | 48 | **28** | 19 | 1 |

- **NO_LANDING (15):**
  - 10: his outline sits on a box, but that box's track never became CERTAIN within 10 s (the bridge lands only on
    CERTAIN tracks);
  - 5: his box became CERTAIN, but a rival's outline claims it too (the demo's case).
- **BACKWARD_NOT_CLEAR (9):** in 7 of 9, a rival prompted at his last TARGET frame overlaps his own box (IoU > 0.3).
- **Of the 19 truly out of the picture, 7 come back inside the clip** after 5–12 s (F05 players 4, 5, 9; F07 17;
  F08 5, 6, 9). The other 12 do not.

So 28 of the 48 abstains are a player still in view on a detected box. This is what a carry that does not wait for a
CERTAIN track is for. 7 are returns after leaving the picture, which is what a re-find is for.

### c) The "alone" gaps (Part A: 2 of 11 bridged)

Of the 9 that fail, **7 are truly out of the picture**: they left alone, mostly at the picture edge (F05 players 2, 3,
4, 11; F07 11; F08 1, 4).
- The bridge's OUT_OF_PICTURE abstain is right for them, and none of the 7 comes back within 10 s.
- The other 2 are on a box:
  - F05 player 10 (BACKWARD_NOT_CLEAR);
  - F08 player 13 (OUT_OF_PICTURE: his outline covers no box clearly for over 1 s, although he is labelled on a detected box on 33 of the 49 labelled frames).

## Step 2: bar and priors

Committed in 438a603, before any code. The Switch 2 prior was amended in 71665de, before any scoring run.

**What I found while reading the follower:** after a LEFT_FRAME end, the follower silences position evidence for
every candidate. So "position informative" could never hold after an exit, and the re-find takes a stated margin
(`reacquire_min_margin` 0.10) plus the exit side instead.

**Versions:** config 2.50.0 (`target.sam2_carry`, `sam2_carry_max_s` 10.0, `reacquire_after_exit`,
`reacquire_min_margin` 0.10); `spana.target` 2.13.0 (`carries`, reason SAM2_CARRY, confirmation `auto_reacquire`).

## Step 3: the change

- **Switch 1 `target.sam2_carry`:**
  - `tools.target_bridge_plan.carry`: frame by frame from S while his outline covers exactly one detected box
    clearly, a track (any state) holds that box, and no rival's outline covers it. The first failure (NONE,
    TWO_BOXES, CLAIMED, NO_TRACK) ends it.
  - The GPU job (`tools/modal_target_bridge.py`) runs a second backward pass from the carry's last frame.
  - `tools.target_bridge_stage.carry_decision` accepts a carry only when that backward pass returns clearly to his
    own S box and no rival's does. Frames between grid frames (60 fps) are carried only when one track holds both
    neighbouring grid boxes.
  - The follower answers carried frames TARGET SAM2_CARRY, and continues on the carry's last track.
  - The validator checks every stored number, the camera breaks, and that each box is the track's observed box.
- **Switch 2 `target.reacquire_after_exit`:** `spana.identity.follower.reacquire_ok`. After a LEFT_FRAME end, the
  existing re-ID re-entry offer becomes TARGET without a tap, confirmation `{kind: auto_reacquire}`, only when
  exactly one candidate fits by the margin and the exit-side rule is on. The validator re-checks it.
- **Not changed:** the tracker, every existing rule, `tools/target_score` (new `--carries`, and `--bridges` skips
  empty lists).

## The one scoring run

**What was run:**
- `run_score.sh` then `compare.py`, giving `score_compare.json`.
- Every run used DEV re-ID embeddings (re-ID v2, local).
- Each variant ran with its own stage: B `stage_carry_log.json`, C `stage_reacquire_log.json`, D
  `stage_both_log.json`.
- Tracks, teams and keepers were hashed before and after: byte-identical.

| DEV, 72 players, 3,449 labelled frames | A today | B carry | **C re-find** | D both |
|---|---|---|---|---|
| unaided correct | 2,294 | 2,266 | **2,366** | 2,338 |
| unaided wrong | 0 | **1** | **0** | **1** |
| wrong TARGET frames by crowd size (alone / 2–3 / 4–6 / 7+ / not in picture) | 0/0/0/0/0 | 0/0/**1**/0/0 | **0/0/0/0/0** | 0/0/**1**/0/0 |
| today's right-bridge labelled frames (541) lost | – | **63** | **0** | **63** |
| players lower than today | – | 3 | **0** | 3 |
| reviewer correct / wrong / actions | 2,641 / 0 / 49 | 2,642 / 1 / 46 | 2,641 / 0 / 47 | 2,642 / 1 / 44 |
| carries (frames) / automatic re-finds | – | 31 (1,130) / 0 | 0 / **8** | 31 (1,130) / 8 |
| 90 min at the DEV gap rate (the high estimate) | US$19.88 | US$25.28 | **US$19.86** | US$25.27 |

The reviewer's "today" is 2,641, not 2,599 as in the 12-17 record. That is because this run gives every variant the
re-ID embeddings, so the reviewer can also confirm re-ID offers.

### Switch 1 (carry): bar MISSED, stays OFF

- **1 wrong frame:** FRESH_07 player 14, frame 66, in a 5.9 s carry (frames 63–239). On that frame the carried box
  belongs to player 15. This is the known swap-and-return at T000018 around 66 / 72: the outline sat for a moment
  on the other player's box, and the backward pass from 239 still came back to his own box. A backward check from
  the end does not prove every frame in between.
- **It loses 63 of today's right-bridge labelled frames:** a carry that ends on a frame where the outline covers two
  boxes, or none, leaves him in a gap where the bridge from that later frame then fails. It also costs over US$20.
- **What it did carry:** 201 correct labelled frames, 13 unverified, 1 wrong.
- **Why it often could not start** (64 of 99 tries carried nothing):
  - his outline already covered no box clearly on the first grid frame (37);
  - no track held the box (12);
  - two boxes (11);
  - a rival claimed it (3).

### Switch 2 (re-find after exit): bar MET, ON

- **Bar points:** 0 wrong in every crowd size; correct 2,294 → 2,366 (+72); none of today's right-bridge frames lost;
  no player lower; US$19.86 per 90 minutes at the high estimate, under the US$20 limit, but only just.
- **What it adds:** 8 automatic re-finds on DEV.
- **What it needs:** re-ID track embeddings (`spana.cli embed`, re-ID v2, local CPU, about 2.5 min for the 3-minute
  piece). Without them, nothing changes.
- **Thin evidence:** 8 re-finds, so the 0 wrong bounds their wrong rate only at about 31 % (95 %).

## Step 5: demo, looking only

Render: `runs/ball_demo/demo_target_carry_2026-12-17.mp4` (67.5 MB), small copy
`demo_target_carry_small_2026-12-17.mp4` (19.2 MB). It shows bridge and re-find on, carry off, and the demo's re-ID
embeddings. The render config is the 12-17 one (keepers, ball trail 0.8 s).

| goalkeeper from frame 4395 (106.8 s) | before (12-17) | after |
|---|---|---|
| seconds TARGET | 59.2 s | 59.2 s |
| gap 1 | 4418–4448, 0.5 s, TRACK_LOST, bridged | the same |
| gap 2 | 7980–10799, 47.0 s, IDENTITY_UNCERTAIN, then TRACK_ENDED | the same, now with a re-ID offer of T000613 (CANDIDATE, dropped) |

**Said plainly:**
- **He is not followed through 2:13.** The carry (OFF anyway) is refused on the demo from its first frame: the "rival"
  detection that spans him and the yellow player in front of him claims his box (`sheets/demo_7979_rivals.jpg`).
  The bridge abstains for the same reason.
- **He is not found again when he comes back.** He returns on T000613 (8136) and T000674 (9126), but his old track
  ended LOST_EXPIRED, not LEFT_FRAME, so the re-find rule does not apply. The re-ID re-entry offer of T000613 that
  now appears is right by eye, but it stays a CANDIDATE.
- When he really does leave the picture (9460), he does not come back within the piece.

## Remaining (Nathan's decisions, not built)

1. **The demo's blocker is the rival choice:** a detection with no track, lying over two people, is prompted as a
   rival. Prompting rivals only from track-held detections is a stated-prior change for a new task. It would need
   a fresh DEV scoring run.
2. **The re-find now needs a LEFT_FRAME end.** Extending it to a track that expired while he stayed in the picture
   (the demo's case) needs its own second, independent piece. The keeper slot (S1 HOLDS T000613) and the ball are not
   inputs of the target layer today.
3. **The carry** needs a per-frame check, not only a check from its end, before it can be trusted through a
   swap-and-return.
