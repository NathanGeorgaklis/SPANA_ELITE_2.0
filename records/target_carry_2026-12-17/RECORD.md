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
