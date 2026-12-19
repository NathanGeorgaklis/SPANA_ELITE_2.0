# STATUS

As of 2026-11-22: main 94b1451. Full suite on Nathan's Mac at 94b1451: 708 passed, 13 skipped.

**DIRECTION 2026-12-17 (Nathan): one target for the whole match; everyone else needs team A / B (or keeper /
referee), above all near the ball; yardsticks = target frames right and never wrong, near-ball team known and never
wrong; no taps after the target is chosen.** (`docs/DECISIONS.md` 2026-12-17)

**FIND THE TARGET AGAIN WITH THE MATCH HEAD 2026-12-19 (branch `identity/target-find-again-match-head`, NOT merged;
from `identity/appearance-same-kit` c782caa): BUILT, `target.find_again` default OFF. DEV bar MET (2,430 of 3,449
correct, 0 wrong, nothing lost; today 2,366). BROADCAST_LOOK bar NOT MET: no find on any of the four pieces, TARGET
33.8 s of 278.8 s before and after.** (`records/target_find_again_2026-12-19/RECORD.md`)
- Built (target layer only): `spana/identity/find_again.py`, config 2.52.0 (7 `target.find_again*` keys),
  **spana.target 2.14.0** (`finds`, `find_again`, reason `FIND_AGAIN`), `spana.head_crops` 1.0.0, `spana.cli
  head-crops` / `find-again` / `target --finds`, `tools/target_find_again.py`, `tools/target_score.py --finds`.
  After a loss: the rest of the unbroken shot, clean crops only on both sides, two crop sets; ruled out first:
  seen beside a TARGET answer, other team, referee, held by another identity, beside his still-observed old track
  without a tracker link; accepted: one winner ahead of every other by the pinned margin 0.284 on both sets (a lone
  candidate is refused); answered from the track's start while CERTAIN; re-checked every 6 crops and dropped when
  it weakens; after a camera cut searched and reported, not answered. With the finds taken out the document is
  the 2.13.0 document frame for frame; tracks / teams / keepers untouched.
- DEV: correct 2,366 -> **2,430**, wrong 0 -> **0**, unverified 30 -> 30, right today no longer right 0. Outfield
  2,296 -> 2,360, 0 wrong; goalkeeper 70 -> 70, 0 wrong (no keeper find). Followed 479.0 -> 491.6 s of 862.4 s.
  3 finds of 83 searches (NO_CANDIDATE 47, NO_REFERENCE 15, NOT_CLEAR 9, SETS_DISAGREE 5, LONE_CANDIDATE 4). The
  margin cannot be lowered: 0.20 gives 2,470 correct and 11 wrong.
- BROADCAST_LOOK, one run, nothing changed after it: P1 6.2 / P2 5.6 / P3 3.6 / P4 18.4 s, all unchanged. Every
  long loss ends NOT_CLEAR (P1 0.761 vs 0.756; P2 0.670 vs 0.624; P3 and P4 only after the camera break). Review
  page `~/spana-find-again/review/page/index.html`: 0 new stretches, 9 "is this him?" items (top three later
  tracks for P1, P2, P3), **waiting for Nathan's answers**; they score the losses, they cannot change the bar.
- Demo (goalkeeper): 59.2 s of 106.8 s before and after. His two later tracks (T000613, T000674, both held by his
  keeper slot) score 0.58 and 0.56, the best other person 0.09: each is the other's runner-up, so neither is clear.
- What still loses him: (1) his own later tracks compete with each other (demo, 3 DEV players, probably P1);
  (2) no clean crop to search with (62 of 83 DEV searches); (3) broadcast look-alikes inside the margin (P2, P4);
  (4) the shot breaks (P3, P4). Next step, not built: let tracks never seen together in one frame stand as one
  player when they are compared with the others.
- Tests: 26 targeted (`tests/test_find_again.py`, each guard), adjacent 418 passed / 3 skipped, full suite once: 1,266 passed, 14 skipped.
- Renders (not committed): `runs/broadcast_look/P{1..4}_*.target.find_again.mp4`,
  `runs/ball_demo/demo_find_again_2026-12-19.mp4`; same answers as before.

**SAME-KIT APPEARANCE: PER-MATCH HEAD 2026-12-19 (branch `identity/appearance-same-kit`, NOT merged; from
`tracking/keep-ids-through-camera-unknown` 83a2e19): BUILT as a re-ID option, default OFF, not read by the tracker
or the target. DEV bar MET; BROADCAST_LOOK: the one answerable return after a cut is NOT first.**
(`records/reid_match_head_2026-12-19/RECORD.md`)
- Built (identity only): general DINOv2 ViT-S/14 features (layer 7, 8 stripes; no football training) and a small
  head fitted per match from that match's own tracks, no labels: crops of one clean track = one player, tracks seen
  in one frame = two players (`spana/identity/match_head.py`, `config/reid_match_head.yaml` `enabled: false`,
  `models/spana_match_head_v1.json`, `spana.cli match-head`, `spana.cli embed --match-head`).
- DEV, same tests and same held-out rule as re-ID v2 (9 min of the same half around each clip as training footage):
  **same-look clean tests 167 of 427 right, 0 wrong (v2 62)** at the pinned margin 0.284; held out all tests 4,209
  resolved / 10 wrong / bound 0.40 % PASS (v2 1,323 / 1); clean 1,517 of 1,917 / 1 wrong (v2 644 / 0); best of two
  0.961 (v2 0.915). **Seen again later: his track first in 14 of 14 (v2 9), 9 of 9 with a gap >= 3 s (v2 4), never
  lost by the margin**; first and clear by the margin in 5 of 14. General features alone: 31 of 427, bound 0.69 %
  FAIL, 9 of 14.
- The head's 6 wrong answers at its margin (of 3,915 given) are all on occluded / overlapping crops; 0 wrong on
  clean crops. One trained map alone swings with the seed under the held-out rule (14 to 180 right), so 5 maps are
  used side by side.
- BROADCAST_LOOK, one local run, no change after it, answered from the stored review: only P4's return is
  identified by the review, and there his track ranks 34th of 222 (after a camera cut: a view the head never saw
  inside one track). P1, P2, P3 cannot be answered without a new review (P3 not scorable). In no piece does the top
  track clear the margin: nobody named, 0 wrong, 0 found.
- Time on this Mac per 90 min: fit about 1,300 s + embed about 1,700 s (v2 embed alone about 5,100 s), cost 0.
  Modal not measured (needs an upload: ask). The larger DINOv2 was not downloaded (needs a yes; not needed on DEV).
- Tests: 8 targeted; full suite 1,240 passed, 14 skipped.
- Remaining: a review that says which later track is his in P1 to P3; learning across camera cuts; wiring into the
  tracker / target is the next task; embeddings are 5 times larger than v2's.

**KEEP IDS THROUGH CAMERA UNKNOWN 2026-12-19 (branch `tracking/keep-ids-through-camera-unknown`, NOT merged; from
`evaluation/broadcast-ceiling-look` b87e4fe): BUILT, switch `tracking.camera_unknown_carry` OFF. DEV bar MET;
BROADCAST_LOOK bar waits for Nathan's 30 answers.** (`records/keep_ids_camera_unknown_2026-12-19/RECORD.md`)
- Finding: on a camera-UNKNOWN frame the tracker ended every track (1,545 of the as-broadcast piece's 2,623).
- Built (tracking only): on an UNKNOWN frame, never a CUT, the boxes before and after are matched directly. If they
  support ONE shift (>= 4 clear fits, >= 60 % of the previous frame's tracks and of the boxes now, no second shift,
  clear pairs agreeing to 0.08 body heights) that shift is the frame's camera motion: status `CARRIED`
  (`spana.tracks` 2.5.0), no track ended, the ordinary association runs (one fit keeps the number, two are uncertain
  as today). Otherwise the frame stays a break as today (`carry_refused` + reason), which also catches cuts the cut
  detector missed. Config 2.50.0 -> 2.51.0 (7 `carry_*` keys + the switch).
- DEV: with the switch on the four labelled clips' tracks are identical (no UNKNOWN frame in them), so 2,366 of 3,449
  target frames, 0 wrong, 0 silent transfers stand. UNKNOWN forced on up to 4 of every 5 frames: tracks 17,998 -> 717,
  0 wrong target time in all runs; every silent transfer (3 places) is on a track born on a REFUSED frame, i.e.
  today's behaviour after any break (same three with the switch off), none on a kept track. DEV G2 pan pieces: tracks
  2,894 -> 2,346 and 2,704 -> 2,286.
- BROADCAST_LOOK, one local run, no change after it, SAM 2 bridges not run (no upload): tracks 960 / 411 / 187 /
  2,623 -> 655 / 411 / 154 / 1,897; ended by camera UNKNOWN 1,917 -> 800 (three main-camera pieces 372 -> 24); median
  track 0.24 / 2.24 / 0.60 / 0.08 s -> 0.76 / 2.24 / 1.26 / 0.24 s; boxes with no team 19.2 % -> 18.6 %; **target
  33.8 s -> 33.7 s of 278.8 s, no new target stretch** (his losses are occlusion, uncertainty, a crowd, and one cut the
  cut detector missed, which the carry refused as built).
- Review page for Nathan (local, private footage): `~/spana-keep-ids/review/page/index.html`, 30 kept-number joins
  (0 new target stretches exist). Switch goes ON only if none is marked wrong.
- LOST_EXPIRED studied on DEV, NOT changed: 37 of 43 are the tracker refusing the player's own box (colour veto 15,
  a rival also fits 9, ...). The fix for the largest cause exists and is OFF by the 2026-11-18 decision
  (`appearance_doubt_link`); the second is "two fit", which must stay uncertain.
- Open: tracks born right after a break start CERTAIN inside a crowd and can swap silently (today's behaviour, seen
  under forced breaks); an unflagged cut back to the same view within ~0.5 s could be carried (22 of 379 simulated).
- Tests: targeted 18 (`tests/test_camera_unknown_carry.py`); adjacent: DEV documents identical, forced runs; full
  suite 1,232 passed, 14 skipped. Renders: `runs/broadcast_look/P*.target.keep_ids.mp4` (not committed).

**BROADCAST CEILING LOOK 2026-12-19 (branch `evaluation/broadcast-ceiling-look`, NOT merged; from
`evaluation/target-outline-and-position`): MEASUREMENT ONLY, nothing built. BAR 1 NOT MET, BAR 2 NOT MET.**
(`records/broadcast_ceiling_look_2026-12-19/RECORD.md`, bars and the BROADCAST_LOOK rules in `docs/DECISIONS.md`)
- Footage set BROADCAST_LOOK (one 1080p 25 fps TV broadcast): Nathan's private testing only; not DEV, not EVAL, never
  fitted on, never in a demo, a training set or the repository. Four approved first-half pieces (491 s), second half
  unopened. Today's system unchanged (`config/default.yaml`; runs at 25 fps with no config copy).
- Target (one selection per piece, no other tap): TARGET 33.8 s of 278.8 s in the picture (12.1 %), **0 wrong**.
  Followed 6.2, 5.6, 3.6 (goalkeeper) and 18.4 s, then lost for the rest of each piece. Inside crowds: 13.0 s
  followed, 0 wrong, 3 losses (103.9 s), 2 never found.
- BAR 1 (found again at once after every return, no tap, never wrong): NOT MET. 3 returns: 2 found within 1 s,
  1 never (camera break; the right player was offered and left CANDIDATE). 3 more long losses with him in the picture
  throughout, never found.
- BAR 2 (every player A or B at all times): NOT MET. 19.2 % of 153,165 player boxes UNKNOWN (18.9 % in crowds);
  sample: 0 of 48 A / B labels wrong (95 % bound 6.0 %). Keeper slots UNKNOWN from the pieces alone.
- What loses him: tracks end (camera-motion UNKNOWN on the panning broadcast camera ended 1,545 of 2,623 tracks in
  the as-broadcast piece; expiry behind people; a wrong LEFT_FRAME) and nothing returns him. Broadcast players are not
  larger than club footage (median box 99 px; DEV 113, demo 183). Number readable on 3 of 10 pictures.
- Named, not built: an automatic re-find after his track ended while he is in the picture (all 244.7 lost seconds).
- Tests: 12 targeted passed; 92 DEV / demo documents hash the same before and after. Modal volume
  `spana-broadcast-look` DELETED; spend US$0.18. Renders in `runs/broadcast_look/` (not committed).

**TARGET OUTLINE AND POSITION 2026-12-18 (branch `evaluation/target-outline-and-position`, NOT merged; from
`identity/target-rivals-refind-carry`): MEASUREMENT ONLY, nothing built.**
(`records/target_outline_position_2026-12-18/RECORD.md`, bars in `docs/DECISIONS.md`, priors `config/target_outline.yaml`)
- A, his SAM 2 outline as the answer: **NO-GO.** On the 1,446 labelled DEV frames today does not answer, the outline
  is on him on 460 and on another person on 270. No check set gives 0 wrong; the loose sets are wrong on about
  45 % of what they accept; the careful one (all checks up to the first failure) gives 80 new correct, 9 shared,
  under the 100 asked; total cost US$24.25 per 90 min. FRESH_07 player 14 frame 66: the outline was on him.
- B, upper bound of a perfect position: **yes by the stated bar**, 25 of 40 cases (13 alone, 12 more with the team
  label). 13 of the 25 are gaps under 1 s that today's camera estimate already covers; 12 cases, all outfield, are
  left for a pitch reference, needing about 0.3 to 0.6 m at the tight end. No goalkeeper case, 1 absence over 10 s.
- Demo (looking only): the outline stays on the goalkeeper from 2:13 through both returns until he leaves the
  picture; `runs/ball_demo/demo_outline_look_2026-12-18.mp4` (4.9 MB).
- Tests: 17 targeted (`tests/test_target_outline_plan.py`); inputs hashed, unchanged; no full suite (no shared code
  changed). Modal volume `spana-target-outline` DELETED; spend US$2.22.
- Recommendation: longer labelled material first (3 to 5 minute pieces, a goalkeeper among the targets).

**TARGET RIVALS / RE-FIND IN THE PICTURE / PER-FRAME CARRY 2026-12-18 (branch `identity/target-rivals-refind-carry`,
NOT merged; from `identity/target-carry-through-uncertain`): DIAGNOSIS ONLY, nothing built, target layer unchanged
(config 2.50.0, spana.target 2.13.0).** (`records/target_rivals_refind_2026-12-18/RECORD.md`, `docs/DECISIONS.md`)
- Today's stage on DEV: 81 gaps tried, 30 bridged, 51 abstain (OUT_OF_PICTURE 24, NO_LANDING 18,
  BACKWARD_NOT_CLEAR 9); the 12-17 record's 48 was the stage before re-find after exit.
- Rivals: 360 prompted, 42 held by no track, 9 of those overlap the target; 2 are a real other person by the labels
  (2 more by eye) and only 6 of 51 abstains have one -> the skip rule was not built. 24 overlapping rivals are
  track-held boxes.
- Expiry in the picture: 23 followed tracks end without LEFT_FRAME while the player stays labelled (22 outfield,
  1 referee, 0 goalkeeper); 19 never TARGET again; 1 re-ID offer (right), position disagrees on it; 13 have no offer
  for BELOW_MIN_SIMILARITY. No keeper-slot document exists for the DEV clips -> the re-find was not built.
- Carry: forward and backward outline on the same box on 1,122 of 1,130 carried grid frames, never on different
  boxes; the one wrong frame (FRESH_07 player 14, frame 66) has both on the same wrong box -> a per-frame
  agreement check does not catch it; carry stays OFF.
- No tests run (no code change). Modal volume `spana-target-rivals` DELETED; spend 237 GPU-seconds (under US$1).
- Open: what closes the 51 abstains and the 19 in-picture expiries is undecided (see the record's last section).

**TARGET CARRY + RE-FIND 2026-12-17 (branch `identity/target-carry-through-uncertain`, NOT merged; from
`identity/target-through-crowds`): re-find after exit ON, SAM 2 carry OFF.** (`records/target_carry_2026-12-17/RECORD.md`)
- Diagnosis: the demo goalkeeper is lost at 2:13 because the bridge's no-shared-box guard was tripped by a
  detection spanning him and the player in front of him (the 12-17 record's "no CERTAIN box" was wrong); he returns on
  T000613 / T000674 (keeper slot holds them) and leaves for good at 9460. DEV: 28 of 48 bridge abstains have the
  player on a detected box, 19 truly out (7 return in the clip).
- One scoring run (DEV unaided correct; wrong): today 2,294 / 0; carry 2,266 / 1 (a swap-and-return frame), 63
  right-bridge frames lost -> OFF; re-find 2,366 / 0, nothing lost, 8 automatic re-finds, US$19.86 per 90 min ->
  ON (config 2.50.0, spana.target 2.13.0; needs re-ID embeddings).
- Demo (looking only): unchanged, 59.2 s of 106.8 s; NOT followed through 2:13, NOT found again (his track expired
  rather than left the picture; a correct re-ID offer stays a CANDIDATE). Video `runs/ball_demo/
  demo_target_carry_2026-12-17.mp4`, small copy 19.2 MB.
- Tests 9 targeted (each guard mutation-checked); full suite 1,185 passed, 14 skipped. Modal volume
  `spana-target-carry` DELETED; this task's Modal spend about US$5.

**TARGET THROUGH CROWDS 2026-12-17 (branch `identity/target-through-crowds`, NOT merged; on
`team/kit-looks-from-decided` + `evaluation/sam2-big-crowds`): `target.sam2_bridge` ON, bar met.**
(`records/target_through_crowds_2026-12-17/RECORD.md`)
- Part A: DEV 72 followed players, 58 gaps after a TARGET frame (55 never TARGET again: with no taps an offer
  never becomes TARGET); target-only SAM 2 bridge CONFIDENT on 22: 19 right, 0 wrong, 3 undecided; labelled frames
  added 378 / 0. Cost for 90 min: about US$16 at the DEV gap rate, US$3.6 at the demo rate.
- Part B: offline stage after the follower (chained per gap, automatic, no tap, every bridge stored with its
  evidence in the target document's `bridges`; spana.target 2.12.0, reason SAM2_BRIDGE). One scoring run: DEV unaided
  correct 1,753 -> 2,294 (0.508 -> 0.665), wrong 0; reviewer 2,365 -> 2,599, wrong 0, actions 60 -> 47; no player
  lower; tracks / teams / keepers byte-identical. A first void invocation (no bridge applied, keying bug) disclosed.
- Demo (looking only): the goalkeeper TARGET 0.4 s -> 59.2 s of 106.8 s; gaps 1 (106.4 s) -> 2 (0.5 s, 47.0 s).
- Tests 8 targeted (each guard mutation-checked); full suite 1,176 passed, 14 skipped. Modal volume
  `spana-target-crowds` DELETED. Possession needs: `records/possession_needs_2026-12-17/RECORD.md`.
- Demo re-rendered (`--keepers`, ball trail ON at 0.8 s, target layer = the goalkeeper on today's tracks with his
  automatic bridge, "DEMO, not a measurement"; render config `records/target_through_crowds_2026-12-17/
  demo_render.config.yaml`, the default stays trail off): `runs/ball_demo/demo_layers_target_bridge_2026-12-17.mp4`
  (67.4 MB), small copy `demo_target_bridge_small_2026-12-17.mp4` (19.2 MB); every earlier video kept as it was
  (`demo_layers_settle_kit_looks_2026-12-15.mp4` the last). Target followed 0.4 s -> 59.2 s of the 106.8 s after his
  selection; gaps 1 (106.4 s) -> 2 (0.5 s, 47.0 s); near-ball team coverage unchanged (nearest person 68.9 % of
  ball-SEEN frames: `team.near_ball_answers` stays OFF).

**KIT LOOKS FROM DECIDED PLAYERS 2026-12-15 (branch `team/kit-looks-from-decided`, NOT merged; on
`tracking/settle-split-fix`): ON (bar met), small yield.** (`records/team_kit_looks_2026-12-15/RECORD.md`)
- Part A: five variants (several looks per team, chroma-only, grass-relative colour). Only c_hue (several looks,
  chroma only) has 0 wrong and 0 on non-players in both trackings: DEV 23 of 131 (e) units (one match), demo 2 of
  157.5 s. Blockers: in hue the two kits' looks crowd each other on DEV_G1 / G2 (light-blue boards, pale kit); on the
  demo the not-a-player set from detector hints holds the yellow team (75 s).
- Part B `team.kit_looks` (config 2.47.0, spana.teams 1.13.0): applied last to colour outliers only; one DEV run:
  0 wrong, 0 on non-players, nothing decided changed, model / keeper slots / sides / target identical; FRESH_07
  0.855 -> 0.868, FRESH_08 0.700 -> 0.712; demo piece unchanged. Full suite 1,118 passed, 14 skipped.
- Demo re-rendered with the adopted config (rule A, settle 0.2 / 0.5, kit looks; `--keepers`, no ball trail, "DEMO,
  not a measurement"): `runs/ball_demo/demo_layers_settle_kit_looks_2026-12-15.mp4`, small copy
  `demo_settle_kit_looks_small_2026-12-15.mp4` (16.9 MB); `demo_layers_crowd_breaks_2026-12-15.mp4` kept. Demo piece:
  UNKNOWN 466.6 -> 436.9 s, in groups 302.1 -> 264.1 s, shirt-colour group (e) 141.1 -> 153.9 s (settled tracks move
  rows from (c) 104.0 -> 65.6 s into (e)), tracks 383 -> 438, drops on players alone 49 -> 53 (63 -> 69 with the
  hinted non-players). Biggest group still (e). Numbers: `records/team_kit_looks_2026-12-15/demo_final_*.json`.

**SAM 2 ON BIG CROWDS 2026-12-16 (branch `evaluation/sam2-big-crowds`, measurement only, NOTHING IN THE PIPELINE
CHANGED): FINAL, MAYBE.** (`records/sam2_big_crowds_2026-12-16/RECORD.md`)
- One scoring run on Nathan's export (132 of 132 answers, all Yes, confirmed by him before the freeze).
- Bar (4+ people, 14 items, 88 people): SAM 2 0 No, right on 33 of 88 (37.5 %); tracker 32 of 88. Without the late
  starts followed under 1 s: SAM 2 25 of 68, tracker 19 of 68, still MAYBE.
- 4-6 people: SAM 2 24 / 41 vs tracker 18 / 41. 7+: SAM 2 9 / 47 vs tracker 14 / 47. 0 wrong and 0 tracker silent
  swaps seen by either. RESTART: SAM 2 16 / 24, tracker 0 (its track ended, by construction).
- SAM 2's misses at 7+ are mostly two masks ending on one box (22 of 38), not the crop (at its limit for 0 of 38).
- Cost: 51.45 container s per footage s; 90 min about US$85, 77 h on 1 GPU, 7.7 h on 10 (crowd-heavy windows).
- Limit: a Yes from pictures is weaker than frame-by-frame labels. Spend about US$1.60. Modal volume
  `spana-sam2-big-crowds` DELETED 2026-12-17.

**SAM 2 CROWD TEST 2026-12-15 (branch `evaluation/sam2-crowd-spike`, measurement only, NOTHING IN THE PIPELINE
CHANGED): GO by the bar, on a small and easy sample.** (`records/sam2_crowd_spike_2026-12-15/RECORD.md`)
- SAM 2.1 large (Apache 2.0, code and checkpoints) on Modal A10. Prompts are our START detection boxes; it runs
  forward and backward, then a stated check (IoU >= 0.30, margin 0.10, both directions agree, no shared box).
- DEV, one scoring run, 21 labelled episodes: **17 RIGHT / 0 WRONG / 4 ABSTAIN**. Objects 37 right / 0 wrong / 5
  abstain. The forward pass alone had 1 wrong player; the check caught it.
- Real swaps: 2 RIGHT (FRESH_07 swap-and-return; FRESH_08 hidden-player case in 1 of its 3 episodes, the other 2
  abstain), 3 ABSTAIN.
- Every episode has 2 players. 51 of 72 uncertainty runs could not be scored (no clean START / END), which includes
  all big chained crowds: those are NOT measured. 0 / 21 wrong gives a 95 % bound of 13 %.
- Colour side test: SAM 2 mask torso puts 5 of 8 outfield colour outliers inside their own kit (all on G3), 0 in the
  other kit; 0 of 8 keeper / referee segments inside any kit.
- Cost: 7.3 GPU s per video s for 2 players. 90 min: uncertain stretches about 26 GPU-h (US$28), everything about
  46 GPU-h (US$51).
- Spent about US$1–2 of the US$30 limit. The task's Modal volume (DEV clips + demo piece) was deleted.
- Demo video: `runs/ball_demo/sam2_crowd_test_2026-12-15.mp4` (5.6 MB, "TEST, not a measurement").
- Next (Nathan's decision): measure 4+ player crowds (the corrected crowd label pack) before building. A build would
  be an offline mask-follow stage that clears doubt only on CONFIDENT.
**CROWD IDENTITY LABEL PACK 2026-12-15 (branch `evaluation/crowd-identity-label-pack`, NOT merged): PREPARED, NOT
LABELLED.** (`records/crowd_identity_label_pack_2026-12-15/RECORD.md`)
- 60 s of DEV Game 2 first half in five crowded windows (stoppage 20 s, free kick, two attacks, start of the
  confrontation), 300 packed frames every 0.2 s, in `~/spana-crowd-label-pack/`; pre-filled from the adopted tracks
  (5,423 boxes) as a separate progress file + a check list per window. New `tools/label_prefill.py`; labeller gets
  "+ later frames" for an ID change. Waiting for Nathan's corrections; nothing frozen or scored.
**SETTLE SPLIT FIX 2026-12-15 (branch `tracking/settle-split-fix`, NOT merged; on main 7776f4a): FIXED, settle
0.2 / 0.5 ADOPTED.** (`records/track_settle_split_fix_2026-12-15/RECORD.md`)
- Release merge first: the seven stacked branches merged into main as `release/unknown-boxes-v1` (main 7776f4a);
  DEV reproduces the keep-ambiguous-box A-on run byte for byte; full suite 1,096 passed, 14 skipped.
- Bug: the settle split ended a track that a hidden track still named as its occluder. Trigger is `settle_s` <
  `occlusion_max_s` (the sticky occluder), not the overlap bound (the 2026-12-14 record's explanation corrected).
  Fix: the occluder follows the body to the new id.
- Bar met: old setting byte-identical (DEV, demo half); validator 17 / 17 demo pieces and 4 / 4 DEV clips at 0.1 / 0.5
  and 0.2 / 0.5; DEV as the settle-looser runs (0 silent, 0 / 0 wrong, FRESH_08 0.700, reviewer 2,365); keeper sides
  unchanged; slots lose 54-234 frames of holding in 4 places (keeper falls back to UNKNOWN), every gain checked by eye.
  `settle_max_overlap_iou` 0.2, `settle_s` 0.5. Full suite 1,100 passed, 14 skipped.

**LOOSER SETTLE 2026-12-14 (branch `tracking/settle-looser`, NOT merged; on `tracking/keep-ambiguous-box`): NOTHING
CHANGED.** (`records/track_settle_looser_2026-12-14/RECORD.md`)
- DEV (rule A on): 0.1 / 0.5 and 0.2 / 0.5 meet every DEV point (uncertain share 0.132 -> 0.114 / 0.106, team answered
  2,670 -> 2,724 / 2,722); all 10-11 labelled transfers flagged in every setting. Thin: 7 labelled swaps on DEV.
- Demo half: with overlap > 0 the tracker refuses its own output (`occluder ... is not live`, 12 of 17 pieces at
  0.2 / 0.5; also without rule A). Settle split ends an occluder on the same frame. Fix proposed, not built.
- Demo re-rendered with the adopted config (rule A on; `--keepers`, ball trail off, "DEMO, not a measurement"):
  `runs/ball_demo/demo_layers_crowd_breaks_2026-12-15.mp4`, small copy `demo_crowd_breaks_small_2026-12-15.mp4`
  (16.9 MB); `demo_layers_crowd_answers_2026-12-14.mp4` kept. Demo piece: tracks 414 -> 383, UNKNOWN 483.7 -> 466.6 s,
  in groups 314.1 -> 302.1 s, drops on players alone 53 -> 49; biggest group still (e) colour outliers 141 s.

**KEEP THE AMBIGUOUS BOX 2026-12-14 (branch `tracking/keep-ambiguous-box`, NOT merged; on `team/crowd-answers` with
`tracking/crowd-uncertainty` merged): rule A ON, rule B OFF.** (`records/track_keep_ambiguous_box_2026-12-14/RECORD.md`)
- Rule A `tracking.keep_ambiguous_box`: a confirmed track whose own next box is refused only because a hidden track
  fits it as well keeps the box, contested and IDENTITY_UNCERTAIN naming the hidden track (both ways). DEV: 0 silent,
  0 / 0 wrong target frames, 36 kept boxes all flagged, real swap flagged to the end; ambiguous spawns 83 -> 60,
  fragments 104 -> 95, ID switches 106 -> 96, reviewer target 2,348 -> 2,362; team coverage FRESH_08 0.715 -> 0.697.
- Rule B `tracking.unconfirmed_low_score` failed (2 silent transfers on FRESH_07, 47 wrong target frames): off.
- Adopted on Nathan's reading (both-on failed only through B). Config 2.46.0. Full suite 1,096 passed, 14 skipped.

**TRACK UNCERTAINTY IN CROWDS 2026-12-14 (branch `tracking/crowd-uncertainty`, Part A only, NO DEFAULT CHANGED).**
(`records/track_crowd_uncertainty_2026-12-14/RECORD.md`)
- Break causes before an AMBIGUOUS_SPAWN (demo 294 spawns / 38,895 uncertain frames; DEV 83 / 3,601): biggest = a
  continuing track's own box refused because a hidden player fits it as well (AMBIGUOUS_WITH_HIDDEN_TRACK; demo 45 %,
  DEV 31 %); then unconfirmed tracks whose low-score box is never tried (demo 30 %); colour veto (DEV 32 %).
- Settle grid on DEV (tracker re-run; overlap 0 / 0.1 / 0.2 x settle_s 1 / 0.5): every cell 0 silent transfers, 0
  wrong-player frames, 0 two-player CERTAIN tracks, 0 wrong team / role; uncertain share 0.138 (today) -> 0.109 at
  best (0.2 / 0.5), team answers +55. Today's cell reproduces exactly.
- Proposed (not built): keep an AMBIGUOUS refusal's box on the continuing track, flagged uncertain with the hidden
  rival, instead of breaking it. Decision is Nathan's.

**TEAM ANSWERS IN CROWDS 2026-12-14 (branch `team/crowd-answers`, NOT merged; on `team/unconfirmed-start-fill`):
ON by default (bar met).** (`records/team_crowd_answers_2026-12-14/RECORD.md`)
- Part A: in a crowd the tracker doubts WHICH player, not which team. Measured on DEV: candidate agreement 5 / 5 wrong
  as stated (the crowd-born FRESH_02 T000048 on an opponent nobody named); safe with "no kit vote for the other team"
  and never-confirmed fragments left out (16 / 0); candidate choice by the stretch's own votes 11 / 0 at min_votes with
  the colour check; unambiguous-body rows answer referees / keepers (not built); "one player one team" and settle
  successor have nothing to answer on DEV. 10 % of labelled stretch rows carry a player none of the candidates is.
  Biggest blocker: a candidate with no team (demo 180 s). Drops on players alone are mostly short (median 0.1 s):
  track ends and episode starts, tracking questions.
- Rule `team.crowd_answers` (AGREEMENT / CHOICE, no new threshold, segment key `crowd`), not the rejected forward carry
  (the 7 old wrong units stay unanswered). Config 2.45.0, `spana.teams` 1.11.0 / 1.12.0.
- DEV one run: wrong 0 / 0, 0 on non-players, model and decided answers identical, target identical apart from hashes.
  Coverage FRESH_02 0.885 -> 0.907, FRESH_07 0.818 -> 0.822, FRESH_08 0.706 -> 0.715 (+30 units).
- Demo: UNKNOWN 497.3 -> 483.7 s; on overlapped boxes 327.1 -> 314.1 s; drops on players alone 63 -> 53; keeper slots
  identical. Biggest group still (e) colour outliers 148 s, then (c) 117 s.
- Tests: 9 targeted (`tests/test_team_crowd_answers.py`); full suite 1,087 passed, 14 skipped.
- Demo re-rendered (`--keepers`, ball trail off, "DEMO, not a measurement", today's demo tracks):
  `runs/ball_demo/demo_layers_crowd_answers_2026-12-14.mp4`, small copy `demo_crowd_answers_small_2026-12-14.mp4`
  (17.6 MB); `demo_layers_start_fill_2026-12-14.mp4` kept.

**UNCONFIRMED-START FILL 2026-12-14 (branch `team/unconfirmed-start-fill`, NOT merged; on top of
`team/kit-foreground-reading` and `team/unknown-coverage-v2`): ON by default (bar met).**
(`records/team_unconfirmed_start_fill_2026-12-14/RECORD.md`)
- Rule `team.start_fill` (decision Nathan 2026-12-14): a track's unconfirmed start takes its first segment's rule-4
  team when every row before it is the same track, CERTAIN, no episode, no rival, camera OK / FIRST, no missing
  frame. Own segment `start_fill`: never in the fit, never a role, not keeper context; keeper-sides drops it on a
  slot's track. Never across uncertainty, never across tracks, never forward. Config 2.44.0, `spana.teams` 1.9.0 /
  1.10.0.
- DEV, one run: wrong team / role 0 / 0, 0 team answers on non-players, model and every other segment identical,
  target identical apart from hashes. Coverage FRESH_02 0.869 -> 0.885, FRESH_05 0.841 -> 0.868, FRESH_07 0.805 ->
  0.818, FRESH_08 0.683 -> 0.706 (+59 units).
- Demo half (looking only): keeper slots / model / keeper-sides changes identical. UNKNOWN box-seconds 503.8 ->
  497.3 s (most unconfirmed starts there are born in crowds or never get a segment). Biggest group still (e) 148 s.
- Tests: 10 targeted (`tests/test_team_start_fill.py`); full suite 1,078 passed, 14 skipped.
- Demo re-rendered (`--keepers`, ball trail off, "DEMO, not a measurement", today's demo tracks, start fill and short
  segments on): `runs/ball_demo/demo_layers_start_fill_2026-12-14.mp4`, small copy
  `demo_start_fill_small_2026-12-14.mp4` (17.6 MB); the round-1 video `demo_layers_short_segments_2026-12-14.mp4` kept.

**KIT READING WITHOUT BACKGROUND 2026-12-14 (branch `team/kit-foreground-reading`, Part A only, NOTHING BUILT).**
(`records/team_kit_foreground_2026-12-14/RECORD.md`)
- Group (e) re-read five ways (today's band, narrower bands, background removed by a ring + grass colour model) on
  DEV against today's kit centres. Best: 12 of 155 outfield (e) units inside their kit (2 segments, FRESH_08), 0 on
  non-players; demo about 1-12 s of 148 s. The colour background model removes the SHIRT when the background has
  the kit's colour (blue boards / light-blue shirt, washed grass / pale kit, grass / green kit). The rest of (e) is
  motion blur, strong light and pose: not a pixel-selection problem.
- No segmentation model is local; a shape mask (person segmentation) is the recommended next step, needs Nathan's OK
  for a download. Group (c) written up as a tracking finding (record section 6).

**FEWER UNKNOWN BOXES 2026-12-14 (branch `team/unknown-coverage-v2`, NOT merged): short segments with unanimous kit
votes, ON by default (bar met).** (`records/team_unknown_coverage_v2_2026-12-14/RECORD.md`)
- Part A (diagnosis, nothing changed): biggest UNKNOWN group on DEV and demo = (e) colour outliers on outfield
  players (DEV: players in front of light advertising boards; demo: mostly the green kit, blur / light). No
  candidate cue answers it safely (shorts / socks and re-ID give team answers to referees and keepers; keepers and
  referees also vote one team unanimously): NOT loosened. Cue 4 answered (d) TOO_FEW_CLEAN_FRAMES with 0 wrong.
  Renderer: draws exactly the teams document (0 mismatches of 95,804 rows): no render finding.
- PIPELINE FINDING: the 2026-12-13 demo piece was tracked on 2026-12-03 without the settle rule (`spana.tracks`
  2.3.0); re-tracked for this task with today's config (3-minute piece only). The demo video before this task did
  not show today's defaults.
- Rule `team.short_segments` (`min_votes` 5 reused, `short_min_margin` 0.15 new prior): a TOO_FEW_CLEAN_FRAMES
  segment whose frames ALL vote one team, within `outlier_distance`, gets that team. Never a role, never in the
  fit, not context for keeper votes. Config 2.43.0, `spana.teams` 1.7.0 / 1.8.0 (+ `short_evidence`).
- DEV, one run: wrong team / role 0 / 0; model identical; no decided answer changed; target identical. Coverage
  FRESH_02 0.860 -> 0.869, FRESH_05 0.841, FRESH_07 0.773 -> 0.805, FRESH_08 0.633 -> 0.683.
- Demo (looking only): answered 64.2 % -> 68.4 %; keeper slots / sides identical. UNKNOWN box-seconds 609.2 s
  (12-13 video) -> 571.4 s (today's tracks) -> 503.8 s. Biggest remaining group: (e) colour outliers, 148 s.
- Tests: 7 targeted (`tests/test_team_short_segments.py`); full suite 1,068 passed, 14 skipped.
- Demo re-rendered (`--keepers`, ball trail off, "DEMO, not a measurement"; today's demo tracks; no target layer:
  the old target document belongs to the old tracks): `runs/ball_demo/demo_layers_short_segments_2026-12-14.mp4`,
  small copy `demo_short_segments_small_2026-12-14.mp4` (17.6 MB); the 12-13 video kept as it was.
- NEXT (not built): kit reading without background pixels for (e); backward fill of unconfirmed starts (cue 3b,
  59 right / 0 wrong on DEV); group (c) crowd frames belongs to tracking.

**KEEPER SLOTS + KEEPER SIDE: ON BY DEFAULT 2026-12-14, MERGED TO MAIN 2026-12-14 (Nathan: "push to main", "yes").**
- The merge of `config/keeper-slots-on` also brought to main the earlier branch work it is built on: team roles on,
  tracker settle rule, team answers on uncertain tracks, re-entry offer, kit evidence in crowds, keeper side by kit
  (off), demo layers render. Config 2.31.0 -> 2.42.0. Full suite on the merge: 1,061 passed, 14 skipped.
- Nathan after the demo look: "i believe this is strong enough now". `keepers.enabled: true`,
  `team.keeper_from_slots: true`; no threshold changed. Full suite 1,061 passed, 14 skipped.
- Carried limits: unseen-footage coverage unproven; keeper-team truth read by Claude; cuda detector DEV benchmark owed.
- The branch stacks `identity/keeper-slots`, `team/keeper-side-from-slot` and `render/demo-keeper-slots`.

**DEMO VIDEO WITH KEEPER SLOTS 2026-12-13 (branch `render/demo-keeper-slots`, NOT merged): a look, not a measurement.**
- `tools/demo_layers_render.py --keepers` (style config 1.2.0): a thick GK box on every frame a keeper slot HOLDS a
  track, in the slot's GK_A / GK_B colour from the teams 1.6.0 `keeper_slots` block; UNCERTAIN / OFF_SCREEN in the
  status panel, legend and a timeline strip per slot. 5 targeted tests; full suite 1,061 passed, 14 skipped.
- Rendered on the 3-minute DEV Game 2 segment from 2730 s, with slots and sides found on the first half plus that
  segment (17 pieces; outside the repo, `runs/ball_demo/demo_layers_keeper_slots_2026-12-13.mp4`). Keeper boxed as a
  goalkeeper: purple keeper 97.7 s (previous video 12.1 s), green keeper 7.8 s (previous 2.9 s); the previous video
  called both GK_A, now they are on opposite teams. Both rules stay default OFF.

**KEEPER SIDE FROM SLOT 2026-12-13 (branch `team/keeper-side-from-slot`, NOT merged): bar met, still OFF until
Nathan has looked.** (`records/keeper_side_from_slot_2026-12-13/RECORD.md`)
- Rule: a keeper's team is decided once per half for his slot: which end the slot holds (end-most in the picture)
  and which outfield team stands toward that end over the half. Not the nearer-team vote, not kit. Per-track keeper
  answers are withdrawn when it is on. `spana.teams` 1.6.0 (written by `spana/teams/keeper_side.py`, CLI
  `keeper-sides`), config 2.42.0 (`team.keeper_from_slots: false`).
- Scored once on DEV Game 2 second half and both halves of Game 3 (Game 2 first half seen): all DECIDED, both
  keepers on the right team in all four halves, same keeper same team across half time, 0 wrong keeper answers
  against the frozen keeper labels. Weakest margin 0.75 (prior 0.7).
- Tests: 4 targeted (`tests/test_keeper_side.py`), full suite 1,056 passed, 14 skipped.
- OWED: DEV benchmark of the cuda (cloud) detector; demo re-render; Nathan's look before anything is switched on.

**KEEPER SLOTS BY TWO SIDES OF THE PITCH 2026-12-13 (branch `identity/keeper-slots`, NOT merged): bar met, still
OFF until Nathan has looked.** (`records/keeper_slots_two_sides_2026-12-13/RECORD.md`)
- Rule: the view groups are joined into two sides of the pitch by the goalkeeper-class tracks that span them;
  one keeper per side. `spana.keepers` 1.2.0, config 2.41.0 (`keepers.enabled: false`).
- One scoring run, labels frozen first: DEV Game 1 second half UNKNOWN `ENDS_NOT_FOUND`, 0 wrong frames, nothing
  held (the keepers are hardly on camera; 15 of 56 goalkeeper-class tracks are a keeper).
- Committed rule on the four seen halves (not scores): all ESTABLISHED, 0 wrong frames, 65 % to 85 % of each
  keeper's labelled frames held. Coverage on unseen footage is not yet proven.
- Labels frozen: `data/labels/DEV_G1_H2/keepers_v1`.
- Tests: 14 targeted (`tests/test_keepers.py`), full suite 1,052 passed, 14 skipped.
- OWED: DEV benchmark of the cuda (cloud) detector; `team/keeper-side-from-slot` and the demo re-render not started.

**KEEPER SLOTS BY END OF PITCH 2026-12-13 (branch `identity/keeper-slots`, NOT merged): bar met, one half of two
gets boxes, still OFF until Nathan has looked.** (`records/keeper_slots_by_end_2026-12-13/RECORD.md`)
- Rule: view groups per half (DINOv2 whole-frame features, frame + mirror, 4 groups), the two groups where
  goalkeeper-class tracks concentrate are the ends, one keeper per end. `spana.keepers` 1.1.0, config 2.40.0
  (`keepers.by_end: true`, `keepers.enabled: false`). Needs `models/dinov2_small` weights locally (not in the repo).
- One scoring run on unseen halves, labels frozen first: DEV Game 3 second half ESTABLISHED, 0 wrong frames
  (82 % and 68 % of the two keepers' labelled frames held); DEV Game 2 second half UNKNOWN `ENDS_NOT_FOUND`,
  0 wrong, nothing held. Diagnosed (looking only): the views separate the keepers, but each side of the pitch
  came out as two view groups (stand in the foreground or not); `find_ends` assumes two end groups and fails closed.
- Labels frozen: `data/labels/DEV_G3_H2/keepers_v1`, `data/labels/DEV_G2_H2/keepers_v1`.
- Tests: 12 targeted (`tests/test_keepers.py`), full suite 1,050 passed, 14 skipped.
- OWED: DEV benchmark of the cuda (cloud) detector; `team/keeper-side-from-slot` and the demo re-render not started.

**KEEPER SLOTS 2026-12-13 (branch `identity/keeper-slots`, NOT merged): built, pass bar NOT met, off.**
(`records/keeper_slots_diag_2026-12-11/RECORD.md`, `records/keeper_slots_2026-12-11/RECORD.md`)
- Decision (Nathan 2026-12-11): no kit rule, no nearer-team vote; two keeper slots per half, found once and followed.
- Part A (DEV Game 2 half 1): each keeper is split into 63 / 73 tracks; most breaks are id changes with no gap and
  the camera being away. Detector goalkeeper class + re-ID with a margin bridged 61 of 98 breaks, 0 wrong.
  Position at an end and movement FAIL: the camera estimate drifts; there is no pitch reference.
- Rule `spana/identity/keepers.py`, `spana.keepers` 1.0.0, CLI `keepers`, config 2.39.0 section `keepers`
  (`enabled: false`). One run: Game 2 half 1 ESTABLISHED, 338 wrong frames in one slot (bar: 0) -> FAIL;
  Game 3 half 1 (unseen) UNKNOWN `SLOTS_NOT_DISTINCT`, 0 wrong, nothing held; Game 1 half 1 UNKNOWN, 0 wrong.
- Keeper labels frozen: `data/labels/DEV_G2_H1/keepers_v1`, `data/labels/DEV_G3_H1/keepers_v1`.
- First halves of DEV Game 1 and Game 3 are processed outside the repo (`~/spana-half-run-g1`, `~/spana-half-run-g3`).
- Tests: 7 targeted (`tests/test_keepers.py`), full suite 1,045 passed, 14 skipped.
- NOT started: `team/keeper-side-from-slot`, demo re-render (both need established slots).

**RELEASE `ball-bar-v1` (2026-12-08): the ball bar is MET and all ball work is on main at tag `ball-bar-v1`**
(`records/release_ball_bar_v1_2026-12-08/RECORD.md`).
- Bar: 23 wrong SEEN / 2,161 = 1.06 %, one-sided 95 % upper bound 1.51 % (< 2 %), frozen unseen draw v2.
- Read it with caution: the clip-level bootstrap bound is 2.23 % (above 2 %), and the errors are concentrated:
  FRESH_32 holds 10 of the 23 and FRESH_30 holds 8. Three clips have no ball in the picture and add no answer.
  Same match as the design material; nine of twelve label sets were model-assisted.
- Main = code and config of the freeze commit 7d1c2bc (config sha256 7ca140b7...2837) + all records and labels
  + one test-only fix (b05b2e0: a frozen clip with no visible ball has no coverage figure). Nine branches merged
  with merge commits, no conflicts. Suite: 1,012 passed, 12 skipped, the 2 known `test_botsort_compare`
  failures. Saved paths re-scored exactly (12 draw-v2 clips, 23 design files).
- Hypothesis-link code KEPT (off): removing it changes the config hash and the path-document schema.
- OPEN ITEMS: (1) detector: a player's white shorts followed as the ball while the ball is out of picture;
  the ball missed in flight after a kick. (2) Occlusion stage stays OFF: item 1b (free occlusions, 35 / 40)
  and item 3 (8 OUT inferences) not met. (3) Outlier quirk (an outlier frame still counts toward `move_d`)
  left in. (4) FRESH_27 frame 26 label left as frozen. (5) About 32 min of Game 2 still unseen.
  (6) Hypothesis-link removal, if wanted: separate task (schema bump, new config hash).

**KEEPER SIDE BY KIT + TEAM CARRY SIMULATION 2026-12-10** (branch `team/keeper-by-kit`, on `team/kit-in-crowds`, not
merged; config 2.38.0, `spana.teams` 1.5.0).
- Carry simulation (`records/team_carry_2026-12-10`, nothing built): keeping a track's last team answer through a
  crowd = 7 wrong of 79 new answers on DEV (3 tracks that moved to an opponent); filling a track's start with its
  first answer = 1 wrong of 149. Nathan to decide on the backward fill.
- `team.keeper_by_kit` (`records/team_keeper_by_kit_2026-12-10`): built, DEV bar met but the rule never fires on
  DEV; **default false** because the demo look showed it spreading a wrong side.
- FOUND, OPEN: on the demo the existing keeper position rule decides BOTH keepers (purple T000586, green T000689)
  as GK_A. One is wrong. DEV never exercised that rule on a keeper. Nathan to decide whether GK_A / GK_B stays on.
- Suite at this commit: 1,038 passed, 14 skipped.

**TEAM KIT READING IN CROWDS 2026-12-10** (branch `team/kit-in-crowds`, based on `identity/reentry-after-uncertain`,
not merged; `records/team_kit_in_crowds_2026-12-10/RECORD.md`; config 2.37.0, `spana.teams` 1.4.0).
- Finding: a box that overlaps another detection gave no kit evidence at all, so crowds had none.
- `team.partial_evidence: true`: such a box is read from the part of its torso band that no other detection box
  covers (at least half the band and 128 px, stated priors). Never in the model fit; only where clean evidence
  gives no eligible segment; never a role.
- DEV, one run, pass bar MET: wrong team / role 0 / 0; fitted model identical; no decided label changed. Coverage
  FRESH_02 0.800 -> 0.860, FRESH_05 0.841, FRESH_07 0.760 -> 0.773, FRESH_08 0.538 -> 0.633; +137 answered units.
- Demo (looking only, settle-on tracks): team / role answers on 60.2 % -> 64.7 % of observed track-frames;
  TOO_FEW_CLEAN_FRAMES 16.0 % -> 10.4 %; model identical; no decided frame changed.
- OPEN: FRESH_08 still 0.63. Partial crops that match neither kit stay UNKNOWN (COLOUR_OUTLIER 12 -> 46 units on
  FRESH_08). 13 % of demo track-frames lie in no segment (unconfirmed tracks, uncertain stretches outside a run).
- MERGE NOTE: config 2.36.0 belongs to `tracking/crowd-continuity`; a merge of both = 2.37.0 with both keys
  (done on `render/demo-video-v1`).
- Suite at this commit: 1,036 passed, 14 skipped.

**RE-ENTRY OFFER AFTER AN UNCERTAIN LOSS 2026-12-10** (branch `identity/reentry-after-uncertain`, based on the team
branch, not merged; `records/reentry_after_uncertain_2026-12-10/RECORD.md`; config 2.35.0, `spana.target` 2.11.0).
- Finding: every offer needed the followed track to be CERTAIN at its last observation; a track that turns uncertain
  in a crowd just before it is hidden (the demo keeper) never got one.
- `target.reentry_after_uncertain: true`: the re-ID re-entry rule then runs from the track's last TARGET frame.
  Offer only; TARGET after the user confirms.
- DEV: wrong frames 0 / 0; unaided re-ID offers 13 right / 0 wrong -> 17 right / 0 wrong; reviewer correct frames
  2,348 -> 2,425, taps 40 -> 37. Demo (looking only): the keeper's new track is offered 4.6 s after the loss.
- OPEN: the offered track itself turns uncertain soon after in the next crowd.

**TEAM ANSWERS ON UNCERTAIN TRACKS 2026-12-10** (branch `team/uncertain-track-answers`, based on the tracking
branch, not merged; `records/team_uncertain_2026-12-10/RECORD.md`; config 2.34.0, `spana.teams` 1.3.0).
- `team.uncertain_segments: true` (Nathan): IDENTITY_UNCERTAIN stretches are answered from the kit, cut at every new
  trigger and every clean frame of the other kit, only between their first and last clean kit frame, never in the
  model fit, never a role.
- DEV: 0 wrong team / role answers, model and CERTAIN answers identical. Coverage FRESH_02 0.733 -> 0.800,
  FRESH_07 0.732 -> 0.760, FRESH_08 0.505 -> 0.538, FRESH_05 unchanged. Only 12 of 148 uncertain stretches get an
  answer: crowds give no clean kit frame. Keepers re-measured: unchanged, no keeper answer on DEV (position rule).
- Demo (looking only): team / role answers on 48.6 % -> 60.2 % of observed track-frames.
- OPEN: kit reading in crowds (uncovered part of a box); goalkeeper position rule; more keeper / referee labels.

**TRACKER UNCERTAINTY: DIAGNOSIS + SETTLE RULE 2026-12-10** (branch `tracking/identity-uncertainty`, based on the
team roles branch, not merged; `records/track_settle_2026-12-10/RECORD.md`; pass bar in DECISIONS, committed first).
- Diagnosis: 65 % (DEV) / 77 % (demo) of uncertain track-frames are AMBIGUOUS_SPAWN (a track born next to >= 2
  hidden players); 112 of 126 DEV episodes and 362 of 390 demo episodes never clear, because colour and re-ID v2
  cannot separate same-kit rivals. 51 of 54 labelled ambiguous-spawn episodes hold one player throughout.
- Settle rule built, ON by default (Nathan, 2026-12-10) (`tracking.settle_uncertain`, `settle_s` 1.0, `settle_max_overlap_iou` 0.0;
  config 2.33.0, `spana.tracks` 2.4.0): an uncertain track that stands alone for 1 s is one player from then on.
  Born uncertain: CERTAIN in place (`resolved_by` SETTLED). With a CERTAIN past: the track ends
  (`IDENTITY_SETTLED`) and a new CERTAIN track continues, naming the old one and its rivals as predecessors.
- DEV, rule on vs off, pass bar MET: silent transfers 0 -> 0 (7 transfers both), wrong-player frames 0 / 0 -> 0 / 0,
  no CERTAIN track holds two players, 0 wrong team / role answers. Uncertain share 0.176 -> 0.138. Team coverage
  FRESH_07 0.687 -> 0.732, FRESH_08 0.372 -> 0.505. Fragments 101 -> 104. Target correct time unchanged.
- Demo (looking only): uncertain 0.520 -> 0.359; team / role answers on 34.5 % -> 48.6 % of observed track-frames;
  first goalkeeper answer (GK_A on the purple keeper's later track, correct by eye). Target answer unchanged.
- DECIDED 2026-12-10 (Nathan): the rule is ON by default. OPEN: 36 % of demo track-frames
  still uncertain (crowds); a looser overlap bound and fewer ambiguous spawns are the next levers.

**TEAM ROLES ON + UNKNOWN DIAGNOSIS 2026-12-10** (branch `team/roles-and-unknown-coverage`, not merged;
`records/team_roles_2026-12-10/RECORD.md`; decision and pass bar in DECISIONS 2026-12-10, committed first).
- Roles on: `spana.teams` 1.2.0, config 2.32.0. Labels GK_A / GK_B / REFEREE_OTHER. Only a colour outlier from both
  kits gets a role; referee from the detector hint; keeper from the hint AND position votes (end-most, his team
  nearer), no memory of ends. Four new `team.role_gk_*` priors, not fitted; one DEV run.
- DEV pass bar MET: 0 wrong role, 0 wrong team of 2,108 answered; no v1.1 team answer changed. The former wrong
  GOALKEEPER on FRESH_08 T000049 is refused.
- Role coverage: FRESH_02 referee 0 -> 56 / 61. Goalkeepers 0 -> 0 (ROLE_POSITION_UNSURE on FRESH_05 and 08).
  FRESH_07 referees 0 (detector says player). Role ground truth is thin: 2 keeper ids, 5 referee ids.
- Demo diagnosis (looking only), 95,804 observed track-frames: no segment 53.8 % (confirmed but
  IDENTITY_UNCERTAIN 50.1 %, unconfirmed 3.6 %); TOO_FEW_CLEAN_FRAMES 3.5 %; COLOUR_OUTLIER 11.9 % (keepers 6
  segments, referees 8, odd pose / blur 7, off-pitch people 5, lighting 0); LOW_VOTE_SHARE 0.5 %; answered 30.4 %.
- TRACKING FINDING (for a separate task): the biggest UNKNOWN group is the tracker's own uncertainty, so no team
  rule was loosened and no outfield fix was built. It also starves the keeper position check (demo T000353: 23
  of about 1,188 frames judged). See also `records/target_reentry_demo_2026-12-10`.
- NEEDED: tracking fix for uncertainty; pitch context for "near his goal"; more role labels on DEV; detector
  class for referees on G3.

**BALL DETECTOR DIAGNOSIS 2026-12-08** (branch `detection/ball-flight-and-false-positives`, not merged;
`records/ball_detector_flight_fp_2026-12-08/RECORD.md`). Nothing in code or config changed.
- Ball in flight after a kick: a faint streak 2-3.5 diameters long; the detector gives no output (under 0.10 on 24
  of 45 flight frames; flight recall 0.576 on the 35 design files against 0.814 for a slow ball). Not resolution, not
  the threshold, not NMS: tiling and the retrained v2a weights do no better. Needs training data + blur augmentation.
- Kit followed as the ball (FRESH_32): blurred white shorts of ball size score 0.38-0.80.
- MEASURED `ball.score_min` 0.40 / 0.50 / 0.60 on all 35 design files (0.30 = ball-bar-v1: 39 wrong / 7,143):
  19 / 14 / 6 wrong SEEN, correct SEEN -3.4 % / -6.1 % / -9.2 %. 0.40 and 0.50 FAIL the acceptance rule (FRESH_23
  0 -> 6 / 5 wrong); 0.60 meets it. Flight recall FALLS with the threshold (0.576 -> 0.455): it buys silence, it does
  not find the ball. DEFAULT STAYS 0.30. Fitted on design material: a fresh unseen draw or a new match is needed
  before any value is switched on.
- RETRAINING PLAN written, waiting for Nathan: ~420 frames from 14 Game 2 clips (streaked balls, kit look-alikes,
  ordinary balls; person boxes to be checked by Nathan), motion-blur augmentation, training on Modal; FRESH_23-34
  and the other-match clips measure. Open decisions: Game 2 clips as training data (ends the independence of the
  ~32 unseen Game 2 minutes for that detector); Game 3 has no recorded training permission (excluded); permissions
  to be confirmed against the signed documents.

## Next tasks (2026-11-22)
1. **Ball: scoring tool BUILT (branch `evaluation/ball-score-v1`, not merged); next: score DEV on the Mac.**
   - DEV ball labels v1 frozen in `data/ball_labels/<clip>/v1` (Nathan, 0.1 s, 131 frames each):
     FRESH_02 129 seen / 2 hidden; FRESH_05 130 / 1; FRESH_07 124 / 7; FRESH_08 54 seen / 3 hidden / 74 out.
     No UNSURE, no other balls.
   - Score by CENTRE distance, not box IoU: FRESH_05 boxes are drawn ~1.5x the ball (centres within 1-4 px of the
     ball view on a spot check), so label box size is not truth for diameter.
   - Scorer built 2026-11-22: `tools/ball_score.py` + `config/ball_score.yaml` (hit radius 0.01 x frame height,
     set before any scoring; `records/ball_score_v1_2026-11-22`). Report only: coverage, wrong answers with the 95 %
     bound (OBSERVED / PREDICTED / all), hit distances, wrong frames. Tested on synthetic outputs and on a perfect
     tracker over the real frozen labels (coverage 1, 0 wrong on all 4 clips). NO real ball output scored yet.
   - Next (Mac): `detect --backend local --ball-out` + `spana.cli ball` on each DEV clip, covering every labelled
     frame (stride 1, or a stride dividing the label step), then
     `python -m tools.ball_score --clip data/ball_labels/<clip>/v1 <clip>.ball.json ... --out ball_score_dev.json`.
     Then set a pass bar and fit the `ball` priors on DEV (separate task).
   - FIRST DEV SCORE 2026-11-23 (`records/ball_score_dev_2026-11-23`): pooled coverage seen 0.64, wrong OBSERVED
     32 / 310 (bound 0.136); FRESH_05 / 07 good (0 / 2 wrong OBSERVED), FRESH_02 / 08 bad. Cause: sporadically
     detected false objects (heads / boots / spots) get confirmed and kept alive; they are seen on 25-37 % of their
     answered frames vs 63-94 % for the real ball. Ball output NOT fit for touches until fixed.
   - Fix built 2026-11-23 on `ball/seen-share-v1` (Nathan chose the seen-share rule; pass bar recorded first in
     DECISIONS 2026-11-23: 0 wrong OBSERVED pooled, FRESH_05 / 07 seen coverage down <= 0.05). Config 2.19.0
     (`ball.min_seen_share` 0.5 over `seen_share_window_s` 1.0), `spana.ball` 1.1.0. MEASURED 2026-11-23: FAILS the
     bar (5 wrong OBSERVED pooled, was 32; all wrong answers 122 -> 23; coverage F05 0.938 / F07 0.758 pass; F02
     0.27 -> 0.16). Not adopted. Next: diagnose the 5 remaining wrong frames (`records/ball_seen_share_2026-11-23`).
   - Player-aware step 1 built 2026-11-23 on `ball/player-aware-v1` (Nathan approved the ball layer reading player
     tracks; pass bar in DECISIONS 2026-11-23, recorded first): `spana.cli ball --tracks`, config 2.20.0
     (`ball.feet_zone_h` 0.20, `ball.reacquire_max_d` 3.0), `spana.ball` 1.2.0. MEASURED 2026-11-23: FAILS the bar
     (wrong OBSERVED pooled 5 -> 2, both FRESH_02; FRESH_07 coverage 0.734 < 0.740; F07 / F08 now 0 wrong OBSERVED).
     Not adopted (`records/ball_player_aware_2026-11-23`). Step 2 ("with player X" memory) not built yet.
   - Step 1 NARROWED 2026-11-23 (DECISIONS; last tracker-tuning round on these clips): block only on-body AND far
     rejoins, and starts on a body. MEASURED 2026-11-23: FAILS the bar on FRESH_02 only (3 wrong OBSERVED, all
     FRESH_02; FRESH_05 / 07 / 08: 0 wrong of 234, coverage 0.938 / 0.758 / 0.333). Pooled wrong OBSERVED 32 -> 3,
     all wrong answers 122 -> 19, seen coverage 0.636 -> 0.586. FRESH_08 coverage drop (0.463 -> 0.333) not
     diagnosed. Tracker tuning on these clips STOPPED. FRESH_02 = detector limit (a false object at a player's feet
     scoring like its small ball): detector data, not tracker rules. Nothing merged; merge decision with Nathan.
   - BALL PATH v1 built 2026-11-23 on `ball/path-v1` (Nathan's design decision: decide afterwards from both ends,
     never guess; DESIGN + pass bar committed before code, `records/ball_path_v1_2026-11-23`). Two passes:
     `spana.cli ball` (now `spana.ball` 1.3.0 with every sighting) then `spana.cli ball-path` (`spana.ball_path`
     1.0.0, config 2.21.0 `ball_path`): only stretches >= 0.5 s seen on >= 50 % of their frames are the ball, split at
     holes > 0.4 s and at far rejoins (amendment 1); overlapping stretches = CONFLICT; gaps recorded from both ends;
     no predicted positions. Replaces the seen-share rule (off) and the "with player X" memory (not built).
     MEASURED 2026-11-23 on the 4 clips: PASSES (0 wrong SEEN on each: 0/36, 0/123, 0/99, 0/60 on FRESH_08's
     every-frame labels; pooled 0/318, bound 0.94 %; coverage 0.279 / 0.946 / 0.798 / 0.370, at or above every earlier
     version). Reviewed twice, all findings fixed (code frozen at 3ab9829). UNSEEN CLIP (FRESH_03, labelled every
     1/30 s after the freeze, scored once, 2026-11-23): FAILS the bar, 4 wrong SEEN of 314 (1.3 %, bound 2.9 %),
     coverage 0.847. The four design clips overstated reliability. Settings not changed. Diagnosed: 3 of the 4 are the ball
     (label OUT marked too early; labels v2 frozen with the reason), 1 is a real near-rejoin error on the last frame.
     Re-score on v2: 1 / 314 (bound 1.5 %), coverage 0.839; weaker evidence than the v1 score (correction prompted by
     the disagreements). All 55 misses on the clip are detector misses. "0 wrong" is not met on unseen footage; a
     replacement bar (error budget on unseen clips; strict bar at event level) is NOT set yet (Nathan). MERGED to
     main 2026-11-23 as an improvement, not as meeting its bar (DECISIONS).
   - BALL BAR from 2026-11-23 (Nathan): 95 % upper bound on wrong SEEN <= 2 %, on unseen clips only, pooled. The path
     is on the edge of it (FRESH_03: 2.9 % on labels v1, 1.5 % on v2); more unseen clips needed.
   - BALL TILING built 2026-11-23 on `detection/ball-tiling-v1` (config 2.22.0, OFF by default): ball-only tiled
     detector pass, two frame-height tiles on 16:9, ~3x detection time. MEASURED 2026-11-23: FAILS the adoption
     rule, stays OFF. Pooled coverage 0.687 -> 0.706 (needed 0.737); FRESH_05 / 07 / 03 gain 0.02-0.06 with no new
     wrong answer, but FRESH_02 gets 42 wrong SEEN of 62 (coverage 0.279 -> 0.155) and FRESH_08 17 of 83. It also
     shows the ball path does not stop a steadily detected false object: its 0 wrong on the design clips depended on
     the untiled detector's false positives being sparse (`records/ball_tiling_v1_2026-11-23`). Not merged. Next
     lever: detector data (small balls, hard negatives), not resolution.
   - TILING FALSE-POSITIVE DIAGNOSIS (CODE TASK 2026-11-23, branch `ball/tiling-fp-diagnostic`, analysis only):
     `tools/diagnostics/ball_tiling_fp.py` + `config/ball_fp_diag.yaml` built and tested (what the tiled detector
     mistook for the ball on FRESH_02 / FRESH_08: source pass, tile overlap, new vs untiled, persistence, contact
     sheets, generic categories). RUN 2026-11-24 (`docs/BALL_TILING_FP_FINDINGS.md`): NOT a tiling / merge bug (146
     accepted false detections, all from one tile pass, none merged, none in the overlap, none at a seam, all
     reproduced); all 146 are NEW with tiling; 5 false objects on FRESH_02 and 1 on FRESH_08 lasting 0.6-2.8 s at
     density 0.63-0.97, not separable from the real ball by duration, density, size or score. The path's "brief
     false alarm" assumption fails for them. Categories (Nathan, from the contact sheets): equipment/cone, ONE physical
     object in 5 stretches / 129 frames across nearly all of FRESH_02 (a persistent false object), and
     crowd/background, 1 object / 17 frames (FRESH_08). Hard negatives to mine from TRAIN
     footage only: cones first, then crowd/background. No pipeline change; tiling stays off; not merged.
   - DETECTOR RETRAINING PLAN written 2026-11-24 (`docs/DETECTOR_BALL_RETRAINING_PLAN.md`, branch
     `detection/ball-retraining-plan`): a PROPOSAL, nothing built or decided. TRAIN footage only: more small-ball
     examples (mined from the path's holes / gaps), hard negatives (the tiled detector's own false ball detections on
     TRAIN footage; look-alikes left unboxed), and training at the scales used at inference; same recipe, runs v2a /
     v2b; checks on valid, DEV bench, the 5 DEV ball clips (untiled and tiled), the diagnosed objects, and an unseen
     clip against the 2 % ball bar. APPROVED 2026-11-24 with one change: ONLY THE MATCH BALL is boxed (spare balls
     get no box; `has-spare-ball` tag; version 2 audited for boxed spare balls first). Adoption rule recorded in
     DECISIONS before any work. Budget ~520 frames; a further TRAIN match is available if needed.
   - RETRAINING TASK 1 DONE 2026-11-24 (`records/detector_retrain_task1_2026-11-24`): `tools/detector_mine.py`
     (TRAIN-only miner: missed balls and tiled-only objects from video windows; spare-ball audit; scale report).
     Scale check: training is 1280 x 720 at 1.0x, ball 9 / 13 / 23 px; FRESH_02's ball reaches the detector at ~8 px
     (below the trained range), FRESH_08's at ~11.5 px (inside it: size does not explain FRESH_08). Spare-ball audit:
     31 ball boxes in 30 frames of version 2 reviewed by Nathan 2026-11-25: 30 match ball, 1 spare ball (TRAIN_M001
     f0020508, valid, second box; to be removed in task 3; the match ball in that frame is already boxed). NEXT: task 2 on Nathan's Mac (audit sheets, mining run on the
     three TRAIN videos, yield report). Nothing labelled or trained.
   - RETRAINING TASK 2 MINED AND REVIEWED 2026-11-28 (`records/detector_retrain_task2_2026-11-25`): the three TRAIN
     videos are 10-minute clips (3000-3600 s); the full broadcasts are no longer on Nathan's Mac. Mined every 30 s
     (`config/detector_mine.yaml`): 232 objects, 493 pictures, all reviewed by Nathan per picture. Match ball 348,
     nothing there 49, crowd/background 43, shin/sock 19, equipment/cone 14, boot/foot 11, spare ball 6, head 2,
     unclear 1. Only crowd/background reaches `min_per_category` 40; equipment/cone (the FRESH_02 failure) is THIN.
     CORRECTION 2026-11-29 (Nathan): every "equipment" answer, in these reviews and in the FRESH_02 diagnostic, was a
     player's JERSEY marked as the ball. New look-alike category `body/kit`; clip totals are equipment/cone 0,
     body/kit 14; the FRESH_02 failure type is body/kit (`docs/BALL_TILING_FP_FINDINGS.md` carries the correction).
     Full broadcasts mined 2026-11-29 (1288 objects); `tiled_only` (193 objects, 1149 pictures) reviewed by Nathan and
     checked against the mined pictures. YIELD BY SPLIT (clips + full tiled_only): train (M002 + M003) match ball 445,
     look-alikes 120 (crowd/background 50, body/kit 20, head 13, shin/sock 13, boot/foot 12, glove/hand 6,
     equipment/cone 6), spare ball 125; valid (M001) match ball 167, look-alikes 262, spare ball 83. Positives and
     valid meet the plan; TRAIN hard negatives do not (about 200 wanted, 40 per category; only crowd/background has
     40). DECIDED 2026-11-29 (Nathan): the Macarthur Rams v Western Rangers match becomes TRAIN_M004_MACARTHUR_RAMS
     (train); mined and its `tiled_only` reviewed the same day. FINAL TASK-2 YIELD (reviewed pictures): train match
     ball 535, look-alikes 300 (crowd/background 176, boot/foot 30, body/kit 20, shin/sock 19, glove/hand 18,
     equipment/cone 18, head 13, pitch marking 6), spare ball 527; valid match ball 167, look-alikes 262, spare ball
     83. Totals meet the plan; per category only crowd/background reaches 40 in train; body/kit stays at 20. The
     commonest non-match-ball object the tiled detector finds is a SPARE BALL.
   - RETRAINING TASK 3 STARTED 2026-11-29. Selection rules recorded in DECISIONS before selecting;
     `tools/detector_select.py` + `config/detector_select.yaml` (9 tests) turn the reviewed mining runs into
     `selection.json` (one entry per frame to export; caps per object and per split / bucket). Selection run on
     Nathan's Mac: at most 538 frames (train 410, valid 128; `records/detector_retrain_task3_2026-11-29`).
     `tools/detector_frames.py` (10 tests): `export` writes the selected frames as JPEGs from the source videos
     (sha256-checked) with proposed boxes from detector v1 (persons; at most one ball, never on a spare-ball or
     look-alike mark; the match-ball mark itself when the detector has nothing there); `upload` sends them to the
     project unreviewed, not added to the dataset, tagged `dataset:v3-new` + `mined:<bucket>`, resumable. Not yet
     run.
   - RETRAINING TASK 3, LABELS SETTLED 2026-12-02 (`records/detector_retrain_task3_2026-11-29/RECORD.md`): 527 frames
     exported, 518 new in the project (9 were version-2 frames), all in the Dataset in their match's split, all
     `reviewed` (sign-off on Nathan's statement, DECISIONS 2026-11-30). Nathan had run Roboflow AUTO LABEL on the
     batches, which replaced the mark-based ball boxes with detector v1's predictions (81 of 249 match-ball frames
     did not box the marked ball; boxes on marked look-alikes). Found by `detector_frames check`; ball labels
     rebuilt from the mining-review marks (`repair`), then 121 crops on 101 frames judged by Nathan on contact sheets
     (`fix-sheet` / `fix-apply`, two rounds). Final: preflight PASSED (`labels_20261201T181005Z.json`, on Nathan's
     Mac until pushed), `check` OK, no mined object boxed on some frames and not on others. Person boxes on the new
     frames are Auto Label's, looked over but not checked box by box. The version-2 spare-ball box (f0020508) is
     removed.
   - RETRAINING TASK 3 DONE 2026-12-02: DATASET VERSION 3 (`records/roboflow_version/version_3.json`,
     `nathans-workspace-9brdc/spana-elite/3`): 1345 images, train 938 (TRAIN_M002 / M003 / M004), valid 405
     (TRAIN_M001), test 2; same settings as version 2 (Fit 1280, no augmentation). After the first label check, three
     more contact-sheet rounds (172 crops in all) settled frames next to rejected marks and near-duplicate pairs with
     a ball box on one frame only; 15 mining-review "match ball" answers were overturned (mostly one spare ball
     rolling along the touchline in the TRAIN_M002 clip). 48 near-duplicates redundant for the ball set aside, 50
     moved-ball pairs kept (DECISIONS 2026-12-02). Final: preflight PASSED, `detector_frames check` OK, no frame with
     two ball boxes, no mined object boxed on some frames and not on others. `detector.dataset_version` still 2.
     NEXT: task 4, train v2a on version 3 with detector v1's recipe (rfdetr-medium, COCO, input 1280, 100 epochs,
     horizontal flip 0.5): Roboflow's default recipe for version 3 is exactly that.
   - RETRAINING TASK 4 STARTED 2026-12-02 (`records/detector_retrain_task4_2026-12-02`): Nathan's go-ahead; training
     `065c8d9b3382f94f9bfa` (v2a) running on version 3 with that recipe. `detector.model_id` unchanged (v1). NEXT:
     when it finishes, task 5: score v1 AND v2a on version 3's valid split (checks A to H), nothing tuned.
   - RETRAINING TASK 4 DONE, TASK 5 CHECKS A TO D DONE 2026-12-03 (`records/detector_retrain_task5_2026-12-02`): v2a =
     `nathans-workspace-9brdc/spana-elite-3-rfdetr-medium-t1` (102 min). Both detectors on version 3's 405 valid
     frames, confidence 0.50: ball recall 0.737 (v1) / 0.714 (v2a); 8-12 px 55 / 50 of 93; 12-16 px 101 / 99 of 120;
     background called ball 33 / 25; goalkeeper recall 0.640 / 0.820; player and referee recall level; referee
     precision 0.981 / 0.892. CHECK A FAILS: V2A IS NOT ADOPTED, `detector.model_id` stays v1. Breakdown: on the
     mined valid frames both find 25 of 79 balls; the loss is 7 balls on version-2 frames that now score just under
     0.50; at `ball.score_min` 0.30 the two are level (234 / 235 of 304). For the ball, v2a at full-frame scale is
     about the same detector as v1: the small-ball misses look like a limit of scale, not of data.
     OPEN, NATHAN TO DECIDE (nothing started): (1) checks G / H, v2a with TILING on FRESH_02 / 08 on the local
     backend (needs v2a's weights as a local model record): what the hard negatives were for; (2) v2b with scale
     copies (not built); (3) the parked tracker-side rules. Dataset version 3 stands whatever is chosen.
     DECIDED 2026-12-03 (Nathan): (1), checks G / H, as EVIDENCE ONLY (v2a stays not adopted; DECISIONS). Protocol
     recorded before any run (`records/detector_retrain_task5_2026-12-02/RECORD.md`): checks F / G / H for v2a on the
     five labelled DEV clips, untiled and tiled, existing player tracks, v1's saved runs as the comparison. BUILT:
     `tools/local_model_record.py` (`write`: a pinned local model record for a retrained detector; `agree`: local
     against the cached hosted predictions of the same model; 10 tests, 9 of 9 mutations caught). NOTHING MEASURED:
     footage and v2a's weights are on Nathan's Mac only. NEXT (Mac): step 0 of the record (download v2a's weights,
     export, `write`, `agree`; paste the agreement), then the runs, FRESH_02 / 08 first, and paste the scorer and
     diagnostic output. (2) v2b and (3) the parked tracker-side rules wait for that result.
     STEP 0 DONE 2026-12-03 (cloud session attached to the Mac): `models/rfdetr_v2a.json` (pinned); local v2a gives
     4082 of 4084 hosted boxes on the 405 valid frames (median IoU 0.956), as good as v1's local check. F / G / H
     runs on the Mac (`~/spana-ball-run/v2a/`).
     CHECKS F / G / H MEASURED 2026-12-03, ALL THREE FAIL (record as above; labels as frozen): F untiled pooled coverage
     0.687 -> 0.723 (needs 0.737), wrong SEEN 1 -> 13 (FRESH_08 10, FRESH_03 3); G tiled pooled coverage 0.706 ->
     0.764 (holds), wrong SEEN 60 -> 20 (FRESH_02 42 -> 0, FRESH_08 17 -> 18, FRESH_03 1 -> 2: fails); H: FRESH_02 no
     accepted false object (was 5), FRESH_08 one, a NEW background object v1 did not accept (v1's own is gone).
     Tiling stays OFF, v2a stays not adopted. The hard negatives worked at tile scale on the failure they matched
     (body/kit, FRESH_02). OPEN: (a) CLOSED 2026-12-03: FRESH_08 labels v2 are right (Nathan, after going through the frames; no v3);
     v2a's 10 untiled wrong SEEN on frames 277-296 are real errors (a ball reported at a player's foot while the
     ball is out of the picture; v1 untiled: 0); check F stands;
     (b) categories of the two FRESH_08 false objects (tiled:
     background spot; untiled: at a player's foot); (c) FRESH_03's wrong frames 288 / 348 not looked at; (d) NATHAN TO
     DECIDE the next step: v2b, more background hard negatives, or the parked tracker-side rules.
     (d) DECIDED 2026-12-03 (Nathan): the grass check, as the rule "off the grass AND still" (next bullet).
     Branch `detection/ball-retraining-plan` holds all of tasks 1 to 5 (merged to main 2026-12-04). The one spare-ball box of version 2 (TRAIN_M001 f0020508) is still to be removed.
   - BALL PATH RULE "OFF THE GRASS AND STILL" v1: BUILT 2026-12-03, NOT MEASURED, OFF BY DEFAULT (branch
     `ball/off-pitch-static-v1`, on top of `detection/ball-retraining-plan`; DECISIONS 2026-12-03; design, settings
     and pass bar written first in `records/ball_off_pitch_static_v1_2026-12-03/DESIGN.md`). A stretch is not the
     ball when every sighting was measured and none is on the grass mask AND it moves less than
     `ball_path.static_max_extent_d` 1.0 ball diameters after camera motion is removed. Why not the plain grass
     check: on FRESH_08 the real ball in the air is off the mask (92 of 162 labelled visible frames on it), so "off
     the grass" alone deletes real ball; exploration on the Mac (design clips, not a test) is in the design record.
     Built: grass measured in the ball pass (`spana.ball` 1.4.0, `on_grass` per sighting, `spana/ball/grass.py`,
     config section `ball_grass` = the `prelabel.grass` values copied as priors); rule in the path (`spana.ball_path`
     1.1.0: stretch keys `on_grass`, `extent_d`, `off_pitch_static`); config 2.23.0. Evidence for the offline path
     only, the tracker is unchanged. Unmeasured grass blocks the rule; it only removes answers.
     `tools/diagnostics/ball_tiling_fp.py` counts such a stretch as rejected. Tests: 22 new (rule 14, grass 7, ball
     document 1 extended), 15 of 15 mutations caught; full suite 892 passed, 2 known failures (`supervision` not
     installed). `records/ball_tiling_v1_2026-11-23/tiling_on.config.yaml` was brought to schema 2.23.0 (still
     default + ONE change; it could no longer load).
     DOES NOT COVER: false objects ON the grass (v2a's object at a player's foot on FRESH_08, FRESH_02's jersey)
     and false objects that move. Saved `spana.ball` 1.3.0 / `spana.ball_path` 1.0.0 files must be re-made
     (`ball`, then `ball-path`; the ball detections are reused).
     PASS BAR 1-3 MEASURED 2026-12-03 ON THE MAC, MET (design clips: a regression result, not independent
     evidence; `records/ball_off_pitch_static_v1_2026-12-03/RECORD.md`; protocol written before the runs): five
     labelled clips x four runs (v1 / v2a, untiled / tiled). Both FRESH_08 background objects removed (v1 tiled 17
     wrong SEEN -> 0, v2a tiled 18 -> 0; extent 0.16 and 0.06 diameters, no sighting on the grass); correct SEEN
     lost: 0 in all 20 run x clip pairs; rule off = the saved paths in all 20; nothing else was removed. The real
     ball in the air on FRESH_08 (0 sightings on the grass, extent 25-26 diameters) is kept. v1 untiled had to be
     re-detected (saved detections pre-date config 2.22.0 and are refused by `ball`); it reproduced the saved paths
     exactly. Still wrong with the rule on, as designed: FRESH_02 v1 tiled 42 (six still objects ON the grass,
     extent 0.25-0.81), FRESH_08 v2a untiled 10 (at a player's foot), FRESH_03 1-3.
     UNSEEN CLIP FRESH_09 MEASURED 2026-12-03 (labels v1 by Nathan, every frame, 391 frames, frozen on the Mac before
     any inference; protocol written first; record as above): BAR MET, TRIVIALLY: no correct SEEN lost in any of the
     four runs because the rule removes NOTHING on this clip. It does no harm here; its only evidence of helping is
     FRESH_08 tiled (design clip). In the default configuration (v1 untiled) it changes no answer on any of the six
     labelled clips. DECIDED 2026-12-03 (Nathan): IT STAYS OFF (DECISIONS); next is the spare-ball rule.
     WHAT FRESH_09 SHOWS INSTEAD, THE LARGEST KNOWN BALL ERROR: a SPARE BALL lying still ON THE GRASS beside the goal
     is taken as the ball while the match ball is out of the picture. Wrong SEEN on FRESH_09: v1 untiled 107 of 205
     answers (coverage 0.370), v1 tiled 185, v2a untiled 18 of 157 (coverage 0.525), v2a tiled 122. The adopted
     configuration is far outside the ball bar (<= 2 %) on this clip. This is parked follow-up (1), the movement rule
     for objects on the grass; the spare-ball stretches' extent is 0.4-10.5 diameters, so stillness as measured
     here would not catch them all (cause of the large values not examined). FRESH_09 is no longer unseen;
     FRESH_10 is the one unused clip left. FRESH_09 labels v1 are in git (pushed from the Mac, 7da6ce5, then picked
     onto this branch; sha256 checked).
     (Earlier note, done:) NEXT, NATHAN: label an unseen clip (FRESH_09 or FRESH_10) with
     the ball labeller; then the rule is run on it (no correct SEEN lost) and switched on by a decision of its
     own. v2a and tiling decisions are unchanged. Mac checkout: 061bfab (`detection/ball-retraining-plan`
     fast-forwarded there, Nathan's approval); outputs `~/spana-ball-run/ops/`.
   - BALL PATH RULE "SPARE BALL" v1: BUILT 2026-12-03, MEASURED, ON BY DEFAULT SINCE 2026-12-04 (Nathan: "yes,
     switch it on"; DECISIONS 2026-12-04; needs `ball --tracks`, without player tracks it removes nothing) (branch `ball/spare-ball-v1`, on
     top of `ball/off-pitch-static-v1`; DECISIONS 2026-12-03; exploration, design, settings and pass bar written
     first in `records/ball_spare_ball_v1_2026-12-03/DESIGN.md`). This is parked follow-up (1). A confident stretch
     is a spare ball, not the ball, when ALL hold: STILL (moves less than `ball_path.still_max_move_d` 1.5 ball
     diameters within `still_window_s` 0.25 s, camera motion removed), NEVER SEEN MOVING (not linked, directly or
     through still stretches, to a stretch that moved: `link_max_wait_s` 0.5, `link_max_d` 3.0) and NO PLAYER NEAR
     (no observed player box within `spare_min_player_gap_d` 10 diameters on any sighting). Nathan chose this form
     ("Add player guard") over his rule as stated: explored on the six labelled clips, stillness alone deletes real
     ball at a player's feet (49 correct SEEN, v1 untiled), and the link test alone keeps all real ball only at a
     setting 0.4 diameters from linking the spare ball to the match ball. The whole-stretch extent of rule 2b is
     not used: under FRESH_09's pan the camera estimate drifts (spare ball extent 6.4-10.5 diameters).
     Built: nearest observed player box measured in the ball pass, only with `--tracks` (`spana.ball` 1.5.0,
     `player_gap` per sighting, `spana/ball/players.py`); rule in the path (`spana.ball_path` 1.2.0: stretch keys
     `move_d`, `player_gap_d`, `moved`, `spare_ball`); config 2.24.0. Evidence for the offline path only, the
     tracker is unchanged. A ball pass without player tracks blocks the rule; it only removes answers.
     `tools/diagnostics/ball_tiling_fp.py` counts such a stretch as rejected. Tests: 25 new (rule 20, player
     distance 4, ball document / command 2 extended), 22 of 22 mutations caught (one only after a test was
     tightened); full suite 916 passed, 2 known failures (`supervision` not installed). The three older measurement
     configs under `records/` were brought to schema 2.24.0 (still default + their stated changes).
     The settings are priors stated AFTER the exploration: the six labelled clips are DESIGN clips. Simulated there
     (saved runs, not this code): every FRESH_09 spare-ball stretch removed in all four runs (v1 untiled 109 of 110
     wrong labelled sightings), no correct one lost.
     DOES NOT COVER: a false still object next to a player (FRESH_02's jersey object under tiling, FRESH_08's foot
     object), a spare ball someone carries or rolls. KNOWN COST: a match ball lying still with no player within
     the guard distance for a whole stretch and never linked to movement is removed until it is played.
     Saved `spana.ball` 1.4.0 / `spana.ball_path` 1.1.0 files must be re-made (`ball --tracks`, then `ball-path`).
     PASS BAR a-c MEASURED 2026-12-03 ON THE MAC (checkout fast-forwarded to 730b344 on Nathan's approval; protocol
     written first; `records/ball_spare_ball_v1_2026-12-03/RECORD.md`; six DESIGN clips x four runs: a regression
     result, not a test). b MET: 0 correct SEEN lost in all 24 run x clip pairs. c MET: rule off = the saved paths
     in all 24. a MET in three runs: FRESH_09 wrong SEEN v1 untiled 107 -> 0, v1 tiled 185 -> 0, v2a untiled
     18 -> 0. v2a tiled 122 -> 45: the still spare-ball stretch is removed, but 45 wrong SEEN remain on a stretch
     where ONE hypothesis is the match ball and then sits on the spare ball (it moved, so the rule keeps it; a
     tracker hand-over, not a stretch-rule matter; v2a and tiling are not adopted). Adopted configuration (v1
     untiled), six clips: wrong SEEN 108 of 837 answers -> 1 of 731. Also removed: FRESH_02's still object under v1
     tiling where no player is near (wrong 42 -> 31, 24 correct SEEN gained from CONFLICT). Every removed stretch is
     FALSE by the labels. Outputs `~/spana-ball-run/spare/`.
     UNSEEN CLIP FRESH_10 MEASURED 2026-12-04 (labels v1 by Nathan, every frame, 391 frames: VISIBLE 376, HIDDEN 15;
     frozen before any inference, in git; protocol written first; record as above): BAR MET, no correct SEEN lost
     in any of the four runs; the rule removed nothing (the clip is a dead ball at a player's feet, no spare ball).
     Not a trivial pass: in v1 untiled / tiled every stretch on the real ball is still and never linked to movement
     and is kept ONLY by the player guard; the rule without the guard would have removed all 55 / 119 correct SEEN.
     Evidence of benefit is still FRESH_09 (and FRESH_02 tiled), design clips. Adopted configuration on FRESH_10:
     56 answers on 391 frames (coverage 0.146), 1 wrong (bound 8.2 %: the clip cannot show the 2 % ball bar).
     The whole recorded pass bar is met. SWITCHED ON 2026-12-04 (`ball_path.spare_ball: true` in
     config/default.yaml). No unused labelled clip is left: any further test needs new clips. The Mac checkout
     (730b344) still has the old default. MERGED TO MAIN 2026-12-04 together with `ball/off-pitch-static-v1` and
     `detection/ball-retraining-plan` (DECISIONS; main had not moved; full suite 916 passed, 2 known failures).
     OPEN: low coverage on a dead ball in a crowd (FRESH_10: 56 of 391). OPEN: the match-ball-to-spare-ball hand-over
     inside one hypothesis (seen in v2a tiled only).
   - UNSEEN FOOTAGE OF GAME 2, IN PROGRESS (Nathan 2026-12-04: "Start step 4 and then step 2"; branch
     `evaluation/ball-unseen-g2-v1`; protocol, picks and how results are read written BEFORE cutting or running:
     `records/ball_unseen_g2_2026-12-04/RECORD.md`). Part A: six new 13 s clips of restarts from the first half
     (FRESH_11 ... FRESH_16: goal kick, free-kick delivery, throw-in, two corners, free-kick restart), picked from
     contact sheets only, cut at 30 fps, labelled every frame by Nathan, frozen before inference. Part B: the second
     half (stream 4030 s to the end, ~52 min) in the adopted configuration at 30 frames a second, as consecutive
     ~13 min files run one by one on the Mac (8 GB, `detect` cannot resume); 12 windows of 5 s (3 per file, seed
     20261204) drawn before the run and labelled by Nathan; nothing of the run is scored or shown until the labels
     are frozen. Deciding pool for the ball bar: FRESH_10 + the six clips + the twelve windows. Tool:
     `tools.label_pack --window START:STOP` (packs of windows inside a longer video, frame indices unchanged).
     DONE SO FAR (Mac, main b97f5fc): the six clips cut (390 frames each) and their label packs built
     (`~/spana-ball-run/unseen_g2/packs/<clip>/index.html`); the half cut into four files G2H2_S0 ... S3
     (stream 4029.62 s to the end); the twelve windows drawn and recorded (`windows.json`); the half run STARTED
     2026-12-05 08:43 Mac time, detached and kept awake (`runs/unseen_g2/run_half.sh`, log `run_half.log`, restart
     skips finished steps), about half a day. NOT DONE: no clip labelled or run; the window packs wait for this
     branch on the Mac (commit 05a55f3 fetched and shown to Nathan, not merged); nothing scored.
     2026-12-05: the half run FINISHED (all four files, 21:31 Mac time, no failure; not read). Nathan exported
     hand labels for FRESH_11 / 12 / 13. At his request FRESH_15 / 16 get boxes pre-drawn by detector v2a tiled
     (amendment 1 of the record, DECISIONS 2026-12-05): model-assisted, reported separately, out of the deciding pool.
     WITHDRAWN the same day (Nathan: "disregard"): no boxes made, nothing written or read; original protocol stands.
     2026-12-06 (Mac time): Nathan approved merging 05a55f3 on the Mac (main there fast-forwarded to it); the four
     window packs are built (`~/spana-ball-run/unseen_g2/packs/G2H2_S0 ... S3`, 450 frames each, 3 windows per
     pack). WAITING ON NATHAN: labels for FRESH_14 / 15 / 16 and the four window packs. Then freeze all, run the
     six clips, score, record.
     Same day, at Nathan's request the four WINDOW packs get boxes pre-drawn by detector v2a tiled (amendment 2,
     DECISIONS 2026-12-06): the windows become a model-assisted estimate; the bar is decided on FRESH_10 + the six
     hand-labelled clips.
     RESULT 2026-12-05 (record as above): THE BALL BAR IS NOT MET. Hand-labelled deciding pool (FRESH_10 + six
     clips): 38 wrong of 1197 SEEN = 3.2 %, bound 4.1 % (bar 2 %). Twelve random windows (model-assisted labels):
     70 of 1415 = 4.9 %, bound 6.0 %, coverage 0.84. Four episodes carry 100 of the 108 wrong answers (FRESH_13
     throw-in 24, FRESH_14 corner 10, window after the second-half kick-off 28, window at stream 5724 s 38); the
     other clips / windows are at 0-3 wrong. NOT EXAMINED yet: what the path followed in those episodes. Whole
     half, unlabelled: SEEN on 62.3 % of 94,563 frames; quiet spells median 0.07 s, p90 1.1 s, 42 over 5 s (14 %
     of the half), longest 33 s; the run took 12 h 48 min on the Mac without failure. Mac checkout is on branch
     `evaluation/ball-unseen-g2-labels-v1` (994a72b: main + tool + labels). NEXT (Nathan to choose): examine the
     four episodes (this makes the material design material).
     EXAMINED 2026-12-06 (Nathan: "yes, examine the four episodes"; record, section Diagnosis; the clips and
     windows are now design material): all four are one failure. A still object that is not the match ball (a
     spare ball by a spectator, a ball behind the fence, twice a white object at the foot of a goalpost) is kept
     ONLY by the player guard of the spare-ball rule (a person within 10 diameters on any one sighting: nearest
     0.0 / 1.1 / 7.8 / 8.1 d). In three of the four the real ball is tracked and moving at the same time. Labels
     right in all four. OPEN, for Nathan: (1) a still stretch overlapping a moved one is spare regardless of the
     guard; (2) a tighter guard; (3) both. Not built. Any change needs new unseen footage.
   - SPARE BALL, "MOVING RIVAL" BUILT 2026-12-06 (branch `ball/spare-ball-v2`, stacked on the evaluation branch;
     Nathan chose "Movement rule only" after the evidence contradicted the tighter guard: waiting match balls have
     people FARTHER away than the spare balls, it would remove 522 correct answers). Design and pass bar recorded
     before code (`records/ball_spare_ball_v2_2026-12-06/DESIGN.md`, DECISIONS 2026-12-06): a confident, still,
     never-moved stretch that shares a frame with a confident stretch that moved is a spare ball whatever the
     player guard says. Config 2.25.0 `ball_path.spare_moving_rival` (OFF in default), `spana.ball_path` 1.3.0
     (+ `moving_rival`), no new threshold. Tests: `tests/test_ball_path.py` class MovingRival (10), full suite 925
     passed; six mutations of the rule all caught. NOT MEASURED yet: needs this branch on the Mac (saved ball
     documents of the 13 labelled clips and four half files; measurement config `rule_on.config.yaml` there).
     Known to remain: FRESH_14's ball behind the fence (no moving rival).
     MEASURED 2026-12-06 (`records/ball_spare_ball_v2_2026-12-06/RECORD.md`; Mac checkout a74e5e3; saved ball
     documents, 13 clips + 4 half files): b / c / d MET (no correct SEEN lost, wrong not higher anywhere, rule off =
     saved paths). a NOT MET AS WRITTEN on FRESH_13 only: the spare-ball stretch is removed with its 24 wrong
     answers, but 8 answers on the REAL ball (in the thrower's hands, 31-40 px wide) are 10.9-14.8 px from the label
     centre and counted wrong by the fixed 10.8 px radius; they were CONFLICT before. Pooled wrong 109 / 3343 ->
     25 / 3507, correct SEEN +248. 2026-12-04 material: hand-labelled pool 38 / 1197 -> 22 / 1396; windows
     70 / 1415 -> 2 / 1380 (REGRESSION on design material, not the 2 % bar). Half: 64 still stretches removed,
     SEEN 62.3 % -> 64.1 %. Switch still OFF: Nathan decides. OPEN: the scorer's fixed hit radius is smaller than
     a close-up ball; FRESH_14's fence ball.
     SCORER 2026-12-06 (`qa/ball-score-size-tolerance`, DECISIONS; `records/ball_score_size_tolerance_2026-12-06/
     RECORD.md`): hit tolerance = max(0.01 x frame height, 0.7 x labelled radius), labelled radius = max(w, h) / 2;
     k = 0.7 chosen by Nathan (hand-drawn boxes are 1.2-1.8x the ball). Rescored on the saved paths: scale 0
     reproduces the old scores exactly; 1457 / 4954 labels raised; 0 regressions (changes: FRESH_16 frame 5 and
     the 8 of FRESH_13, all wrong -> hit on balls of radius > 22 px). Pooled rule off 109 -> 108 / 3343, rule on
     25 -> 16 / 3507. Pass-bar item a is MET as written with the new scorer (b, c, d unchanged: met).
     SWITCHED ON 2026-12-06 (Nathan, DECISIONS; `ball/spare-moving-rival-on`): `ball_path.spare_moving_rival: true`
     in config/default.yaml. OPEN: FRESH_14's fence ball; the 2 % bar needs new unseen footage.
     MERGED TO MAIN 2026-12-06 (Nathan, DECISIONS): `ball/spare-moving-rival-on`, which holds
     `evaluation/ball-unseen-g2-v1` + its labels branch, `ball/spare-ball-v2` and `qa/ball-score-size-tolerance`
     (main had not moved; full suite 938 passed, 2 known failures for a missing package in the cloud container).
   - FENCE BALL (FRESH_14), `ball/hypothesis-link`, 2026-12-06: diagnosed as NOT a pitch-boundary case. The corner
     ball and its own flight are the same tracker hypothesis but were not linked (wait 0.533 s vs 0.5, 11 diameters
     vs 3.0), so the corner ball was never `moved` and the fence ball had no moving rival. Nathan chose option A:
     "hypothesis link" (`ball_path.link_same_hypothesis`, wait `link_hypothesis_max_wait_s` 1.0 = ball.lost_max_s).
     BUILT, OFF (spana.ball_path 1.4.0 with `hypothesis_link`, config 2.26.0). Rule and pass bar:
     `records/ball_hypothesis_link_2026-12-06/DESIGN.md`.
     MEASURED 2026-12-06 (`RECORD.md` there): PASS BAR NOT MET, the rule stays OFF. a / b / d met (FRESH_14:
     11 / 192 -> 1 / 351 wrong, +169 correct SEEN), c NOT met: FRESH_09 0 -> 32 wrong. There the tracker hands the
     identity of a still object to the match ball 430 px away after 0.5 s, so the still object counts as played and
     is kept. A tracker identity across a far rejoin is not evidence of the same object; no distance limit is
     proposed (it would be fitted to two clips). FRESH_14's 10 wrong answers remain. NEXT: Nathan to choose.
     2026-12-06, `ball/still-rivals`: Nathan chose option D, "still rivals" (`ball_path.still_rivals_silent`): a
     ball-answer stretch that never moved and shares a frame with another such stretch answers on none of its
     frames. BUILT, OFF (spana.ball_path 1.5.0 with `still_rival`, config 2.27.0). Rule and pass bar:
     `records/ball_still_rivals_2026-12-06/DESIGN.md`.
     MEASURED 2026-12-06 (`RECORD.md` there): PASS BAR MET, a / b / c / d. FRESH_14 11 / 192 -> 1 / 182, no correct
     SEEN lost anywhere; pooled 16 / 3507 -> 6 / 3497 (six single frames left). Unlabelled half: 12 still rivals,
     1,577 frames SEEN -> UNKNOWN (64.1 % -> 62.4 %), right or wrong not known.
     SWITCHED ON 2026-12-07 (Nathan, DECISIONS): `ball_path.still_rivals_silent: true` in config/default.yaml.
   - NEW UNSEEN CLIPS FOR THE BALL BAR, `evaluation/ball-unseen-g2-random-v1`, 2026-12-06
     (`records/ball_unseen_g2_random_2026-12-06/RECORD.md`): six 13 s clips of Game 2's first half drawn at RANDOM
     (seed 20261206; FRESH_17..22 at 381 / 1206 / 1522 / 1685 / 1956 / 2531 s), protocol and draw recorded before
     cutting. Cut, packs built (390 frames each, `~/spana-ball-run/unseen_g2_random/packs/`), nothing run on them.
     AMENDMENT 1 (2026-12-07, Nathan): labels MODEL-ASSISTED, boxes pre-drawn by detector v2a tiled, he checks every frame.
     2026-12-07: labels frozen (FRESH_17 by hand, 18..22 model-assisted; Mac commit 4f26e7f), `still_rivals_silent`
     ON, configuration line written.
     RESULT 2026-12-07: BALL BAR NOT MET, narrowly. Pooled 29 wrong / 1,504 SEEN = 1.93 %, bound 2.62 % (bar 2 %);
     coverage 0.71. 16 of the 29 are one still object beside a player on FRESH_17 (the hand-labelled clip), with
     no rival stretch; the other 13 are single frames / short runs on the tracked ball's own stretches. The six
     clips are design material now. NEXT: Nathan to choose.
   - ERROR CLASSES OF THAT RUN, 2026-12-07 (branch `ball/unseen-g2-error-classes`, not merged;
     `records/ball_unseen_g2_error_classes_2026-12-07/RECORD.md`). FRESH_17..22 are DESIGN MATERIAL (DECISIONS).
     Class A (16): a still false object at the picture edge, kept by the player guard, answered 0.1 s after the ball
     was tracked moving 1,100 px away. Rule "still jump" (`ball_path.still_jump_silent`, config 2.28.0, path 1.6.0).
     Class B (13) is five things: 3 one-frame swaps onto another detection, rule "outlier sighting"
     (`ball_path.outlier_silent`, config 2.29.0, path 1.7.0); 2 WRONG LABELS (FRESH_18 208, FRESH_20 217);
     3 frames labelled HIDDEN where the ball is found on the labelled line (FRESH_20 254-256); 3 detector box
     errors of 14-20 px; 2 lone / last sightings on a nearby object. The last 10 are not path errors, not fixed.
     BOTH SWITCHES OFF by default. Measured on the saved ball documents (design material, not a bar result):
     six clips 29 / 1504 -> 10 / 1485 with both on (jump alone 13 / 1488, outlier alone 26 / 1501), 17 earlier
     files 6 / 3497 unchanged, correct SEEN lost 0 everywhere, switches off = fb3818f exactly on all 23 files.
     UNSEEN BUDGET: 35.7 min of the first half of Game 2 never drawn, viewed or labelled; a fresh draw of six
     clips gives ~1,500 SEEN answers; at a true 1 % wrong rate ~1,300 answers give a 90 % chance to meet the bar
     if errors were independent (they cluster: 10-12 clips would be safer).
     NEXT (Nathan): switch decisions for the two rules; approve a fresh unseen draw; the two wrong labels and the
     HIDDEN judgement; detector items as a detector task.
   - FROZEN for the unseen Game 2 draw v2, 2026-12-07 (branch `evaluation/ball-unseen-g2-random-v2`):
     `still_rivals_silent`, `still_jump_silent`, `outlier_silent` ON; `ball_occlusion.enabled` OFF. Config sha256
     7ca140b7...2837. Suite 1,012 passed, 2 known failures. Known quirk left in: an outlier frame still counts
     toward `move_d`. NOTHING in code, config or scorer changes until the draw is scored.
   - RESULT 2026-12-08: BALL BAR MET on the frozen unseen draw v2
     (`records/ball_unseen_g2_random_v2_2026-12-07/RECORD.md`, branch `evaluation/ball-unseen-g2-random-v2`, not
     merged). 23 wrong SEEN / 2,161 = 1.06 %, 95 % binomial upper bound 1.51 % (< 2 %); twelve random clips
     FRESH_23..34, frozen config, one run, nothing changed after the freeze. CAUTIONS: clip-level bootstrap
     bound 2.23 % (information); FRESH_32 holds 10 of 23 (a player's white shorts followed as the ball while
     the ball is out), FRESH_30 holds 8 (kicks); three clips have no ball and add no answer; nine clips
     model-assisted labels; same match as the design material. Classes: still object 0, single frame / short
     run 7, kick / flight 6, moving non-ball object 10; first wrong layer the detector in all. OCCLUSION side
     measurement: anchored 73 / 74 MET, wrong anchor 0 / 36 MET, SEEN identical MET; free 35 / 40 = 87.5 % NOT
     MET, 8 OUT inferences NOT MET (both follow wrong SEEN answers of the path); switch stays OFF. No HIDDEN
     best-guess points in the labels. FRESH_23..34 ARE DESIGN MATERIAL NOW. About 32 min of Game 2 still unseen.
   - FROZEN for the unseen Game 2 draw v2, 2026-12-07 (branch `evaluation/ball-unseen-g2-random-v2`):
     `still_rivals_silent`, `still_jump_silent`, `outlier_silent` ON; `ball_occlusion.enabled` OFF. Config sha256
     7ca140b7...2837. Suite 1,012 passed, 2 known failures. Known quirk left in: an outlier frame still counts
     toward `move_d`. NOTHING in code, config or scorer changes until the draw is scored.
   - UNSEEN GAME 2 DRAW v2, 2026-12-07 (`records/ball_unseen_g2_random_v2_2026-12-07/RECORD.md`): protocol
     committed before the draw (99335a3); twelve random 13 s clips FRESH_23..34 drawn (seed 2026120702) and cut,
     checksums in the record; label packs built. WAITING FOR NATHAN'S LABELS (by hand, or on boxes pre-drawn by
     detector v2a tiled, which is not the detector under test; HIDDEN frames with a best-guess point). The
     pipeline under test has not run on any of the twelve and does not until the labels are frozen in git.
     Then: one run, ball bar (primary), occlusion side measurement (secondary).
   - FREEZE SHEET, 2026-12-07 (branch `evaluation/freeze-sheet-v1`, records only;
     `records/freeze_sheet_2026-12-07/RECORD.md`). WAITING FOR NATHAN'S SWITCH DECISIONS before the frozen
     unseen draw. Bar item 2 corrected (definition error, threshold unchanged): wrong anchor 9 / 954 = 0.94 %
     on the design files, not independent. Recommended: `still_rivals_silent` stays ON, `still_jump_silent`
     and `outlier_silent` ON, `ball_occlusion.enabled` stays OFF (side measurement on the draw). Draw: 35.7
     min never viewed; 12 random 13 s clips proposed (~3,000 SEEN, 47 wrong allowed); at the 1.93 % of the
     only unseen run the pool could not supply the bar, so the draw needs the two path switches on.
   - BALL OCCLUSION ANCHOR RELEASE (v2), 2026-12-07 (branch `ball/occlusion-anchor-release`, on top of
     `ball/occlusion-inference`, not merged; `records/ball_occlusion_anchor_release_2026-12-07/RECORD.md`).
     ACCEPTANCE BAR NOT MET: item 2 (wrong anchor) 50 / 954 = 5.2 % against <= 2 %, unchanged; it is decided
     by the anchor at the vanish, which no release rule changes. Items met: inside the region anchored
     92 / 99 = 92.9 % (was 50.9 %), free 142 / 143 = 99.3 % (was 76.5 %); OUT inferences 0 (was 34); SEEN and
     path score identical. `ball-state` v2 (`spana.ball_state` 1.1.0, config 2.31.0, switch still OFF) reads
     the ball document too: an inference is WITHDRAWN whole when ball-tracker sightings appear outside its
     region on 2 frames in 0.2 s (SEEN_ELSEWHERE) or the ball is seen again outside it (REAPPEARED_ELSEWHERE);
     edge margin (OUT_OF_PICTURE); short gaps tagged. Coverage given up: VISIBLE-missed frames with a position
     31.8 % -> 11.9 %, HIDDEN frames 21.6 % -> 8.2 %. Handed on: DETECTOR misses the ball for 1-6 frames at a
     kick; PATH refuses real same-hypothesis flight sightings after a kick (FRESH_11 318-325). OPEN (Nathan):
     the meaning of bar item 2; the switch (not ready); anchor geometry. Suite 1,012 passed, 2 known failures.
   - BALL OCCLUSION INFERENCE v1, 2026-12-07 (branch `ball/occlusion-inference`, on top of the error-class branch,
     not merged; `records/ball_occlusion_inference_2026-12-07/{DESIGN,RECORD}.md`). New SEPARATE stage
     `spana.cli ball-state --path --tracks` -> `spana.ball_state` 1.0.0 (SEEN = the path's / OCCLUDED_ANCHORED /
     OCCLUDED_FREE / LOST / UNKNOWN, radius, occlusion log). Config 2.30.0 `ball_occlusion`, `enabled` OFF, priors
     not fitted. Path, tracker, detector, scorer unchanged. NO CONSUMER.
     MEASURED on 23 DEV files (design material): SEEN identical off / on everywhere (35 / 5,001, 4,966 correct).
     2,607 occlusions: anchored 959, free 922, unknown 726. Reacquired inside the radius 1,366 of 1,654 = 82.6 %
     (anchored 72.8 %, free 93.0 %; mostly 1-3 frame gaps). Wrong anchor 50 of 954. HIDDEN-label frames given a
     position 74 of 346. On VISIBLE frames the path misses (the only position truth) the label is inside the
     radius on 393 of 644 = 61 % (anchored 51 %), median error 37.5 px; 34 inferred positions on OUT frames.
     NOT GOOD ENOUGH TO CONSUME. First thing to look at: an anchored ball that really leaves the player (a kick
     the detector misses) is followed for up to 4 s (FRESH_11, 15, 17).
     LABEL GAP: HIDDEN labels carry no position (1 of 346), so hidden positions cannot be scored.
     NEXT (Nathan): keep OFF; decide whether to diagnose the anchored failure; hidden-ball labels.
   - PARKED UNTIL THE RETRAINING IS FINISHED (Nathan, 2026-11-29: "remember these steps and we will return to it
     afterwards"). Spare balls are the commonest thing the tiled detector finds that is not the match ball, and the
     detector alone cannot reliably tell a still spare ball from a still match ball. Three follow-ups, in this order:
     (1) BALL TRACKER / PATH, MOVEMENT RULE: a ball first seen standing still and never seen moving (camera-compensated)
     is a spare ball and ignored; a ball seen moving that comes to rest is still the match ball; of two balls the one
     that has moved wins. (2) GRASS CHECK as a second signal in the ball layer: reuse the dataset tools' grass mask
     (`spana/dataset/review_flags.py` ball_offpitch, `prelabel.grass` settings); a ball not on grass is never the match
     ball. Does not separate balls on grass just outside the touchline. (3) PITCH-LINES LAYER (INTERFACES: pitch
     context NOT DEFINED): find the lines, fit the pitch per frame, "inside the lines" rule; needs pitch-line labels on
     DEV frames; a project of its own, also the basis for positions / heat maps. For (1) and (2): rule, settings and
     pass bar recorded BEFORE building, judged only on unseen clips. Nothing built.
     2026-12-03: the grass part of (2) and the stillness part of (1) are built together for OFF-grass objects only
     (bullet above; the plain form of (2), "not on grass = never the match ball", was found to delete real ball in
     the air and is NOT built). Still parked: a movement rule for objects ON the grass (spare ball), and (3).
     2026-12-03, later: the movement rule (1) is built with a player guard (`ball/spare-ball-v1`, bullet above),
     not measured. Still parked: (3).
     AT THE PLAN'S STOP POINT: Nathan decides about more TRAIN footage. The answers were checked
     against the mined pictures (`detector_mine review-apply`; M001 uses `review_M001_v2.txt`). Nathan
     re-downloaded the three full TRAIN broadcasts (next: mine them) and offered two more matches, both with
     permission for TRAIN or DEV (`records/dev_permissions/DEV_PERMISSIONS_2026-11-28.md`): Game 2 again, which
     stays DEV, and a NEW match, Macarthur Rams v Western Rangers (held unassigned until 2026-11-29, see below). Nothing labelled or trained.
     Next lever for coverage: tiling for the football detector. Touches v1 (unmerged) reads `spana.ball` OBSERVED: it must be switched to the path's SEEN frames, and
     its `possession` section becomes config 2.22.0 on merge (2026-12-03: 2.22.0, 2.23.0 and 2.24.0 are taken; the next
     free number at merge time).
   - CORRECTION 2026-11-23: FRESH_08 re-scored on Nathan's every-frame labels (ball labels v2, 391 frames; on his
     Mac, not yet pushed): 2 wrong OBSERVED of 59 (frames 361-362, ball out of the picture), not 0; coverage 0.352;
     77 of 162 visible frames have no answer. The every-3rd-frame labels missed the 2 errors, so FRESH_05 / 07's
     "0 wrong" may hide the same.
     If touches v1 merges after this, its `possession` section becomes config 2.21.0.
2. **Possession / touches v1: review and merge decision.**
   - The work is on `origin/possession/touches-v1` (160e1b0, not merged; another session). It has QA on scripted
     scenes only; no DEV touch labels exist.
   - It claims config 2.18.0, which main now uses for the `team` section. On merge it must take the next free
     version (2.19.0), the same rule as the ball and team merges.
   - It needs scored ball tracks first (task 1) to mean anything on DEV.
3. **Team classification v1.1: Nathan's coverage review.**
   - On main, answers TEAM_A / TEAM_B / UNKNOWN only. DEV held out 0 wrong of 2,052, bound 0.146 %.
   - Coverage: FRESH_02 0.67, FRESH_05 0.84, FRESH_07 0.69, FRESH_08 0.37.
   - Nothing consumes `spana.teams` yet. Linking's team input stays unwired until decided.
   - Roles ON since 2026-12-10 (`records/team_roles_2026-12-10`); goalkeepers still unanswered on DEV.
4. **Target identity: parked** at the reviewer baseline of 0.879 correct, 0 wrong, 6.48 actions / min, until re-ID
   separates same-kit teammates.
   - `tracking.appearance_doubt_link` stays off, and transitive predecessors are not built (DECISIONS 2026-11-22).
   - The remaining effort is contact track changes, a player-tracking matter with no generic fix found
     (`records/contact_continuity_diag_2026-11-22`).
5. **Re-ID:** v2 stays, and the adoption rule is unchanged (all tests held out). The lever is more TRAIN identities
   for same-kit separation.
6. **Housekeeping:**
   - `origin/infra/modal-reid-train` 7dd0286 (a docs note: run Modal with `--detach`) is not merged. Merge it or
     drop it.
   - `~/SPANA_ELITE_2.0` needs `git pull` (its local `main` is behind origin).

## Log (entries since 2026-11-20; the 2026-11-20 snapshot first, newer entries below it)

Snapshot as of 2026-11-20 (branch identity/reid-merge-v1 = main 74eb1a0 + the re-ID resolution work; PR #13; main also has
the memoised re-entry rule, records/reentry_cache_2026-11-20, and records/fresh08_followup_2026-11-20).
- Full suite: `python -m pytest tests -q` → 539 passed, 5 skipped (container, Python 3.13, with torch + transformers for the re-ID tests).
- Full suite on Nathan's Mac, branch tracking/tracker-bench-v1-gtalink (2026-11-21, project venv): 604 passed, 12 skipped; bench venv: harness + summary tests 15 passed.
- Full suite on Nathan's Mac, branch tracking/tracker-bench-v1-botsort (2026-11-20): 546 passed, 6 skipped; the BoT-SORT bench tests run end to end only with `trackers` on PYTHONPATH (8 passed).
- Target / re-ID / guard tests (53) also passed on Nathan's Mac.
- Tracklet linking v1 merged to main (2026-11-20, Nathan's Mac): `tests/test_tracklet_linking.py` 19 passed; full suite
  565 passed, 6 skipped.
- Transfer flag rule merged to main (2026-11-20, Nathan's Mac; full suite 572 passed, 6 skipped). Silent-transfer counts
  below that predate it use the OLD rule; under the merged rule our tracker has 3 silent of 7 (see Next task 0).
- Silent-transfer fix merged to main (2026-11-20, Nathan approved; config 2.13.0, both rules on): DEV silent
  3 -> 0, wrong frames 1 / 2 -> 0 / 0, but reviewer correct 0.783 -> 0.680 (`records/silent_transfer_fix_2026-11-20`).
  Full suite 583 passed, 6 skipped.
- Re-ID episode resolution MERGED to main (2026-11-20, Nathan approved; config 2.14.0, `reid_resolve` OFF by default,
  follower guard kept; stays off until re-ID separates same-kit teammates AND references / clean crops reach the episodes): STOP condition met. Re-ID v2 separates no same-look pair on FRESH_07 / 08 at the calibrated margin (0 of 66 clean
  rival tests; FRESH_02 50 / 129, 0 wrong); margin not lowered. On: 2 / 2 resolutions right, 0 silent, 0 / 0 wrong,
  0 transfers on linked tracks, unaided 0.508 -> 0.513, reviewer 0.680 -> 0.680 (follower guard). 112 of 126 episodes
  refused: NO_REFERENCE 49 (39 ambiguous spawns whose predecessors were never CERTAIN), NO_CLEAN_CROP 29, NOT_OBSERVED
  24, BELOW_MARGIN 7 (`records/reid_episode_resolution_2026-11-20`). Full suite 596 passed, 6 skipped.
- Re-ID v4 DEV evaluation (2026-11-21, branch `identity/reid-v4-dev-eval`; nothing adopted, config unchanged): v4
  (Modal, M001-M003, v2 / v3 loss without the teammate triplet) pinned in `models/spana_reid_v4.json`. FAILS held out:
  re-ID alone 384 resolved, bound 1.23 % (v2 1,323 / 0.36 % on the same tables); clean floored 164 / 1.81 % (v2 644 /
  0.46 %); FRESH_07 held out no margin. Rival accuracy 0.924 vs 0.915. Same-kit: clean same-look rival tests right at
  0.517 30 / 427 vs v2 62 / 427 (0 wrong). v2 stays (`records/reid_v4_dev_eval_2026-11-21`).
- Re-ID v5 = v4 design, teammate-only triplet (2026-11-21, branch `identity/reid-v5-dev-eval`; code identity/reid-v4
  on main 8343082 which now has the Modal app; nothing adopted, config unchanged): FAILS the all-tests held-out rule
  (1,725 resolved, 6 wrong, bound 0.69 % vs v2 0.36 %), PASSES the clean floored check better than v2 (794 / 0 /
  0.38 % vs 644 / 0 / 0.46 %); same-kit clean same-look tests right at 0.517 53 / 427 vs v2 62 / 427. v2 stays
  (`records/reid_v5_dev_eval_2026-11-21`). Re-ID training now runs on Modal from main (`tools/modal_reid.py`).
- Ball tracker v1 MERGED to main (2026-11-22, Nathan; config 2.15.0 `ball` section, dataset config 1.8.0, `spana.ball` 1.0.0,
  `spana.cli ball`, `detect --ball-out`). Full suite in the container: 635 passed, 14 skipped, 2 failed (BoT-SORT bench
  only: `supervision` not installed, as on main). UNMEASURED on footage: every `ball` value is a prior; next = DEV
  ball-track labels, then score and fit on DEV only.
- Demo render MERGED to main (2026-11-22, Nathan): `tools/target_render.py --ball` overlay + real-time playback for
  strided runs. DEV FRESH_05 at stride 3 (local ONNX CPU): ball OBSERVED 244 / PREDICTED 15 / LOST 2 of 261 frames
  (unscored: no DEV ball labels); player 6 with simulated review 60 / 62 labelled frames correct, 0 wrong. Visual only.
- DEV ball labelling tool (2026-11-22): `tools.label_pack --kind ball` + `tools/ball_labeller.html` +
  `tools.freeze_ball_labels`, schema `spana.ball_labels` 1.0.0 (INTERFACES). `tests/test_ball_labels.py` incl. headless
  Chrome session. NO ball labels exist yet: next = Nathan labels FRESH_02/05/07/08 at 0.1 s, freeze, then the ball
  tracker scoring tool (DEV only).
- Player confirmation MERGED to main (2026-11-22, Nathan accepted range scope; config 2.16.0, spana.target 2.10.0):
  the player's IS_ME / NOT_ME on a track, with conflict rule, human-confirmed gallery, undo and logging
  (`spana/identity/confirmation.py`, `spana.cli crops`). An IS_ME answers only the confirmed frames
  (`target.confirmation_scope: range`); whole-episode scope rejected (51 wrong frames on DEV vs 0; DECISIONS
  2026-11-22). DEV, correct taps: silent 0, wrong 0 / 0, 0 transfers on linked tracks, reviewer correct 0.680 -> 0.870,
  ABSTAIN 735 -> 295, actions 4.11 -> 7.52 / min. 5 % wrong taps: 1 drawn, through (1 wrong frame, no evidence
  existed); 30 %: 8 / 22 blocked, 14 through (27 wrong frames), all contained to the tapping player. Gallery re-ID
  (off) cleared 0 episodes. Undo exact (30 / 30). `records/player_confirmation_2026-11-20`. Full suite on Nathan's Mac after the merge: 663 passed, 12 skipped.
- Re-ID adoption rule KEPT (2026-11-22, Nathan): all DEV rival tests, held out (2026-11-18); not changed to the clean
  check after v5. v2 stays, `config/default.yaml` unchanged. Evidence-only record of the leave-one-TRAIN-match-out run
  of the teammate-triplet design (`identity/reid-v4` 066650f, Mac-trained, not in `models/`) now on main
  (`records/reid_v4_2026-11-21`): floored clean DEV check held out 274 resolved / 0 wrong, bound 1.09 % -> FAIL
  (FRESH_07 no floor). That branch's training code / config / DECISIONS rows were not brought over.
- Cue eval deterministic (2026-11-22, branch `evaluation/cue-eval-deterministic`): `tools/dev/appearance_cue_eval.py`
  orders rival tests by sorted player pair, not set iteration; DEV reruns under two hash seeds give byte-identical
  tables / report / calibration, and calibration equals the v5 record (v2 exact, v5 within 2.2e-16)
  (`records/cue_eval_deterministic_2026-11-22`). Table hashes from now on differ from earlier records (new order).
- Episode references diagnosis (2026-11-22, branch `identity/episode-references-diag`, analysis only, no code):
  NO_REFERENCE 49: 79 of 100 missing references belong to predecessors that were themselves ambiguous spawns, never
  CERTAIN (circular chain); 17 CERTAIN but never clean, 4 never confirmed. Following chains to their roots would make
  17 / 43 spawn episodes evaluable (true player among candidates 16 / 17). NO_CLEAN_CROP 29: real contact (IoU
  mostly > 0.2); the uncertain track is observed a median 5 of 59 frames while its player continues on the rival or
  a new spawn: first failing layer player tracking. Proposed (awaiting Nathan): transitive predecessors for
  ambiguous spawns, off by default (`records/episode_references_diag_2026-11-22`).
- Stretch confirmation / reviewer policy (2026-11-22, Nathan: option 1; no product change): the simulated reviewer
  stretches a confirmation over unobserved frames, never over a two-player box, and skips stretches < 2 labelled frames
  (`config/reviewer_policy.yaml`). New DEV baseline 0.879 correct, 0 wrong, 6.48 actions / min (was 0.870 / 0 / 7.52;
  5 % wrong taps: 2 wrong frames, own taps). 4.1 / min not reachable: the effort is 56 track changes (player tracking).
  `records/stretch_confirm_2026-11-22`.
- Contact-continuity diagnosis (2026-11-22, branch `tracking/contact-continuity-diag`, analysis only): 103 labelled
  track changes on DEV. First failing gate: appearance veto 36 (motion passed, clean box, stale colour model of the
  old track), TAKEN_BY_OTHER 15, hidden-track refusal 10, motion / extent gates 19, low-score box 7, detector miss 4,
  old track on another player's box 11. The existing `tracking.appearance_doubt_link` (off) measured: changes 103 ->
  100, 0 silent, 0 wrong, +1 flagged transfer, reviewer 0.879 -> 0.885 at 6.55 / min. Recommendation: no tracking
  task now (`records/contact_continuity_diag_2026-11-22`). Decision (Nathan): the doubt link stays OFF; merged to
  main as a record. Target identity parked at 0.879 / 0 wrong until re-ID separates same-kit teammates.
- Team classification v1 design (2026-11-22, branch `team/classification-v1-design`, no code): see the layer row;
  scoring on DEV needs a new frozen side label per FRESH GT id (`records/design/TEAM_CLASSIFICATION_V1_DESIGN.md`).
- Team classification v1 built (2026-11-22, branch `team/classification-v1`): `spana.teams` 1.0.0, config 2.17.0;
  unscored until the DEV side labels exist (done: labels frozen, scored and merged; see below).
- DEV team side labels (2026-11-22, branch `evaluation/team-labels-dev`): contact sheets made for the 73 FRESH GT ids
  (`tools/team_label_sheet.py`, `config/team_labels.yaml`; sheets and `<clip>.sides.json` templates in
  `~/SPANA_team_labels/`, not in the repo). Labelled by Nathan and FROZEN 2026-11-22 to
  `data/labels/<clip>/teams_v1/`: 73 ids. G1: A 9, B 8, REF 1. G2: A 6, B 5, GK_A 1. G3 (FRESH_07 + FRESH_08, one A / B):
  A 19, B 19, GK_B 1, REF 4. In G3, A = light-blue kit and B = red. The existing GT v1 is untouched.
- Team classification v1 scored (2026-11-22, branch `evaluation/team-score-v1`, priors, nothing tuned or adopted):
  **FAILS acceptance on DEV.** Pooled held out: 16 wrong of 2,194 answered frames, bound 1.11 % > 0.5 %. All 16 are
  GOALKEEPER on one red player's track (FRESH_08 T000049: colour 0.48 from its team, detector "goalkeeper" 70 %). No
  TEAM_A / TEAM_B swap on any DEV frame. Coverage: FRESH_02 0.72, FRESH_05 0.89, FRESH_07 0.69, FRESH_08 0.46.
  Roles: 3 of 7 ids answered right, 0 role ids wrong; the G3 referees stay UNKNOWN (no detector hint). TRAIN check
  (team sides only): M002 / M003 0 wrong; M001 686 / 11,861 wrong (clusters overlap, separation 0.44). Options for
  Nathan in `records/team_score_dev_2026-11-22`.
- Team classification v1.1 (2026-11-22, Nathan: option 3 + option 2): roles OFF (`team.roles_enabled`), match
  abstains when the kit clusters overlap (`team.min_separation_radius_ratio` 1.0, stated prior); config 2.18.0,
  `spana.teams` 1.1.0. DEV held out: 0 / 2,052, bound 0.146 %: PASS. No DEV team answer changed. TRAIN_M001
  abstains (CLUSTERS_OVERLAP); M002 / M003 0 wrong. Merged to main with the label and score branches
  (`records/team_score_v11_2026-11-22`).
DEV numbers below come from `records/`; nothing here has been scored on EVAL.

| Layer | State | Module path | Tests | Notes |
|---|---|---|---|---|
| player detection | PARTIAL | `spana/detection/` (`onnx_backend.py`, `postprocess.py`, `tiling.py`, `roboflow_backend.py`, `base.py`) | `tests/test_detection_camera.py`, `tests/test_merge_detections.py`, `tests/test_multi_body.py`, `tests/test_roboflow_dataset.py`, `tests/test_detector_eval.py`, `tests/test_detection_interface.py`, `tests/test_dev_bench.py` | Football detector v1 trained (`nathans-workspace-9brdc/spana-elite-2-rfdetr-medium-t1`, RF-DETR medium, dataset version 2), adapter `RoboflowDetector.from_detector_config` (config `detector`, confidence / iou 0.50 untuned). Scored only on the M001 valid split (table below), which shares a broadcaster with training: generalisation unknown. DEV benchmark uploaded and pre-labelled (76 frames, 2 DEV matches), waiting for Nathan's label review; not scored. Pipeline CLI still uses pinned COCO YOLOX-s, person only (`models/yolox_s.json`); FRESH_02 recall 0.971 (NESTED_V1). YOLOX inference test skipped without weights. |
| player tracking | PARTIAL | `spana/tracking/` (`tracker.py`, `kalman.py`, `camera.py`), `spana/appearance.py` | `tests/test_tracker.py`, `tests/test_camera_uncertainty.py`, `tests/test_identity_uncertain.py`, `tests/test_unconfirmed_low_score.py`, `tests/test_cli_e2e.py`, `tests/test_foundation.py`, `tests/test_silent_transfer_fix.py` | Generic multi-player tracker with camera compensation and per-track IDENTITY_UNCERTAIN (`spana.tracks` 2.2.0: + `identity_doubt`). Silent-transfer fix ON (merged 2026-11-20): ambiguous spawns start uncertain and nested crossings of similar-looking tracks mark both uncertain; DEV silent 3 -> 0, wrong 0 / 0, reviewer correct 0.783 -> 0.680 (`records/silent_transfer_fix_2026-11-20`). DEV 4 clips (local detector): 120 fragments, 121 ID switches, 6 transfers, 0 silent (NESTED_V2). Fragmentation remains the largest error. Stale tracks past their recovery window no longer block S3c / S4
(`tracking.rival_eligible_only` ON, `records/rival_eligible_2026-11-19`): fragments 110 -> 105, ID switches 112 -> 107,
same 7 flagged transfers, 0 silent, reviewer 0.778 / 2 / 5.64 -> 0.783 / 2 / 5.50 (FRESH_08 player 10 no longer split at 99 / 104; still split at 148 by the colour veto: doubt link re-measured, still fails
the bar; 10-minute window check passed, `records/fresh08_followup_2026-11-20`).
Root cause (`records/veto_root_cause_2026-11-20`, analysis only): an appearance learned from motion-blurred crops during a fast
pan, frozen 2.5 s in a crowd; across DEV 9 of 22 wrong own-box vetoes had pan-learned models, and lowering the threshold
is unsafe (2 right vetoes at 0.62 / 0.67). The two-way re-entry check prevented 6 wrong offers per 1 right withheld. Where ByteTrack kept one track (76 of 120 fragments) ours broke mostly at the identity gate (44; 25 of them the torso-colour veto on the track's own next box), then low-score (7), LOST timeout (4), M2 nested (4), other (17) (`records/continuity_attribution_2026-11-18`). Appearance doubt link (`tracking.appearance_doubt_link`, S3b): continues such tracks flagged IDENTITY_UNCERTAIN: fragments 120 → 108, silent transfers 0, but reviewer correct-time 0.778 → 0.698 because doubts rarely resolve and the follower abstains on them. Self-consistent doubt resolution (`tracking.doubt_resolve_self_consistent`, option (a)): 5 more doubts cleared, fragments 106. With the follower's tap vouch (b): 0.783 correct, 2 wrong, but actions 6.27 / min = today, so the pass bar (fewer actions) is not met; **all off by default** (`records/doubt_resolution_2026-11-18`). Nested-box fix (M2) deferred pending Nathan's approval. Tests also `tests/test_appearance_doubt_link.py`. |
| tracklet linking (tracking post-processing) | BUILT, on main (separate stage, not in a default pipeline) | `spana/tracking/linking.py`, `config/tracking/linking.yaml` 1.1.0, `spana.cli link` | `tests/test_tracklet_linking.py` | Offline stage after the tracker, same `spana.tracks` contract + link log (`records/tracklet_linking_v1_2026-11-20`). Uncertainty / rival appearance clearance OFF (`allow_uncertain_clearance`, decision 2026-11-20; with it on, FRESH_02 player 8 was linked to teammate 10). DEV 4 clips, clearance off: fragments 105 -> 85, ID switches 107 -> 88, 0 transfers on linked tracks, 0 silent, wrong-player time unchanged (1 / 2 frames, same frames), correct time unaided 0.535 -> 0.606, reviewer 0.783 -> 0.785 at 5.50 -> 4.18 actions per min. |
| target identity | PARTIAL | `spana/identity/follower.py`, `spana/identity/confirmation.py` | `tests/test_target_follow.py`, `tests/test_target_relink.py`, `tests/test_player_confirmation.py` | Player confirmations (merged 2026-11-22, spana.target 2.10.0): range-scoped IS_ME / NOT_ME, conflict rule, gallery, undo; DEV reviewer 0.870 / 0 wrong (`records/player_confirmation_2026-11-20`). Follows one tapped track (selection `track_at_frame` 1.0.0) into `spana.target` 2.0.0 (TARGET / CANDIDATE / ABSTAIN / LOST). Fails closed (v1 rules). Relink v1: after a loss, proposes CANDIDATE on the tracker's unique predecessor link (gap ≤ `target.relink_max_gap_s` 0.5); TARGET only after the user confirms (`confirm_candidate` 1.0.0) or with `relink_auto_confirm` (off). DEV, 4 clips (`records/target_relink_v1_2026-11-16`): correct-time 0.509 without confirmation (= v1, wrong 1 frame) → **0.597 with a simulated user (wrong 2 frames: +1 from a tracker identity change after a correct confirmation)**; auto-confirm 0.597, wrong 3. Ceiling 0.853. Recovery inputs (`spana.target` 2.1.0): confirm / reject offers, tap to re-select, gap list. **Simulated after-match reviewer: correct-time 0.779, wrong 2 frames (the two known ones), but about 6.3 user actions per followed player-minute** (`records/target_recovery_v1_2026-11-17`). Long re-entries unsolved. Re-ID model: pilot trained on TRAIN_M001 only (`tools/reid_crops.py`, `tools/reid_train.py`, `config/reid_train.yaml`); DEV rival test 0.888 vs shirt colour 0.902, but 2–4× colour's true accepts at 1 % false accepts on hard pairs; not used by the product (`records/reid_pilot_v1_2026-11-18`). Colour + re-ID combined (DEV eval only, `tools/dev/cue_fusion.py`): pooled TAR @ 0.5 % FAR on hard pairs 0.172 vs re-ID 0.146 / colour 0.061, but below colour on FRESH_05 (0.717 vs 1.000) → not promising under the decision rule (`records/reid_fusion_dev_2026-11-18`). |
| ball tracking | PARTIAL (v1 built, UNMEASURED) | `spana/ball/tracker.py`, `spana/detection/ball_view.py` | `tests/test_ball_tracker.py` | v1 2026-11-19: ball view of the football detector from the same detector pass (`detect --ball-out`, `detector.ball_classes`), ball tracker over several hypotheses with camera compensation, speed-bound gate, confirmation (3 obs / 0.30 s), fail-closed answer OBSERVED / PREDICTED / LOST / AMBIGUOUS (`spana.ball` 1.0.0, `spana.cli ball`, decision log). All `ball` config values are priors: **no DEV ball-track labels exist, so nothing is measured**. Synthetic tests only (pan, cut, kick, hidden ball, static false positive, two balls). |
| team classification | BUILT (v1.2: TEAM_A / TEAM_B / GK_A / GK_B / REFEREE_OTHER / UNKNOWN; roles ON 2026-12-10; branch `team/roles-and-unknown-coverage`, not merged) | `spana/teams/classifier.py`, `spana.teams` 1.2.0 (`validate_teams`), CLI `teams`, config `team` 2.32.0 (`roles_enabled: true`, `role_gk_*` priors), `tools/team_review_sheet.py` | `tests/test_teams.py`, `tests/test_team_labels.py`, `tests/test_team_score.py` | DEV held out (`records/team_roles_2026-12-10`): 0 wrong team, 0 wrong role of 2,108 answered (bound 0.142 %), no v1.1 team answer changed. Role coverage: referee FRESH_02 56 / 61; NO goalkeeper answered (FRESH_05 / 08 ROLE_POSITION_UNSURE); FRESH_07 referees boxed as player. Team coverage unchanged (0.67 / 0.84 / 0.69 / 0.37). Blocked by tracking: on the demo 54 % of observed track-frames have no segment (50 % confirmed but IDENTITY_UNCERTAIN). No consumer yet. |
| pitch context | NOT BUILT | none | none | Grass mask in `spana/dataset/prefilter.py` filters pre-labels only; no pitch model / homography. |
| possession/touches | NOT BUILT | none | none | |
| event segmentation | NOT BUILT | none | none | |
| event classification | NOT BUILT | none | none | |
| outcomes | NOT BUILT | none | none | |
| statistics | NOT BUILT | none | none | |
| clips | NOT BUILT | none | none | |

Supporting (not pipeline layers): `spana/video.py`, `spana/provenance.py`, `spana/artifacts.py`, `spana/config.py`,
`spana/evaluation.py` + `tools/benchmark.py` (scoring vs frozen labels), `spana/labels.py`, `spana/cli.py`.
Re-ID training on Modal (cloud GPU): `tools/modal_reid.py` + `tools/modal_reid_plan.py`, config
`config/modal_reid.yaml` (A10G, 120 min per call, training stops at 105 and resumes on rerun), volume `spana-reid`;
auto-deployed by `.github/workflows/modal-deploy.yml` on main (secrets MODAL_TOKEN_ID / MODAL_TOKEN_SECRET set by
Nathan 2026-11-20). Not yet run on real crops; `tests/test_modal_reid.py`.

## Detector v1 (M001 valid, 295 frames, confidence 0.50, IoU 0.50; `records/detector_v1/RECORD.md`)
mAP50 0.922, mAP50-95 0.730. Not a generalisation measure: M001 shares a broadcaster with the training matches.

| class | AP50 | AP50-95 | precision | recall | labels |
|---|---|---|---|---|---|
| player | 0.970 | 0.813 | 0.940 | 0.952 | 2383 |
| goalkeeper | 0.830 | 0.647 | 0.905 | 0.642 | 134 |
| referee | 0.967 | 0.785 | 0.978 | 0.929 | 239 |
| ball | 0.920 | 0.674 | 0.939 | 0.884 | 225 |

Known weaknesses:
- Goalkeeper recall 0.64 (86 / 134): 23 goalkeepers boxed as player, 25 missed.
- 118 false player boxes (background row of the confusion matrix). Some are off the pitch (e.g. coaching staff in
  the foreground of f0014544). The off-pitch share has not been counted yet: the DEV benchmark scoring will count it
  with the grass mask, for analysis only.
- Ball recall 0.20 under 8 px short side (1 / 5); 0.81 at 8-12 px, >= 0.92 from 12 to 24 px.

DEV benchmark (`tools/dev_bench.py`, project `spana-elite-dev-bench`): uploaded 2026-11-15 from the full DEV match
videos at 1280x720. 76 frames: 38 per match (40 selected, 2 per match removed by Nathan as footage of other
matches), tagged `match:<id>`, `split:dev`, `bench:v1`, `prelabel:detector-v1`; `spana-elite` unchanged. Manifests in
`records/dev_bench/`, details in `records/detector_v1/RECORD.md`. Reviewed by Nathan (hand-edited): 66 approved
(G1 34, G2 32) accepted into the bench Dataset and tagged `reviewed`; 10 rejected graphics / close-up frames dropped
(kept, untagged). Labels frozen (`data/labels/dev_bench/bench_v1/`, sha256 088678a9…) and scored 2026-11-16
(`tools/dev_bench_score.py`):

| | M001 valid | DEV (66 fr.) | DEV G1 | DEV G2 |
|---|---|---|---|---|
| mAP50 | 0.922 | 0.701 | 0.693 | 0.736 |
| player recall | 0.952 | 0.804 | 0.922 | 0.597 |
| goalkeeper recall | 0.642 | 0.412 | 0.200 | 0.714 |
| referee precision | 0.978 | 0.367 | 0.641 | 0.216 |
| ball recall | 0.884 | 0.705 | 0.550 | 0.833 |

Main DEV failure: class confusion from kit colour (91 of 708 players boxed as referee, 85 of them the yellow-kit
team in G2; goalkeepers boxed as referee in G1). Players are found but given the wrong class. Off-pitch false positives
are rare on DEV (1 of 33). Details: `records/detector_v1/RECORD.md`.

## Tracker bench v1, A-D harness (`bench/`, `config/tracking/`; run on DEV 2026-11-21, `records/tracker_bench_v1_harness_2026-11-21`)
- Candidates on the same frozen DEV detections: REF (ours), A ByteTrack and B BoT-SORT + CMC (Roboflow `trackers`
  2.7.0, Apache-2.0), C Deep-EIoU (no licence: EVAL-ONLY, benchmark use only), D GTA-Link offline linking on B and on
  C (MIT code). C / D use SPANA re-ID v2 embeddings. Licences in DECISIONS 2026-11-20. Bench venv only
  (`bench/requirements-bench.txt`); tests: `tests/test_bench_harness.py` (skip what needs bench packages elsewhere).
- **Recommended by the pre-registered rule: ours (REF)**, the only candidate with 0 unflagged wrong-player frames
  (73 tapped players). D on BoT-SORT: 254 (BoT-SORT alone 273; FRESH_07 / FRESH_08 unchanged), so GTA-Link does not close
  the silent-swap gap. ByteTrack 109, Deep-EIoU 152 (best IDF1 0.812, no licence). Ours has the lowest continuity
  (IDF1 0.674, coverage 0.626 vs 0.71-0.81). The BoT-SORT rejection is reproduced by this independent scorer (273 vs 272).

## Open failures
- No failing tests. Skipped: YOLOX inference (weights not fetched), two Playwright labeller UI tests (no browser).
- Detection -> tracking: wired and run 2026-11-16 (`PersonView`, `detect --backend roboflow`, detections 1.4.0).
  On FRESH_02 / FRESH_05 the football detector's person view beats YOLOX on every tracking metric (NESTED_V2):
  - detection recall 0.973 → 0.980 / 0.989 → 0.998;
  - duplicate detections 126 → 17 / 84 → 3;
  - ID switches 28 → 25 / 22 → 8;
  - fragments 28 → 24 / 21 → 8.
  Details: `records/person_view_2026-11-16/RECORD.md`.
- Local football detector (option A, 2026-11-16): `detect --backend local`, torch on the Apple GPU, 0.44 s/frame
  end to end, no hosted calls. On FRESH_02 / FRESH_05 tracking equals hosted (ID switches 24 / 7, duplicate
  detections 17 / 1; `records/local_inference_2026-11-16/RECORD.md`). The CLI default backend is still onnx (YOLOX)
  and needs no extra arguments; for tracking work, use `--backend local`.
- Ball, DEV: not run on footage yet. Needs (1) a `detect --backend local --ball-out` + `ball` run on the 4 DEV clips
  on Nathan's Mac, (2) per-frame ball-centre labels on 1-2 DEV clips to score it (the 66 bench frames are too sparse
  for tracking). Camera motion is re-estimated in the ball pass (masking only ball boxes), not shared with tracking.
- Tracking, DEV: fragmentation / ID switches (FRESH_02 33, FRESH_05 20, FRESH_07 48 ID switches, NESTED_V1;
  `records/unconfirmed_low_score_2026-11-08/RECORD.md`).
- Tracking, DEV: one-directional duplicate refusal (M2: full-body box enclosing a partial-body track spawns a
  duplicate). Diagnosed, fix deferred (`records/partial_body_2026-11-08/RECORD.md`).
- Tracking, DEV: IDENTITY_UNCERTAIN often never resolves for same-kit players (FRESH_07: 0 resolved, 8.1 % of
  confirmed observed track-frames uncertain; `records/identity_one_sided_2026-11-08/RECORD.md`).
- Detection, DEV: label boxes looser than detector boxes, so IoU 0.5 scoring under-reports recall
  (`records/benchmark_FRESH_02_v1/BENCHMARK_RECORD.md`).
- Target identity: `target.tap_vouches_doubt` (`spana.target` 2.2.0, reason USER_VOUCHED) lets a tap answer on a
  doubt-only track for that episode; built and validated, off by default (no action saving on DEV,
  `records/doubt_resolution_2026-11-18`). `target.resume_after_doubt_resolved` (`spana.target` 2.3.0): a resolved
  no-rival doubt no longer taints the track. With doubt link + (a): unaided 0.509 → 0.547 (1 wrong frame), reviewer
  0.783 / 6.27 actions with the vouch or 0.753 / 5.92 without; pass bar not met, off
  (`records/resume_after_doubt_2026-11-18`).
- Review video label (2026-11-21, `identity/persistent-target-label`, `records/persistent_target_label_2026-11-21`):
  `tools/target_render.py` labels the selected player `YOU` on every TARGET frame (track id as a small tag), so a
  track change at a re-entry no longer looks like lost identity. Display only. DEV before / after videos and
  re-entry verdicts NOT run (no footage in the cloud session); commands for Nathan's Mac are in the record.
- Target identity, DEV: 30 tapped players followed with 0 wrong player-frames.
  - Time without an answer: F02 0.50, F05 0.28. Main causes: the track ends while the player is still in the
    picture (F02 340, F05 116 player-frames), then IDENTITY_UNCERTAIN (F02 100).
  - `records/target_follow_v1_2026-11-16/RECORD.md`.
- Re-ID headroom, DEV (4 clips): 108 losses of a player's track + 13 tracker identity switches / parallel tracks.
  - Only the tracker's own link within 0.5 s is safe (44 / 44).
  - Position + colour agreement picked 4 real wrong players in same-kit clusters.
  - `records/reid_headroom_F07_F08_2026-11-16/RECORD.md`.
- Long run, DEV G2 10-minute window: the tracker emitted an occluder that was not live on its frame (fixed on
  `tracking/occluder-live-fix`; DEV clip tracks unchanged).
  - Follower: 0 wrong answers, but 0 answered time for the chosen player without user taps (his track was
    uncertain, then ended on a camera pan after 7.3 s).
- Target relink, DEV: with confirmation, FRESH_02 player 9 gets 1 wrong TARGET frame (276). Track T000045 was
  confirmed correctly at frame 270, then changed player; it names two predecessors. Auto-confirm adds a wrong
  second-hop relink (FRESH_02 player 15 → player 16's track).
- Target identity, DEV F07: 1 wrong player-frame. A two-person box at a crossing, unflagged by the detector and the
  tracker.
- Tracking vs Roboflow ByteTrack, DEV (`records/bytetrack_compare_2026-11-18`): on the same detections ByteTrack has
  less than half our fragments / ID switches and longer tracks, but all 14 of its identity transfers are silent; a
  follower on it shows the wrong player 6.3 % of the time (8.1 % with the after-match reviewer) vs ours 0.03 % /
  0.06 %. Not adopted; its continuity (low-score second association, motion-only lost pool) is worth porting with
  our uncertainty flags.
- Tracker bench v1, DEV (`records/tracker_bench_v1_2026-11-20`): Roboflow `trackers` 2.7.0 BoT-SORT (published
  defaults, camera motion compensation on, bench-only install) on the same detections as ours / ByteTrack. Best
  continuity (fragments ours 105 / ByteTrack 49 / BoT-SORT 42; reviewer actions 5.50 / 2.23 / 1.81 per min) but
  20 identity transfers, all silent (ByteTrack 14 silent, ours 7 all flagged). Wrong-player time unaided 0.03 % /
  6.3 % / 7.9 %, with the reviewer 0.06 % / 8.2 % / 9.2 %. Not adopted; the adoption task was dropped (Nathan) and an
  uncertainty layer on BoT-SORT is not triggered, since BoT-SORT widens the silent-transfer gap.
  Cross-checked 2026-11-21 by the A-D harness (`records/tracker_bench_v1_harness_2026-11-21`): BoT-SORT 273 unflagged
  wrong frames there vs 272 here; GTA-Link on BoT-SORT 254.
- Tracking continuity, DEV (`records/continuity_attribution_2026-11-18`): of the 76 fragments ByteTrack bridged, 44
  are identity-gate refusals; 25 of those are the colour veto on a continuing track's own next box (IoU 0.46–0.99,
  similarity 0.36–0.70). The doubt link removes 12 fragments with 0 silent transfers, but only 3 of 24 doubts
  resolve (the frozen colour model never catches up) and the follower cannot use a doubted track even after a tap:
  reviewer correct-time 0.778 → 0.698, actions 6.27 → 5.50 per min. Shipped off; needs (a) a no-rival doubt
  resolution rule, or (b) a user tap counting as evidence on a doubted track, or (c) stay off.
- Config schema is 2.4.0 on this branch; 2.3.0 is used by the unmerged `tracking/exit-hold-v1` /
  `identity/target-render-v1` and by Nathan's local inference / profiling keys: reconcile when merging.

## Hardcoded values / magic numbers found
- Moved to config 2026-11-22 (`tracking/thresholds-to-config`, config 2.17.0, same values; synthetic tracker / camera
  outputs byte-identical): `camera.cut_hist_hue_bins` / `cut_hist_sat_bins` (were `[32, 32]` in
  `spana/tracking/camera.py`), `tracking.confirm_min_observed_frames` (was `observed_frames >= 2` in
  `spana/tracking/tracker.py`). Not yet re-run on DEV footage (expected identical tracks).
- `spana/evaluation.py:216` `dup_ioa=0.6` default; `spana/evaluation.py:41` `HEIGHT_BINS_PX` (reporting only).
- `tools/benchmark.py:23` `IGNORE_IOA = 0.5` (scoring convention); `tools/roboflow_ball_sheet.py:22` `CROP_FRAC = 0.09`.
- Numerical guards only (`_EPS = 1e-9`, `_INVALID = 1e6`): not thresholds.
- No player/team/clip/frame-specific logic found in `spana/`. Match ids appear only in `config/roboflow.yaml`
  (licence allow-list) and DEV clip names only in config comments.

## Earlier next-task lists (2026-11-19 and before; superseded by "Next tasks" at the top)
0. Ball v1 on DEV (2026-11-19): run it on the DEV clips, label ball centres on 1-2 DEV clips, then score and fit the
   `ball` priors on DEV only. Then team classification v1 (kit grouping per match from track history: A / B / GK /
   REF), which also gives re-ID a cue and works around the detector's kit-colour role confusion.
0. Transfer flagging fix (merged 2026-11-20; `records/benchmark_transfer_flagging_2026-11-20`). `tools/benchmark.py` now flags a transfer only if the track was
   IDENTITY_UNCERTAIN within 0.5 s (`config/benchmark.yaml`) and reports recovery- / link-caused columns. Re-score:
   our tracker 7 transfers, silent 0 -> **3** (FRESH_02 T000045 ambiguous spawn 9 -> 10; FRESH_07 T000018
   14 -> 15 -> 14, the follower's one wrong frame); same 3 in both linking runs (none link-caused); ByteTrack /
   BoT-SORT unchanged (rejection stands). Earlier "0 silent" claims superseded (DECISIONS 2026-11-20). Next: a
   tracking task for the 3 silent transfers (ambiguous spawn with no uncertain state; FRESH_07 T000018
   swap-and-return).
   DONE, merged to main 2026-11-20 (`records/silent_transfer_fix_2026-11-20`; Nathan accepted the cost). Two root
   causes:
   - Ambiguous spawns started CERTAIN. Now `tracking.ambiguous_spawn_uncertain`: they start IDENTITY_UNCERTAIN.
   - FRESH_07 was a crossing without a contest, not an assignment swap (margin 0.37). Each track gated only its own
     box, and one took a merged box holding the other's body. Now `tracking.crossing_uncertain`, containment
     >= 0.60 of an observed, similar-looking track.
   DEV: silent 3 -> 0, wrong frames 1 / 2 -> 0 / 0, h1 0 silent at 10 / 25 / 60 fps, linked 0 transfers on linked
   tracks.
   Cost: reviewer correct 0.783 -> 0.680, unaided 0.535 -> 0.508, actions 5.50 -> 4.11 / min (reviewer ABSTAIN
   frames 435 -> 735), links 21 -> 10. Recovering that time is owned by the re-ID resolution task (item 1 (c)):
   resolving same-look uncertain episodes.
1. Long-play capability (`records/window_f05_2026-11-18`, 10-minute DEV window of match G2; re-measured with the
   extent link in `records/extent_link_window_2026-11-18`).
   - Following one player unattended lasts one track; tracks end mostly at camera pans (LEFT_FRAME) and in crowds
     (LOST_EXPIRED), so the user acts about every few seconds on broadcast footage.
   - Review actions on the DEV clips by cause (`records/review_min_gap_2026-11-18` reviewer run, 81 actions):
     track lost 24 (13 offer confirmations), identity uncertain at a crossing 20, left the picture 18, occluded 12.
   - Priorities:
     (a) re-identification across pans / re-entries and at crossings. Built for testing (Nathan's option 1): re-entry
         OFFERS by re-ID v2 (`target.reentry_offer`, `spana.cli embed`, `spana.target` 2.4.0;
         `records/reentry_reid_offers_2026-11-18`): at 0.75 / 0.10 offers right 16, wrong 1, undecided 2 on DEV;
         reviewer 0.776 / 2 wrong / 5.57 actions per min (no offers: 0.778 / 2 / 5.64). Nathan tests in the app.
         Automatic re-entry links ruled out (`records/reid_reentry_eval_2026-11-18`): 79 labelled re-entries, best
         match right 78 %; at ~40–50 % coverage about 1 pick in 10 is wrong; 0-wrong settings cover < 20 % with a
         >= 18 % bound. Crossing resolution by re-ID likewise not built. Next for re-ID: more TRAIN identities
         (TRAIN_M003) and/or team classification. Two-way (mutual) best match now on (`target.reentry_mutual`,
         margin 0; `records/reentry_position_mutual_2026-11-18`): offers 16 right / 0 wrong / 1 undecided (was
         16 / 1 / 2), offline 33 / 2 (was 28 / 3); the camera-carried position bound changed nothing (off).
         Position is now a SCORE (`target.reentry_position_weight` 0.5; `records/reentry_position_score_2026-11-18`,
         `spana.target` 2.5.0 with a reentry_log): offline rank-1 wrong 17 -> 13 (6 short-gap fixes, 2 new), offer
         rule right 33 -> 36 / wrong 2; in the follower neutral (offers 15 / 0 / 1 vs 16 / 0 / 1; RE-SCORED
         2026-11-19 by who the offered box is, `records/offer_verdict_2026-11-19`: 15 right / 1 wrong, reviewer
         0.777 / 2 / 5.78 vs 0.778 / 2 / 5.64 without offers; the wrong one was made while the player was off
         screen, found by Nathan in the FRESH_08 review videos). Pan / long
         returns untouched by design. Option 2 (better signatures, `records/reid_signatures_v2_2026-11-19`, branch
         identity/reid-signatures-v2, not on main): quality-weighted crop sets (`spana.track_embeddings` 1.1.0)
         matched best-pair (`target.reentry_signature: set`, floor 0.65): by who the offered box is, 18 right /
         3 wrong (all wrong offers made while our player was off screen). Not for main as is.
         Exit side (`target.reentry_exit_edge` 0.05, `records/reentry_exit_side_2026-11-19`, `spana.target` 2.7.0):
         after the player left the picture only tracks born at the side they left by are offered (17 / 17 DEV
         returns within 0.011 of it). Follower: mean 15 / 0 (was 15 / 1), set 0.65 18 / 0 (was 18 / 3), no right
         offer lost; reviewer 0.777 / 2 / 5.71 (no offers: 0.778 / 5.64). Lookalikes in the picture untouched.
         Offer hold (`target.offer_hold_s`, `spana.target` 2.8.0, `records/offer_hold_2026-11-19`): ON at 0.2 s
         after re-measuring on main's new tracks (right offer frames 442 -> 450, wrong unchanged; player 10's offer
         now lasts 48-147). Merged main, DEV: re-ID offers 16 right / 0 wrong, unaided 0.536 / 1 wrong frame,
         reviewer 0.783 / 2 / 5.50.
         Wait-for-evidence + withdraw built but off (withdrew right offers, reviewer 0.762). A
         re-entry OFFER costs the reviewer one action, like a tap: it eases the action but does not lower actions
         per minute; only re-ID that acts without the user (auto-link at a strict margin, or crossing resolution)
         would, and both touch the 2026-11-16 rule that relinks need the user. Nathan to choose;
     (b) tracker: keep tracks alive across pans, fewer LOST_EXPIRED in crowds. The exit hold was tried
         (`records/exit_hold_2026-11-18`): no net gain without a stronger appearance signal; off by default.
     (c) re-ID evidence at crossings (IDENTITY_UNCERTAIN), merged onto main in `identity/reid-merge-v1`
         (config 2.12.0 `reid_resolve`, tracks 2.3.0 `resolved_by`, target 2.9.0 `resume_after_reid`; all OFF):
         - TRAIN labels: M002 v1 (107 player tracklets, 21 players; group-then-confirm, `confirmed_only`) and M003 v1
           (81 player tracklets, 19 players; direct flow). Re-ID v2 (M001 + M002) DEV rival 0.921 vs colour 0.902;
           v3 (+ M003) 0.933 (`records/reid_retrain_m001_m002_2026-11-18`, `records/reid_retrain_m001_m003_2026-11-19`).
         - Margin (`records/reid_calibration_dev_2026-11-18`): v2 alone passes held out (1 / 1,036, bound 0.46 %);
           0.517 chosen. v3 fails the floored clean check (286 / 0, bound 1.04 %; `records/reid_margin_floor_dev_2026-11-19`);
           its confident errors are crops of the wrong person (`records/reid_v3_wrong_answers_2026-11-19`). About 3
           more labelled DEV clips would let clean tests prove 0.5 %.
         - Merge DEV check (`records/reid_merge_dev_2026-11-19`): with `reid_resolve` off, tracks / follower / reviewer
           equal main exactly; on (+ `resume_after_reid`): tracks identical, 2 FRESH_02 episodes cleared by re-ID,
           unaided 0.532 -> 0.537, reviewer 0.777 -> 0.782, wrong frames 1 / 2 (same players), silent swaps 0,
           flagged transfers 7, actions 5.71 / min unchanged. Re-checked on main 24ccd58 (target 2.9.0, config 2.12.0):
           off = main; on: unaided 0.536 -> 0.540, reviewer 0.783 -> 0.787, wrong 1 / 2 (same players), silent 0,
           transfers 7, actions 5.50 unchanged. Still off by default (Nathan's decision).
         - Episode resolution (2026-11-20, merged to main, off by default,
           `records/reid_episode_resolution_2026-11-20`):
           - Built: a separate re-ID run (config 2.14.0, `reid_resolve.min_evidence_frames` 3). Colour that cannot tell
             same-look rivals apart no longer vetoes; ambiguous spawns are cleared by one predecessor beating the
             others by the margin. Every evidence frame / refusal is logged (`reid_evidence`). The follower resumes
             after REID only on a track attached while CERTAIN.
           - DEV on, against main 67df7ce: 0 silent, 0 / 0 wrong, 0 linked transfers; 2 REID resolutions, both right;
             unaided 0.508 -> 0.513, reviewer 0.680 -> 0.680, ABSTAIN 735 -> 735, uncertain 22 / 16 / 39 % unchanged.
           - STOP: re-ID v2 cannot separate same-kit teammates on G3 (same-player median 0.595 vs teammate proxy
             0.407; clean same-look rival tests at 0.517: F07 0 / 52, F08 0 / 14). Next: re-ID on more
             permissioned TRAIN footage; and references for spawned tracks (39 spawn episodes are blocked by
             predecessors with no trustworthy reference, which re-ID quality alone will not fix).
2. Relink v1 accepted as built (Nathan, 2026-11-16). Watch confirmed tracks that named several predecessors.
3. Tracking-error history on the 4 DEV clips (for reference):
   Remaining tracking errors (F07 38 / F08 51 fragments): fewer fragments mean fewer gaps and fewer review actions.
   ByteTrack shows how much continuity is possible on the same detections (F07 11 / F08 22 fragments) and what it
   costs without flags (silent swaps) (`records/bytetrack_compare_2026-11-18`). Causes attributed
   (`records/continuity_attribution_2026-11-18`): identity gate 44, other 17 (height-ratio gate 8, motion gate 7),
   low-score 7, LOST timeout 4, M2 nested 4. The colour-veto part: doubt link + (a) self-consistent resolution +
   (b) tap vouch measured (`records/doubt_resolution_2026-11-18`): 106 fragments, 0 silent, reviewer 0.783 / 2 wrong,
   but 6.27 actions per min (= today): a doubt costs one tap like a fragment did. Resume after a no-rival doubt
   (`records/resume_after_doubt_2026-11-18`): unaided 0.547, reviewer 0.783 / 6.27 or 0.753 / 5.92; pass bar not
   met, all off (Nathan may relax the bar to "no more actions"). Doubt path closed for now. Gate / low-score
   breaks diagnosed (`records/gate_break_diagnosis_2026-11-18`): the 15 gate breaks are partial-body extent
   changes (box shrinks to 0.59–0.67 behind an occluder, or grows 1.13–1.57× on re-emerging, so the centre gate
   fails); this overlaps the deferred M2 decision. 4 low-score breaks are short-gap re-associations S4 refuses
   because of the low score. Proposed, not built:
   - A, extent-change continuation (15; needs Nathan, certain or flagged?);
   - B, low-score short-gap recovery (4).
   Both built and measured (`records/extent_and_low_score_2026-11-18`; `tracking.extent_change_link`,
   `tracking.low_score_recovery`): fragments 120 → 115 / 116 / 114 (A / B / both), silent 0, but flagged
   transfers 7 / 7 / 8 (knock-on crossings, not on linked tracks) and reviewer correct 0.768 / 0.769 / 0.761. Pass
   bar not met: both OFF. After the code review (`826d41f`: gap links recorded as recoveries with S4's motion rule;
   the linked box replaces the Kalman extent) A v2: fragments 110, reviewer 0.779 / 2 wrong / 6.06 actions, unaided
   0.532, silent 0, but 7 transfers (the same flagged knock-on FRESH_07 crossing). Bar revised by Nathan to "silent
   0 and no transfer on a linked track": **A is ON by default** (`c427922`; B off). 10-minute DEV window
   (`records/extent_link_window_2026-11-18`): 1,804 -> 1,747 track starts (−3 %), uncertainty after a link 7.0 % vs
   8.0 % baseline, uncertain share flat; wrong frames outside the labelled 26 s unmeasurable.
   Review list (`target.review_min_gap_s` 1.0, `records/review_min_gap_2026-11-18`): reviewer 0.778 correct,
   2 wrong, 5.64 actions per followed min (was 6.06 listing every gap; 6.27 before the extent link). Only 6 of 87
   actions were on gaps < 1 s: the review effort is in long gaps (track ends at pans, crowds, re-entries).
   Across these attempts fewer fragments barely reduced review effort: longer tracks collect uncertainty and the
   reviewer still spends about one action per gap. The remaining lever is item 1 (a).
