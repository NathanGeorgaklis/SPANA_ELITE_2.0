# Re-entry offer after an uncertain loss, 2026-12-10

Branch `identity/reentry-after-uncertain` (based on `team/uncertain-track-answers`). Decision and pass bar:
`docs/DECISIONS.md` 2026-12-10, committed (365699c) before any code or config change. Versions: config 2.35.0,
`spana.target` 2.11.0. `target.reentry_after_uncertain: true`.

## Finding (demo, looking only)

The followed keeper's track turns IDENTITY_UNCERTAIN at frame 7980 (two players cross it in a crowd), is hidden
from 7989 and expires. Every offer in the follower, predecessor relink and re-ID re-entry alike, required the
track to be CERTAIN at its LAST observation, so nothing was ever offered, although the keeper is back on a new
CERTAIN track 4.6 s later. No track names the lost one as its only predecessor (two tracks born 1.9 s later name
it among 4 and 8 candidates), so "offer the track that continues from it" had nothing to offer. The first failing
layer is the target follower's gate, not the tracker.

## Rule

When the followed track is lost while uncertain, and its last CERTAIN observation was a TARGET frame
(TRACK_OBSERVED, not tainted), the existing re-ID re-entry rule runs from that frame: `lost_frame` is the last
TARGET frame, candidates are the tracks born after it, thresholds and the mutual / exit-side rules are unchanged.
The lost signature was already safe: `spana.track_embeddings` samples CERTAIN rows only. A track that was CERTAIN
again while tainted (AFTER_UNCERTAIN) is not a source. No predecessor relink is made from an uncertain loss.
The offer is a CANDIDATE; TARGET only after the user confirms.

## DEV result (`run_dev.sh`; 4 clips, settle-on tracks, re-ID v2 signatures, every labelled player followed)

| | before (code at 1060d85) | after |
|---|---|---|
| wrong-player TARGET frames, unaided / reviewer | 0 / 0 | **0 / 0** |
| unaided: re-ID offers proposed / right / wrong | 13 / 13 / 0 | 17 / 17 / **0** |
| unaided: predecessor offers proposed / right / wrong / undecided | 7 / 5 / 0 / 2 | 7 / 5 / 0 / 2 |
| unaided: frames with a right offer shown / wrong offer shown | 321 / 0 | 382 / 0 |
| reviewer: correct frames | 2,348 | **2,425** |
| reviewer: abstain / lost frames | 627 / 444 | 612 / 382 |
| reviewer: offers confirmed (re-ID + predecessor) / taps | 19 / 40 | 26 / 37 |

Pass bar MET: (a) 0 wrong; (b) today's offers unchanged (same 13 re-ID and 7 predecessor offers unaided);
(c) 4 new offers, 4 right, 0 wrong; (d) reviewer correct frames up by 77. The sample is small (4 new offers).
The reviewer run confirms earlier offers, which changes later losses, so its offer counts are not the unaided ones.

## Demo look (not a measurement)

With signatures for the demo tracks the keeper's new track T000608 is offered at frame 8265 (similarity 0.84,
runner-up 0.51, among 12 candidates), shown for 71 frames, then dropped when that track itself turns uncertain in
the next crowd. Without a user confirmation the answer stays LOST, as designed.

## Remaining

- The offered track turns uncertain 1.2 s later; a confirmed player is then followed only until that point
  (AFTER_UNCERTAIN). Carrying a user's confirmation through a later episode is the player-confirmation feature
  (2.10.0), not changed here.
- A followed track that stays observed but uncertain for a long time gets no offer (the player may have left on
  another track). Not measured, not built.

## Tests

`tests/test_reentry_after_uncertain.py` (5): off = nothing offered; on = the returning player is offered from the
last TARGET frame and never answered without the user; a confirmed offer becomes the target; no predecessor relink
from an uncertain loss; a track tainted before its last CERTAIN rows is not a source.
