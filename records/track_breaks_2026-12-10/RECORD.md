# Track breaks in crowds: Part A diagnosis, 2026-12-10

Branch `tracking/crowd-continuity` (based on `identity/reentry-after-uncertain`, 642a734). Nothing in code or
config was changed for this part. Input: the stored DEV tracks of `records/track_settle_2026-12-10/run_dev.sh`
with the settle rule on (config 2.33.0 values; the later config versions do not change the tracker), their
decision logs, and the cached local-detector detections. Tool: `diagnose.py` (read-only), output `breaks.json`
(every event with frames, track ids and the tracker's logged reason).

    PYTHONPATH=. python records/track_breaks_2026-12-10/diagnose.py --tracks-dir ~/spana-track-settle-run/on_final \
        --det-dir runs/person_view_compare --out breaks.json

## Method

A break: on a labelled frame a track is clearly on a player; on the next labelled frame (labels are every 6
frames) the player is still labelled and that track is not on them. The first frame in between where the track
is not observed is the break frame. The player's box there is interpolated between the two labelled boxes. The
first failing layer is read from the detections on that frame and from the tracker's own `unmatched` decision
for that track (its per-candidate gate report). IoU / IoA 0.5 are conventions of this diagnosis.

3,153 labelled steps had a clear track on the player; 95 broke.

## Result

| first failing layer | owner | FRESH_02 | FRESH_05 | FRESH_07 | FRESH_08 | all |
|---|---|---|---|---|---|---|
| APPEARANCE_VETO: the player's detection is there, passes every motion check, the track refuses it on torso colour | tracking | 6 | 0 | 8 | 12 | **26** |
| track stays observed but is no longer on the player's labelled box (18 on nobody, 8 on another player of which 5 ambiguous) | mixed, see below | 7 | 0 | 9 | 10 | 26 |
| DETECTOR_MISSED: no detection on the player | detection | 4 | 1 | 6 | 4 | 15 |
| DETECTOR_MERGED: one box holds the player and another labelled player | detection | 1 | 0 | 3 | 5 | 9 |
| GIVEN_TO_OTHER: detection passed the track's gates, an existing track took it | tracking | 1 | 0 | 1 | 5 | 7 |
| REFUSED AMBIGUOUS_WITH_HIDDEN_TRACK (fail-closed rule) | tracking | 1 | 0 | 3 | 2 | 6 |
| MOTION_GATE (centre / mahalanobis / height) | tracking | 0 | 0 | 2 | 2 | 4 |
| other (no unmatched decision logged for the frame) | tracking | 0 | 0 | 0 | 2 | 2 |
| **all** | | 20 | 1 | 32 | 42 | 95 |

Of the 69 breaks where the track really stopped being observed: tracker 45 (appearance veto 26), detector 24.
**The leading cause is tracker-owned: the appearance veto.** The motion gate, named in the task context as a
suspect, is the smallest cause (4).

### The appearance veto breaks (all 26 listed in `breaks.json`)

- In all 26 the refused detection is high-score or near it, overlaps the track's predicted box (IoU 0.46 - 0.97,
  median about 0.78) and overlaps no other detection by more than 0.05. In 22 of 26 a NEW track is then born on
  that same detection; in 4 an existing track takes it.
- 19 of 26 are refused with a similarity between 0.60 and 0.70 against the limit `appearance.min_similarity`
  0.70: a single-frame dip of the torso histogram on the same body. 16 of 26 happen with the player's labelled
  box overlapping no other labelled player (not in a crowd at all).
- 13 of the 26 are followed by an AMBIGUOUS_SPAWN (the new track names two or more hidden tracks, one of them
  the track that just refused its own body), so they feed the uncertain share directly. Chains exist: one
  FRESH_02 player goes through four tracks in 28 frames (T000039, T000040, T000043, T000047), alone on the
  pitch, each refused at similarity 0.64 - 0.69.
- 3 of 26 are real "different content" refusals (similarity 0.17 - 0.36), each with a second track gating the
  same detection.

### Track still observed but off the player (26)

18: the track's box no longer matches any labelled player on the next labelled frame and no track is on the
player (partial or shifted boxes in overlaps; 14 of 18 with the player's box overlapping another by more than
0.05). 8: the track is on another labelled player, 5 of them ambiguous attributions inside merged boxes, 3
clear (FRESH_02 T000048 and FRESH_07 T000018 twice, both known and flagged IDENTITY_UNCERTAIN). These are box
quality in overlaps first (detection), not a track ending.

### Existing mechanism for the leading cause

`tracking.appearance_doubt_link` (DECISIONS 2026-11-18) already lets a continuing track take its only, exclusive,
overlapping detection through a colour veto, but always as IDENTITY_UNCERTAIN, and the doubt almost never
clears. It was measured (fragments 120 to 108, 0 silent transfers) and left OFF because every doubt costs the
user a tap. Part B therefore does not turn it on; it looks for the subset where the continuation needs no flag.
