# What the possession / touches layer will need to judge the target's passes, 2026-12-17 (report only, nothing built)

Nathan's direction of 2026-12-17: the target's events are judged by who touches the ball next. A teammate means a
completed pass. An opponent means it was intercepted.

There is no possession layer yet (`docs/INTERFACES.md`, "Not yet defined": possession / touches).

## Inputs it needs, and what each document must say

| from | what | today |
|---|---|---|
| `spana.target` | per frame: TARGET (with the box, which gives his feet), or ABSTAIN / LOST. A pass is judged only while he is TARGET on the frames the ball leaves him. Automatic SAM 2 bridges are marked, so a review can list the passes that rest on one (target-through-crowds, Part B). | exists |
| `spana.ball_path` | the SEEN frames (ball centre and diameter). Never PREDICTED positions (`spana.ball_state` has no consumer, by design). | exists (1.7.0) |
| `spana.teams` | for any box at any frame: TEAM_A / TEAM_B / GK_A / GK_B / REFEREE_OTHER / UNKNOWN. Two sources: the segment answer of the box's track, then a near-ball answer if the rule is on (`near_ball`, 1.15.0, today OFF). A role (keeper) counts with its team; a referee is "nobody". | exists |
| `spana.tracks` | the boxes on each frame, to find the person nearest the ball (the "toucher"), with their feet | exists |
| camera status | cut / UNKNOWN frames end the window (no event across a cut) | exists, in tracks |

## The judgement (a proposal, every value a stated prior later)

1. **He has the ball:** on SEEN frames, the ball centre is within `touch_radius_h` of his feet (in his box heights)
   for at least `min_touch_s`, while he is TARGET.
2. **The ball leaves him:** the first SEEN frame after that where the ball is beyond `release_radius_h` of his feet
   and moving away.
3. **The next toucher:** within `max_flight_s`, the first person, other than him, whose feet the ball comes within
   `touch_radius_h` of for at least `min_touch_s`, on SEEN frames. That person's box gives the team on that frame.
4. **Outcome:**
   - teammate (same team as his own answer): COMPLETED;
   - opponent (other team, or the other team's keeper): INTERCEPTED;
   - otherwise UNKNOWN, which is **left out of the stats**. Causes:
     - the next toucher's team is UNKNOWN;
     - a second person is within the radius on the same frames (contested);
     - the ball is not SEEN for longer than `max_hole_s` in the flight;
     - a cut;
     - he is not TARGET at the release.

   Never guess a teammate from position.
5. **His own team** is read from his own segments while TARGET, which is today's team answer on his track. If his
   team is UNKNOWN, every event is UNKNOWN.

The weak link today is step 3's team: on DEV the nearest person to the ball is UNKNOWN about one time in four
(`records/team_near_ball_2026-12-17`).

## The smallest labelled set to prove it (a yes / no review, about 20 minutes)

- **Footage:** DEV Game 2 first half, already approved for this use. The demo piece is in it, but it is for looking
  only, so take the other DEV pieces of the same half (`~/spana-half-run`, 16 pieces of 3 minutes). Not EVAL.
- **Target:** one outfield player Nathan picks with one tap at the start of a piece, followed through the half.
- **Items:** every moment the ball comes within 1 box height of the target's feet for at least 0.2 s on SEEN frames,
  whether or not the possession rule (still to be built) would call it a pass. Using this wider set means missed
  passes can be counted too. Each item is a 4-second clip: 1 s before the ball reaches him, 3 s after.
- **Questions per item, in this order:**
  1. "Did HE pass or shoot the ball here?" Yes / No / Can't tell.
  2. On Yes: "Who touched it next?" Teammate / Opponent / Nobody (out of play or a shot) / Can't tell.
- **Size:** about 60 items at 20 s each is 20 minutes. A midfielder has the ball about 40-60 times a match, so
  this is roughly the first half of one target, about 40 passes with a known outcome after the No items.
  - 40 judged passes with 0 wrong outcomes bounds the wrong rate at about 7 % (95 %).
  - Two such sessions (about 80 passes) bring it to about 4 %.
- **Scoring:**
  - The layer's COMPLETED / INTERCEPTED against the answers: wrong must be 0.
  - The share of the target's true passes that get a non-UNKNOWN outcome is the coverage that matters.
  - Each UNKNOWN is listed with its reason.

The review page of the SAM 2 crowd task (`tools/sam2_review_page.html`: keys, saves in the browser, one Export, a
browser check) can be reused for the form.
