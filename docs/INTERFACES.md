# INTERFACES

Taken from the code as of 2026-11-14. Records: `spana/records.py`. Artifacts: `spana/artifacts.py`
(canonical JSON, validated, atomic, never overwritten; any change to keys/types/units/meaning bumps the version).

## Video input — `spana/video.py`, `spana/provenance.py`
- In: video path (optional `--video-sha256` guard). Out: `VideoMeta` (incl. sha256, PTS timing) + BGR frames.
- Provenance block in every artifact: git state, package versions, config sha256, input hashes, argv.

## Player detection — `spana/detection/`
- Interfaces (`base.py`): `PlayerDetector.detect(frame_bgr) -> List[Detection]` (persons only);
  `Detector.detect(frame_bgr) -> List[Detection]` + `class_names` (generic multi-class, e.g. Roboflow backend).
- `Detection`: `box` (x1,y1,x2,y2 source px), `score`, `class_id`, `multi_body`.
- Artifact out: **`spana.detections` 1.4.0** — top level `schema, schema_version, provenance, video, model,
  class_names, detection_config, frame_stride, frames`; frame `{frame, t, detections}`; row
  `[x1, y1, x2, y2, score, class_id, multi_body(0/1)]`; `class_id` indexes `class_names` (1.4.0 added it; 1.2.0 /
  1.3.0 person-only artifacts migrate with `tools/refilter_detections.py`, names rebuilt from `model.person_class_id`).
- CLI: `python -m spana.cli detect --video --config --model-record --out [--start --stop --stride]` (onnx, person
  only); `--backend roboflow --dataset-config --match-id` (football detector as a person view; hosted inference, so
  the match must be an allow-listed DEV match with third-party processing confirmed; EVAL refused); `--backend local
  --model-record models/rfdetr_v1.json --dataset-config --runtime {torch,onnx} --device {mps,cpu}` (the same football
  detector run on this machine, `spana/detection/rfdetr_local.py`; weights / ONNX sha256-checked; frames stay local).
- Local model record of a retrained detector (2026-12-03, `tools/local_model_record.py`): `write --like RECORD --out NEW
  --weights W --onnx O --name --source --version --validation` takes variant, classes, resolution, output order and
  licence from an existing record and the sha256 from the files (never overwrites; refuses the old model's files).
  `agree --model-record R --pred predictions.json --runtime --device --out REPORT.json` compares the local model with
  the hosted predictions cached by `tools.detector_eval` on the cached project images: `spana.local_model_agreement`
  `{model_record, local, hosted_request, frames_of, result {frames, confidence, match_iou, hosted_found_by_local,
  local_found_by_hosted: {boxes, matched, share, median_iou, median_score_difference, by_class}}}`. A report, not a
  gate; thresholds are `detector.confidence` and `detector_eval.match_iou`.

## Detection -> tracking (defined 2026-11-14; wired 2026-11-16)
What the tracking layer receives from any detector, the football detector included:
- One record per processed frame: `frame` (int, source video frame index, strictly increasing), `t` (seconds,
  PTS), `detections`. This is the `spana.detections` 1.4.0 frame built by `spana.artifacts.detection_frame`.
- Persons only (`PlayerDetector`). One row per detection: `[x1, y1, x2, y2, score, class_id, multi_body]`. Box in
  source pixels, inside the frame, `x2 > x1`, `y2 > y1`. Score in [0, 1]. `class_id` names the box's class via the
  artifact's `class_names`; for the football detector it is a role hint only (player / goalkeeper / referee), which
  the tracker does not use. Roles come from a later layer (decision 2026-11-16).
- Football detector -> persons: `spana.detection.person_view.PersonView` wraps `RoboflowDetector`:
  1. keeps `detector.person_classes` (`config/roboflow.yaml`) and drops the ball;
  2. applies `detection.score_low` and `min_box_height_frac`;
  3. merges duplicates across classes with class-agnostic NMS at `detection.nms_iou`, keeping the higher-scoring box;
  4. sets `multi_body` from `detection.multibody_*`.
  The artifact records `model.person_view`.
- Thresholds: one source, default.yaml `detection`:
  - The football detector is asked for boxes down to `detection.score_low` (0.10). PersonView refuses a detector
    whose request confidence is higher.
  - The tracker uses `score_low` / `score_high` as for YOLOX.
  - `detector.confidence` (0.50, roboflow.yaml) stays the operating point for detector evaluation only.
- `cmd_track` checks the artifact's `detection_config` against default.yaml `detection` for both backends.
  The roboflow backend does not use the tiling and union keys in that section.
- Checked by `tests/test_detection_interface.py` and `tests/test_person_view.py` (including detect -> track on a
  synthetic clip and the licence gate).

## Player tracking — `spana/tracking/`
- In: `spana.detections` (must match video sha256 and current `detection_config`) + video frames.
- Artifact out: **`spana.tracks` 2.5.0** (2.4.0, 2.3.0, 2.2.0 and 2.1.0 still validate with their own meaning) — top level `schema, schema_version, provenance, video,
  detections_sha256, frames, tracklets`; frame `{frame, t, camera{status, affine, inliers, hist_distance},
  tracks[], ended[[track_id, EndReason]]}`; track keys: `track_id, state, confirmed, source, box,
  detection_index, detection_score, confidence, contested, age_frames, missed_frames, time_since_observed_s,
  observed_frames, epoch, occluder, max_overlap_iou, overlap_with, recoveries, last_gap_s,
  possible_predecessors, identity, identity_rivals, uncertain_episodes, identity_doubt, resolved_by`
  (2.2.0: + `identity_doubt`. 2.3.0: + `resolved_by` = `REID` / `APPEARANCE` / null — the cue that cleared the
  latest IDENTITY_UNCERTAIN episode; null while uncertain or before any episode; REID only if re-ID cleared every
  rival on every frame of the run and there was no appearance doubt; config `reid_resolve`); tracklet keys: `track_id, epoch,
  first_frame, last_frame, last_observed_frame, observed_frames, confirmed, end_reason, recoveries,
  possible_predecessors`.
  - `occluder` always names a track live on the same frame (validator). Since 2026-12-15 (no schema change): when the
    occluder ends in a settle split, the hidden track's `occluder` names the new id that continues the same body
    (`records/track_settle_split_fix_2026-12-15`). Default `settle_s` 0.5 / `settle_max_overlap_iou` 0.2 since
    2026-12-15 (were 1.0 / 0.0).
  - 2.5.0 (camera-UNKNOWN carry, `tracking.camera_unknown_carry`, OFF by default; `carry_gate_h`,
    `carry_clear_margin_h`, `carry_max_height_ratio`, `carry_min_tracks`, `carry_min_share`, `carry_max_alt_share`,
    `carry_max_scatter_h`; config 2.51.0; `records/keep_ids_camera_unknown_2026-12-19`): camera `status` may be
    **`CARRIED`**. The camera estimate was UNKNOWN on that frame and the tracker took the camera motion from the
    player boxes instead: `affine` is a pure translation (the shift most tracks agree on), `inliers` the number of
    tracks that fit exactly one box clearly under it (>= 2 for the validator, >= `carry_min_tracks` from the
    tracker). **A CARRIED frame is NOT a break**: no track is ended for the camera, the epoch does not change, and
    the frame was associated by the ordinary rules. Readers that treat CUT / UNKNOWN as a break (follower, ball
    occlusion) continue through it; readers that take evidence only on OK / FIRST frames (team colour) take none on
    it; the tracker learns no appearance and no re-ID reference on it. UNKNOWN keeps its meaning (every track ended,
    new epoch) and is what the frame stays when the boxes do not support one shift. The switch off writes no CARRIED
    frame; such a document also validates as 2.4.0. The ball documents never carry CARRIED (the ball tracker has
    its own camera reading). Decisions: `carry` (`tracks, boxes, clear, other_shift, shift, scatter_h, std_px`) and
    `carry_refused` (same + `reason`: TOO_FEW_BOXES, NO_COMPATIBLE_PAIR, TOO_FEW_CLEAR, MOST_BOXES_DO_NOT_MATCH,
    TWO_SHIFTS, BOXES_DISAGREE).
  - 2.4.0 (settle rule, `tracking.settle_uncertain`, ON by default since 2026-12-10 (Nathan); `settle_s`, `settle_max_overlap_iou`; config
    2.33.0; `records/track_settle_2026-12-10`): an uncertain track that stood alone (observed, uncontested, no new
    trigger, no other live track's box over it) for `settle_s` is one player from then on. `resolved_by` may be
    `SETTLED`: the track was never CERTAIN before (born uncertain) and is CERTAIN in place; it does NOT say which
    of its `possible_predecessors` it is. `EndReason` may be `IDENTITY_SETTLED`: a track with a CERTAIN past ended
    and, on the same frame and box, a new track starts confirmed and CERTAIN (age 0), naming the ended track and
    its rivals in `possible_predecessors`. A track id's CERTAIN rows therefore never join the two sides of a
    possible swap. Decisions: `identity_resolved` (resolved_by SETTLED, `alone_s`), `identity_settled_split`, and a
    `spawn` row with `split_of`. Neither value is valid in a 2.3.0 or older document.
  - 2.2.0: `identity_doubt` (bool) = the track continued through an appearance veto on an exclusive motion link
    (`tracking.appearance_doubt_link`, decision `doubt_link`). `identity` is CERTAIN only with no
    `identity_rivals` and no `identity_doubt`, so IDENTITY_UNCERTAIN may have no rivals. 2.1.0 documents still
    validate with their 2.1.0 meaning (no `identity_doubt` key, uncertain <=> rivals).
  - Config 2.13.0 (2026-11-20, `records/silent_transfer_fix_2026-11-20`), same contract and version, no key added:
    `identity_rivals` may also name the `possible_predecessors` of an ambiguous spawn (`tracking.ambiguous_spawn_uncertain`:
    a track born naming >= 2 predecessors starts IDENTITY_UNCERTAIN, `uncertain_episodes` 1). A crossing without a
    contest (`tracking.crossing_uncertain`, `crossing_min_ioa`, `crossing_hidden_rivals`) also marks both tracks.
- Side output: decision log `*.decisions.jsonl` (every association, refusal, spawn, end). `identity_uncertain` rows
  carry `rule`: CONTESTED_MATCH, CROSSING (+ `rival_inside, rival_observed, look_similarity`) or AMBIGUOUS_SPAWN
  (+ `rivals`); `identity_resolved` rivals may include `(predecessors)`: PREDECESSOR. Since config 2.46.0 (tracks
  schema unchanged, 2.4.0): `match_kept_ambiguous` (`track_id, detection, own_cost, hidden_tracks`) and
  `identity_uncertain` rule KEPT_AMBIGUOUS_BOX (`rival`) when `tracking.keep_ambiguous_box` (ON) keeps a confirmed
  track's own box that only a hidden track fits as well: the row is contested and IDENTITY_UNCERTAIN, its rivals the
  hidden tracks (both ways), instead of `match_refused` AMBIGUOUS_WITH_HIDDEN_TRACK and a new ambiguous spawn. `match`
  rows may have stage S3L (`tracking.unconfirmed_low_score`, OFF: unconfirmed tracks on low-score boxes).
- Side output: decision log `*.decisions.jsonl` (every association, refusal, spawn, end).
- Tracker protocol (`spana/tracking/protocol.py`, 2026-11-20, used by the tracker bench only; `spana.cli track`
  still drives `MultiPlayerTracker` directly): `Tracker.update(detections, FrameInput) -> List[TrackOutput]`.
  `FrameInput{index, t, image (BGR or None), embeddings (N x D per detection or None)}`; `TrackOutput{track_id,
  detection_index, box, identity_certain}` = a confirmed track observed on exactly one of the frame's detections.
  `check_outputs` enforces unique ids / detections and the detection's box. Candidates: `bench/adapters/`
  (`bench/README.md`); nothing under `spana/` imports `bench`.
- CLI: `python -m spana.cli track --video --config --detections --out`.

- Offline tracklet linking (`spana/tracking/linking.py`, on main 2026-11-20): in a
  `spana.tracks` document (2.1.0-2.3.0) + its decision log + the video; out the SAME contract and version (no field
  added): a linked chain is one track (the first member's id), written as a tracker recovery (gap rows LOST / HELD,
  camera-carried box, `recoveries` + 1, `last_gap_s` = gap; `uncertain_episodes` carried along the chain;
  `confidence` never raised). Side outputs: `*.decisions.jsonl` (the input log, ids renamed, + `link` rows) and
  `*.links.jsonl` (`spana.links` 1.0.0: header `{kind, schema, schema_version, tracks_in, tracks_out, linking_config,
  embedder}`, then per predecessor tracklet with a candidate `{kind link|abstain, from_track, to_track, head, gap_s,
  displacement_h, gate_h, similarity, terms{gap, motion, appearance, team}, cost, margin_successors,
  margin_predecessors, cleared_by_appearance, reasons, from_last_observed_frame, to_first_frame, candidates,
  predecessor_candidates}`). Provenance gains `stage, embedder, links, abstentions, source_tracks_provenance`.
  Config `config/tracking/linking.yaml` (own schema 1.1.0: + `allow_uncertain_clearance`, off). `Embedder`: `embed(frame, boxes) -> [vec|None]`,
  `aggregate(vecs)`, `similarity(a, b) -> [0,1]|None`. CLI: `python -m spana.cli link --video --config
  --linking-config --tracks --decisions --out`.

## Tracks -> keeper slots (defined 2026-12-13; `spana.keepers` 1.2.0; `keepers.enabled: false`)
- **1.2.0 (config 2.41.0):** `views` gains `sides`: two disjoint lists of view groups (null exactly when `ends` is
  null); `ends` are the two seed groups, `ends[i]` lies in `sides[i]`. View groups in neither list are middle.
- **1.1.0 (`keepers.by_end: true`):** also needs the pinned view backbone (`models/dinov2_small.json`, weights in
  `keepers.view_backbone_dir`, local, hash checked). The document gains `views` {sampled_frames, frames_per_group,
  candidate_seconds_per_group, ends, backbone}; status reasons `TWO_ENDS`, `ENDS_NOT_FOUND`,
  `END_HAS_NO_CLEAR_KEEPER`; unplaced reasons `NOT_AT_ONE_END`, `CROWDED`. The 1.0.0 fields below are unchanged.
- **Command:** `spana/identity/keepers.py`, CLI `python -m spana.cli keepers --match-id M --half N --config C
  --piece VIDEO TRACKS DETECTIONS [--piece ...] --out keepers.json` (pieces of one half in time order).
- **In:** validated `spana.tracks` + its `spana.detections` per piece, the videos, the pinned re-ID model
  (`reid_resolve.model_record`). Tracks and detections are read only; track ids are not rewritten.
- **Out: `spana.keepers` 1.0.0:** `half`, `inputs` (per piece: hashes, fps, frame range), `keepers_config`, `model`,
  `status` ESTABLISHED (`TWO_GROUPS`) | UNKNOWN (`FEWER_THAN_TWO_GROUPS`, `TOO_LITTLE_EVIDENCE`,
  `SLOTS_NOT_DISTINCT`, `THIRD_GROUP_TOO_LARGE`), `groups`, `candidates`, `slots` S1 / S2 (two people, no team
  meaning): `tracks` [{piece, track_id, frame, frame_end, observed_frames, gk_share, similarity, margin}] and
  `timeline` runs {piece, frame, frame_end, state, reason, track_id} covering every frame of every piece: HELD
  (`SLOT_TRACK_OBSERVED`), UNCERTAIN (`SLOT_TRACK_NOT_OBSERVED`, `UNPLACED_GOALKEEPER_CLASS_TRACK`), OFF_SCREEN
  (`NO_SLOT_TRACK_IN_VIEW`), UNKNOWN (the status reason); `unplaced` goalkeeper-class tracks with a reason.
- **Guarantees (validator):** a track is in at most one slot; a slot is on at most one track per frame; HELD only
  inside its track's range; with status UNKNOWN no slot holds anything.
- **Not a consumer contract yet:** nothing reads this document; the team side per slot is NOT DEFINED.

## Tracks -> team classification (defined 2026-11-22; `spana.teams` 1.13.0: roles, uncertain stretches, partial kit evidence, keeper kit, 2026-12-10; short segments, start fill, crowd answers 2026-12-14; kit looks 2026-12-15)
- **Command:** `spana/teams/classifier.py`, CLI `python -m spana.cli teams --match-id M --config C --clip VIDEO TRACKS
  DETECTIONS [--clip ...] --out teams.json`. Every clip of one match goes in together, so TEAM_A is one kit across
  the match's clips. Design: `records/design/TEAM_CLASSIFICATION_V1_DESIGN.md`.
- **In:** per clip the video, a `spana.tracks` document (2.1.0-2.3.0), and the `spana.detections` artifact it was
  made from (`class_names` gives the role hint, used only with roles on; roles are on since 2026-12-10). Both are validated and hash-checked.
- **Out: `spana.teams` 1.13.0** (1.0.0 - 1.12.0 still validate; 1.8.0 / 1.10.0 / 1.12.0 / 1.14.0 = 1.7.0 / 1.9.0 /
  1.11.0 / 1.13.0 + the 1.6.0 keeper_slots block, written by `keeper-sides` from a 1.7.0 / 1.9.0 / 1.11.0 / 1.13.0
  document):
  - 1.13.0 (`team.kit_looks`, config 2.47.0, `records/team_kit_looks_2026-12-15`): + segment key `kit_looks` (null,
    or {reason_before COLOUR_OUTLIER | COLOUR_OUTLIER_NO_ROLE, look_distance, other_team_distance,
    not_a_player_distance, votes, frames}) and model key `kit_looks` (null, or {space "hue", not_a_player_looks,
    TEAM_A [{frames, tracks}], TEAM_B [...]}: the looks summary beside the clusters). A TEAM answer on a segment that
    was a colour outlier after every other rule, from each team's looks learned on its own decided CERTAIN players in
    this match (chroma only). Never a role, never context (applied last), not positional context for keeper votes or
    keeper sides; `keeper-sides` turns it back to UNKNOWN (its `reason_before`) on a track a keeper slot holds.
    `classify` needs `appearance.hue_bins` with the key on.
  - 1.11.0 (`team.crowd_answers`, config 2.45.0, `records/team_crowd_answers_2026-12-14`): + segment key `crowd`
    (null, or {rule AGREEMENT | CHOICE, candidates [track ids]}). A TEAM answer on an uncertain stretch (identity
    UNCERTAIN segment): AGREEMENT = every candidate of the stretch (the track's own CERTAIN past, its possible
    predecessors and rivals, never-confirmed fragments left out) has that team and no kit frame of the stretch votes
    the other, until a new candidate is named; CHOICE = candidates on both teams and the stretch's kit votes all choose
    it (>= `min_votes`, median within `outlier_distance`). Never on a stretch holding a colour outlier, never a role,
    never in the fit, not positional context; `keeper-sides` turns it back to UNKNOWN on a track a keeper slot holds or
    next to one (`--changes`). The validator checks the candidates' teams in the document. `classify` needs the
    clips' `crowd_stretches` (tracks rows) with the key on.
  - 1.9.0 (`team.start_fill`, config 2.44.0, `records/team_unconfirmed_start_fill_2026-12-14`): + segment key
    `start_fill` (bool). True on a segment of its own over a track's unconfirmed start: the track's rows from its
    first row to the row before its first segment, every one unconfirmed, identity CERTAIN, `uncertain_episodes`
    0, no `identity_rivals`, camera OK / FIRST, no missing frame; label = the first segment's TEAM_A / TEAM_B
    (rule 4, identity CERTAIN, not short evidence). No evidence of its own (`evidence_frames` 0, votes 0). The
    validator needs the key on, the fill first in its track and directly before a same-team CERTAIN answer with
    evidence; with the tracks documents it checks every row. Not positional context for the goalkeeper vote or
    `keeper-sides`; `keeper-sides` drops the fill of any track a keeper slot holds (reported in `--changes` as
    after UNKNOWN). Never across an uncertain row, never across tracks, never forward.
  - 1.7.0 (`team.short_segments`, ON, config 2.43.0, `records/team_unknown_coverage_v2_2026-12-14`): + segment key
    `short_evidence` (bool). True on a TEAM_A / TEAM_B answer of a segment with too few clean frames (today's
    TOO_FEW_CLEAN_FRAMES) whose evidence frames, at least `team.min_votes`, ALL vote that team, within
    `team.outlier_distance` of it and farther from the other centre by `team.short_min_margin`. The validator
    needs the key on, a team label, no role votes and every vote for that label. Such answers are not used as
    positional context by the goalkeeper vote or by `keeper-sides`; on a keeper slot's segment the key is false.
  - 1.5.0 (`team.keeper_by_kit`, OFF, config 2.38.0, `records/team_keeper_by_kit_2026-12-10`): + segment key
    `role_kit` (null, or {side, segments, distance} on a GK_A / GK_B segment whose side was taken from the decided
    keeper candidates of the same kit; the validator needs the key on, the side equal to the label and no
    majority of own votes for the other side).
  - 1.4.0 (`team.partial_evidence`, ON, config 2.37.0, `records/team_kit_in_crowds_2026-12-10`): + segment key
    `partial_evidence_frames` (how many of `evidence_frames` were read from the part of an overlapped box's torso
    band that no other detection box covers; `team.partial_min_visible_share`, `partial_min_visible_px`). Partial
    evidence is never in the model fit and is used only where clean evidence gives no eligible segment; a segment
    with `partial_evidence_frames` > 0 is TEAM_A / TEAM_B / UNKNOWN only (the validator refuses a role).
  - 1.3.0 (`team.uncertain_segments`, ON, config 2.34.0, `records/team_uncertain_2026-12-10`): + segment key
    `identity` CERTAIN | UNCERTAIN. An UNCERTAIN segment is a run of confirmed IDENTITY_UNCERTAIN rows of one
    episode count and rival set, between its first and last clean kit frame that voted; it is TEAM_A / TEAM_B (no
    vote for the other team) or UNKNOWN, never a role, and never in the model fit. It says which kit the track
    wears there, NOT which player it is: identity consumers keep reading `spana.tracks`. Uncertain frames outside
    a run are in no segment (`label_at`: OUTSIDE_SEGMENT). `model` describes the CERTAIN segments only.
  - `{schema, schema_version, provenance, match_id, inputs [{clip, video_sha256, tracks_sha256,
    detections_sha256}], team_config, appearance_config, feature: torso_colour_hs_hist_v1, model {status FITTED |
    ABSTAIN, reason None | TOO_FEW_SEGMENTS | CLUSTERS_NOT_SEPARATED | CLUSTERS_OVERLAP | CLUSTER_TOO_SMALL,
    clusters [{label, segments, evidence_frames, radius}], separation, trimmed_segments, outlier_segments}, tracks
    [{clip, track_id, segments [{frame, frame_end, label, reasons, evidence_frames, votes {TEAM_A, TEAM_B, abstain},
    dist {TEAM_A, TEAM_B}, role_hint_share {class: share}, role_position (1.2.0) null | {frames, GK_A, GK_B,
    none}}], flags [TEAM_CHANGE]}]}`.
  - A segment is a maximal run of the track's rows that are confirmed and identity CERTAIN. Frames outside every
    segment read UNKNOWN / OUTSIDE_SEGMENT (`label_at`).
  - A decided label has no reason; UNKNOWN has at least one.
  - `TEAM_CHANGE` is a QA flag when one track has two different decided labels.
- **Labels** (`TeamLabel`): `TEAM_A, TEAM_B, GK_A, GK_B, REFEREE_OTHER, UNKNOWN` (1.2.0). `GOALKEEPER, REFEREE`
  exist only in documents of 1.1.0 or older and fail validation in 1.2.0; the new role labels fail in older ones.
  - **Roles are ON** (`team.roles_enabled: true`, decision 2026-12-10, reverses 2026-11-22). Only a colour outlier
    from both kits can get a role. REFEREE_OTHER = the detector's referee hint holds the majority. GK_A / GK_B = the
    goalkeeper hint holds the majority AND the position votes agree: per evidence frame, among team-answered
    observed players (`role_gk_min_players`, `role_gk_min_team_players` per team), the candidate is end-most in
    picture x (`role_gk_side_share`) and one team is nearer on average by `role_gk_team_margin_h` of his box
    heights; the segment needs `role_min_frames` votes at `role_min_share` with the other side under
    `role_conflict_share`. No memory of ends (half-time switch safe). Otherwise UNKNOWN.
  - With `roles_enabled: false` every role label fails validation and a colour outlier is UNKNOWN / COLOUR_OUTLIER,
    never the nearest team.
  - A / B are per-match names: TEAM_A is the cluster of the earliest-starting segment, with no home / away meaning.
- **Reasons** (`TeamReason`): `TOO_FEW_CLEAN_FRAMES, LOW_VOTE_SHARE, COLOUR_OUTLIER (1.1.0), COLOUR_OUTLIER_NO_ROLE,
  ROLE_HINT_CONFLICT, ROLE_POSITION_UNSURE (1.2.0: keeper hint, position votes exist but do not decide),
  MATCH_MODEL_ABSTAIN`, plus `OUTSIDE_SEGMENT` (`label_at` only).
- **Match abstention:** the whole match is UNKNOWN when the two kit centres are closer than
  `team.min_cluster_separation`, or not farther apart than `team.min_separation_radius_ratio` x the larger cluster
  radius (CLUSTERS_OVERLAP), or a cluster is too small.
- **Config:** `team` (schema 2.32.0: `roles_enabled: true`, `role_gk_*`) plus the `appearance` crop geometry.
- **Validation:** `validate_teams(doc, tracks_by_clip)`.
- **Consumers:** none yet. Linking's `teams` input stays unwired.
- **Scoring:** `tools/team_score.py`, DEV side labels `data/labels/<clip>/teams_v1` (`records/team_score_v11_2026-11-22`,
  `records/team_roles_2026-12-10`). For 1.2.0 it also reports `role_units, role_answered, role_wrong, role_coverage,
  team_player_wrong`; a GK_A label is scored through the A / B permutation, REF and OTHER as REFEREE_OTHER.
- **Review sheets:** `python -m tools.team_review_sheet --video --tracks --teams --clip --out-dir [--groups]
  [--title]` (`config/team_review.yaml`, presentation only): contact sheets of sample crops per label / UNKNOWN
  reason, plus `<clip>_summary.json`. Never overwrites. For looking, not a measurement.

## DEV team side labels (defined 2026-11-22, `evaluation/team-labels-dev`)
- **`spana.team_sides` 1.0.0** (`tools/team_label_sheet.py` writes the template; Nathan fills it in):
  - `{schema, schema_version, split: DEV, match_id, clip {name, sha256}, label_version, gt_sha256, annotator,
    sides_allowed, sides {gt id: A | B | GK_A | GK_B | REF | OTHER}, notes}`;
  - one file per clip; the same letter means the same kit in every clip of the match.
- **Frozen** by `tools/freeze_team_labels.py` to `data/labels/<clip>/teams_v<N>/{sides.json, FROZEN.json}`:
  - DEV only;
  - hashes of the frozen GT re-checked;
  - exactly the GT ids, each with one side;
  - never overwritten.
  The GT version `v<N>` itself is not touched.

### State enums (`spana/records.py`)
| enum | values |
|---|---|
| `TrackState` | ACTIVE, OCCLUDED, LOST, TERMINATED (only via `ended`) |
| `IdentityState` (per track, orthogonal to TrackState) | CERTAIN, IDENTITY_UNCERTAIN |
| `PositionSource` | OBSERVED (ACTIVE only), PREDICTED, HELD (OCCLUDED/LOST only) |
| `CameraStatus` | OK, UNKNOWN, CUT, FIRST, CARRIED (`spana.tracks` 2.5.0 only: motion taken from the player boxes, not a break) |
| `EndReason` | UNCONFIRMED_MISSED, UNCONFIRMED_TIMEOUT, LOST_EXPIRED, CAMERA_CUT, CAMERA_MOTION_UNKNOWN, LEFT_FRAME |
| `TargetState` (target identity) | TARGET, CANDIDATE (2.0.0: proposed relink awaiting confirmation), LOST, ABSTAIN |
| `TargetReason` (target identity) | TRACK_OBSERVED, NOT_CONFIRMED, IDENTITY_UNCERTAIN, AFTER_UNCERTAIN, TRACK_OCCLUDED, TRACK_LOST, TRACK_ENDED, RELINK_PREDECESSOR (2.0.0), USER_VOUCHED (2.2.0), REENTRY_REID (2.4.0), PLAYER_CONFIRMED / GALLERY_REID / PLAYER_REJECTED / CONFIRMATION_CONFLICT (2.10.0) |

## Ball tracking — `spana/ball/`, `spana/detection/ball_view.py` (defined 2026-11-19)
- Ball view: `BallView(detector, detector.ball_classes, cfg.ball)` keeps ball-class boxes with score >=
  `ball.score_min`, NMS at `ball.nms_iou`, no size floor. `detect --backend {roboflow,local} --ball-out PATH` writes
  it from the same detector pass as the person view (one request per frame; the detector is asked down to
  min(detection.score_low, ball.score_min)). It is a `spana.detections` 1.4.0 document with `model.ball_view` and
  `detection_config` = the `ball` config section. `track` refuses it; `ball` refuses anything else.
- Ball tiling (2026-11-23, config 2.22.0, OFF by default): with `ball.tile_size_frac` > 0 the ball view also runs
  the detector on square tiles of side `tile_size_frac` x frame height (`spana.detection.ball_view.tile_grid`: the
  fewest evenly spaced tiles with at least `ball.tile_overlap_frac` overlap; two on 1920 x 1080 at 1.0).
  - Only the ball class is kept from tiles.
  - A tile box within `ball.tile_edge_margin_frac` of the side of an internal tile edge is dropped.
  - Everything is merged by the view's NMS.
  - Persons are never tiled.
  - Local backend only: hosted inference refuses it.
  - The three tile keys are part of `VIEW_KEYS`: `spana.cli ball` refuses ball detections made under another tile
    setting (and ball-view detections made before 2.22.0, which lack the keys).
- **Ball path, `spana.ball_path` 1.2.0** (2026-12-03; 1.0.0 and 1.1.0 are no longer written or accepted;
  `spana/ball/path.py`, `validate_ball_path`): the ball decided
  OFFLINE over one whole `spana.ball` 1.5.0 document. `spana.cli ball-path --ball B --config C --out P`.
  - Consumers of ball positions (possession / touches, events) should read the path's SEEN frames, not the
    tracker's per-frame state.
  - Top level: `schema, schema_version, provenance, video, ball_sha256, ball_path_config, frames, stretches, gaps`.
  - Frame: `{frame, t, state, reason, stretch, center, diameter, score}`.
    - SEEN / CONFIDENT_STRETCH: exactly one confident stretch covers the frame and sighted the ball on it. It
      carries the position.
    - UNKNOWN / HOLE (inside the one covering stretch, not sighted), OUTLIER (1.7.0: sighted, but off the line of
      its neighbours; names its stretch), CONFLICT (two or more confident stretches),
      GAP (between path segments), NO_BALL (before the first or after the last): never a position.
  - Stretch: `{stretch, hypothesis, first_frame, last_frame, sightings, frames, duration_s, density, confident,
    on_grass, extent_d, off_pitch_static, move_d, player_gap_d, moved, hypothesis_link, moving_rival, still_rival, still_jump, spare_ball, outliers}`.
    - It is the sightings of one hypothesis, split at holes > `ball_path.max_hole_s`, at CUT / UNKNOWN camera frames,
      and before a sighting with `rejoin_d` > the ball document's `ball_config.reacquire_max_d`.
    - Confident = `duration_s >= ball_path.min_stretch_s` and `density >= ball_path.min_density`.
    - Every stretch is listed, confident or not.
    - 1.1.0, rule "off the grass AND still" (config 2.23.0, `ball_path.off_pitch_static`, OFF by default;
      `records/ball_off_pitch_static_v1_2026-12-03/DESIGN.md`):
      - `on_grass`: how many of its sightings lie on the ball pass's grass mask; null when any was not measured.
      - `extent_d`: its sighting centres carried through `camera_affine` into the picture of its last sighting, the
        largest distance between two of them, in ball diameters (max of `ball.min_diameter_px` and its median
        sighting diameter).
      - `off_pitch_static`: the rule is on, `on_grass` is 0 and `extent_d` < `ball_path.static_max_extent_d`. Such
        a stretch is NOT the ball: it covers no frame (NO_BALL / GAP, never CONFLICT with another stretch).
      - Wherever this section says "confident stretch" for frames and gaps, read "confident and not
        `off_pitch_static`". A consumer that lists accepted stretches must test both keys.
      - `on_grass` and `extent_d` are written for every stretch, rule on or off.
    - 1.7.0 (2026-12-07; 1.6.0 is no longer written or accepted: re-run `ball-path`), "outlier sighting" (config
      2.29.0, `ball_path.outlier_silent`, built OFF, `outlier_window_s` 0.2, `outlier_min_d` 2.0, `outlier_agree_d`
      1.0; `records/ball_unseen_g2_error_classes_2026-12-07/RECORD.md`): stretch key `outliers`, written rule on or
      off: how many sightings of a confident stretch lie more than `outlier_min_d` diameters from where the two
      sightings before point AND from where the two after point back, while those two predictions agree within
      `outlier_agree_d`. With the switch on such a frame is UNKNOWN / OUTLIER (no position, `stretch` named).
      A consumer that lists reasons must know OUTLIER (`tools/detector_mine.py` window summaries do not count it).
      `summary` counts `outlier` frames and `outlier_sightings`.
    - 1.6.0 (2026-12-07), "still jump" (config
      2.28.0, `ball_path.still_jump_silent`, built OFF; `records/ball_unseen_g2_error_classes_2026-12-07/RECORD.md`):
      stretch key `still_jump`, written rule on or off: a confident stretch that is not `moved` and begins farther
      from where the last confident moved stretch before it ended (no camera break between) than
      `ball.gate_base_d + ball.max_speed_d_per_s x wait` diameters. With the switch on it answers on none of its
      frames (UNKNOWN / CONFLICT, like a silent still rival). `summary` counts `still_jumps`.
    - 1.5.0 (2026-12-06), "still rivals" (config
      2.27.0, `ball_path.still_rivals_silent`, ON by default since 2026-12-07; `records/ball_still_rivals_2026-12-06/DESIGN.md`): stretch
      key `still_rival`, written rule on or off: a ball-answer stretch that is not `moved` and shares a frame with
      another such stretch. With the switch on it answers on none of its frames: a frame it alone covers is
      UNKNOWN / CONFLICT (no position) and a gap across it is of kind CONFLICT. `summary` counts `still_rivals`.
    - 1.4.0 (2026-12-06), "hypothesis link" (config
      2.26.0, `ball_path.link_same_hypothesis`, built OFF, `link_hypothesis_max_wait_s` 1.0;
      `records/ball_hypothesis_link_2026-12-06/DESIGN.md`): stretch key `hypothesis_link`, written rule on or off:
      the stretch is confident and another confident stretch of the same tracker hypothesis starts / ended within
      the wait with no camera break between. With the switch on the two are linked for `moved` whatever the
      distance.
    - 1.3.0 (2026-12-06), "moving rival" (config 2.25.0,
      `ball_path.spare_moving_rival`, ON by default since 2026-12-06; `records/ball_spare_ball_v2_2026-12-06/DESIGN.md`): stretch key
      `moving_rival` (written rule on or off) = confident, not `moved`, and a confident stretch that `moved` and is
      not `off_pitch_static` shares at least one frame with it. With the switch on such a stretch is `spare_ball`
      whatever its `player_gap_d`, also without player tracks. The switch needs `spare_ball`.
    - 1.2.0, rule "spare ball" (config 2.24.0, `ball_path.spare_ball`, ON by default since 2026-12-04;
      `records/ball_spare_ball_v1_2026-12-03/DESIGN.md`):
      - `move_d`: the largest distance between two of its sightings at most `ball_path.still_window_s` apart, the
        earlier carried through `camera_affine` into the later one's picture, in ball diameters (as `extent_d`).
        Still = `move_d` < `ball_path.still_max_move_d`.
      - `player_gap_d`: the smallest, over its sightings, of the sighting's `player_gap` / max(`ball.min_diameter_px`,
        that sighting's diameter); null when any was not measured (ball pass without `--tracks`).
      - `moved`: not still, or (confident stretches only) linked directly or through still confident stretches to a
        confident stretch that is not still. Linked = one's last sighting is before the other's first, no CUT /
        UNKNOWN camera frame between, wait <= `ball_path.link_max_wait_s`, and the earlier one's last position
        carried into the later one's first picture is <= `ball_path.link_max_d` diameters away.
      - `spare_ball`: the rule is on, the stretch is confident, `moved` is false, `player_gap_d` is not null and
        > `ball_path.spare_min_player_gap_d`. Such a stretch is NOT the ball: it covers no frame, like
        `off_pitch_static`. Wherever this section says "confident stretch" for frames and gaps, read "confident,
        not `off_pitch_static` and not `spare_ball`". A consumer that lists accepted stretches must test all three.
      - `move_d`, `player_gap_d` and `moved` are written for every stretch, rule on or off.
  - Gap: `{from, to, frames, duration_s, kind, distance_d, allowed_d}`. `from` / `to` =
    `{frame, t, center, diameter, stretch}` of the last SEEN frame before and the first SEEN frame after.
    - `kind`: CAMERA_BREAK, CONFLICT, IMPLAUSIBLE (beyond `gate_base_d + max_speed_d_per_s x duration` diameters
      after carrying `from` through the camera transforms; rare at the default bound), OPEN.
    - Only OPEN supports "left here, arrived there".
  - Names no player (possession does that). No PREDICTED answers.
  - Validation with the ball document recomputes everything.
  - `tools/ball_score.py` scores a path document: SEEN = OBSERVED.
- **Ball state v2, `spana.ball_state` 1.1.0** (2026-12-07; config 2.31.0; DECISIONS 2026-12-07;
  `records/ball_occlusion_anchor_release_2026-12-07/RECORD.md`). `spana.cli ball-state --path P --ball B --tracks T
  --config C --out S`: `--ball` is the `spana.ball` document the path was made from (hash = the path's
  `ball_sha256`), read only. Document key `ball_sha256` added. New frame reasons: LOST / SEEN_ELSEWHERE, LOST /
  REAPPEARED_ELSEWHERE (withdrawn inferences: no position), OCCLUDED_* / SHORT_GAP. New occlusion keys:
  `short_gap` (bool), `withdrawn_frames` (count; then `inferred_frames` is 0). OUT_OF_PICTURE now also ends an
  anchored inference. `validate_ball_state(doc, path, tracks, ball)` recomputes with all three. New config keys
  `ball_occlusion.release_window_s`, `release_min_frames`, `edge_margin_h`, `edge_margin_d`, `short_gap_s`.
  Consumers: none (possession / events / stats / clips must not read it).
- **Ball state (occlusion inference), `spana.ball_state` 1.0.0** (2026-12-07; `spana/ball/occlusion.py`,
  `validate_ball_state`; config 2.30.0 section `ball_occlusion`, `enabled` OFF by default;
  `records/ball_occlusion_inference_2026-12-07/DESIGN.md`). A SEPARATE stage after the ball path:
  `spana.cli ball-state --path P --tracks T --config C --out S`. Reads the ball path and the player tracks of the
  same video (read only); the detector, the ball tracker and the ball path never read it.
  - NO CONSUMER YET (possession, touches, events, stats, clips): a follow-up task. An inferred position is an
    inference, never an observation: no consumer may count OCCLUDED_* as SEEN.
  - Top level: `schema, schema_version, provenance, video, ball_path_sha256, tracks_sha256, ball_occlusion_config,
    frames, occlusions`.
  - Frame, one per path frame: `{frame, t, state, reason, center, radius, anchor_track, since_seen_frames, stretch}`.
    - SEEN / PATH_SEEN: exactly the path's SEEN frames, position and stretch copied. No radius.
    - OCCLUDED_ANCHORED / AT_FEET | HIGH_ON_PLAYER: inferred at an anchor point of the box of `anchor_track`;
      `center`, `radius` (uncertainty, pixels).
    - OCCLUDED_FREE / BALL_ALONE | LEAVING_PLAYER: inferred along the ball's own constant-velocity line.
    - LOST / MAX_DURATION | MAX_RADIUS | ANCHOR_LOST | ANCHOR_UNCERTAIN | CAMERA_BREAK | OUT_OF_PICTURE: an
      inference was given up; no position until the next SEEN frame.
    - UNKNOWN / DISABLED | NO_BALL_YET | NO_HISTORY | NO_PLAYER_HISTORY | PLAYERS_EQUALLY_CLOSE | PATH_CONFLICT:
      no inference; no position.
    - `since_seen_frames`: path frames since the last SEEN frame (0 on SEEN, null before the first).
  - Occlusion, one per disappearance (switch on): `{from_frame, from_stretch, last_seen_center, first_frame, case
    ANCHORED|FREE|UNKNOWN, reason, anchor_track, inferred_frames, end REACQUIRED|REACQUISITION_MISS|LOST|UNKNOWN|
    END_OF_CLIP, end_reason, end_frame, reappear_frame, reappear_stretch, reappear_distance, reappear_radius,
    joined, wrong_anchor}`. `joined` (the stretches before and after are the same ball) only when the ball was
    SEEN again inside the radius of a still-running inference.
- `spana.ball` 1.5.0 (2026-12-03; 1.0.0 - 1.4.0 still validate): + `player_gap` per sighting.
  - `player_gap`: pixels from the sighting's centre to the nearest OBSERVED player box of the frame's tracks (0 inside
    a box), capped at the picture diagonal, which is also the value on a frame with no player box
    (`spana/ball/players.py`); null = the pass ran without `--tracks` (then every `player_gap` is null, and it is a
    number on every sighting when `tracks_sha256` is set).
  - Evidence for the offline ball path only (`spare_ball`); the tracker never sees it and no answer depends on it.
- `spana.ball` 1.4.0 (2026-12-03): + `on_grass` per sighting, top-level `grass_config`.
  - `on_grass`: true / false = the sighting's centre on the grass mask of its frame (`spana/ball/grass.py`: the HSV
    grass mask of `spana.dataset.prefilter.grass_mask` with the `ball_grass` config section, copied priors); null =
    not measured.
  - `grass_config`: the `ball_grass` settings used, or null when nothing was measured (then every `on_grass` is
    null; `tools/detector_mine.py` writes such documents). `spana.cli ball` always measures.
  - Evidence for the offline ball path only. The tracker never sees it and no answer of the ball document depends
    on it: a ball in the air is off the mask.
- `spana.ball` 1.3.0 (2026-11-23): + per-frame `sightings` and `camera_affine`.
  - `sightings`: `[{hypothesis, center, diameter, score, rejoin_d}]`, every hypothesis observed on the frame,
    confirmed or not, selected or not.
    - `rejoin_d`: null when observed on the previous processed frame or starting; else diameters from its predicted
      position.
  - `camera_affine`: previous frame -> this frame; identity unless the camera is OK.
  - The tracker's own `state` (incl. PREDICTED) stays for review; `ball.min_seen_share` is 0 (off).
- `spana.ball` 1.2.0 (2026-11-23; 1.0.0 / 1.1.0 still validate): + top-level `tracks_sha256` (or null).
  `spana.cli ball ... [--tracks T.json]` (same video; must cover every ball detection frame) gives the tracker the
  boxes of the player tracks OBSERVED on each frame. A candidate inside a player's box above the feet zone
  (`ball.feet_zone_h`) is on the body: it cannot start a hypothesis (decision `blocked` / ON_BODY), and a hypothesis
  NOT observed on the previous processed frame rejoins it only within `ball.reacquire_max_d` diameters of the
  predicted position (narrowed 2026-11-23: candidates off the body rejoin as before).
  Without `--tracks` the ball pass knows no players, as before.
- `spana.ball` 1.1.0 (2026-11-23; 1.0.0 documents still validate): + LOST reason SPARSE_OBSERVATIONS. A confirmed
  hypothesis is the answer (OBSERVED / PREDICTED) only while observed on >= `ball.min_seen_share` of its processed
  frames over the last `ball.seen_share_window_s`; a sparse one still counts as a rival (AMBIGUOUS) but is never
  answered. `spana.cli ball` reuses ball detections made under the same ball VIEW keys (`score_min`, `nms_iou`;
  `spana.detection.ball_view.VIEW_KEYS`): tracker settings can change without re-detecting.
- `spana.ball` 1.0.0 (`spana.cli ball --video --config --detections --out`, + `*.decisions.jsonl`): top level
  `schema, schema_version, provenance, video, detections_sha256, ball_config, frames, hypotheses`; frame
  `{frame, t, camera_status, state, reason, hypothesis, center[x,y], diameter, confidence, contested, candidates,
  confirmed_live}` (centre / diameter in source px; confidence uncalibrated); hypothesis
  `{hypothesis, first_frame, last_observed_frame, observed_frames, confirmed_frame, end_frame, end_reason}`.
- `BallState` / `BallReason`: OBSERVED (SINGLE_CONFIRMED, CONTINUING), PREDICTED (SHORT_GAP), LOST
  (NO_CONFIRMED_BALL, GAP_TOO_LONG, PREDICTED_OUTSIDE, CAMERA_DISCONTINUITY), AMBIGUOUS (RIVAL_CANDIDATES,
  SELECTED_HIDDEN_RIVAL). Position / hypothesis / confidence are set only for OBSERVED / PREDICTED, and only on a
  confirmed hypothesis. `BallEndReason`: UNCONFIRMED_EXPIRED, LOST_EXPIRED, CAMERA_DISCONTINUITY.
- Independent of player tracking: no track input; camera motion is estimated in the ball pass.

## Target identity — `spana/identity/` (defined 2026-11-16)
Follow the user's chosen player through a clip, and say so when unsure.
- In: a validated `spana.tracks` artifact + the user's selection.
- Selection (versioned; new kinds are added, never changed): `{kind, version, frame, track_id}`.
  - `track_at_frame` 1.0.0 = a tap on a box the app showed: the track must be live and ACTIVE (observed) on that
    frame. Otherwise `SelectionError` (refused, never guessed).
  - Tap is the chosen way to pick (decision 2026-11-16). Shirt number / photo may come later as hints.
- Out: **`spana.target` 2.14.0** (`spana/artifacts.py` `validate_target`; canonical, atomic, never overwritten).
  2.14.0 (config 2.52.0, `records/target_find_again_2026-12-19`; decision 2026-12-19; `target.find_again`, default
  OFF): + top-level `finds` and `find_again`, + answer reason `FIND_AGAIN` (TARGET), + `target_config.find_again` /
  `find_again_min_crops` / `find_again_max_crops` / `find_again_sample_gap_s` / `find_again_separate_max_iou` /
  `find_again_check_crops` / `find_again_across_cut`. A find = the per-match appearance head found him again on one
  track after a loss (`spana/identity/find_again.py`, see "Find the target again" below): `{track_id,
  last_target_frame, from_frame, to_frame, across_cut, automatic: true, ended (TRACK_END | IDENTITY_UNCERTAIN |
  NEXT_TARGET | SHOT_END | DROPPED), evidence {margin, scores [set 1, set 2], seconds [..], second_tracks,
  candidates, ruled_out {reason: n}, reference_crops, crops, decided_frame, checks [[frame, score]], dropped},
  answers [[frame, box]], replaced [[frame, state, reason, track_id, box]]}`. Its answers are laid over the
  follower's finished answers: TARGET `FIND_AGAIN` only on frames that had no TARGET answer; `replaced` keeps what
  those frames answered before, so with the finds taken out the document is the 2.13.0 document, frame for frame.
  `find_again` = null, or what the search read `{head_crops_sha256, head_model, margin, teams_sha256, held_tracks}`.
  The validator puts `replaced` back and validates the rest as 2.13.0, then checks every find: only with
  `target_config.find_again`; ahead by `margin` on both crop sets; enough clean crops; after a TARGET frame; never
  in the place of a TARGET answer; across a camera cut only with `find_again_across_cut`; with the tracks, every
  answer on an observed CERTAIN box of its track; every `FIND_AGAIN` frame in exactly one find. `gaps` are the gaps
  of the answers with the finds. Switched off: `finds` [], `find_again` null, answers as 2.13.0.
  2.13.0 (config 2.50.0, `records/target_carry_2026-12-17`; decision 2026-12-17): + top-level `carries` (SAM 2 carries
  through unsure stretches, `target.sam2_carry`, OFF: `{last_target_frame, from_track, first, last, frames
  [[frame, track_id, box]], automatic, evidence {forward_min_best, forward_min_margin, backward_best,
  backward_second, stop, stop_frame, crop, gpu_s}}`), TARGET reason SAM2_CARRY (on the carried box, whatever the
  tracker's state for it; then on the carry's last track while CERTAIN), relink confirmation `{kind: auto_reacquire,
  frame}` (`target.reacquire_after_exit`, ON: a re-ID re-entry offer after a LEFT_FRAME end, exactly one candidate
  by `reacquire_min_margin` over the next, exit-side rule on); target_config + `sam2_carry, sam2_carry_max_s,
  reacquire_after_exit, reacquire_min_margin`. `follow(..., carries=)` / `target_document(..., carries=)`;
  `tools/target_score --carries`. The re-find needs track embeddings (`spana.cli embed`).
  2.12.0 (`target.sam2_bridge`, config 2.49.0, `records/target_through_crowds_2026-12-17`; decision 2026-12-17):
  + top-level `bridges` (automatic CONFIDENT SAM 2 bridges of the target's gaps, no tap: `{frame, track_id,
  from_track, last_target_frame, automatic: true, evidence {forward_best, forward_second, backward_best,
  backward_second, frames [S, E], crop, rivals_forward, rivals_backward, out_of_picture_s, gpu_s}}`) and
  target_config `sam2_bridge, sam2_bridge_min_box_iou, sam2_bridge_min_margin, sam2_bridge_max_s,
  sam2_bridge_out_of_picture_max_s`; + TARGET reason SAM2_BRIDGE (on the landing track from E while it is observed,
  confirmed, CERTAIN). Made by an offline stage after the follower (`tools/target_bridge_stage.py`: per gap in time
  order, SAM 2 forward from his last TARGET box with the nearest rivals, landing on the first frame his outline covers
  one CERTAIN box clearly that no rival claims, backward from that box; CONFIDENT only when both directions are clear
  and the backward outline comes back to his own box; never on forward alone); `follow(..., bridges=)` /
  `target_document(..., bridges=)` apply them (refused with the switch off, or onto a box that cannot be TARGET).
  Validated: bridges only with the switch on; each lands after a TARGET frame of its from_track within
  sam2_bridge_max_s, both directions clear by the stored numbers, out_of_picture_s within the limit; with the tracks,
  on an observed, confirmed, CERTAIN box and across no CUT / UNKNOWN camera frame; TARGET on a bridge track only from
  its frame. A later review lists every automatic bridge from `bridges`. 2.11.0 documents keep their meaning.
  2.11.0 (`target.reentry_after_uncertain`, ON, config 2.35.0, `records/reentry_after_uncertain_2026-12-10`):
  + `target_config.reentry_after_uncertain`. A re-ID offer (`relinks[].evidence.kind` reid) may now come from a track
  that was IDENTITY_UNCERTAIN when it was hidden; its `lost_frame` is then the track's last TARGET frame
  (TRACK_OBSERVED), not its last observation. Still CANDIDATE only. 2.10.0 documents keep their meaning.
  2.9.0, 2.8.0, 2.7.0, 2.6.0, 2.5.0, 2.4.0, 2.3.0, 2.2.0, 2.1.0, 2.0.0 and 1.0.0 documents still validate with their own meaning.
  - 2.10.0 (player confirmations, `spana/identity/confirmation.py`, config 2.16.0): + user actions
    `player_confirmation` 1.0.0 / `revoke_confirmation` 1.0.0 (below); + top level `crop_features` (meta of the clean
    crop features used, or null), `claims_identities` (other identities whose CERTAIN answers were given),
    `confirmation_log`, `gallery {human_confirmed: [...]}`, `gallery_reid_log`; + target_config
    `confirm_contradict_reid_margin, confirm_contradict_colour_margin, gallery_reid_resolve, confirmation_scope,
    reid_resolve_enabled, reid_margin`; + reasons TARGET PLAYER_CONFIRMED / GALLERY_REID, ABSTAIN PLAYER_REJECTED /
    CONFIRMATION_CONFLICT. Validated: one log entry per confirmation (action order); CONFLICT exactly when conflicts
    are listed; REVOKED exactly when revoked; gallery entries only from an applied IS_ME's frames; with the tracks,
    each confirmation names one episode of a track observed on its first frame, PLAYER_CONFIRMED only on covered
    frames, GALLERY_REID only after the logged qualifying frame, no TARGET on a NOT_ME episode. Appearance conflict
    verdicts are logged with their margins but not recomputed (the crops are not in the document).
  - 2.9.0: + target_config `resume_after_reid` (answer again after an episode the tracker cleared by re-ID,
    `resolved_by` REID; off by default). Needs tracks 2.3.0 for a REID resolution to exist.
  - 2.8.0: + target_config `offer_hold_s` (an offer kept while its track is briefly hidden; CANDIDATE still only
    on frames where the track is ACTIVE, confirmed, CERTAIN).
  - 2.7.0: + target_config `reentry_exit_edge`, `reentry_exit_edge_max_frac`; + `reentry_log[].exit_excluded`
    (candidates ruled out because the player left the picture by another side). With the tracks the validator
    re-checks every re-ID offer with `spana.identity.reid.exit_side`.
  - 2.6.0: + target_config `reentry_signature` ("mean" | "set"), `reentry_wait_samples`, `reentry_withdraw`; with
    "set" a re-ID offer's similarity is the crop-set similarity (candidate crops <= proposed_frame when waiting);
    relink `dropped_reason` may be WITHDRAWN.
  - 2.5.0: + top-level `reentry_log` (re-entry rule decisions logged when they change during a loss: `frame,
    from_track, offer, reason, track, appearance, position, position_informative, position_reason, combined,
    second_combined, margin, reverse_second_combined, candidates[{track, appearance, position, position_reason,
    combined}]`); + target_config `reentry_mutual, reentry_position_weight`; re-ID evidence `{kind, similarity,
    position, combined, position_informative, second_combined, candidates}` (ranked by combined score).
  - 2.4.0: + `embeddings_sha256` (the `spana.track_embeddings` document used, or null); + target_config
    `reentry_offer, reentry_max_gap_s, reentry_min_similarity, reentry_min_margin`; relink `evidence.kind`:
    `predecessor` {possible_predecessors, candidates} or `reid` {similarity, second_similarity, candidates};
    CANDIDATE reason REENTRY_REID. `validate_target(doc, tracks, embeddings)` recomputes re-ID similarities.
  - 2.2.0: no `target_config.resume_after_doubt_resolved`.
  - 2.1.0: no `target_config.tap_vouches_doubt`, no USER_VOUCHED.
  - 2.0.0: `confirmations` instead of `user_actions`, no `gaps`, no `rejection` in relinks.
  - 1.0.0: TARGET only on the selected track, `track_end`, `track_id` null without an answer, CANDIDATE refused.
  - Top level: `schema, schema_version, provenance, video, tracks_sha256, selection, user_actions, target_config,
    track_ends, relinks, frames, gaps`.
  - `target_config`: `{resume_after_uncertain, relink_max_gap_s, relink_auto_confirm, tap_vouches_doubt,
    resume_after_doubt_resolved, reentry_*, resume_after_reid}` from default.yaml `target` (by version, above).
  - `user_actions` (2.1.0; decisions 2026-11-16: non-blocking offer, tap to re-select, after-match review).
    Versioned records, each applied on its own frame and refused (`UserActionError`) if it does not apply. At most
    one track-changing action (`confirm_relink` / `track_at_frame`) per frame.

| action | fields | effect |
|---|---|---|
| `confirm_candidate` 1.0.0 | `frame, track_id` | accept the CANDIDATE shown on that frame |
| `confirm_relink` 1.0.0 | `frame, from_track, to_track, proposed_frame` | accept an offer by its relink entry, also after it was dropped (the offered track must be live on that frame); TARGET on it from that frame on |
| `reject_candidate` 1.0.0 | `frame, from_track, to_track, proposed_frame` | decline an offer: withdrawn (`REJECTED_BY_USER`), never re-proposed for that loss |
| `track_at_frame` 1.0.0 | `frame, track_id` | a tap on an observed box mid-clip: re-selects the player from that frame on; earlier answers kept |

  - **Player confirmation event** (spana.target 2.10.0; decision 2026-11-20). The player's own statement about a
    track; both records are user actions, refused (`UserActionError`) if they do not apply:

| record | fields | meaning |
|---|---|---|
| `player_confirmation` 1.0.0 | `confirmation_id` (unique), `track_id`, `frame`, `frame_end` (= `frame` for one tap), `verdict` IS_ME / NOT_ME, `source` "player" | the track is / is not me on frames `frame..frame_end`; the track must be observed on `frame`, live throughout, in ONE uncertainty episode (same `uncertain_episodes`) |
| `revoke_confirmation` 1.0.0 | `confirmation_id`, `source` | undo: that confirmation is ignored; every output recomputes as if it had never been made (logged REVOKED) |

    - Episode = (track id, `uncertain_episodes`). Effects only on this target's document: the tracks document, rivals
      and other identities are never changed.
    - IS_ME, applied: the track becomes the answered track from `frame` (like a tap). With `target.confirmation_scope`
      `range` (default) it is answered TARGET PLAYER_CONFIRMED (TRACK_OBSERVED where CERTAIN) on `frame..frame_end`
      only; afterwards, if the track was still uncertain on `frame_end`, the episode taints the track as any
      uncertainty episode (target.resume_after_uncertain). `episode` (measurement only) covers the rest of the
      episode.
    - NOT_ME, applied: the episode is removed from target candidates (ABSTAIN PLAYER_REJECTED while answered; never
      offered by relink / re-entry; no gallery crops).
    - CONFLICT (not applied; logged with evidence; `spana.identity.follower.reconfirmation_list(doc)` lists them for
      re-confirmation): IS_ME when another identity's CERTAIN answer (`claims`) is on the track in the range
      (OTHER_IDENTITY_CERTAIN), the target is CERTAIN on another track (TARGET_CERTAIN_ELSEWHERE), the player said
      NOT_ME for that episode (PLAYER_CONTRADICTION), or every clean crop of the range is nearer another identity's
      reference than the target's own by `confirm_contradict_reid_margin` (REID_CONTRARY) /
      `confirm_contradict_colour_margin` (COLOUR_CONTRARY). NOT_ME when the target is CERTAIN on that track
      (TARGET_CERTAIN: the target then ABSTAINs there, CONFIRMATION_CONFLICT) or the player said IS_ME for it.
    - `confirmation_log[]`: `{confirmation_id, record, status APPLIED|CONFLICT|REVOKED, episode, track_identity,
      track_rivals, target_track, conflicts[{reason, ...}], evidence {clean_crops, appearance {crops, identities
      {id: {reid: [margins], colour: [margins]}}, references}}, gallery_crops, revocation}`.
    - `gallery.human_confirmed[]`: `{confirmation_id, track_id, frame, box}`, one per CLEAN crop (CropFeatures) of an
      applied IS_ME's frames; the machine partition is the target's own TARGET answers (not stored).
    - Gallery re-ID (`target.gallery_reid_resolve` and `reid_resolve.enabled`, off by default): on a later episode
      that alone taints the answered track, each clean uncontested crop is compared with the latest gallery crop from
      before the episode and every rival's reference (its latest clean CERTAIN crop before the episode; the target's
      own earlier tracks are not rivals): CLEAR at >= reid_resolve.margin for every rival, AGAINST at <= -margin (run
      reset), else HOLD (NO_CLEAN_CROP / NO_GALLERY_REFERENCE / NO_RIVAL / NO_RIVAL_REFERENCE / BELOW_MARGIN). Once a
      run spans tracking.identity_resolve_s with reid_resolve.min_evidence_frames clears, each further CLEAR frame
      is answered TARGET GALLERY_REID; nothing carries past it. `gallery_reid_log[]`: `{track_id, episode, evaluated,
      clear, against, hold{reason: n}, resolved_frame, margins, answered}`.
  - Clean crop features (`spana.identity.confirmation.CropFeatures`, `.npz`, `spana.crop_features` 1.0.0 meta with
    tracks_sha256 and re-ID model): per (frame, track) of an ACTIVE, uncontested, non-multi-body observation with no
    other detection above `reid.clean_max_iou` and >= `reid.min_crop_height_px` tall: torso colour and (with
    `--reid`) the pinned re-ID embedding. CLI `python -m spana.cli crops --video --tracks --detections --config
    [--reid] --out X.crops.npz`; `spana.cli target ... [--crops X.crops.npz] [--claims OTHER.target.json ...]`.
  - Review list (not part of the document): `spana.identity.follower.review_list(gaps, cfg)` returns the gaps
    lasting at least `target.review_min_gap_s` (`gap_duration_s` = end_t - start_t); 0 lists every gap.
  - `gaps` (2.1.0): the review timeline. Maximal runs of frames without a TARGET answer:
    `{start_frame, end_frame, start_t, end_t, frames, states, offers: [[from_track, to_track, proposed_frame]]}`.
    The validator recomputes them from the frames.
  - `track_ends`: `{track_id, frame, reason: EndReason}` for each answered track that ended.
  - `relinks`: one entry per proposal: `from_track, to_track, lost_frame` (from_track's last observation),
    `proposed_frame, gap_s, evidence {possible_predecessors, candidates}, confirmation` (null, the user's record,
    or `{kind: auto_confirm, frame}`), `rejection` (2.1.0: null or the user's record), `outcome`
    (PENDING / CONFIRMED / DROPPED) and `dropped_reason` (kept when an offer is confirmed after it was dropped).
  - Frame `{frame, t, state, reason, track_id, box}`, one per tracks frame from the selection frame to the end.
    `track_id` always names the track the answer refers to; `box` is set exactly for TARGET and CANDIDATE.
  - Validated against the tracks artifact:
    - same frames;
    - TARGET / CANDIDATE boxes are those of an ACTIVE, confirmed, CERTAIN track, except TARGET USER_VOUCHED (2.2.0):
      an ACTIVE, confirmed track uncertain only by an appearance doubt (tracks `identity_doubt`, no rivals), whose
      latest tap (selection / re-selection) is on it, made during the doubt, with no rival and the same
      `uncertain_episodes` since, and `tap_vouches_doubt` true;
    - TARGET only on the selection, a re-selection or a relink confirmed at or before that frame;
    - every re-selection is an observed box on its frame;
    - every relink supported by the tracks: the new track names the lost one, it is the only such track born in
      the window, and the gap is within `relink_max_gap_s`.
- Follower (`spana/identity/follower.py`), per frame, on the ANSWERED track (the selection, or a confirmed relink):

| state | reason | when |
|---|---|---|
| TARGET | TRACK_OBSERVED | answered track ACTIVE, confirmed, CERTAIN |
| TARGET | USER_VOUCHED | ... ACTIVE, confirmed, uncertain only by an appearance doubt that the user tapped it during (`target.tap_vouches_doubt`; ends on a rival or a new episode) |
| ABSTAIN | NOT_CONFIRMED | ... not yet confirmed |
| ABSTAIN | IDENTITY_UNCERTAIN | ... IDENTITY_UNCERTAIN now |
| ABSTAIN | AFTER_UNCERTAIN | ... was uncertain since it became the answered track and `target.resume_after_uncertain` is false (2.3.0: an episode that was only ever a no-rival doubt does not count when `target.resume_after_doubt_resolved` is true) |
| ABSTAIN | TRACK_OCCLUDED | ... OCCLUDED |
| LOST | TRACK_LOST | ... LOST |
| LOST | TRACK_ENDED | ... ended (any EndReason incl. CAMERA_CUT) |
| CANDIDATE | RELINK_PREDECESSOR | proposed relink, awaiting the user's confirmation (below) |

  - Never answers before the selection frame.
  - A gap the tracker bridged on the same track id is followed again (the tracker's decision, not this layer's).
  - **Relink (decision 2026-11-16).** Only the tracker's unique predecessor link (DEV 44 / 44). It applies while
    the answered track A is not observed, and only if A was confirmed, CERTAIN and untainted at its last
    observation.
    - B is proposed as CANDIDATE while all hold:
      - B is the only track born within `target.relink_max_gap_s` after A's last observation whose
        `possible_predecessors` names A;
      - B is ACTIVE, confirmed and CERTAIN;
      - no CUT / UNKNOWN camera frame since A's last observation.
    - The candidate is dropped (no further proposal for that loss) when A is observed again, a second such track
      appears, a cut follows, or B stops qualifying.
    - The user's confirmation makes B the answered track (TARGET from that frame). Losses can repeat (chains).
    - `target.relink_auto_confirm` (default false) promotes immediately; for measurement only.
- CLI: `python -m spana.cli target --tracks --config --select-track --select-frame [--actions FILE]
  [--embeddings FILE] --out`
- Re-ID signatures (`spana/identity/reid.py`): **`spana.track_embeddings` 1.1.0** (1.0.0 still validates) — 1.1.0
  adds per track `first_crops, last_crops`: `[{frame, quality (0, 1], emb}]`, crop sets under the looser
  `reid.set_*` rules, compared by `set_similarity` (quality-weighted best pair). `schema, schema_version,
  provenance, video, tracks_sha256, model {name, version, sha256, embedding_dim}, reid_config, tracks`; per track
  `{first, last, first_frames, last_frames}`: unit-length signatures (mean of up to `reid.samples` clean crops at the
  track's start / end) or null. Validated by `validate_track_embeddings(doc, tracks)`. Model pinned by
  `models/spana_reid_v2.json` (ONNX sha256; weights not in git). CLI: `python -m spana.cli embed --video --tracks
  --config --model-record --out`.
- Re-ID evidence in the tracker (config 2.12.0 `reid_resolve`, off by default): `spana.cli track` loads the model
  record named by `reid_resolve.model_record` and refuses it unless the record pins exactly
  `reid_resolve.model_sha256` and the ONNX file has that hash (`spana.identity.reid.load_pinned`). Model registry:
  `models/spana_reid_v2.json` (`c269450e…`, the calibrated one), `models/spana_reid_v3.json` (`56a1b4c8…`, candidate,
  not referenced by config), `models/spana_reid_v4.json` (`2df55a90…`, failed held out 2026-11-21, not referenced by
  config), `models/spana_reid_v5.json` (`1332759f…`, teammate triplet, fails the all-tests held-out rule 2026-11-21,
  not referenced by config); weights are not in git (`*.onnx` ignored). The tracks provenance records `reid_model`.
  (`--confirm` kept as an alias).
- DEV scorer: `tools/target_score.py`. Per labelled player: selected on the first labelled frame with an
  unambiguous NESTED_V2 track match.
  - `--bridges FILE` (2.12.0): `{clip: {player: [bridge, ...]}}` from `tools/target_bridge_stage.py`, applied to the
    unaided follower and to the simulated reviewer (bridges first, then its taps); needs target.sam2_bridge true.
  - Reports correct / wrong / unverified / candidate (correct, wrong, unverified) / abstain / lost time, per player
    and pooled per clip.
  - Relinks are counted as proposed / right / wrong / undecided / confirmed / dropped.
  - `--simulate-user` confirms every candidate judged right.
  - `--simulate-reviewer` works through the gap list. Per gap: confirm a right offer or reject a wrong one,
    otherwise tap the player on the gap's first labelled frame. Reports the actions taken (effort).
  - `--confirmations` (2.10.0): a reviewer tap on an IDENTITY_UNCERTAIN track issues `player_confirmation` IS_ME over
    the following labelled frames of the gap where the track is still this player's (same episode); other players'
    CERTAIN answers (their reviewer run without confirmations) are the claims; a CONFLICT is retried once.
    `--review-sim-config config/review_sim.yaml` adds a seeded share of wrong taps (another player's track, rivals
    first); `--crops` loads `<tracks>.crops.npz`. Reports confirmations issued / applied / conflict by reason /
    wrong / blocked / through and an undo check per player.

- Review video (for people, not an input to any layer): `tools/target_render.py`.
  - Usage: `--video --tracks --target --out`, H.264 via ffmpeg.
  - Draws every observed track, the answer (green TARGET labelled `YOU` on every TARGET frame across track changes,
    the track id only as a small tag; dashed amber offer; no label on any player for ABSTAIN / LOST), the reason in
    plain words, and a
    timeline with the review gaps and the user's actions.
  - `tools/target_demo.py` renders a synthetic demo (drawn players, scripted tracks, real follower; no footage).
- Re-ID headroom (analysis tool, not product code): `tools/reid_headroom.py`.
  - Per labelled player, handovers between their tracks: LOSS (old track gone before the new one was born) /
    OVERLAP.
  - Ranks and picks of three clues among the tracks born meanwhile: tracker `possible_predecessors`,
    camera-compensated foot position, torso colour similarity.
  - Simple relink rules (picks / correct / wrong) and the follower's ceiling with perfect relinking.

- Overlap-guard cost (analysis tool): `tools/guard_cost.py`.
  - What a TARGET → ABSTAIN overlap guard would cost (correct answers lost) and gain (wrong answers avoided) per
    (iou, min_s, hold_s) setting.
  - Sliced into all, contested and near-ball moments.
  - Ball positions from `tools/ball_pass.py` (local detector, one class, schema `spana.class_pass` 1.0.0; DEV
    analysis only).

## Find the target again — `spana/identity/find_again.py` (defined 2026-12-19; `target.find_again: false`)
- **Layer:** target identity. Reads the tracks, the follower's answers, the head crops and, when given, the teams
  and keepers documents and other identities' target documents. Tracks / teams / keepers are never changed.
- **In:** (1) **`spana.head_crops` 1.0.0** (.npz, `HeadCrops`): the per-match head's embedding of every clean row
  (`match_head.clean_row`) of a tracks document, keyed (frame, track id); `meta` = `{schema, schema_version,
  tracks_sha256, model {name, version, sha256}, clean_max_iou, min_crop_height_px}`; refused for another tracks
  document. CLI `python -m spana.cli head-crops --video V --tracks TRK --config C --head-config H --match-head
  HEAD.npz --out CROPS.npz` (needs the head option on in H). (2) the player's `spana.target` document (its answers
  without finds are searched). (3) optional `spana.teams` (+ the clip's name), `spana.keepers`, `--claims`.
- **Command:** `python -m spana.cli find-again --tracks TRK --target TARGET.json --head-crops CROPS.npz --config C
  --head-config H [--teams TEAMS --clip NAME] [--keepers K] [--claims T ...] --out FINDS.json` (refused unless
  `target.find_again`); the margin is `margin` of H (`config/reid_match_head.yaml`, pinned 0.284). **Out:**
  `{finds, find_again, log}`; `finds` + `find_again` go to `spana.cli target --finds FINDS.json` (spana.target
  2.14.0). `log` = every search `{last_target_frame, window, across_cut, outcome (FOUND | NO_REFERENCE |
  NO_CANDIDATE | LONE_CANDIDATE | SETS_DISAGREE | NOT_CLEAR | NOTHING_TO_ANSWER), candidates, ruled_out, top [[track,
  score set 1, score set 2] x 3]}`. Many players at once: `tools/target_find_again.py` (manifest -> `{clip: {player:
  {...}}}`, read by `tools/target_score.py --finds`).
- **Rule** (module docstring is the contract): after a loss, the rest of the unbroken shot up to his next TARGET
  answer; clean crops only on both sides, two alternate crop sets each; ruled out first: SEEN_WITH_TARGET (seen
  beside a TARGET answer as a separate box), OTHER_TEAM / REFEREE (decided label other than his), HELD (keeper slot
  that is not his, other identities), OLD_TRACK_SEEN (beside his still-observed old track with no tracker link);
  accepted: the best candidate on both sets, ahead of every other by the margin on each; a lone candidate is not
  accepted; answered from where the track starts while CERTAIN; later crops are checked every
  `find_again_check_crops` and the answer is dropped when they no longer lead by the margin; a search after a camera
  CUT / UNKNOWN frame is logged with `across_cut` and answered only with `find_again_across_cut`.

## Per-match appearance head — `spana/identity/match_head.py` (defined 2026-12-19; option, `enabled: false`)

- Config: `config/reid_match_head.yaml` (`spana.reid_match_head_config` 1.0.0, strict keys; not part of
  `config/default.yaml`). `enabled: false`: `spana.cli match-head` and `embed --match-head` refuse to run. `margin`
  (0.284) is valid only for `margin_backbone_sha256` and the values in the file. Model record:
  `models/spana_match_head_v1.json` (no weights of its own; backbone `models/dinov2_small.json`).
- `python -m spana.cli match-head --config C --head-config H --piece VIDEO TRACKS [--piece ...] --out HEAD.npz`:
  one head per match from its pieces (validated `spana.tracks` documents and their videos; no labels). Training
  rows = clean rows (ACTIVE, OBSERVED, confirmed, CERTAIN, not contested, overlap <= `reid.clean_max_iou`, height >=
  `reid.min_crop_height_px`) every `sample_every_s`; negatives = tracks OBSERVED in one frame. Prints the head's
  sha256 and what it was fitted on. `MatchHeadError` (no head) below `min_tracks` usable tracks. Deterministic for
  the same input and config.
- `HEAD.npz`: `mean` (d), `proj` (d x heads * out_dim), `heads`. Embedding = `heads` unit blocks side by side,
  scaled so that the dot product of two embeddings is the mean of the heads' cosines (range -1..1).
- `python -m spana.cli embed --video V --tracks T --config C --match-head HEAD.npz --head-config H --out E`: an
  ordinary `spana.track_embeddings` 1.1.0 document; `model` = `{name: spana_match_head, version, sha256,
  embedding_dim: 1280}` where sha256 covers the backbone weights, the head and the feature settings. Crops are the
  bare box (crop pad 0) at 224 x 112. Embeddings of two matches (two heads) are NOT comparable.
- Nothing reads these embeddings by default: the tracker's `reid_resolve` and the target follower keep re-ID v2.

## Evaluation (supporting) — `spana/evaluation.py`, `spana/labels.py`, `tools/benchmark.py`
- Ball scorer (2026-11-22): `tools/ball_score.py --clip LABEL_DIR BALL_JSON [--clip ...] --out R.json
  [--config config/ball_score.yaml]`. `spana.ball` vs frozen DEV `spana.ball_labels` by centre distance. Since
  2026-12-06 (config/ball_score.yaml 1.1.0, DECISIONS) the radius of a labelled box is max(`hit_radius_frac_height` x
  frame height, `hit_radius_box_scale` x max(box w, box h) / 2): floor 10.8 px at 1080p, scale 0.7, floor alone
  without a usable box; scale 0 = the fixed radius used until then. Report rows carry `label_radius_px` and
  `tolerance_px`, clips `tolerance_raised`. `tools/detector_mine.py` still uses the floor only; outcome table in the tool's docstring (VISIBLE hit / wrong position /
  wrong spare ball / miss; HIDDEN: OBSERVED wrong, PREDICTED fine; OUT: any answer wrong; UNSURE not scored). Refuses
  another video / frame size, uncovered labelled frames, the same video twice, non-DEV labels. Report only.
- In: tracks + detections artifacts, frozen MOT labels (`data/labels/<clip>/v1`). Out: `Report` metrics JSON.
- Match rules: IoU 0.5, NESTED_V1, NESTED_V2 (default).
- Transfers (rule of 2026-11-20): flagged only if IDENTITY_UNCERTAIN within
  `config/benchmark.yaml` `transfer_flag_tolerance_s` (`spana.evaluation.TransferFlags`, from every tracks frame + the
  decision log's `link` rows); report summary + `recovery_caused_transfers/silent`, `link_caused_transfers/silent`,
  `transfers_on_linked_tracks`, `flag_tolerance_s`; events + `previous_frame, recovery_caused, link_caused,
  on_linked_track`; report top level + `bench_config {path, sha256, transfer_flag_tolerance_s}`. CLI
  `tools/benchmark.py ... [--bench-config]`.

## Re-ID labels (supporting) — `spana/reid_labels.py`
- Schemas `spana.reid_match` 1.1.0, `spana.reid_identities` 1.0.0. Splits TRAIN / DEV / EVAL (EVAL needs approval).
- Side labels: A, B, GK_A, GK_B, REF, OTHER (labels only; no classifier consumes them).

## Player identity label pre-fill (supporting) — `tools/label_prefill.py`, `tools/labeller.html` (2026-12-15)

- In: a players label pack (`tools.label_pack`, DEV only, raw frames) and a `spana.tracks` document of the same video
  (sha256 must match). Out: `PREFILL_from_tracks.json`, a `spana.labels_progress` 1.0.0 state for the labeller's
  "Load progress" (one box per OBSERVED track row on each packed frame, one ID per track, nothing done, not frozen,
  empty annotator) with a `prefill` block (`spana.labels_prefill` 1.0.0: tracks sha256 and schema, config sha256,
  windows, label ID -> track id); and `CHECK.md` (starts with possible predecessors, ends, uncertainty onsets, grouped
  by packed frame). Refuses non-DEV / non-players packs, another video, an existing output.
- `tools/labeller.html`: "+ later frames" next to the ID field changes a box's ID on this and every later packed frame
  (not ignore regions); refused as a whole when the new ID is already on one of those frames. Export format unchanged
  (MOT 1.1); the progress state, including any `prefill` block, is kept in the frozen record.
- Record: `records/crowd_identity_label_pack_2026-12-15`.

## Ball labels (supporting) — `spana/ball_labels.py`, `tools/ball_labeller.html`, `tools/freeze_ball_labels.py` (2026-11-22)
- `spana.ball_labels` 1.0.0, DEV only, one answer per labelled frame for the match ball: VISIBLE (`box` [x1,y1,x2,y2]),
  HIDDEN (in the picture, not seen; optional best-guess `point` [x,y], never scored as a position), OUT (not in the
  picture), UNSURE (not scored); `other_balls` boxes non-match balls on any frame.
- Pack: `tools.label_pack --kind ball` (raw frames only, before inference); `--window START:STOP` (repeatable, video
  frame indices) packs only windows of a longer video, frame indices unchanged, `windows` in the manifest (2026-12-04). Frozen at
  `data/ball_labels/<clip>/v<N>/{ball_labels_frozen.json, FROZEN.json}`; `load_frozen` refuses a record whose sha256
  changed after freezing; versions are never overwritten.

## Detection dataset (supporting) — `spana/dataset/`
- Roboflow splits train/valid/test; SPANA splits train/dev/eval (eval never uploaded).
- Upload manifest frame statuses: uploaded, duplicate, failed, not_uploaded.
- DEV benchmark manifest **`spana.dev_bench` 1.0.0** (`tools/dev_bench.py`, `records/dev_bench/`): match, project,
  bench / prelabel tags, detector model id + thresholds, rules, config sha256s, clips (file name, sha256), per-frame
  clip index, frame index, time, image sha256, blur, pHash, upload id, status, pre-label class counts, error.
  Benchmark frames live in `dev_bench.project` only and carry `match:<id>`, `split:dev`, `dev_bench.bench_tag`.

## Not yet defined
| layer | inputs / outputs | state enum |
|---|---|---|
| ball tracking | NOT DEFINED | NOT DEFINED |
| pitch context | NOT DEFINED | NOT DEFINED |
| possession/touches | NOT DEFINED | NOT DEFINED |
| event segmentation | NOT DEFINED | NOT DEFINED |
| event classification | NOT DEFINED | NOT DEFINED |
| outcomes | NOT DEFINED | NOT DEFINED |
| statistics | NOT DEFINED | NOT DEFINED |
| clips | NOT DEFINED | NOT DEFINED |

### spana.teams 1.6.0 (keeper side from slot, 2026-12-13)
Written only by `spana.cli keeper-sides` (`spana/teams/keeper_side.py`) from a 1.5.0 teams document of one half, that
half's `spana.keepers` document and its tracks. Adds the top-level `keeper_slots` block: `status` DECIDED / UNKNOWN,
`reason` (NO_SLOTS, MATCH_MODEL_ABSTAIN, SLOT_END_UNSURE, SLOTS_SAME_END, TEAM_ORDER_UNSURE), `keepers_sha256`,
`order` {frames, TEAM_A, TEAM_B, low_team}, `slots` [{slot, end LOW / HIGH / null, label GK_A / GK_B / null, frames,
LOW, HIGH}]; and the segment key `role_slot` (slot name or null). A segment on a track while a slot holds it carries
the slot's label, or UNKNOWN `KEEPER_SIDE_UNKNOWN` when the slot has no side. GK_A / GK_B exist only with a
`role_slot`; any other keeper answer is UNKNOWN `KEEPER_NOT_IN_SLOT`. The two slots get opposite labels or none.
`spana.cli teams` writes 1.11.0 since 2026-12-14 (crowd answers); `keeper-sides` then writes 1.12.0 (1.10.0 from a
1.9.0, 1.8.0 from a 1.7.0, 1.6.0 from a 1.5.0 input).
