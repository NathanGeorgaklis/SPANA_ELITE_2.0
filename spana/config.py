"""Typed, validated configuration.

Every tunable value lives in a YAML file. The loader fails closed: a missing key, an unknown key,
a wrong type or an out-of-range value raises ConfigError. No value has a code default.

Units convention:
  * times are seconds (converted to frames with `frames_for(seconds, fps)`);
  * lengths are fractions of a body height (``*_h``), of the frame height/diagonal (``*_frac``) or, for the ball,
    multiples of the ball's own image diameter (``*_d``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Tuple, Type, TypeVar, get_args, get_origin, get_type_hints

import yaml

CONFIG_SCHEMA_VERSION = "2.52.0"   # 2.1.0: + target section; 2.2.0: + target relink keys; 2.3.0: + tracking.exit_hold_s;
#   2.4.0: + tracking appearance doubt link (+ self-consistent resolution), extent-change link, low-score recovery,
#   target.tap_vouches_doubt / resume_after_doubt_resolved / review_min_gap_s; 2.5.0: + reid section, target re-entry
#   offer keys; 2.6.0: + target.reentry_position_gate / reentry_mutual; 2.7.0: + target.reentry_position_* score;
#   2.8.0: + reid.set_* (crop sets), target.reentry_signature / reentry_wait_samples / reentry_withdraw;
#   2.9.0: + target.reentry_exit_edge / reentry_exit_edge_max_frac; 2.10.0: + target.offer_hold_s;
#   2.11.0: + tracking.rival_eligible_only; 2.12.0: + reid_resolve section (re-ID evidence for IDENTITY_UNCERTAIN),
#   target.resume_after_reid; 2.13.0: + tracking.ambiguous_spawn_uncertain, crossing_uncertain, crossing_min_ioa;
#   2.14.0: + reid_resolve.min_evidence_frames (re-ID clears an episode on its own run, never on one frame)
#   2.15.0: + ball section (ball view + ball tracker)
#   2.16.0: + target.confirm_contradict_reid_margin / confirm_contradict_colour_margin / gallery_reid_resolve
#   / confirmation_scope (player confirmations of target identity episodes, spana.identity.confirmation)
#   2.17.0: + camera.cut_hist_hue_bins / cut_hist_sat_bins, tracking.confirm_min_observed_frames (were hard-coded
#   32 / 32 / 2; same values)
#   2.18.0: + team section (team classification v1; roles_enabled, min_separation_radius_ratio; spana.teams 1.1.0).
#   The team branches numbered it 2.17.0 / 2.18.0 before main took 2.17.0; only 2.18.0 reached main.
#   2.19.0: + ball.min_seen_share / seen_share_window_s (a sparsely observed hypothesis is never the answer)
#   2.20.0: + ball.feet_zone_h / reacquire_max_d (player-aware re-acquisition; used only when the ball pass is given
#   the player tracks)
#   2.21.0: + ball_path section (offline ball path: confident stretches, spana.ball.path)
#   2.22.0: + ball.tile_size_frac / tile_overlap_frac / tile_edge_margin_frac (ball-only tiled detector pass)
#   2.23.0: + ball_grass section (grass mask of the ball pass: on_grass per sighting), ball_path.off_pitch_static /
#   static_max_extent_d (a stretch off the grass that does not move is not the ball)
#   2.24.0: + ball_path.spare_ball / still_window_s / still_max_move_d / link_max_wait_s / link_max_d /
#   spare_min_player_gap_d (a still stretch never linked to movement with no player near is a spare ball)
#   2.25.0: + ball_path.spare_moving_rival (a still, never-moved stretch sharing a frame with a moved one is a spare ball)
#   2.26.0: + ball_path.link_same_hypothesis / link_hypothesis_max_wait_s (stretches of one tracker hypothesis are linked)
#   2.27.0: + ball_path.still_rivals_silent (two still ball-answer stretches at once: neither answers on any frame)
#   2.28.0: + ball_path.still_jump_silent (a never-moved stretch born where the moving ball cannot have got to is silent)
#   2.29.0: + ball_path.outlier_silent / outlier_window_s / outlier_min_d / outlier_agree_d (a sighting off the line
#   that the two sightings before it and the two after it agree on is UNKNOWN / OUTLIER)
#   2.30.0: + ball_occlusion section (occlusion inference, spana.ball.occlusion: where the unseen ball most likely is)
#   2.31.0: + ball_occlusion.release_window_s / release_min_frames (seen elsewhere: the inference is withdrawn),
#           edge_margin_h / edge_margin_d (off the picture), short_gap_s (short gaps tagged)
#   2.32.0: team.roles_enabled ON (decision 2026-12-10; GK_A / GK_B / REFEREE_OTHER, spana.teams 1.2.0);
#           + team.role_gk_min_players / role_gk_min_team_players / role_gk_side_share / role_gk_team_margin_h
#           (the goalkeeper's side from the players in the picture)
#   2.33.0: + tracking.settle_uncertain / settle_s / settle_max_overlap_iou (an uncertain track that stands alone
#           long enough is one player from then on: cleared in place if born uncertain, else split; tracks 2.4.0)
#   2.34.0: + team.uncertain_segments (team answers on IDENTITY_UNCERTAIN stretches from the kit, decision
#   2026-12-10, spana.teams 1.3.0).
#   2.35.0: + target.reentry_after_uncertain (re-ID re-entry offers after a loss while uncertain, spana.target
#   2.11.0, decision 2026-12-10).
#   2.36.0: used by the unmerged tracking/crowd-continuity (tracking.lone_continuation); not on this branch.
#   2.37.0: + team.partial_evidence / partial_min_visible_share / partial_min_visible_px (kit evidence from the
#   uncovered part of an overlapped box, spana.teams 1.4.0, decision 2026-12-10).
#   2.38.0: + team.keeper_by_kit (keeper side decided once per kit, spana.teams 1.5.0, decision 2026-12-10).
#   2.39.0: + keepers section (two keeper slots per half, spana.keepers 1.0.0, decision 2026-12-11; off).
#   2.40.0: keepers by end of pitch (by_end, view_*, end_*; spana.keepers 1.1.0), gate_gk_share 0.5 -> 0.8
#           (priors, DECISIONS 2026-12-13; still off).
#   2.41.0: + keepers.side_track_min_s / side_min_tie_s / side_max_other_tie (view groups joined into two sides of
#           the pitch, spana.keepers 1.2.0, DECISIONS 2026-12-13; still off).
#   2.42.0: + team.keeper_from_slots / keeper_side_* (a keeper's team from his slot, spana.teams 1.6.0, decision
#           2026-12-13).
#   2.43.0: + team.short_segments / short_min_margin (short segments with unanimous kit votes, spana.teams 1.7.0,
#           decision 2026-12-14).
#   2.44.0: + team.start_fill (a track's clean unconfirmed start takes its first segment's team, spana.teams 1.9.0,
#           decision 2026-12-14).
#   2.45.0: + team.crowd_answers (team answers in crowds from the candidates' teams or the stretch's own kit votes,
#           spana.teams 1.11.0, decision 2026-12-14).
#   2.46.0: + tracking.keep_ambiguous_box / unconfirmed_low_score (crowd breaks, decision 2026-12-14; built off).
#   2.47.0: + team.kit_looks / kit_looks_k / kit_looks_min_tracks (each team's look from its own decided players,
#           spana.teams 1.13.0, decision 2026-12-15; built off).
#   2.49.0: + target.sam2_bridge / sam2_bridge_min_box_iou / sam2_bridge_min_margin / sam2_bridge_max_s /
#           sam2_bridge_out_of_picture_max_s (automatic CONFIDENT SAM 2 bridges of the target's gaps, spana.target
#           2.12.0, decision 2026-12-17; built off). (2.48.0 is team.near_ball_* on branch team/near-ball.)
#   2.50.0: + target.sam2_carry / sam2_carry_max_s (SAM 2 carries the target through unsure stretches) and
#           target.reacquire_after_exit / reacquire_min_margin (automatic re-ID re-find after he left the picture),
#           spana.target 2.13.0, decision 2026-12-17; built off.
#   2.52.0: + target.find_again / find_again_min_crops / find_again_max_crops / find_again_sample_gap_s /
#           find_again_separate_max_iou / find_again_check_crops / find_again_across_cut (the per-match appearance
#           head finds the target again after a loss, spana.target 2.14.0; default off).
#   2.51.0: + tracking.camera_unknown_carry / carry_gate_h / carry_clear_margin_h / carry_max_height_ratio /
#           carry_min_tracks / carry_min_share / carry_max_alt_share / carry_max_scatter_h (tracks carried across a camera-UNKNOWN frame by
#           matching the boxes directly; frame status CARRIED, spana.tracks 2.5.0; CODE TASK 2026-12-19; built off).


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DetectionConfig:
    score_low: float          # detections below this are discarded
    score_high: float         # detections at/above this may start tracks and match in stage 1
    nms_iou: float            # class-wise NMS IoU
    min_box_height_frac: float  # min box height as a fraction of frame height
    tiling_enabled: bool        # add overlapping high-resolution tiles to the full-frame pass
    tile_size_frac: float       # tile side as a fraction of frame height
    tile_overlap_frac: float    # overlap between neighbouring tiles, fraction of the tile side
    tile_edge_margin_frac: float  # tile boxes this close to an internal tile edge are truncated -> dropped
    union_member_ioa: float     # union-box rule: a member lies inside the union box by this share of its area
    union_member_max_iou: float # ... and two members overlap each other by at most this IoU (distinct people)
    multibody_member_ioa: float   # multi-body flag: a confident detection lies inside the box by this share of its area
    multibody_member_score: float # ... and scores at least this
    multibody_min_extent: float   # ... and the box is at least this many times wider or taller than it

    def validate(self) -> None:
        _pos("detection.tile_size_frac", self.tile_size_frac)
        _unit("detection.tile_overlap_frac", self.tile_overlap_frac)
        _unit("detection.tile_edge_margin_frac", self.tile_edge_margin_frac)
        _unit("detection.union_member_ioa", self.union_member_ioa)
        _unit("detection.union_member_max_iou", self.union_member_max_iou)
        _unit("detection.multibody_member_ioa", self.multibody_member_ioa)
        _unit("detection.multibody_member_score", self.multibody_member_score)
        if not self.multibody_min_extent > 1.0:
            raise ConfigError("detection.multibody_min_extent must be > 1")
        if self.tile_overlap_frac >= 1.0 or self.tile_edge_margin_frac >= self.tile_overlap_frac:
            raise ConfigError("detection: need tile_edge_margin_frac < tile_overlap_frac < 1")
        _unit("detection.score_low", self.score_low)
        _unit("detection.score_high", self.score_high)
        _unit("detection.nms_iou", self.nms_iou)
        _unit("detection.min_box_height_frac", self.min_box_height_frac)
        if self.score_low > self.score_high:
            raise ConfigError("detection.score_low must be <= detection.score_high")


@dataclass(frozen=True)
class CameraConfig:
    analysis_width_px: int        # frames are downscaled to this width for motion/cut analysis (compute only)
    max_features: int
    feature_quality: float        # goodFeaturesToTrack qualityLevel (relative corner strength)
    feature_min_distance_frac: float  # min corner spacing as a fraction of the analysis-frame width
    min_inliers: int
    ransac_reproj_frac: float     # RANSAC threshold as a fraction of the analysis-frame diagonal
    cut_hist_distance: float      # Bhattacharyya distance on HSV histograms above which a frame is a cut
    cut_hist_hue_bins: int        # ... histogram bins over hue (cut_hist_distance is calibrated for these bins)
    cut_hist_sat_bins: int        # ... and over saturation
    max_log_scale_rate_per_s: float  # plausible zoom speed, |log(scale)| per second
    scale_noise_log: float           # per-estimate |log(scale)| noise allowance on top of the rate
    disagreement_noise_scale: float  # camera motion std = this x per-axis RMS disagreement of tracked features

    def validate(self) -> None:
        _pos_int("camera.analysis_width_px", self.analysis_width_px)
        _pos_int("camera.max_features", self.max_features)
        _unit("camera.feature_quality", self.feature_quality)
        _pos("camera.feature_min_distance_frac", self.feature_min_distance_frac)
        _pos_int("camera.min_inliers", self.min_inliers)
        _pos("camera.ransac_reproj_frac", self.ransac_reproj_frac)
        _unit("camera.cut_hist_distance", self.cut_hist_distance)
        _pos_int("camera.cut_hist_hue_bins", self.cut_hist_hue_bins)
        _pos_int("camera.cut_hist_sat_bins", self.cut_hist_sat_bins)
        _pos("camera.max_log_scale_rate_per_s", self.max_log_scale_rate_per_s)
        _pos("camera.scale_noise_log", self.scale_noise_log)
        if not self.disagreement_noise_scale >= 0:
            raise ConfigError("camera.disagreement_noise_scale must be >= 0")


@dataclass(frozen=True)
class KalmanConfig:
    pos_std_h: float       # measurement / process std of position, in body heights
    vel_std_h_per_s: float  # process std of velocity, body heights per second
    init_vel_std_h_per_s: float

    def validate(self) -> None:
        _pos("kalman.pos_std_h", self.pos_std_h)
        _pos("kalman.vel_std_h_per_s", self.vel_std_h_per_s)
        _pos("kalman.init_vel_std_h_per_s", self.init_vel_std_h_per_s)


@dataclass(frozen=True)
class TrackingConfig:
    low_score_min_iou: float       # S2 (low-score detections) minimum IoU with the predicted box
    gate_base_h: float             # centre gate radius at zero elapsed time, body heights
    max_speed_h_per_s: float       # plausible max player speed (gate growth), body heights / s
    gate_max_h: float              # absolute cap on the gate radius; also the distance-cost scale
    gate_chi2: float               # Kalman gate: max squared Mahalanobis distance of the centre (2 dof)
    max_height_ratio: float        # det/pred height ratio must lie in [1/r, r]
    iou_weight: float              # cost = iou_weight*(1-IoU) + (1-iou_weight)*dist_h/gate_max_h
    contest_margin: float          # a rival within this cost margin marks the match CONTESTED
    confirm_s: float               # observed span required to confirm a new (uncertain) track
    confirm_min_observed_frames: int  # ... and at least this many observed frames (whatever the frame rate)
    confirm_nested_ioa: float      # ... and its box must not lie inside another observed box by this share
    unconfirmed_max_s: float       # an unconfirmed track older than this is terminated
    rematch_max_s: float           # LOST track: longest gap bridged by motion (exclusive pairs only)
    occlusion_min_ioa: float       # unobserved track is OCCLUDED when this share of its box is covered by an
                                   #   observed track's box
    occlusion_max_s: float         # longest OCCLUDED gap that may be recovered (appearance-distinct only)
    max_accel_h_per_s2: float      # long-gap recovery: plausible change of velocity while hidden, body heights/s^2
    predict_max_s: float           # after this unobserved time position is HELD (velocity frozen)
    lost_max_s: float              # unobserved track TERMINATED after this time
    exit_hold_s: float             # a confirmed track whose prediction left the image is held (LOST, velocity frozen,
                                   #   camera-compensated) this long, recoverable by the long-gap rules; then LEFT_FRAME
                                   #   (0 = end on leaving, as before 2026-11-18)
    duplicate_iou: float           # unmatched det overlapping an observed box above this IoU does not spawn
    duplicate_ioa: float           # ... or lying inside an observed box by this share of its own area
    confidence_window_s: float     # window of the track confidence (see tracker docstring)
    history_s: float               # per-track history kept in memory (API), seconds
    identity_resolve_s: float      # IDENTITY_UNCERTAIN ends after clean appearance evidence favours the track this long
    appearance_doubt_link: bool    # continue a track through an appearance veto on an exclusive motion link,
                                   #   flagged IDENTITY_UNCERTAIN (identity_doubt) instead of ending it
    appearance_doubt_min_iou: float  # ... only when the detection overlaps the predicted box by at least this IoU
    doubt_resolve_self_consistent: bool  # a doubt (no rival) may also clear on crops consistent with each other
                                   #   while the track stays exclusive, for identity_resolve_s; adopts that appearance
    extent_change_link: bool       # S3c: continue a recent confirmed track through a box that changed extent
                                   #   (part of the body hidden / re-emerging): nested, one edge kept, exclusive
    extent_edge_max_h: float       # ... the kept (top or bottom) edge moves at most this many body heights
    extent_max_ratio: float        # ... detection / predicted height within [1/r, r] (wider than max_height_ratio)
    low_score_recovery: bool       # S4: a confirmed track unobserved <= rematch_max_s may recover on a low-score
                                   #   detection overlapping its prediction by >= low_score_min_iou
    rival_eligible_only: bool      # S3c / S4: only a track that could take a detection on this frame (observed on the
                                   #   previous frame, or still recoverable) counts as another claimant / RIVAL_TRACK
    ambiguous_spawn_uncertain: bool  # a track spawned naming >= 2 possible predecessors starts IDENTITY_UNCERTAIN
                                   #   (its predecessors are its rivals) instead of CERTAIN
    crossing_uncertain: bool       # a confirmed track whose box holds a similar-looking confirmed track's body
                                   #   (crossing_min_ioa) marks both IDENTITY_UNCERTAIN, contested or not
    crossing_min_ioa: float        # ... share of the other track's box (matched detection, else prediction) inside it
    settle_uncertain: bool         # an IDENTITY_UNCERTAIN track (with rivals) that stands alone for settle_s is one
                                   #   player from then on: born uncertain -> CERTAIN in place (resolved_by SETTLED);
                                   #   with a CERTAIN past -> ends (IDENTITY_SETTLED) and a new CERTAIN track continues
    settle_s: float                # ... continuously observed, uncontested, no new uncertainty trigger, for this long
    settle_max_overlap_iou: float  # ... while no other live track's box overlaps it by more than this IoU
    crossing_hidden_rivals: bool   # ... the other track may also be unobserved (its prediction; live or recoverable),
                                   #   not only observed on its own detection on this frame
    keep_ambiguous_box: bool       # a confirmed track whose own next box is refused only as AMBIGUOUS_WITH_HIDDEN_TRACK
                                   #   keeps it, contested and IDENTITY_UNCERTAIN with the hidden track(s) as rivals
    unconfirmed_low_score: bool    # after S3, an unconfirmed track still without a box may take a low-score box (S2 rule)
    camera_unknown_carry: bool     # camera motion UNKNOWN (not a CUT): carry the tracks across by matching the boxes
                                   #   before and after directly instead of ending every track (frame status CARRIED)
    carry_gate_h: float            # ... a box fits a track within this centre distance (body heights) after the one
                                   #   shift the boxes agree on
    carry_clear_margin_h: float    # ... and fits CLEARLY only when the next nearest box, and the next nearest track
                                   #   to that box, is farther by this many body heights
    carry_max_height_ratio: float  # ... box / track height within [1/r, r]
    carry_min_tracks: int          # the carry needs at least this many clearly fitting tracks, else it is a break
    carry_min_share: float         # ... and that share of the tracks seen on the frame before, and of the boxes now
    carry_max_alt_share: float     # ... and no other shift fitting more than this share of the best shift's tracks
    carry_max_scatter_h: float     # ... and the clear pairs' median distance from the shift at most this (body heights)

    def validate(self) -> None:
        for n in ("low_score_min_iou", "iou_weight", "contest_margin", "duplicate_iou", "duplicate_ioa",
                  "occlusion_min_ioa", "confirm_nested_ioa", "appearance_doubt_min_iou", "crossing_min_ioa",
                  "settle_max_overlap_iou"):
            _unit(f"tracking.{n}", getattr(self, n))
        for n in ("gate_base_h", "max_speed_h_per_s", "gate_max_h", "gate_chi2", "confirm_s", "unconfirmed_max_s", "rematch_max_s",
                  "occlusion_max_s", "max_accel_h_per_s2", "predict_max_s", "lost_max_s", "confidence_window_s", "history_s",
                  "identity_resolve_s", "settle_s"):
            _pos(f"tracking.{n}", getattr(self, n))
        if self.max_height_ratio < 1.0:
            raise ConfigError("tracking.max_height_ratio must be >= 1")
        _pos_int("tracking.confirm_min_observed_frames", self.confirm_min_observed_frames)
        _pos("tracking.extent_edge_max_h", self.extent_edge_max_h)
        if self.extent_max_ratio < self.max_height_ratio:
            raise ConfigError("tracking.extent_max_ratio must be >= tracking.max_height_ratio")
        if self.gate_base_h > self.gate_max_h:
            raise ConfigError("tracking.gate_base_h must be <= tracking.gate_max_h")
        if self.confirm_nested_ioa > self.duplicate_ioa:
            raise ConfigError("tracking.confirm_nested_ioa must be <= tracking.duplicate_ioa")
        _pos("tracking.carry_gate_h", self.carry_gate_h)
        _pos("tracking.carry_clear_margin_h", self.carry_clear_margin_h)
        if self.carry_max_height_ratio < 1.0:
            raise ConfigError("tracking.carry_max_height_ratio must be >= 1")
        if isinstance(self.carry_min_tracks, bool) or not isinstance(self.carry_min_tracks, int) or \
                self.carry_min_tracks < 2:
            raise ConfigError("tracking.carry_min_tracks must be an integer >= 2 (one box proves no shift)")
        if not 0.5 < self.carry_min_share <= 1.0:
            raise ConfigError("tracking.carry_min_share must be in (0.5, 1]: most boxes must match")
        _unit("tracking.carry_max_alt_share", self.carry_max_alt_share)
        if not 0.0 < self.carry_max_scatter_h <= self.carry_gate_h:
            raise ConfigError("tracking.carry_max_scatter_h must be in (0, carry_gate_h]")
        if self.confirm_s > self.unconfirmed_max_s:
            raise ConfigError("tracking.confirm_s must be <= tracking.unconfirmed_max_s")
        if not self.rematch_max_s <= self.occlusion_max_s <= self.lost_max_s:
            raise ConfigError("tracking: need rematch_max_s <= occlusion_max_s <= lost_max_s")
        if self.predict_max_s > self.lost_max_s:
            raise ConfigError("tracking.predict_max_s must be <= tracking.lost_max_s")
        if not 0.0 <= self.exit_hold_s <= self.lost_max_s:
            raise ConfigError("tracking: need 0 <= exit_hold_s <= lost_max_s")


@dataclass(frozen=True)
class AppearanceConfig:
    enabled: bool
    min_crop_height_px: int        # absolute floor: a colour histogram needs pixels (documented exception)
    torso_top_frac: float          # torso band, fractions of the box height from the top
    torso_bottom_frac: float
    torso_width_frac: float        # central share of the box width
    hue_bins: int
    sat_bins: int
    tau_s: float                   # time constant of the track's appearance running average
    clean_max_iou: float           # appearance is updated only when the box overlaps no other track above this
    min_similarity: float          # recovery after occlusion needs at least this similarity to the track
    min_margin: float              # ... and must beat every other track's similarity by this margin

    def validate(self) -> None:
        _pos_int("appearance.min_crop_height_px", self.min_crop_height_px)
        for n in ("torso_top_frac", "torso_bottom_frac", "torso_width_frac", "clean_max_iou", "min_similarity",
                  "min_margin"):
            _unit(f"appearance.{n}", getattr(self, n))
        if self.torso_top_frac >= self.torso_bottom_frac:
            raise ConfigError("appearance.torso_top_frac must be < torso_bottom_frac")
        _pos_int("appearance.hue_bins", self.hue_bins)
        _pos_int("appearance.sat_bins", self.sat_bins)
        _pos("appearance.tau_s", self.tau_s)


@dataclass(frozen=True)
class TargetConfig:
    """Target identity (following the user's selected player)."""
    resume_after_uncertain: bool   # after the followed track was IDENTITY_UNCERTAIN, answer again once it is
                                   #   CERTAIN (true) or abstain for the rest of the track (false, fail closed)
    relink_max_gap_s: float        # a relink candidate must be born within this time of the lost track's last
                                   #   observation (spana.identity.follower)
    relink_auto_confirm: bool      # promote a CANDIDATE to TARGET without the user's confirmation (measurement only)
    tap_vouches_doubt: bool        # a user's tap on a track that is uncertain ONLY by an appearance doubt (no rival)
                                   #   answers TARGET (USER_VOUCHED) for the rest of that doubt episode
    resume_after_doubt_resolved: bool  # an uncertainty episode that was only ever a no-rival doubt does not taint
                                   #   the followed track: it is answered again once the tracker resolves the doubt
    review_min_gap_s: float        # after-match review list: only gaps at least this long (0 = every gap)
    reentry_offer: bool            # offer a returning track by re-ID signature after a loss (needs track embeddings)
    reentry_max_gap_s: float       # ... born at most this long after the lost track's last observation
    reentry_min_similarity: float  # ... cosine similarity of the lost track's last and the candidate's first signature
    reentry_min_margin: float      # ... and above every other candidate's similarity by at least this
    reentry_position_gate: bool    # ... and reachable from where the lost player was (camera-carried, speed bound)
    reentry_mutual: bool           # ... and the lost track is also the candidate's best match among lost tracks
    reentry_position_weight: float # combined = appearance + weight * position fit (0 = appearance only)
    reentry_position_base_h: float # position fit: reach = base_h + speed_h_per_s * gap (body heights) ...
    reentry_position_speed_h_per_s: float
    reentry_position_time_scale_s: float  # ... times exp(-gap / time_scale_s)
    reentry_position_max_gap_s: float     # position carries no information beyond this gap
    reentry_position_max_pan_frac: float  # ... nor when the camera moved the scene more than this share of the width
    reentry_signature: str         # "mean": one averaged signature per track end; "set": quality-weighted best-pair
                                   #   matching of the crop sets (spana.track_embeddings 1.1.0)
    reentry_wait_samples: int      # set only: a candidate is judged once it has this many crops up to the current
                                   #   frame, from those crops only (0 = all its crops, also later ones)
    reentry_withdraw: bool         # withdraw a re-ID offer when the rule, re-run on the evidence so far, no longer
                                   #   offers that track
    reentry_exit_edge: bool        # a player who left the picture is only offered tracks born at the side they left by
    reentry_exit_edge_max_frac: float  # ... within this share of the frame width / height of that side
    reentry_after_uncertain: bool  # re-ID re-entry offers also after a loss while IDENTITY_UNCERTAIN, counted from
                                   #   the track's last TARGET frame (spana.target 2.11.0)
    offer_hold_s: float            # keep an offer whose track is briefly hidden (OCCLUDED / LOST, still CERTAIN) this
                                   #   long after its last usable frame (0 = drop at once, the behaviour before)
    resume_after_reid: bool        # answer again after an IDENTITY_UNCERTAIN episode that the calibrated re-ID margin
                                   #   cleared for every rival (track resolved_by == REID); others stay as above
    confirm_contradict_reid_margin: float   # a player's IS_ME is in CONFLICT when every clean crop of the confirmed
                                   #   track is nearer another identity's re-ID reference than the target's by this
    confirm_contradict_colour_margin: float # ... or nearer another identity's torso colour by this (Bhattacharyya)
    gallery_reid_resolve: bool     # a later uncertainty episode of the answered track may be cleared for the target by
                                   #   re-ID against the human-confirmed gallery (needs reid_resolve.enabled)
    confirmation_scope: str        # "range": an IS_ME answers the frames it names (fail closed); "episode": the rest
                                   #   of the episode too (measurement only: identity can change inside an episode)
    sam2_bridge: bool              # a CONFIDENT SAM 2 bridge of a gap makes the target TARGET again on the far side,
                                   #   automatically (no tap), marked in the document (spana.target 2.12.0)
    sam2_bridge_min_box_iou: float # the bridge's check: an outline covers a detection box at least this much ...
    sam2_bridge_min_margin: float  # ... and better than any other box by this much IoU
    sam2_bridge_max_s: float       # never bridged later than this after the last TARGET frame
    sam2_bridge_out_of_picture_max_s: float  # never across a stretch longer than this where his outline covers no box
    sam2_carry: bool               # SAM 2 carries him frame by frame from his last TARGET frame while his outline sits
                                   #   on exactly one detected box (any tracker state), accepted only when a backward pass
                                   #   from the carry's end returns to his own box (spana.target 2.13.0)
    sam2_carry_max_s: float        # one carry job covers at most this long (it continues in the next job)
    reacquire_after_exit: bool     # after his track left the picture, a re-ID re-entry offer becomes TARGET without a
                                   #   tap when exactly one candidate fits by a margin and the exit side agrees (2.13.0)
    reacquire_min_margin: float    # ... its combined score at least this above the next candidate's
    find_again: bool               # after a loss, the per-match appearance head finds him again in the rest of the shot
                                   #   (spana.identity.find_again, spana.target 2.14.0); automatic, fail closed
    find_again_min_crops: int      # clean crops needed per crop set, on his side and on a candidate's
    find_again_max_crops: int      # clean crops used per side (split alternately into the two sets)
    find_again_sample_gap_s: float # clean crops are taken at least this far apart
    find_again_separate_max_iou: float  # a box beside a TARGET answer is another person only below this overlap
    find_again_check_crops: int    # keep checking: every this many further clean crops of the found track
    find_again_across_cut: bool    # also answer a find made after a camera cut (default: reported only)

    def validate(self) -> None:
        _pos("target.relink_max_gap_s", self.relink_max_gap_s)
        if not (isinstance(self.review_min_gap_s, (int, float)) and self.review_min_gap_s >= 0):
            raise ConfigError("target.review_min_gap_s must be >= 0")
        _pos("target.reentry_max_gap_s", self.reentry_max_gap_s)
        _pos("target.confirm_contradict_reid_margin", self.confirm_contradict_reid_margin)
        _pos("target.confirm_contradict_colour_margin", self.confirm_contradict_colour_margin)
        if self.confirmation_scope not in ("range", "episode"):
            raise ConfigError("target.confirmation_scope must be 'range' or 'episode'")
        if not isinstance(self.sam2_bridge, bool):
            raise ConfigError("target.sam2_bridge must be true or false")
        for n in ("sam2_bridge_min_box_iou", "sam2_bridge_min_margin"):
            _unit(f"target.{n}", getattr(self, n))
        if not self.sam2_bridge_min_box_iou > 0 or not self.sam2_bridge_min_margin > 0:
            raise ConfigError("target.sam2_bridge_min_box_iou / sam2_bridge_min_margin must be > 0")
        _pos("target.sam2_bridge_max_s", self.sam2_bridge_max_s)
        if self.sam2_bridge_out_of_picture_max_s < 0:
            raise ConfigError("target.sam2_bridge_out_of_picture_max_s must be >= 0")
        for n in ("sam2_carry", "reacquire_after_exit"):
            if not isinstance(getattr(self, n), bool):
                raise ConfigError(f"target.{n} must be true or false")
        _pos("target.sam2_carry_max_s", self.sam2_carry_max_s)
        _unit("target.reacquire_min_margin", self.reacquire_min_margin)
        if not self.reacquire_min_margin > 0:
            raise ConfigError("target.reacquire_min_margin must be > 0")
        for n in ("find_again", "find_again_across_cut"):
            if not isinstance(getattr(self, n), bool):
                raise ConfigError(f"target.{n} must be true or false")
        for n in ("find_again_min_crops", "find_again_max_crops", "find_again_check_crops"):
            v = getattr(self, n)
            if not (isinstance(v, int) and not isinstance(v, bool) and v >= 1):
                raise ConfigError(f"target.{n} must be an integer >= 1")
        if self.find_again_max_crops < 2 * self.find_again_min_crops:
            raise ConfigError("target.find_again_max_crops must be at least twice find_again_min_crops")
        _pos("target.find_again_sample_gap_s", self.find_again_sample_gap_s)
        _unit("target.find_again_separate_max_iou", self.find_again_separate_max_iou)
        if not -1.0 <= self.reentry_min_similarity <= 1.0:
            raise ConfigError("target.reentry_min_similarity must be a cosine in [-1, 1]")
        if not 0.0 <= self.reentry_min_margin <= 2.0:
            raise ConfigError("target.reentry_min_margin must be in [0, 2]")
        if self.reentry_position_weight < 0:
            raise ConfigError("target.reentry_position_weight must be >= 0")
        for n in ("reentry_position_base_h", "reentry_position_speed_h_per_s", "reentry_position_time_scale_s",
                  "reentry_position_max_gap_s"):
            _pos(f"target.{n}", getattr(self, n))
        _unit("target.reentry_position_max_pan_frac", self.reentry_position_max_pan_frac)
        if self.reentry_signature not in ("mean", "set"):
            raise ConfigError("target.reentry_signature must be mean or set")
        _pos_int("target.reentry_wait_samples", self.reentry_wait_samples, allow_zero=True)
        _unit("target.reentry_exit_edge_max_frac", self.reentry_exit_edge_max_frac)
        if not (isinstance(self.offer_hold_s, (int, float)) and self.offer_hold_s >= 0):
            raise ConfigError("target.offer_hold_s must be >= 0")


@dataclass(frozen=True)
class ReidConfig:
    """Re-ID signatures per track (spana.identity.reid). The model and its crop convention come from the model
    record; these choose which observations are embedded."""
    samples: int                   # observations embedded at each end of a track (first / last signature)
    sample_min_gap_s: float        # ... at least this far apart in time
    min_crop_height_px: int        # absolute floor: smaller boxes carry too few pixels (training crops >= 40 px)
    clean_max_iou: float           # ... and overlap no other observed box by more than this
    set_samples: int               # crop sets (1.1.0): crops kept at each end of a track ...
    set_min_gap_s: float           # ... at least this far apart
    set_min_height_px: int         # ... at least this tall (looser than min_crop_height_px; quality weighted)
    set_max_iou: float             # ... overlapping other observed boxes by at most this (looser than clean_max_iou)

    def validate(self) -> None:
        _pos_int("reid.samples", self.samples)
        _pos_int("reid.set_samples", self.set_samples)
        _pos("reid.set_min_gap_s", self.set_min_gap_s)
        _pos_int("reid.set_min_height_px", self.set_min_height_px)
        _unit("reid.set_max_iou", self.set_max_iou)
        if self.set_min_height_px > self.min_crop_height_px or self.set_max_iou < self.clean_max_iou:
            raise ConfigError("reid.set_* must be at least as loose as min_crop_height_px / clean_max_iou")
        _pos("reid.sample_min_gap_s", self.sample_min_gap_s)
        _pos_int("reid.min_crop_height_px", self.min_crop_height_px)
        _unit("reid.clean_max_iou", self.clean_max_iou)


@dataclass(frozen=True)
class ReidResolveConfig:
    """Re-ID evidence for clearing IDENTITY_UNCERTAIN (spana.tracking.tracker; calibration records/reid_calibration_dev_*,
    records/reid_margin_floor_dev_2026-11-19). The model comes from a pinned model record (spana.identity.reid)."""
    enabled: bool                  # off by default: the tracker then behaves exactly as without this section
    model_record: str              # models/<name>.json (ONNX path + sha256 + preprocessing), relative to the repo
    model_sha256: str              # the margin below was calibrated for exactly this ONNX file
    margin: float                  # sim(query, own reference) - sim(query, rival reference) needed to clear a rival;
                                   #   the opposite margin is evidence against
    ref_update_s: float            # a CERTAIN track's reference embedding is refreshed at most this often
    min_evidence_frames: int       # clean frames on which re-ID cleared every rival, within a run of at least
                                   #   tracking.identity_resolve_s, before re-ID alone resolves an episode (>= 2)

    def validate(self) -> None:
        _pos("reid_resolve.margin", self.margin)
        _pos("reid_resolve.ref_update_s", self.ref_update_s)
        if self.min_evidence_frames < 2:
            raise ConfigError("reid_resolve.min_evidence_frames must be >= 2: never resolve on a single frame")
        if not (len(self.model_sha256) == 64 and all(c in "0123456789abcdef" for c in self.model_sha256)):
            raise ConfigError("reid_resolve.model_sha256 must be a sha256 hex digest (the calibrated model)")


@dataclass(frozen=True)
class BallConfig:
    """Ball view of the detector (spana.detection.ball_view) and the ball tracker (spana.ball.tracker)."""
    score_min: float               # ball candidates below this are discarded (the detector is asked down to it)
    nms_iou: float                 # overlapping ball boxes above this IoU are one candidate
    min_diameter_px: float         # floor on a hypothesis' diameter (gates scale with it)
    gate_base_d: float             # a candidate may join a hypothesis within this many diameters of its last position
    max_speed_d_per_s: float       # ... plus this speed x time since the last observation (a hard kick)
    confirm_min_obs: int           # a hypothesis is confirmed after this many observations ...
    confirm_window_s: float        # ... within this window; unconfirmed hypotheses unobserved this long end
    predict_max_s: float           # the selected ball is reported PREDICTED for at most this long unobserved
    lost_max_s: float              # a confirmed hypothesis ends after this long unobserved
    diameter_window: int           # the hypothesis diameter is the median of its last N observed diameters
    velocity_smoothing: float      # weight of the newest velocity estimate in the running velocity (1 = newest only)
    min_seen_share: float          # a confirmed hypothesis may be the answer only while observed on at least this
    seen_share_window_s: float     #   share of its processed frames over this window (sparse = not the ball)
    feet_zone_h: float             # with player tracks: the bottom share of a player's box where a ball at the feet
                                   #   is; a candidate inside a box above it is on the body (cannot start or bring
                                   #   back a ball; it counts only for a hypothesis observed on the previous frame)
    reacquire_max_d: float         # with player tracks: a hypothesis not observed on the previous frame rejoins a
                                   #   candidate ON A BODY only within this many diameters of its predicted position
    tile_size_frac: float          # ball view: 0 = full frame only; else also run the detector on square tiles of
                                   #   side tile_size_frac x frame height (the ball is seen larger); ball class only
    tile_overlap_frac: float       # ... neighbouring tiles overlap by at least this share of the tile side
    tile_edge_margin_frac: float   # ... a tile box within this share of the side of an INTERNAL tile edge is cut
                                   #   off there and dropped (the neighbouring tile sees it whole)

    def validate(self) -> None:
        _unit("ball.score_min", self.score_min)
        _unit("ball.nms_iou", self.nms_iou)
        _unit("ball.velocity_smoothing", self.velocity_smoothing)
        _unit("ball.min_seen_share", self.min_seen_share)
        _pos("ball.seen_share_window_s", self.seen_share_window_s)
        _unit("ball.feet_zone_h", self.feet_zone_h)
        _pos("ball.reacquire_max_d", self.reacquire_max_d)
        if not 0.0 <= self.tile_size_frac <= 1.0:
            raise ConfigError("ball.tile_size_frac must be in [0, 1] (0 = no tiling)")
        if not 0.0 <= self.tile_overlap_frac < 1.0:
            raise ConfigError("ball.tile_overlap_frac must be in [0, 1)")
        if not 0.0 <= self.tile_edge_margin_frac <= self.tile_overlap_frac / 2 + 1e-9:
            raise ConfigError("ball.tile_edge_margin_frac must be in [0, tile_overlap_frac / 2]: a ball cut by one "
                              "tile's edge must lie whole inside its neighbour")
        for n in ("min_diameter_px", "gate_base_d", "max_speed_d_per_s", "confirm_window_s", "predict_max_s",
                  "lost_max_s"):
            _pos(f"ball.{n}", getattr(self, n))
        _pos_int("ball.confirm_min_obs", self.confirm_min_obs)
        _pos_int("ball.diameter_window", self.diameter_window)
        if self.predict_max_s > self.lost_max_s:
            raise ConfigError("ball.predict_max_s must be <= ball.lost_max_s")


@dataclass(frozen=True)
class TeamConfig:
    """Team classification v1 (spana.teams.classifier; design records/design/TEAM_CLASSIFICATION_V1_DESIGN.md).
    Distances are Hellinger distances between torso hue-saturation histograms (crop geometry from `appearance`),
    in [0, 1]. No kit colour is known in advance; the two team clusters are fitted per match."""
    feature: str                   # torso_hs (the only v1 feature)
    sample_every_s: float          # evidence is sampled at most this often per track
    min_segment_frames: int        # clean evidence frames for a segment to be labelled ...
    min_segment_s: float           # ... spanning at least this long
    min_cluster_segments: int      # each team cluster needs this many segments, else the match model abstains
    min_cluster_separation: float  # distance between the two team centres, else the match model abstains
    min_separation_radius_ratio: float  # the centres must be farther apart than this x the larger cluster radius,
                                   #   else the match model abstains (CLUSTERS_OVERLAP)
    outlier_distance: float        # a segment farther than this from both centres is a colour outlier
    trim_rounds: int               # outliers removed and the two clusters refitted this many times
    max_kmeans_iter: int           # safety cap on the 2-means iterations (it converges well before)
    vote_margin: float             # a frame votes for X when d_X + margin < d_other
    min_votes: int                 # a team label needs this many votes ...
    min_vote_share: float          # ... and this share of the segment's evidence frames (> 0.5)
    roles_enabled: bool            # GK_A / GK_B / REFEREE_OTHER answers at all (false: colour outliers stay UNKNOWN)
    role_min_share: float          # an outlier is a referee / goalkeeper candidate when this share of its observed
    role_min_frames: int           #   rows (at least this many) carries that detector class ...
    role_conflict_share: float     # ... and the other role class stays below this share. The same three values
                                   #   judge the goalkeeper's side votes (share of the judged frames)
    role_gk_min_players: int       # a frame is judged for the keeper's side with this many team players in it ...
    role_gk_min_team_players: int  # ... at least this many of each team
    role_gk_side_share: float      # end-most: this share of those players stand on one side of him (picture x)
    role_gk_team_margin_h: float   # his team's players are on average nearer by this many of his box heights
    uncertain_segments: bool       # team answers also on IDENTITY_UNCERTAIN stretches, from the kit only (1.3.0)
    partial_evidence: bool         # an overlapped box gives kit evidence from the part of its torso band that no
                                   #   other detection box covers (never in the model fit, never a role; 1.4.0) ...
    partial_min_visible_share: float  # ... when that part is at least this share of the band ...
    partial_min_visible_px: int    # ... and at least this many pixels
    keeper_by_kit: bool            # an undecided keeper candidate takes the side of the decided candidates of its kit
    keeper_from_slots: bool        # a keeper's team comes from his slot only (spana.teams.keeper_side, 1.6.0)
    keeper_side_sample_every_s: float   # frames judged for the slot ends and the team order, at most this often
    keeper_side_min_team_players: int   # a frame votes on the team order with this many answered players of each team
    keeper_side_order_margin_w: float   # ... when the teams' mean picture x differ by this share of the frame width
    keeper_side_min_frames: int    # a slot's end and the team order each need this many voting frames ...
    keeper_side_min_share: float   # ... and this share of them for one answer (> 0.5)
    short_segments: bool           # a TOO_FEW_CLEAN_FRAMES segment whose >= min_votes frames ALL vote one team, within
                                   #   outlier_distance of it, gets that team (never a role, never in the fit; 1.7.0) ...
    short_min_margin: float        # ... when its median is farther from the other centre by at least this
    start_fill: bool               # the rows of a track before its first segment take that segment's rule-4 team when
                                   #   every one of them is CERTAIN with no uncertainty trigger (spana.teams 1.9.0)
    crowd_answers: bool            # an uncertain stretch takes the team all its candidates share, or the team its own
                                   #   kit votes choose between candidates of both teams (spana.teams 1.11.0)
    kit_looks: bool                # a colour-outlier segment takes the team whose own decided players' looks (chroma
                                   #   only, this match) it sits in, clear of the other team's and every not-a-player look
    kit_looks_k: int               # looks per team (k-means centres)
    kit_looks_min_tracks: int      # a look is kept only with frames of at least this many tracks
    referee_class: str             # detector class name of the referee role hint (detections class_names)
    goalkeeper_class: str          # detector class name of the goalkeeper role hint

    def validate(self) -> None:
        if self.feature != "torso_hs":
            raise ConfigError(f"team.feature must be torso_hs, got {self.feature!r}")
        for n in ("sample_every_s", "min_segment_s"):
            _pos(f"team.{n}", getattr(self, n))
        _unit("team.partial_min_visible_share", self.partial_min_visible_share)
        if not self.partial_min_visible_share > 0:
            raise ConfigError("team.partial_min_visible_share must be > 0")
        for n in ("min_segment_frames", "min_cluster_segments", "max_kmeans_iter", "min_votes", "role_min_frames",
                  "role_gk_min_players", "role_gk_min_team_players", "partial_min_visible_px"):
            _pos_int(f"team.{n}", getattr(self, n))
        _pos_int("team.trim_rounds", self.trim_rounds, allow_zero=True)
        _pos("team.min_separation_radius_ratio", self.min_separation_radius_ratio)
        for n in ("min_cluster_separation", "outlier_distance", "vote_margin", "role_min_share",
                  "role_conflict_share"):
            _unit(f"team.{n}", getattr(self, n))
        if not 0.5 < self.min_vote_share <= 1.0:
            raise ConfigError(f"team.min_vote_share must be in (0.5, 1], got {self.min_vote_share}")
        if not 0.5 < self.role_gk_side_share <= 1.0:
            raise ConfigError(f"team.role_gk_side_share must be in (0.5, 1], got {self.role_gk_side_share}")
        _pos("team.keeper_side_sample_every_s", self.keeper_side_sample_every_s)
        if self.keeper_side_min_team_players < 1 or self.keeper_side_min_frames < 1:
            raise ConfigError("team.keeper_side_min_team_players / keeper_side_min_frames must be >= 1")
        if not 0 <= self.keeper_side_order_margin_w < 1:
            raise ConfigError("team.keeper_side_order_margin_w must be in [0, 1)")
        if not 0.5 < self.keeper_side_min_share <= 1:
            raise ConfigError("team.keeper_side_min_share must be in (0.5, 1]")
        if not isinstance(self.short_segments, bool):
            raise ConfigError("team.short_segments must be true or false")
        _unit("team.short_min_margin", self.short_min_margin)
        if not isinstance(self.start_fill, bool):
            raise ConfigError("team.start_fill must be true or false")
        if not isinstance(self.crowd_answers, bool):
            raise ConfigError("team.crowd_answers must be true or false")
        if not isinstance(self.kit_looks, bool):
            raise ConfigError("team.kit_looks must be true or false")
        _pos_int("team.kit_looks_k", self.kit_looks_k)
        _pos_int("team.kit_looks_min_tracks", self.kit_looks_min_tracks)
        if not self.short_min_margin > 0:
            raise ConfigError("team.short_min_margin must be > 0")
        if self.role_gk_team_margin_h < 0:
            raise ConfigError("team.role_gk_team_margin_h must be >= 0")
        if self.role_gk_min_players < 2 * self.role_gk_min_team_players:
            raise ConfigError("team.role_gk_min_players must be >= 2 x team.role_gk_min_team_players")
        if not self.role_conflict_share < self.role_min_share:
            raise ConfigError("team.role_conflict_share must be < team.role_min_share")
        if not (self.referee_class and self.goalkeeper_class) or self.referee_class == self.goalkeeper_class:
            raise ConfigError("team.referee_class / goalkeeper_class must be two different class names")


@dataclass(frozen=True)
class BallGrassConfig:
    """Grass mask of the ball pass (spana.ball.grass): is a ball sighting's centre on the grass. Evidence for the
    offline ball path only (ball_path.off_pitch_static); never an online gate, a ball in the air is off the mask."""
    hsv_lower: Tuple[int, ...]     # OpenCV HSV (H 0..179, S and V 0..255): a grass pixel lies within lower..upper
    hsv_upper: Tuple[int, ...]
    close_frac: float              # closing kernel as a fraction of frame height (pitch lines, players, shadows)
    min_component_frac: float      # grass components smaller than this fraction of the frame area are ignored
    convex_hull: bool              # fill each grass component to its convex hull (players on the pitch stay inside)
    dilate_frac: float             # final dilation as a fraction of frame height

    def validate(self) -> None:
        for n in ("hsv_lower", "hsv_upper"):
            v = getattr(self, n)
            if len(v) != 3 or not (0 <= v[0] <= 179 and 0 <= v[1] <= 255 and 0 <= v[2] <= 255):
                raise ConfigError(f"ball_grass.{n} must be [H 0..179, S 0..255, V 0..255]")
        if any(a > b for a, b in zip(self.hsv_lower, self.hsv_upper)):
            raise ConfigError("ball_grass.hsv_lower must be <= hsv_upper per channel")
        for n in ("close_frac", "min_component_frac", "dilate_frac"):
            _unit(f"ball_grass.{n}", getattr(self, n))


@dataclass(frozen=True)
class BallPathConfig:
    """Offline ball path (spana.ball.path): which sightings are the ball, decided over the whole clip."""
    max_hole_s: float              # a hypothesis' sightings farther apart than this are separate stretches
    min_stretch_s: float           # a stretch is the ball only if it lasts at least this long (first to last sighting)
    min_density: float             # ... and was sighted on at least this share of its frames
    off_pitch_static: bool         # a stretch with every sighting measured off the grass mask that moves less than ...
    static_max_extent_d: float     # ... this many ball diameters (camera motion removed) is not the ball
    spare_ball: bool               # a confident stretch that is still, never linked to movement, with no player near
    still_window_s: float          # still: moves less than still_max_move_d ball diameters between any two sightings
    still_max_move_d: float        # ... at most still_window_s apart (camera motion removed)
    link_max_wait_s: float         # two confident stretches are linked when one starts at most this long after the
    link_max_d: float              # ... other ends, at most this many ball diameters from where it ended
    spare_min_player_gap_d: float  # a player box within this many ball diameters of any sighting: not a spare ball
    spare_moving_rival: bool       # ... unless a confident stretch that moved shares a frame with it (needs spare_ball)
    link_same_hypothesis: bool     # two confident stretches of one tracker hypothesis are linked, whatever the distance,
    link_hypothesis_max_wait_s: float  # ... when one starts at most this long after the other ends
    still_rivals_silent: bool      # a never-moved answer stretch sharing a frame with another one answers nowhere
    still_jump_silent: bool        # a never-moved stretch that begins out of the moving ball's reach answers nowhere
    outlier_silent: bool           # a sighting off the line of the two before and the two after it is not answered
    outlier_window_s: float        # ... the outer two of those four at most this long before / after it
    outlier_min_d: float           # ... it lies more than this many ball diameters from both predictions
    outlier_agree_d: float         # ... which are at most this many ball diameters apart

    def validate(self) -> None:
        _pos("ball_path.max_hole_s", self.max_hole_s)
        _pos("ball_path.min_stretch_s", self.min_stretch_s)
        _unit("ball_path.min_density", self.min_density)
        _pos("ball_path.static_max_extent_d", self.static_max_extent_d)
        for n in ("still_window_s", "still_max_move_d", "link_max_wait_s", "link_max_d", "spare_min_player_gap_d",
                  "link_hypothesis_max_wait_s", "outlier_window_s", "outlier_min_d", "outlier_agree_d"):
            _pos(f"ball_path.{n}", getattr(self, n))
        if self.spare_moving_rival and not self.spare_ball:
            raise ConfigError("ball_path.spare_moving_rival needs ball_path.spare_ball")


@dataclass(frozen=True)
class BallOcclusionConfig:
    """Ball occlusion inference (spana.ball.occlusion): a position for the ball while the path does not see it.
    _h = player box heights, _d = ball diameters (of the last SEEN frame), _s = seconds."""
    enabled: bool                         # false: nothing is inferred (every unseen frame UNKNOWN / DISABLED)
    evidence_window_s: float              # the SEEN frames this long before the ball vanished decide the case
    min_evidence_frames: int              # ... at least this many of them, else UNKNOWN
    anchor_max_gap_h: float               # a player is close when the ball is within this of his box (0 inside)
    anchor_margin_h: float                # two close players whose distances differ by at most this: UNKNOWN
    anchor_max_rel_speed_h_per_s: float   # ball and close player move alike below this: anchored to him
    anchor_high_min_h: float              # ball last seen higher above the box bottom than this: upper anchor
    anchor_feet_y_h: float                # the feet anchor point, above the box bottom
    anchor_upper_y_h: float               # the upper anchor point, above the box bottom
    anchored_radius0_h: float             # uncertainty radius of an anchored ball at once ...
    anchored_growth_h_per_s: float        # ... and its growth
    anchored_max_radius_h: float          # beyond this radius: LOST
    anchored_max_s: float                 # unseen longer than this: LOST
    free_radius0_d: float                 # the same four for a ball on its own line
    free_growth_d_per_s: float
    free_max_radius_d: float
    free_max_s: float
    release_window_s: float               # contrary sightings (outside the region) within this long ...
    release_min_frames: int               # ... on this many frames: the inference ends and is withdrawn
    edge_margin_h: float                  # anchored: anchor point this near a picture edge and nearing it: LOST
    edge_margin_d: float                  # free: inferred point this near an edge and moving out of it: LOST
    short_gap_s: float                    # seen again at most this long after the last SEEN frame: a short gap

    def validate(self) -> None:
        for n in ("evidence_window_s", "anchor_max_gap_h", "anchor_max_rel_speed_h_per_s", "anchored_radius0_h",
                  "anchored_max_radius_h", "anchored_max_s", "free_radius0_d", "free_max_radius_d", "free_max_s",
                  "release_window_s"):
            _pos(f"ball_occlusion.{n}", getattr(self, n))
        for n in ("anchor_margin_h", "anchored_growth_h_per_s", "free_growth_d_per_s", "edge_margin_h",
                  "edge_margin_d", "short_gap_s"):
            if getattr(self, n) < 0:
                raise ConfigError(f"ball_occlusion.{n} must be >= 0")
        for n in ("anchor_high_min_h", "anchor_feet_y_h", "anchor_upper_y_h"):
            _unit(f"ball_occlusion.{n}", getattr(self, n))
        if self.release_min_frames < 2:
            raise ConfigError("ball_occlusion.release_min_frames must be >= 2 (never one frame alone)")
        if self.min_evidence_frames < 2:
            raise ConfigError("ball_occlusion.min_evidence_frames must be >= 2 (a velocity needs two frames)")
        if self.anchored_radius0_h > self.anchored_max_radius_h or self.free_radius0_d > self.free_max_radius_d:
            raise ConfigError("ball_occlusion: a starting radius above its maximum")


@dataclass(frozen=True)
class KeepersConfig:
    """Keeper slots (spana.identity.keepers): the two goalkeepers of a half, found once and followed. All values
    are priors (DECISIONS 2026-12-11), similarities are cosine similarities of the pinned re-ID model."""
    enabled: bool                  # consumers (render, team side) use the slots only when true
    gate_gk_share: float           # a track is a candidate when the detector calls it goalkeeper this often
    min_track_s: float             # ... and it has at least this much boxed time
    samples: int                   # crops averaged into a candidate's embedding
    min_crop_height_px: int        # crops this tall are preferred for the embedding
    link_similarity: float         # similarity to a group / slot centre to belong to it
    margin: float                  # ... and this far ahead of every other group
    min_evidence_s: float          # boxed time each of the two slot groups needs, else no slot is established
    min_tracks: int                # tracks each of the two slot groups needs
    max_third_ratio: float         # a third group with more than this x the second group's time: no slot
    reach_max_gap_s: float         # the reach test applies to gaps up to this long (camera carry is short-lived)
    reach_h_per_s: float           # keeper speed limit over such a gap, box heights per second
    reach_slack_h: float           # allowance for box jitter between two tracks, box heights
    by_end: bool                   # tell the two keepers apart by the end of the pitch (views), not by look alone
    view_step_s: float             # one frame every this many seconds is grouped by view
    view_width_px: int             # ... resized to this size for the backbone (multiples of 14 * 4 wide)
    view_height_px: int
    view_groups: int               # view groups per half (k-means)
    view_components: int           # principal components of the frame / mirror mean
    view_mirror_components: int    # ... and of the frame-minus-mirror difference
    view_restarts: int             # k-means restarts
    view_seed: int                 # ... with this seed (deterministic)
    view_backbone_record: str      # models/*.json pinning the image backbone
    view_backbone_dir: str         # directory with its weights (not in git)
    end_min_share: float           # a track is at an end with at least this share of its frames in that group
    end_max_other_share: float     # ... and at most this share in the other end's group
    crowd_cover: float             # a box covered this much by another track's box is not a one-person crop
    crowd_max_share: float         # ... a track with at least this share of such frames is not placed (by_end)
    member_similarity: float       # similarity to the end's keeper a track needs to join the slot (by_end)
    side_track_min_s: float        # a track ties two view groups when it has at least this long in each
    side_min_tie_s: float          # a view group joins a side with at least this much tie to the side's seed group
    side_max_other_tie: float      # ... and at most this share of that tie to the other side's seed (else middle)

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigError("keepers.enabled must be a boolean")
        for n in ("gate_gk_share", "link_similarity", "max_third_ratio"):
            _unit(f"keepers.{n}", getattr(self, n))
        for n in ("min_track_s", "min_evidence_s", "reach_max_gap_s", "reach_h_per_s"):
            if not getattr(self, n) > 0:
                raise ConfigError(f"keepers.{n} must be > 0")
        if not 0 <= self.margin < 1 or self.reach_slack_h < 0:
            raise ConfigError("keepers.margin must be in [0, 1) and keepers.reach_slack_h >= 0")
        _pos_int("keepers.samples", self.samples)
        _pos_int("keepers.min_crop_height_px", self.min_crop_height_px)
        if self.min_tracks < 2:
            raise ConfigError("keepers.min_tracks must be >= 2")
        if not isinstance(self.by_end, bool):
            raise ConfigError("keepers.by_end must be a boolean")
        if not self.view_step_s > 0:
            raise ConfigError("keepers.view_step_s must be > 0")
        for n in ("view_width_px", "view_height_px", "view_components", "view_mirror_components", "view_restarts"):
            _pos_int(f"keepers.{n}", getattr(self, n))
        if self.view_width_px % 56 or self.view_height_px % 14:
            raise ConfigError("keepers.view_width_px must be a multiple of 56 and view_height_px of 14")
        if not isinstance(self.view_groups, int) or self.view_groups < 3:
            raise ConfigError("keepers.view_groups must be an integer >= 3")
        if not isinstance(self.view_seed, int) or not self.view_backbone_record or not self.view_backbone_dir:
            raise ConfigError("keepers.view_seed must be an integer and the view backbone must be named")
        _unit("keepers.end_min_share", self.end_min_share)
        _unit("keepers.end_max_other_share", self.end_max_other_share)
        for n in ("crowd_cover", "crowd_max_share", "member_similarity"):
            _unit(f"keepers.{n}", getattr(self, n))
        if self.member_similarity < self.link_similarity:
            raise ConfigError("keepers.member_similarity must not be below keepers.link_similarity")
        if not self.side_track_min_s > 0 or not self.side_min_tie_s > 0:
            raise ConfigError("keepers.side_track_min_s and keepers.side_min_tie_s must be > 0")
        _unit("keepers.side_max_other_tie", self.side_max_other_tie)
        if not self.end_max_other_share < self.end_min_share:
            raise ConfigError("keepers.end_max_other_share must be below keepers.end_min_share")


@dataclass(frozen=True)
class OutputConfig:
    box_decimals: int
    score_decimals: int

    def validate(self) -> None:
        _pos_int("output.box_decimals", self.box_decimals, allow_zero=True)
        _pos_int("output.score_decimals", self.score_decimals, allow_zero=True)


@dataclass(frozen=True)
class SpanaConfig:
    schema_version: str
    detection: DetectionConfig
    camera: CameraConfig
    kalman: KalmanConfig
    tracking: TrackingConfig
    appearance: AppearanceConfig
    target: TargetConfig
    reid: ReidConfig
    reid_resolve: ReidResolveConfig
    ball: BallConfig
    ball_grass: BallGrassConfig
    ball_path: BallPathConfig
    ball_occlusion: BallOcclusionConfig
    team: TeamConfig
    keepers: KeepersConfig
    output: OutputConfig

    def validate(self) -> None:
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ConfigError(f"config schema_version {self.schema_version!r} != {CONFIG_SCHEMA_VERSION!r}")
        for f in fields(self):
            v = getattr(self, f.name)
            if hasattr(v, "validate"):
                v.validate()

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def sha256(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()


T = TypeVar("T")


def _build(cls: Type[T], data: Any, where: str) -> T:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected a mapping")
    hints = get_type_hints(cls)
    names = [f.name for f in fields(cls)]
    missing = [n for n in names if n not in data]
    unknown = [k for k in data if k not in names]
    if missing:
        raise ConfigError(f"{where}: missing keys {missing}")
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")
    kwargs = {}
    for n in names:
        t, v, path = hints[n], data[n], f"{where}.{n}" if where else n
        kwargs[n] = _value(t, v, path)
    return cls(**kwargs)


def _value(t: Any, v: Any, path: str) -> Any:
    """One typed value. Supports the scalar types, nested dataclasses and homogeneous tuples (``Tuple[X, ...]``,
    written as YAML lists)."""
    if get_origin(t) is tuple:
        args = get_args(t)
        if len(args) != 2 or args[1] is not Ellipsis:  # pragma: no cover - guarded by the dataclass definitions
            raise ConfigError(f"{path}: only Tuple[X, ...] is supported")
        if not isinstance(v, list):
            raise ConfigError(f"{path}: expected a list")
        return tuple(_value(args[0], item, f"{path}[{i}]") for i, item in enumerate(v))
    if dataclasses.is_dataclass(t):
        return _build(t, v, path)
    if t is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ConfigError(f"{path}: expected a finite number")
        return float(v)
    elif t is int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ConfigError(f"{path}: expected an integer")
        return v
    elif t is bool:
        if not isinstance(v, bool):
            raise ConfigError(f"{path}: expected true/false")
        return v
    elif t is str:
        if not isinstance(v, str):
            raise ConfigError(f"{path}: expected a string")
        return v
    else:  # pragma: no cover - guarded by the dataclass definitions above
        raise ConfigError(f"{path}: unsupported type {t}")


def config_from_dict(data: Mapping[str, Any]) -> SpanaConfig:
    cfg = _build(SpanaConfig, data, "")
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> SpanaConfig:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        return config_from_dict(yaml.safe_load(fh))


def frames_for(seconds: float, fps: float) -> int:
    """Seconds -> whole frames (at least 1). fps must be a validated positive value."""
    if not (fps > 0 and math.isfinite(fps)):
        raise ConfigError(f"invalid fps {fps!r}")
    return max(1, int(round(seconds * fps)))


def _unit(name: str, v: float) -> None:
    if not 0.0 <= v <= 1.0:
        raise ConfigError(f"{name} must be in [0, 1], got {v}")


def _pos(name: str, v: float) -> None:
    if not v > 0.0:
        raise ConfigError(f"{name} must be > 0, got {v}")


def _pos_int(name: str, v: int, allow_zero: bool = False) -> None:
    if v < 0 or (v == 0 and not allow_zero):
        raise ConfigError(f"{name} must be a {'non-negative' if allow_zero else 'positive'} integer, got {v}")


def typed_from_dict(cls: Type[T], data: Any, where: str = "") -> T:
    """Build any config dataclass with the same fail-closed rules as the main config (used by other config files)."""
    return _build(cls, data, where)
