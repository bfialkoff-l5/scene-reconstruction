from __future__ import annotations

from dataclasses import dataclass


INTRINSIC_K_ROWS = 4
INTRINSIC_K_COLS = 5

SCAN_CSV_COLUMNS = (
    "frame_number",
    "time_s",
    "sharpness",
    "motion_blur",
    "feature_count",
    "occupancy_frac",
    "edge_occupancy_frac",
    "corner_occupancy_frac",
    "brightness",
    "underexposure",
    "saturation",
    "quality_score",
    "occupancy_mask",
    "accepted",
    "reject_reason",
)

SCAN_REJECT_REASONS = (
    "decode_error",
    "truncated",
    "low_sharpness",
    "high_motion_blur",
    "low_features",
    "poor_occupancy",
    "poor_edge_coverage",
    "poor_corner_coverage",
    "underexposed",
    "oversaturated",
)

PAIR_EDGE_COLUMNS = (
    "frame_a",
    "frame_b",
    "time_delta_s",
    "raw_match_count",
    "symmetric_match_count",
    "spatial_bins_covered",
    "f_inliers",
    "f_median_error",
    "h_inliers",
    "h_median_error",
    "median_normalized_displacement",
    "parallax_proxy",
    "rotation_deg",
    "approx_rotvec_x",
    "approx_rotvec_y",
    "approx_rotvec_z",
    "approx_trans_dir_x",
    "approx_trans_dir_y",
    "approx_trans_dir_z",
    "approx_motion_confidence",
    "inlier_edge_coverage_frac",
    "inlier_corner_coverage_frac",
    "inlier_radial_coverage_frac",
    "motion_degenerate",
    "homography_ratio",
    "pair_weight",
    "accepted",
    "near_duplicate",
    "homography_dominant",
    "ambiguous_texture",
)

SELECTION_CSV_COLUMNS = (
    "frame_number",
    "time_s",
    "selected",
    "bridge",
    "selection_order",
    "reject_reason",
)

SELECTION_REJECT_REASONS = (
    "not_selected",
    "low_quality",
    "poor_edge_coverage",
    "poor_corner_coverage",
    "disconnected_candidate",
)

MOTION_TIMELINE_COLUMNS = (
    "interval_index",
    "start_frame",
    "end_frame",
    "start_time_s",
    "end_time_s",
    "flow_rms",
    "affine_tx",
    "affine_ty",
    "rotation_deg",
    "divergence",
    "shear",
    "residual_flow_rms",
    "spatial_coverage_frac",
    "flow_reliability",
)

MOTION_WINDOW_COLUMNS = (
    "window_index",
    "start_time_s",
    "end_time_s",
    "start_frame",
    "end_frame",
    "score",
    "usable_motion",
    "affine_diversity",
    "residual_parallax_hint",
    "content_quality",
    "flow_reliability",
    "motion_sig_tx",
    "motion_sig_ty",
    "motion_sig_rot",
    "motion_sig_div",
    "selected",
    "reject_reason",
)

MOTION_WINDOW_REJECT_REASONS = (
    "static",
    "blurred",
    "untextured",
    "unreliable",
    "uniform_motion",
)

BANK_FAILURE_REASONS = (
    "insufficient_selection",
    "disconnected_bank",
    "insufficient_parallax",
    "poor_feature_coverage",
    "low_motion_diversity",
    "weak_pair_geometry",
    "near_duplicate_dominant",
    "poor_boundary_coverage",
)

PHASE3_FAILURE_REASONS = (
    "insufficient_viable_banks",
    "indistinct_motion_signatures",
)

HEALTH_FAILURE_REASONS = (
    "weak_footage",
    "disconnected_graph",
    "insufficient_parallax",
    "pure_rotation",
    "pure_translation",
    "insufficient_selection",
    "ambiguous_texture_dominant",
)
