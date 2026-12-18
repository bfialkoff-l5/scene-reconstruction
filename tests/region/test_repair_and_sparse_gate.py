"""Unit tests for hardened `repair_rolled_shots.py` and `check_sparse_gate.py`."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from scene_recon.region.odm_v2.check_sparse_gate import (
    evaluate_camera_orientations,
    evaluate_sky_3d_points,
    evaluate_sparse_gate,
)
from scene_recon.region.odm_v2.repair_rolled_shots import (
    compute_local_cam_z,
    count_flipped_shots,
    detect_rolled_shots,
    prune_sky_points,
    select_resection_batch,
    should_accept_repaired_reconstruction,
)


def _enu_camera_R(pitch_down_deg: float = 30.0, roll_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """Build an OpenSfM world-to-camera rotation matrix `R` in ENU (+Z up).

    Camera coordinates: +X right, +Y down, +Z forward (optical axis).
    With `pitch_down_deg > 0`, camera looks downward (`R[2,2] = -sin(pitch) < 0`)
    and image-up points upward (`-R[1,2] = cos(pitch) * cos(roll) > 0`).
    """
    p = math.radians(pitch_down_deg)
    r = math.radians(roll_deg)
    y = math.radians(yaw_deg)

    # Forward axis in ENU world (horizontal heading yaw, tilted down by pitch)
    fwd = np.array([math.cos(p) * math.sin(y), math.cos(p) * math.cos(y), -math.sin(p)], dtype=np.float64)
    # Level right axis perpendicular to fwd and world +Z
    right0 = np.array([math.cos(y), -math.sin(y), 0.0], dtype=np.float64)
    # Down axis completing right-handed frame (X=right, Y=down, Z=fwd => X x Y = Z => Y = Z x X)
    down0 = np.cross(fwd, right0)
    down0 /= np.linalg.norm(down0)

    # Apply roll around optical axis (+Z_cam)
    right = math.cos(r) * right0 + math.sin(r) * down0
    down = -math.sin(r) * right0 + math.cos(r) * down0
    return np.vstack([right, down, fwd])


class _FakePose:
    def __init__(self, origin: np.ndarray):
        self._origin = np.asarray(origin, dtype=np.float64)

    def get_origin(self) -> np.ndarray:
        return self._origin


class _FakePoint:
    def __init__(self, xyz):
        self.coordinates = np.asarray(xyz, dtype=np.float64)


class _FakeRecon:
    def __init__(self, cam_origins: dict[str, np.ndarray], pts: dict[str, np.ndarray]):
        self.shots = {sid: SimpleNamespace(pose=_FakePose(c)) for sid, c in cam_origins.items()}
        self.points = {pid: _FakePoint(p) for pid, p in pts.items()}

    def remove_point(self, pid: str) -> None:
        del self.points[pid]


# ---------------------------------------------------------------------------
# 1. repair_rolled_shots.py — Bug A: GPS residuals, sky/inverted detection, sky point pruning
# ---------------------------------------------------------------------------


def test_detect_rolled_shots_catches_gps_drifted_transition_shots_and_ignores_constant_offset():
    """Severely drifted transition shots (15-75 m) must be flagged even when rotation passes;
    a constant 4.4 m horizontal + 2 m vertical GPS offset (like Raba) must produce 0 false flags."""
    R_clean = _enu_camera_R(pitch_down_deg=32.0, roll_deg=2.0, yaw_deg=0.0)
    R_map: dict[str, np.ndarray] = {}
    C_map: dict[str, np.ndarray] = {}
    gps_map: dict[str, np.ndarray] = {}
    const_offset = np.array([3.2, -3.0, 2.0], dtype=np.float64)  # ~4.4 m horizontal shift

    rng = np.random.default_rng(7)
    for i in range(60):
        sid = f"0066_20260119_raba_3__AvatarS0070__{1000 + i * 20:06d}.png"
        R_map[sid] = R_clean
        gps = np.array([float(i * 5.0), 0.0, 160.0], dtype=np.float64)
        gps_map[sid] = gps
        # Clean flight has ~1.5 m jitter + constant 4.4 m datum shift
        C_map[sid] = gps + const_offset + rng.normal(0.0, 0.8, size=3)

    bad_clean, info_clean = detect_rolled_shots(R_map, C_map=C_map, gps_map=gps_map)
    assert info_clean["direct_outliers"] == 0
    assert info_clean["gps_outliers"] == 0
    assert info_clean["rot_outliers"] == 0
    assert len(bad_clean) == 0

    # Inject 5 severely drifted transition shots (16-75 m off) with normal rotation
    C_drifted = dict(C_map)
    drifted_sids = [sorted(R_map.keys())[k] for k in (20, 21, 22, 40, 41)]
    drifts = [16.0, 32.0, 75.0, 20.0, 48.0]
    for sid, d_m in zip(drifted_sids, drifts):
        C_drifted[sid] = C_map[sid] + np.array([d_m, 0.0, 0.0], dtype=np.float64)

    bad_drift, info_drift = detect_rolled_shots(R_map, C_map=C_drifted, gps_map=gps_map)
    assert info_drift["rot_outliers"] == 0
    assert info_drift["gps_outliers"] == 5
    assert info_drift["direct_outliers"] == 5
    assert set(drifted_sids).issubset(bad_drift)


def test_detect_rolled_shots_catches_sky_pointing_and_inverted_cameras():
    """Physical sky-pointing (R[2,2]>0) and inverted (R[1,2]>-0.25) shots must be caught
    even when relative tolerances around shallow oblique median would otherwise let them slip."""
    R_base = _enu_camera_R(pitch_down_deg=20.0, roll_deg=0.0)  # R[2,2] = -0.342 => med+0.45 = +0.108
    R_map = {
        f"0084_20260122_kokav_1__AvatarS0089__{1000 + i * 20:06d}.png": R_base
        for i in range(40)
    }
    keys = sorted(R_map.keys())
    # Shallow sky-pointing shot (pitch = -3 deg => R[2,2] = +0.052 < med+0.45, yet looking at sky!)
    R_map[keys[10]] = _enu_camera_R(pitch_down_deg=-3.0, roll_deg=0.0)
    # Inverted (upside-down) shot (roll = 180 deg)
    R_map[keys[25]] = _enu_camera_R(pitch_down_deg=20.0, roll_deg=180.0)

    bad, info = detect_rolled_shots(R_map)
    assert info["sky_pointing_shots"] == 1
    assert info["inverted_shots"] == 1
    assert info["flipped_shots"] == 2
    assert info["direct_outliers"] == 2
    assert keys[10] in bad
    assert keys[25] in bad

    counts = count_flipped_shots(R_map)
    assert counts == {"sky_pointing": 1, "inverted": 1, "flipped": 2}


def test_prune_sky_points_strips_sky_points_using_local_cam_z_on_hilly_terrain():
    """Sky point pruning uses IDW local_cam_z - 5 m: preserves hilltop ground points and
    resists single low takeoff camera, while stripping true sky and non-finite points."""
    cam_origins = {}
    # Valley cluster around x=0, cam Z=100 m
    for i in range(6):
        cam_origins[f"valley_{i}"] = np.array([float(i * 5), 0.0, 100.0])
    # Hilltop cluster around x=500, cam Z=180 m (plus 1 low takeoff shot at Z=110 m)
    for i in range(6):
        cam_origins[f"hill_{i}"] = np.array([500.0 + float(i * 5), 0.0, 180.0])
    cam_origins["takeoff_low"] = np.array([510.0, 10.0, 110.0])

    pts = {
        "valley_ground": np.array([10.0, 0.0, 40.0]),          # 60 m below valley cam -> KEEP
        "hill_ground": np.array([510.0, 0.0, 130.0]),          # Above valley cams, 50 m below hilltop -> KEEP
        "near_takeoff_ground": np.array([510.0, 8.0, 115.0]),  # Above single takeoff shot, below IDW-5 (~158m) -> KEEP
        "valley_sky_close": np.array([10.0, 0.0, 96.5]),       # > 100 - 5 = 95 -> STRIP
        "hill_sky_high": np.array([510.0, 0.0, 220.0]),        # > local_cam_z - 5 -> STRIP
        "nan_pt": np.array([10.0, 0.0, np.nan]),               # non-finite -> STRIP
    }
    rc = _FakeRecon(cam_origins, pts)
    n_removed = prune_sky_points(rc, margin_m=5.0, k_nearest=5)
    assert n_removed == 3
    assert set(rc.points.keys()) == {"valley_ground", "hill_ground", "near_takeoff_ground"}

    # Verify compute_local_cam_z direct output
    cam_arr = np.asarray(list(cam_origins.values()))
    lz = compute_local_cam_z(cam_arr, np.array([[10.0, 0.0], [510.0, 0.0]]), k=5)
    assert lz[0] == pytest.approx(100.0)
    assert lz[1] > 150.0


# ---------------------------------------------------------------------------
# 2. repair_rolled_shots.py — Bug B: Epoch-based batching avoids top-60 starvation
# ---------------------------------------------------------------------------


def test_select_resection_batch_skips_epoch_failures_and_unblocks_behind_top60():
    """Failing boundary shots in `failed_this_epoch` must not starve recoverable shots behind them."""
    remaining = [f"img_{i:04d}.png" for i in range(150)]
    # Top 60 have highest visibility (1000..941), remaining 90 have visibility 940..851
    vis_counts = {im: 1000 - i for i, im in enumerate(remaining)}
    failed_this_epoch: set[str] = set()

    batch1 = select_resection_batch(remaining, vis_counts, failed_this_epoch, min_vis=10, batch_size=60)
    assert len(batch1) == 60
    assert [im for _, im in batch1] == remaining[:60]

    # Suppose all 60 fail in round 1 -> added to failed_this_epoch
    failed_this_epoch.update(im for _, im in batch1)

    # Round 2 MUST advance to shots 60..119 instead of retrying 0..59
    batch2 = select_resection_batch(remaining, vis_counts, failed_this_epoch, min_vis=10, batch_size=60)
    assert len(batch2) == 60
    assert [im for _, im in batch2] == remaining[60:120]

    # After Frontier BA clears failed_this_epoch, top boundary shots are eligible again
    failed_this_epoch.clear()
    batch_after_ba = select_resection_batch(remaining, vis_counts, failed_this_epoch, min_vis=10, batch_size=60)
    assert [im for _, im in batch_after_ba] == remaining[:60]


# ---------------------------------------------------------------------------
# 3. repair_rolled_shots.py — Bug C: Rollback guard never reverts to flipped cameras
# ---------------------------------------------------------------------------


def test_should_accept_repaired_reconstruction_never_rolls_back_to_flipped_cameras():
    """Kokav rollback scenario: 1474 shots with 203 flipped -> 1261 clean shots (0 flipped) MUST be accepted."""
    ok, reason = should_accept_repaired_reconstruction(
        orig_shots=1474,
        orig_points=1_628_900,
        orig_direct_outliers=226,
        new_shots=1261,
        new_points=1_422_510,
        new_direct_outliers=0,
        orig_flipped_shots=203,
        new_flipped_shots=0,
    )
    assert ok is True
    assert reason == "accepted"

    # Dramatic reduction in flipped shots (e.g. 200 -> 2) retaining >= max(orig_clean, 0.70*orig) -> accepted
    ok2, _ = should_accept_repaired_reconstruction(
        orig_shots=1000,
        orig_points=1_000_000,
        orig_direct_outliers=200,
        new_shots=820,
        new_points=850_000,
        new_direct_outliers=2,
        orig_flipped_shots=200,
        new_flipped_shots=2,
    )
    assert ok2 is True

    # Catastrophic shot loss below 70% even when unflipping -> still rejected
    ok3, reason3 = should_accept_repaired_reconstruction(
        orig_shots=1000,
        orig_points=1_000_000,
        orig_direct_outliers=350,
        new_shots=650,
        new_points=800_000,
        new_direct_outliers=0,
        orig_flipped_shots=350,
        new_flipped_shots=0,
    )
    assert ok3 is False
    assert "regressed" in reason3

    # Increasing flipped shots -> rejected
    ok4, reason4 = should_accept_repaired_reconstruction(
        orig_shots=1000,
        orig_points=1_000_000,
        orig_direct_outliers=5,
        new_shots=1000,
        new_points=1_000_000,
        new_direct_outliers=5,
        orig_flipped_shots=5,
        new_flipped_shots=8,
    )
    assert ok4 is False
    assert "flipped" in reason4

    # Backward compatibility when orig_flipped_shots == 0: 1578 -> 1431 still rejected
    ok5, reason5 = should_accept_repaired_reconstruction(
        orig_shots=1578,
        orig_points=2_442_497,
        orig_direct_outliers=0,
        new_shots=1431,
        new_points=2_272_072,
        new_direct_outliers=0,
    )
    assert ok5 is False
    assert "regressed" in reason5


# ---------------------------------------------------------------------------
# 4. check_sparse_gate.py — Orientation, sky 3D points, and hard gate checks
# ---------------------------------------------------------------------------


def test_evaluate_camera_orientations_clean_nadir_and_corrupted():
    shot_R = {f"s{i}": _enu_camera_R(pitch_down_deg=30.0, roll_deg=10.0) for i in range(100)}
    # Near-nadir shot (89 deg downward) should not trigger false severe roll
    shot_R["nadir"] = _enu_camera_R(pitch_down_deg=89.0, roll_deg=90.0)
    res_clean = evaluate_camera_orientations(shot_R)
    assert res_clean["n_sky_pointing_shots"] == 0
    assert res_clean["n_inverted_shots"] == 0
    assert res_clean["n_severe_roll_shots"] == 0

    # Inject 1 sky-pointing, 1 upside-down, and 1 60-deg rolled shot
    shot_R["sky"] = _enu_camera_R(pitch_down_deg=-15.0, roll_deg=0.0)
    shot_R["inv"] = _enu_camera_R(pitch_down_deg=25.0, roll_deg=175.0)
    shot_R["rolled"] = _enu_camera_R(pitch_down_deg=25.0, roll_deg=60.0)
    res_bad = evaluate_camera_orientations(shot_R)
    assert res_bad["n_sky_pointing_shots"] == 1
    assert res_bad["n_inverted_shots"] == 1
    # Both `inv` (roll=175 deg) and `rolled` (roll=60 deg) exceed |roll|>45 deg
    assert res_bad["n_severe_roll_shots"] == 2


def test_evaluate_sky_3d_points_clean_and_corrupted():
    cams = np.array([[float(i * 10), 0.0, 200.0] for i in range(20)], dtype=np.float64)
    # 1,000 ground points at Z=120 m (80 m below cams)
    ground = np.column_stack([np.linspace(0, 190, 1000), np.zeros(1000), np.full(1000, 120.0)])
    clean = evaluate_sky_3d_points(cams, ground, margin_m=5.0, k_nearest=5)
    assert clean["n_sky_3d_points"] == 0
    assert clean["sky_3d_points_pct"] == 0.0

    # Add 20 sky points at Z=210 m (above cams) -> 20 / 1020 = 1.9608%
    sky = np.column_stack([np.linspace(0, 190, 20), np.zeros(20), np.full(20, 210.0)])
    corrupted = evaluate_sky_3d_points(cams, np.vstack([ground, sky]), margin_m=5.0, k_nearest=5)
    assert corrupted["n_sky_3d_points"] == 20
    assert corrupted["sky_3d_points_pct"] == pytest.approx(100.0 * 20 / 1020, abs=1e-3)


def test_evaluate_sparse_gate_pass_and_all_failure_modes():
    clean_orient = {"n_sky_pointing_shots": 0, "n_inverted_shots": 0, "n_severe_roll_shots": 1}
    clean_sky = {"n_sky_3d_points": 200, "sky_3d_points_pct": 0.015}
    clean_flights = {
        "F1": {"n": 300, "dZ_std": 0.39},
        "F2": {"n": 300, "dZ_std": 0.36},
        "F3": {"n": 300, "dZ_std": 0.55},
    }

    gate_ok = evaluate_sparse_gate(
        registered_shots=1500,
        orientations=clean_orient,
        sky_points=clean_sky,
        per_flight_gps=clean_flights,
    )
    assert gate_ok["passed"] is True
    assert gate_ok["failed_checks"] == []
    assert gate_ok["metrics"]["max_flight_dZ_std"] == 0.55

    # 1. Sky-pointing shot fails gate
    g1 = evaluate_sparse_gate(
        registered_shots=1500,
        orientations={**clean_orient, "n_sky_pointing_shots": 1},
        sky_points=clean_sky,
        per_flight_gps=clean_flights,
    )
    assert not g1["passed"] and any("n_sky_pointing_shots" in c for c in g1["failed_checks"])

    # 2. Inverted shot fails gate
    g2 = evaluate_sparse_gate(
        registered_shots=1500,
        orientations={**clean_orient, "n_inverted_shots": 1},
        sky_points=clean_sky,
        per_flight_gps=clean_flights,
    )
    assert not g2["passed"] and any("n_inverted_shots" in c for c in g2["failed_checks"])

    # 3. Severe roll > 0.5% fails gate (10 / 1500 = 0.67% > 0.5%)
    g3 = evaluate_sparse_gate(
        registered_shots=1500,
        orientations={**clean_orient, "n_severe_roll_shots": 10},
        sky_points=clean_sky,
        per_flight_gps=clean_flights,
    )
    assert not g3["passed"] and any("severe_roll_fraction" in c for c in g3["failed_checks"])

    # 4. Sky 3D points > 0.1% fails gate
    g4 = evaluate_sparse_gate(
        registered_shots=1500,
        orientations=clean_orient,
        sky_points={"n_sky_3d_points": 2000, "sky_3d_points_pct": 0.15},
        per_flight_gps=clean_flights,
    )
    assert not g4["passed"] and any("sky_3d_points_pct" in c for c in g4["failed_checks"])

    # 5. Per-flight dZ_std > 1.5 m fails gate and reports offending flights
    bad_flights = {**clean_flights, "F1": {"n": 355, "dZ_std": 1.744}, "F3": {"n": 367, "dZ_std": 2.166}}
    g5 = evaluate_sparse_gate(
        registered_shots=1500,
        orientations=clean_orient,
        sky_points=clean_sky,
        per_flight_gps=bad_flights,
    )
    assert not g5["passed"]
    assert any("max_flight_dZ_std" in c for c in g5["failed_checks"])
    assert g5["metrics"]["flagged_dZ_std_flights"] == ["F1", "F3"]
