"""Unit tests for `scene_recon.region.odm_v2.viewer_publish` and runner Stage 13 wiring."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scene_recon.region.odm_v2 import runner, viewer_publish


def _make_atlases(base_dir: Path, count: int, *, nested_odm_input: bool = True) -> Path:
    tex_dir = (base_dir / "odm_input" / "odm_texturing") if nested_odm_input else (base_dir / "odm_texturing")
    tex_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (tex_dir / f"odm_textured_model_geo_material{i:04d}_map_Kd.png").write_bytes(b"png")
    return tex_dir


# ---------------------------------------------------------------------------
# 1. Exact N×4K atlas count label formatting
# ---------------------------------------------------------------------------


def test_format_review_label_standalone_4k_and_idempotent(tmp_path):
    ws = tmp_path / "ws"
    _make_atlases(ws, 28)

    raw = "11 · Tier 2 Hardened (Clean SfM + Geo-Lock + 12m Mesh + 4K)"
    formatted = viewer_publish.format_review_label_with_atlas_count(raw, ws)
    assert formatted == "11 · Tier 2 Hardened (Clean SfM + Geo-Lock + 12m Mesh + 28×4K)"

    # Strictly idempotent on repeated application
    assert viewer_publish.format_review_label_with_atlas_count(formatted, ws) == formatted


@pytest.mark.parametrize(
    "already_formatted",
    [
        "10 · Tier 2 (1280px 4M + Radiometry + 31×4K Atlases)",
        "10 · Tier 2 (1280px 4M + Radiometry + 31x4K Atlases)",
        "10 · Tier 2 (1280px 4M + Radiometry + 31X4K Atlases)",
        "10 · Tier 2 (1280px 4M + Radiometry + 31 × 4K Atlases)",
        "08 · Wave 1A (4096px Atlases, 14K points)",
    ],
)
def test_format_review_label_preserves_existing_nx4k_and_non_standalone(tmp_path, already_formatted):
    ws = tmp_path / "ws"
    _make_atlases(ws, 28)
    assert viewer_publish.format_review_label_with_atlas_count(already_formatted, ws) == already_formatted


def test_format_review_label_explicit_placeholder(tmp_path):
    ws = tmp_path / "ws"
    _make_atlases(ws, 19)

    raw = "10 · Tier 2 (1280px 4M + Radiometry + {n_atlases}×4K Atlases)"
    formatted = viewer_publish.format_review_label_with_atlas_count(raw, ws)
    assert formatted == "10 · Tier 2 (1280px 4M + Radiometry + 19×4K Atlases)"
    # Idempotent
    assert viewer_publish.format_review_label_with_atlas_count(formatted, ws) == formatted


def test_format_review_label_zero_atlases_unchanged(tmp_path):
    ws = tmp_path / "ws"
    # No odm_texturing directory yet
    raw_4k = "11 · Tier 2 Hardened (Clean SfM + Geo-Lock + 12m Mesh + 4K)"
    raw_ph = "11 · Tier 2 ({n_atlases}×4K)"
    assert viewer_publish.format_review_label_with_atlas_count(raw_4k, ws) == raw_4k
    assert viewer_publish.format_review_label_with_atlas_count(raw_ph, ws) == raw_ph

    # Empty odm_texturing with unrelated files
    tex = ws / "odm_input" / "odm_texturing"
    tex.mkdir(parents=True)
    (tex / "other.png").write_bytes(b"png")
    (tex / "odm_textured_model_geo_material0000_map_Kd.png.bak").write_bytes(b"bak")
    assert viewer_publish.count_textured_atlases(ws) == 0
    assert viewer_publish.format_review_label_with_atlas_count(raw_4k, ws) == raw_4k
    assert viewer_publish.format_review_label_with_atlas_count(raw_ph, ws) == raw_ph


def test_format_review_label_accepts_odm_input_directly(tmp_path):
    odm_input = tmp_path / "odm_input"
    _make_atlases(odm_input, 12, nested_odm_input=False)
    assert (
        viewer_publish.format_review_label_with_atlas_count("Tier 2 + 4K", odm_input)
        == "Tier 2 + 12×4K"
    )


# ---------------------------------------------------------------------------
# 2. publish_workspace & runner.py Stage 13 wiring (Recon Viewer v2 only)
# ---------------------------------------------------------------------------


def test_publish_workspace_wires_reference_ortho_only_when_provided(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _make_atlases(ws, 24)
    (ws / "odm_input" / "provenance.json").write_text(json.dumps({"mesh_sha256": "sha1"}))
    cache = tmp_path / "cache"
    tmp_work = tmp_path / "tmp"
    ref_file = tmp_path / "Kfar_Saba.gpkg"
    ref_file.write_bytes(b"gpkg")

    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout='{"site": "kfar_saba", "variant": "odm_v2_main"}\n', stderr="")

    monkeypatch.setattr(viewer_publish.subprocess, "run", fake_run)

    # Without reference_ortho_gpkg -> no --reference-ortho flag passed
    res_no_ref = viewer_publish.publish_workspace(
        ws,
        "kfar_saba",
        fast_viewer_cache=cache,
        fast_viewer_tmp=tmp_work,
        variant="odm_v2_main",
        label="11 · Tier 2 + 4K",
    )
    assert res_no_ref["label"] == "11 · Tier 2 + 24×4K"
    assert res_no_ref["backend"] == "fast"
    assert "--reference-ortho" not in cmds[-1]

    # With reference_ortho_gpkg -> mounts and passes --reference-ortho
    cmds.clear()
    res_with_ref = viewer_publish.publish_workspace(
        ws,
        "kfar_saba",
        fast_viewer_cache=cache,
        fast_viewer_tmp=tmp_work,
        variant="odm_v2_main",
        label="11 · Tier 2 + 4K",
        reference_ortho_gpkg=ref_file,
    )
    assert res_with_ref["status"] == "completed"
    assert "--reference-ortho" in cmds[-1]
    assert "/ref-src/Kfar_Saba.gpkg" in cmds[-1]


def test_runner_stage13_passes_reference_ortho_gpkg(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "odm_input").mkdir(parents=True)
    ref_gpkg = tmp_path / "Kfar_Saba.gpkg"
    ref_gpkg.write_bytes(b"gpkg")

    recorded: dict = {}

    def fake_publish(workspace, site, **kwargs):
        recorded["workspace"] = workspace
        recorded["site"] = site
        recorded.update(kwargs)
        return {"status": "completed", "backend": "fast", "viewer_url": "http://localhost:8080/"}

    monkeypatch.setattr(viewer_publish, "publish_workspace_to_fast_viewer", fake_publish)

    base_argv = [
        "--site", "kfar_saba",
        "--workspace", str(ws),
        "--images-dir", str(tmp_path),
        "--geo-txt", str(tmp_path / "geo.txt"),
        "--cameras-json", str(tmp_path / "cameras.json"),
        "--fast-viewer-cache", str(tmp_path / "cache"),
        "--fast-viewer-tmp", str(tmp_path / "tmp"),
        "--review-variant", "odm_v2_tier2_hardened",
        "--review-label", "11 · Tier 2 Hardened + 4K",
        "--from-stage", "publish_viewer",
        "--stop-after", "publish_viewer",
    ]

    # Case A: --reference-ortho-gpkg supplied
    runner.main(base_argv + ["--reference-ortho-gpkg", str(ref_gpkg)])
    assert recorded["site"] == "kfar_saba"
    assert recorded["reference_ortho_gpkg"] == ref_gpkg.resolve()

    # Case B: --reference-ortho-gpkg omitted -> passes None
    recorded.clear()
    runner.main(base_argv)
    assert recorded["site"] == "kfar_saba"
    assert recorded["reference_ortho_gpkg"] is None
