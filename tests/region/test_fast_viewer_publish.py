"""Unit tests for Recon Viewer v2 (`:8080` / `:8000`) publishing, idempotency, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scene_recon.region.odm_v2 import fast_viewer_cli, runner, viewer_publish


def _make_workspace(tmp_path: Path, *, atlases: int = 35, mesh_sha: str = "sha_abc123") -> Path:
    ws = tmp_path / "ws"
    tex = ws / "odm_input" / "odm_texturing"
    tex.mkdir(parents=True, exist_ok=True)
    for i in range(atlases):
        (tex / f"odm_textured_model_geo_material{i:04d}_map_Kd.png").write_bytes(b"png")
    (ws / "odm_input" / "provenance.json").write_text(
        json.dumps({"mesh_sha256": mesh_sha}),
        encoding="utf-8",
    )
    return ws


def test_fast_viewer_publish_formats_nx4k_and_invokes_packer(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path, atlases=35, mesh_sha="sha_psagot_1")
    cache = tmp_path / "cache"
    tmp_work = tmp_path / "tmp"
    ref = tmp_path / "Psagot.gpkg"
    ref.write_bytes(b"gpkg")

    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        return SimpleNamespace(returncode=0, stdout='{"site":"psagot","variant":"odm_v2_tier2_hardened"}\n', stderr="")

    monkeypatch.setattr(viewer_publish.subprocess, "run", fake_run)

    res = viewer_publish.publish_workspace_to_fast_viewer(
        ws,
        "psagot",
        cache_dir=cache,
        tmp_dir=tmp_work,
        variant="odm_v2_tier2_hardened",
        label="11 · Tier 2 Hardened (Clean SfM + Geo-Lock + 12m Mesh + 4K)",
        reference_ortho_gpkg=ref,
        threads=12,
    )
    expected_label = "11 · Tier 2 Hardened (Clean SfM + Geo-Lock + 12m Mesh + 35×4K)"
    assert res["status"] == "completed"
    assert res["backend"] == "fast"
    assert res["label"] == expected_label
    assert res["viewer_url"] == "http://localhost:8080/#site=psagot&variant=odm_v2_tier2_hardened&view=ortho"

    cmd = captured["cmd"]
    assert "docker" in cmd and "pack.py" in " ".join(cmd)
    assert expected_label in cmd
    assert "--reference-ortho" in cmd
    assert "/ref-src/Psagot.gpkg" in cmd


def test_fast_viewer_publish_mesh_sha256_idempotency(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path, atlases=28, mesh_sha="sha_same_999")
    cache = tmp_path / "cache"
    man_dir = cache / "sites" / "kokav" / "variants" / "odm_v2_tier2_hardened"
    man_dir.mkdir(parents=True)
    man_path = man_dir / "manifest.json"
    man_path.write_text(
        json.dumps({"site": "kokav", "variant": "odm_v2_tier2_hardened", "mesh_sha256": "sha_same_999", "label": "old"}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        viewer_publish.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("docker should not be invoked when mesh_sha256 matches")),
    )

    res = viewer_publish.publish_workspace_to_fast_viewer(
        ws,
        "kokav",
        cache_dir=cache,
        tmp_dir=tmp_path / "tmp",
        variant="odm_v2_tier2_hardened",
        label="11 · Tier 2 Hardened + 4K",
    )
    assert res["status"] == "already_packed"
    assert res["mesh_sha256"] == "sha_same_999"
    # Display label refreshed in manifest without re-encoding
    updated = json.loads(man_path.read_text(encoding="utf-8"))
    assert updated["label"] == "11 · Tier 2 Hardened + 28×4K"


def test_runner_stage13_publishes_exclusively_to_fast_viewer(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path, atlases=16)
    calls: list[dict] = []

    def fake_fast(workspace, site, **kwargs):
        calls.append({"workspace": workspace, "site": site, **kwargs})
        return {"status": "completed", "backend": "fast", "variant": kwargs.get("variant"), "label": "L", "viewer_url": "http://localhost:8080/"}

    monkeypatch.setattr(viewer_publish, "publish_workspace_to_fast_viewer", fake_fast)

    argv = [
        "--site", "dvira",
        "--workspace", str(ws),
        "--images-dir", str(tmp_path),
        "--geo-txt", str(tmp_path / "geo.txt"),
        "--cameras-json", str(tmp_path / "cameras.json"),
        "--fast-viewer-cache", str(tmp_path / "cache"),
        "--fast-viewer-tmp", str(tmp_path / "tmp"),
        "--from-stage", "publish_viewer",
        "--stop-after", "publish_viewer",
    ]
    runner.main(argv)

    assert len(calls) == 1
    assert calls[0]["site"] == "dvira"
    assert calls[0]["cache_dir"] == str(tmp_path / "cache")


def test_fast_viewer_cli_workspace_and_catalog(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path, atlases=23)
    recorded: dict = {}

    def fake_fast(workspace, site, **kwargs):
        recorded["workspace"] = workspace
        recorded["site"] = site
        recorded.update(kwargs)
        return {"status": "completed", "viewer_url": "http://localhost:8080/#site=eitan"}

    monkeypatch.setattr(viewer_publish, "publish_workspace_to_fast_viewer", fake_fast)
    rc = fast_viewer_cli.main([
        "--cache-dir", str(tmp_path / "cache"),
        "--tmp-dir", str(tmp_path / "tmp"),
        "--threads", "12",
        "workspace",
        "--site", "eitan",
        "--workspace", str(ws),
        "--variant", "odm_v2_tier2",
        "--label", "10 · Tier 2 + 4K",
    ])
    assert rc == 0
    assert recorded["site"] == "eitan"
    assert recorded["threads"] == 12

    cat_cmds: list[list[str]] = []
    monkeypatch.setattr(
        fast_viewer_cli.subprocess,
        "run",
        lambda cmd, **kw: (cat_cmds.append(list(cmd)), SimpleNamespace(returncode=0))[1],
    )
    rc2 = fast_viewer_cli.main([
        "--cache-dir", str(tmp_path / "cache"),
        "--tmp-dir", str(tmp_path / "tmp"),
        "catalog",
        "--sites", "eitan", "psagot",
    ])
    assert rc2 == 0
    assert "--sites" in cat_cmds[0] and "psagot" in cat_cmds[0]


def test_fast_viewer_publish_packs_copc_pointcloud(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path, atlases=14, mesh_sha="sha_dvira_copc")
    fp = ws / "odm_input" / "odm_filterpoints"
    fp.mkdir(parents=True, exist_ok=True)
    (fp / "point_cloud.laz").write_bytes(b"laz")

    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout='{"status":"packed"}\n', stderr="")

    monkeypatch.setattr(viewer_publish.subprocess, "run", fake_run)

    res = viewer_publish.publish_workspace_to_fast_viewer(
        ws,
        "dvira",
        cache_dir=tmp_path / "cache",
        tmp_dir=tmp_path / "tmp",
        variant="odm_v2_unified",
        label="12 · Unified Recipe + 4K",
        threads=12,
    )
    assert res["copc_status"] == "packed"
    assert len(cmds) == 2
    assert any("pdal" in arg for arg in cmds[1])
    assert "/out-var/cloud.copc.laz" in cmds[1]

