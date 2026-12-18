"""Unit tests for `scene_recon.region.odm_v2.viewer_publish` and runner Stage 13 wiring."""

from __future__ import annotations

import json
import sys
import types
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


def _make_review_dir(tmp_path: Path) -> Path:
    rev = tmp_path / "recon-review"
    rev.mkdir(parents=True, exist_ok=True)
    (rev / "compose.yml").write_text("services: {}\n", encoding="utf-8")
    (rev / "data" / "media" / "review-sites").mkdir(parents=True, exist_ok=True)
    return rev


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


def test_publish_viewer_applies_atlas_count_to_task_spec(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _make_atlases(ws, 28)
    (ws / "odm_input" / "provenance.json").write_text(json.dumps({"mesh_sha256": "sha_new"}))
    rev = _make_review_dir(tmp_path)

    captured_spec = {}

    def fake_run(cmd, **kwargs):
        spec_file = rev / "data" / "media" / "_staging_import" / "spec_kfar_saba_odm_v2_tier2_hardened.json"
        captured_spec.update(json.loads(spec_file.read_text(encoding="utf-8")))
        return SimpleNamespace(returncode=0, stdout='{"ready": true, "project": 8, "task": "t-1"}\n', stderr="")

    monkeypatch.setattr(viewer_publish.subprocess, "run", fake_run)
    res = viewer_publish.publish_workspace_to_review_viewer(
        ws,
        "kfar_saba",
        review_dir=rev,
        variant="odm_v2_tier2_hardened",
        label="11 · Tier 2 Hardened (Clean SfM + Geo-Lock + 12m Mesh + 4K)",
    )
    expected = "11 · Tier 2 Hardened (Clean SfM + Geo-Lock + 12m Mesh + 28×4K)"
    assert res["label"] == expected
    assert captured_spec["name"] == expected
    assert captured_spec["label"] == expected


# ---------------------------------------------------------------------------
# 2. Automatic reference orthophoto COG import (`ensure_reference_ortho_task`)
# ---------------------------------------------------------------------------


def test_ensure_reference_ortho_skips_when_missing_or_none(tmp_path, monkeypatch):
    rev = _make_review_dir(tmp_path)
    called = False

    def fail_run(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("subprocess.run should not be called")

    monkeypatch.setattr(viewer_publish.subprocess, "run", fail_run)

    r_none = viewer_publish.ensure_reference_ortho_task("kfar_saba", None, review_dir=rev)
    assert r_none["status"] == "skipped"

    r_empty = viewer_publish.ensure_reference_ortho_task("kfar_saba", "", review_dir=rev)
    assert r_empty["status"] == "skipped"

    r_missing = viewer_publish.ensure_reference_ortho_task(
        "kfar_saba", tmp_path / "does_not_exist.gpkg", review_dir=rev
    )
    assert r_missing["status"] == "skipped"

    ref_file = tmp_path / "Kfar_Saba.gpkg"
    ref_file.write_bytes(b"gpkg")
    r_norev = viewer_publish.ensure_reference_ortho_task(
        "kfar_saba", ref_file, review_dir=tmp_path / "no-such-review"
    )
    assert r_norev["status"] == "skipped"
    assert not called


def test_ensure_reference_ortho_idempotent_skip_from_site_manifest(tmp_path, monkeypatch):
    rev = _make_review_dir(tmp_path)
    ref_file = tmp_path / "Kokav.gpkg"
    ref_file.write_bytes(b"gpkg")

    cat = rev / "data" / "media" / "review-sites"
    (cat / "kokav.json").write_text(
        json.dumps(
            {
                "site": "kokav",
                "label": "Kokav",
                "project": 7,
                "tasks": {
                    "reference": {
                        "id": "21f5145e-0113-429b-ab0f-abe8ff531fc2",
                        "name": "01 · Reference ortho — Kokav.gpkg",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        viewer_publish.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not invoke docker")),
    )

    res = viewer_publish.ensure_reference_ortho_task("kokav", ref_file, review_dir=rev)
    assert res["status"] == "already_exists"
    assert res["project"] == 7
    assert res["task"] == "21f5145e-0113-429b-ab0f-abe8ff531fc2"


def test_ensure_reference_ortho_idempotent_skip_from_sites_json(tmp_path, monkeypatch):
    rev = _make_review_dir(tmp_path)
    ref_file = tmp_path / "Raba.gpkg"
    ref_file.write_bytes(b"gpkg")

    cat = rev / "data" / "media" / "review-sites"
    (cat / "sites.json").write_text(
        json.dumps(
            {
                "sites": [
                    {
                        "site": "raba",
                        "label": "Raba",
                        "project": 6,
                        "tasks": {
                            "reference": {
                                "id": "e12fa13e-b536-4796-ace1-675ee431af75",
                                "name": "01 · Reference ortho — Raba.gpkg",
                            }
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        viewer_publish.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not invoke docker")),
    )

    res = viewer_publish.ensure_reference_ortho_task("raba", ref_file, review_dir=rev)
    assert res["status"] == "already_exists"
    assert res["project"] == 6
    assert res["task"] == "e12fa13e-b536-4796-ace1-675ee431af75"


def test_ensure_reference_ortho_stages_runs_valid_inline_script_and_cleans_up(tmp_path, monkeypatch):
    rev = _make_review_dir(tmp_path)
    ref_file = tmp_path / "Kfar_Saba.gpkg"
    ref_file.write_bytes(b"fake-gpkg-bytes")

    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        stage_dir = rev / "data" / "media" / "_staging_import" / "kfar_saba_reference"
        spec_path = rev / "data" / "media" / "_staging_import" / "spec_kfar_saba_reference.json"
        assert (stage_dir / "Kfar_Saba.gpkg").is_file()
        captured["spec"] = json.loads(spec_path.read_text(encoding="utf-8"))
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "23 objects imported automatically (use -v 2 for details).\n"
                '{"status": "imported", "project": 8, "task": "ref-uuid-1", '
                '"name": "01 \\u00b7 Reference ortho \\u2014 Kfar_Saba.gpkg"}\n'
            ),
            stderr="",
        )

    monkeypatch.setattr(viewer_publish.subprocess, "run", fake_run)

    res = viewer_publish.ensure_reference_ortho_task(
        "kfar_saba",
        ref_file,
        review_dir=rev,
        site_label="Kfar Saba",
        project_pk=8,
    )
    assert res["status"] == "imported"
    assert res["project"] == 8
    assert res["task"] == "ref-uuid-1"

    # Spec contents
    assert captured["spec"]["site"] == "kfar_saba"
    assert captured["spec"]["site_label"] == "Kfar Saba"
    assert captured["spec"]["project"] == 8
    assert captured["spec"]["name"] == "01 · Reference ortho — Kfar_Saba.gpkg"
    assert captured["spec"]["staged_source"] == "/webodm/app/media/_staging_import/kfar_saba_reference/Kfar_Saba.gpkg"
    assert captured["spec"]["original_source"] == str(ref_file.resolve())

    # Inline script compiles cleanly
    c_idx = captured["cmd"].index("-c")
    inline_code = captured["cmd"][c_idx + 1]
    compile(inline_code, "<reference_ortho_inline>", "exec")

    # Staging artifacts are cleaned up after completion
    assert not (rev / "data" / "media" / "_staging_import" / "kfar_saba_reference").exists()
    assert not (rev / "data" / "media" / "_staging_import" / "spec_kfar_saba_reference.json").exists()


@pytest.mark.parametrize("db_has_existing_ref", [False, True])
def test_ensure_reference_ortho_inline_script_execution(tmp_path, monkeypatch, db_has_existing_ref):
    """Execute the generated Django inline script against stubbed WebODM/Django modules."""
    rev = _make_review_dir(tmp_path)
    media_root = rev / "data" / "media"
    cat = media_root / "review-sites"
    # Pre-existing variant task on the site (no reference yet in JSON)
    (cat / "kfar_saba.json").write_text(
        json.dumps(
            {
                "site": "kfar_saba",
                "label": "Kfar Saba",
                "project": 8,
                "tasks": {
                    "odm_v2_tier2_hardened": {
                        "id": "mesh-task-1",
                        "name": "11 · Tier 2 Hardened (28×4K)",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    ref_file = tmp_path / "Kfar_Saba.gpkg"
    ref_file.write_bytes(b"gpkg-payload")

    created_tasks: list = []
    gdal_calls: list[list[str]] = []
    delayed_pks: list[str] = []

    class FakeProject:
        def __init__(self, pk: int, name: str):
            self.pk = pk
            self.name = name

    proj8 = FakeProject(8, "Kfar Saba")

    class FakeTask:
        def __init__(self, pk: str, project: FakeProject, name: str, **kwargs):
            self.pk = pk
            self.project = project
            self.name = name
            self.auto_processing_node = kwargs.get("auto_processing_node", False)
            self.partial = kwargs.get("partial", True)
            self.import_url = kwargs.get("import_url", "")
            self.status = 20
            self.pending_action = None
            self.last_error = None
            self.saved = False
            self.deleted = False

        def create_task_directories(self):
            (media_root / "project" / str(self.project.pk) / "task" / str(self.pk) / "assets").mkdir(
                parents=True, exist_ok=True
            )

        def assets_path(self, *parts: str) -> str:
            return str(media_root / "project" / str(self.project.pk) / "task" / str(self.pk) / "assets" / Path(*parts))

        def save(self):
            self.saved = True

        def delete(self):
            self.deleted = True

        def refresh_from_db(self):
            self.status = 40

    existing_ref_task = FakeTask("existing-ref-99", proj8, "01 · Reference ortho — Kfar_Saba.gpkg", partial=False)

    class FakeTaskManager:
        def filter(self, **kwargs):
            class _QS:
                def first(self_qs):
                    return existing_ref_task if db_has_existing_ref else None

            return _QS()

        def create(self, **kwargs):
            t = FakeTask("new-ref-42", **kwargs)
            created_tasks.append(t)
            return t

    class FakeProjectManager:
        def get(self, pk):
            assert pk == 8
            return proj8

        def get_or_create(self, name, defaults=None):
            return proj8, False

    FakeProject.objects = FakeProjectManager()
    FakeTask.objects = FakeTaskManager()

    # Build stub modules for Django/WebODM imports inside the inline script
    django_mod = types.ModuleType("django")
    django_conf = types.ModuleType("django.conf")
    django_conf.settings = SimpleNamespace(MEDIA_ROOT=str(media_root))
    django_contrib = types.ModuleType("django.contrib")
    django_contrib_auth = types.ModuleType("django.contrib.auth")
    django_contrib_auth_models = types.ModuleType("django.contrib.auth.models")
    django_contrib_auth_models.User = SimpleNamespace(objects=SimpleNamespace(filter=lambda **kw: SimpleNamespace(first=lambda: None), first=lambda: None))

    app_mod = types.ModuleType("app")
    app_models = types.ModuleType("app.models")
    app_models.Project = FakeProject
    app_models.Task = FakeTask
    app_pending = types.ModuleType("app.pending_actions")
    app_pending.IMPORT = 5
    app_mod.pending_actions = app_pending

    nodeodm_mod = types.ModuleType("nodeodm")
    nodeodm_sc = types.ModuleType("nodeodm.status_codes")
    nodeodm_sc.RUNNING = 20
    nodeodm_sc.COMPLETED = 40
    nodeodm_mod.status_codes = nodeodm_sc

    worker_mod = types.ModuleType("worker")
    worker_tasks = types.ModuleType("worker.tasks")

    def _delay(pk_str: str):
        delayed_pks.append(pk_str)
        for t in created_tasks:
            if str(t.pk) == pk_str:
                t.status = 40

    worker_tasks.process_task = SimpleNamespace(delay=_delay)

    stub_modules = {
        "django": django_mod,
        "django.conf": django_conf,
        "django.contrib": django_contrib,
        "django.contrib.auth": django_contrib_auth,
        "django.contrib.auth.models": django_contrib_auth_models,
        "app": app_mod,
        "app.models": app_models,
        "app.pending_actions": app_pending,
        "nodeodm": nodeodm_mod,
        "nodeodm.status_codes": nodeodm_sc,
        "worker": worker_mod,
        "worker.tasks": worker_tasks,
    }

    import io
    import contextlib

    def fake_docker_run(cmd, **kwargs):
        # Extract inline script and rewrite container path -> host path inside spec for execution
        c_idx = cmd.index("-c")
        inline_code = cmd[c_idx + 1]
        spec_host = media_root / "_staging_import" / "spec_kfar_saba_reference.json"
        spec_data = json.loads(spec_host.read_text(encoding="utf-8"))
        spec_data["staged_source"] = str(
            media_root / "_staging_import" / "kfar_saba_reference" / "Kfar_Saba.gpkg"
        )
        spec_host.write_text(json.dumps(spec_data), encoding="utf-8")

        def fake_gdal_run(gdal_cmd, check=False):
            gdal_calls.append(list(gdal_cmd))
            Path(gdal_cmd[-1]).write_bytes(b"COG-DATA")
            return SimpleNamespace(returncode=0)

        with monkeypatch.context() as mc:
            for mname, mod in stub_modules.items():
                mc.setitem(sys.modules, mname, mod)
            mc.setenv("REVIEW_REF_IMPORT_SPEC", str(spec_host))
            mc.setattr(viewer_publish.subprocess, "run", fake_gdal_run)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(inline_code, "<inline_ref>", "exec"), {})
            return SimpleNamespace(returncode=0, stdout=buf.getvalue(), stderr="")

    monkeypatch.setattr(viewer_publish.subprocess, "run", fake_docker_run)

    res = viewer_publish.ensure_reference_ortho_task(
        "kfar_saba", ref_file, review_dir=rev, site_label="Kfar Saba", project_pk=8
    )

    if db_has_existing_ref:
        assert res["status"] == "already_exists"
        assert res["task"] == "existing-ref-99"
        assert created_tasks == []
        assert gdal_calls == []
        assert delayed_pks == []
    else:
        assert res["status"] == "imported"
        assert res["project"] == 8
        assert res["task"] == "new-ref-42"
        assert res["name"] == "01 · Reference ortho — Kfar_Saba.gpkg"
        assert len(created_tasks) == 1
        t = created_tasks[0]
        assert t.auto_processing_node is False
        assert t.import_url == "file://external"
        assert t.partial is False
        assert t.pending_action == 5
        assert delayed_pks == ["new-ref-42"]
        assert len(gdal_calls) == 1
        assert gdal_calls[0][:6] == ["gdal_translate", "-of", "COG", "-co", "COMPRESS=DEFLATE", "-co"]
        ortho_path = media_root / "project" / "8" / "task" / "new-ref-42" / "assets" / "odm_orthophoto" / "odm_orthophoto.tif"
        assert ortho_path.is_file()
        prov_path = media_root / "project" / "8" / "task" / "new-ref-42" / "assets" / "review-import.json"
        assert json.loads(prov_path.read_text(encoding="utf-8"))["source"] == str(ref_file.resolve())

        # Site manifest & sites.json updated with reference first while preserving existing variant task
        updated_site = json.loads((cat / "kfar_saba.json").read_text(encoding="utf-8"))
        assert list(updated_site["tasks"].keys()) == ["reference", "odm_v2_tier2_hardened"]
        assert updated_site["tasks"]["reference"]["id"] == "new-ref-42"
        assert updated_site["tasks"]["reference"]["name"] == "01 · Reference ortho — Kfar_Saba.gpkg"
        assert updated_site["tasks"]["reference"]["map"] == "/map/project/8/task/new-ref-42/"
        assert updated_site["tasks"]["reference"]["model"] == "/3d/project/8/task/new-ref-42/"
        sites_manifest = json.loads((cat / "sites.json").read_text(encoding="utf-8"))
        assert any(s["site"] == "kfar_saba" and "reference" in s["tasks"] for s in sites_manifest["sites"])


# ---------------------------------------------------------------------------
# 3. publish_workspace_to_review_viewer & runner.py Stage 13 wiring
# ---------------------------------------------------------------------------


def test_publish_viewer_wires_reference_ortho_only_when_provided(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _make_atlases(ws, 24)
    (ws / "odm_input" / "provenance.json").write_text(json.dumps({"mesh_sha256": "sha1"}))
    rev = _make_review_dir(tmp_path)
    ref_file = tmp_path / "Kfar_Saba.gpkg"
    ref_file.write_bytes(b"gpkg")

    calls: list[str] = []

    def fake_run(cmd, **kwargs):
        env_args = " ".join(cmd)
        if "REVIEW_REF_IMPORT_SPEC" in env_args:
            calls.append("reference")
            return SimpleNamespace(returncode=0, stdout='{"status": "imported", "project": 8, "task": "ref-1"}\n', stderr="")
        calls.append("variant")
        return SimpleNamespace(returncode=0, stdout='{"ready": true, "project": 8, "task": "var-1"}\n', stderr="")

    monkeypatch.setattr(viewer_publish.subprocess, "run", fake_run)

    # Without reference_ortho_gpkg -> strictly backward-compatible single call
    res_no_ref = viewer_publish.publish_workspace_to_review_viewer(
        ws, "kfar_saba", review_dir=rev, variant="odm_v2_main", label="11 · Tier 2 + 4K"
    )
    assert calls == ["variant"]
    assert "reference_import" not in res_no_ref
    assert res_no_ref["label"] == "11 · Tier 2 + 24×4K"

    # With reference_ortho_gpkg -> runs variant import then reference COG import
    calls.clear()
    res_with_ref = viewer_publish.publish_workspace_to_review_viewer(
        ws,
        "kfar_saba",
        review_dir=rev,
        variant="odm_v2_main",
        label="11 · Tier 2 + 4K",
        reference_ortho_gpkg=ref_file,
    )
    assert calls == ["variant", "reference"]
    assert res_with_ref["reference_import"]["status"] == "imported"
    assert res_with_ref["reference_import"]["task"] == "ref-1"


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
        return {"status": "completed", "viewer_url": "http://localhost:8000/static/review/index.html"}

    monkeypatch.setattr(viewer_publish, "publish_workspace_to_review_viewer", fake_publish)

    base_argv = [
        "--site", "kfar_saba",
        "--workspace", str(ws),
        "--images-dir", str(tmp_path),
        "--geo-txt", str(tmp_path / "geo.txt"),
        "--cameras-json", str(tmp_path / "cameras.json"),
        "--review-dir", str(tmp_path / "rev"),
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
