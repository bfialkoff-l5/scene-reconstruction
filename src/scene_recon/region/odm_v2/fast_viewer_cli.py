#!/usr/bin/env python3
"""Standalone CLI entrypoint `scene-recon-viewer-pack` for Recon Viewer v2 (`:8080`).

Supports:
  - `scene-recon-viewer-pack workspace --site <id> --workspace <dir> [--variant ...] [--label ...] [--reference-ortho ...]`
  - `scene-recon-viewer-pack catalog [--sites eitan psagot ...] [--all-variants]`
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from . import viewer_publish


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scene-recon-viewer-pack",
        description="Pack ODM v2 workspaces or historical media archives into Recon Viewer v2 streaming cache.",
    )
    ap.add_argument(
        "--cache-dir",
        default=viewer_publish.DEFAULT_FAST_VIEWER_CACHE,
        help=f"Derived streaming cache root (default: {viewer_publish.DEFAULT_FAST_VIEWER_CACHE})",
    )
    ap.add_argument(
        "--tmp-dir",
        default=viewer_publish.DEFAULT_FAST_VIEWER_TMP,
        help=f"Scratch NVMe temp directory (default: {viewer_publish.DEFAULT_FAST_VIEWER_TMP})",
    )
    ap.add_argument(
        "--image",
        default=viewer_publish.DEFAULT_FAST_VIEWER_IMAGE,
        help=f"Fast viewer Docker image (default: {viewer_publish.DEFAULT_FAST_VIEWER_IMAGE})",
    )
    ap.add_argument("--threads", type=int, default=8, help="Parallel worker threads (default: 8)")
    ap.add_argument("--force", action="store_true", help="Force re-encoding even when mesh_sha256 matches")

    sub = ap.add_subparsers(dest="command", required=True)

    p_ws = sub.add_parser("workspace", help="Pack a single ODM v2 workspace into the fast viewer cache")
    p_ws.add_argument("--site", required=True, help="Site slug (e.g. psagot)")
    p_ws.add_argument("--site-label", default=None, help="Human-readable site display name")
    p_ws.add_argument("--workspace", required=True, help="Path to ODM v2 workspace containing odm_input/")
    p_ws.add_argument("--variant", default="odm_v2_main", help="Variant key (default: odm_v2_main)")
    p_ws.add_argument("--label", default="", help="Display label (auto-formats standalone 4K -> N×4K)")
    p_ws.add_argument("--reference-ortho", default=None, help="Optional reference ortho GeoPackage/GeoTIFF")

    p_cat = sub.add_parser("catalog", help="Pack sites from a legacy read-only media archive")
    p_cat.add_argument("--media-dir", default=viewer_publish.DEFAULT_LEGACY_MEDIA_DIR)
    p_cat.add_argument("--sites", nargs="*", default=None, help="Subset of site slugs to pack (default: all)")
    p_cat.add_argument("--all-variants", action="store_true", help="Pack all historical variants, not only latest")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "workspace":
        res = viewer_publish.publish_workspace_to_fast_viewer(
            Path(args.workspace),
            args.site,
            cache_dir=args.cache_dir,
            tmp_dir=args.tmp_dir,
            variant=args.variant,
            label=args.label,
            site_label=args.site_label,
            reference_ortho_gpkg=args.reference_ortho,
            viewer_image=args.image,
            threads=args.threads,
            force=args.force,
        )
        print(json.dumps(res, indent=2))
        return 0

    media_root = Path(args.media_dir).resolve()
    cache_root = Path(args.cache_dir).resolve()
    tmp_root = Path(args.tmp_dir).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    cmd = [
        "docker", "run", "--rm",
        "--entrypoint", "",
        "-v", f"{cache_root}:/cache",
        "-v", f"{tmp_root}:/tmp-work",
        "-v", f"{media_root}:/webodm-media:ro",
        args.image,
        "python3", "/app/packer/pack.py",
        "--cache-dir", "/cache",
        "--tmp-dir", "/tmp-work",
        "--threads", str(max(1, int(args.threads))),
        "catalog",
    ]
    if args.sites:
        cmd += ["--sites", *args.sites]
    if args.all_variants:
        cmd += ["--all-variants"]
    if args.force:
        cmd += ["--force"]

    proc = subprocess.run(cmd)
    return int(proc.returncode)


if __name__ == "__main__":
    sys.exit(main())
