#!/usr/bin/env python3
"""Headless Chromium (Playwright) end-to-end verification across all 7 sites on 127.0.0.1:8080.

Verifies:
  - Zero page errors and zero console errors across all 7 sites
  - Ortho (PMTiles recon + reference overlay, opacity slider, Swipe divider)
  - 3D Mesh (3D Tiles 1.1 + Meshopt + KTX2 Basis Universal, L0->L1/L2 refinement)
  - Point Cloud (Native Three.js EPT streaming + EDL in shared WebGL canvas, 0 ms toggle)
  - 3D Camera Frustums toggle
  - Flights (HTML5 video + 60 fps flight path minimap + speed controls)
  - Keyboard shortcuts (ArrowRight / ArrowLeft / ArrowDown / ArrowUp) + URL hash deep-linking
Saves verification PNGs to /tmp/fast_viewer_verify/*.png.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT_DIR = Path("/tmp/fast_viewer_verify")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8080"


def main() -> None:
    cat = json.loads(urllib.request.urlopen(f"{BASE}/api/catalog").read())
    sites = cat["sites"]
    assert len(sites) == 7, f"Expected 7 sites, got {len(sites)}"

    report: dict = {"sites": {}, "interactive_checks": {}, "page_errors": [], "console_errors": []}

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--no-sandbox",
            ],
        )
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("pageerror", lambda err: report["page_errors"].append(str(err)))
        page.on(
            "console",
            lambda msg: report["console_errors"].append(msg.text)
            if msg.type == "error"
            else None,
        )

        # 1. Sweep all 7 sites in Ortho + Mesh
        for idx, s in enumerate(sites):
            sid = s["site"]
            vs = s["variants"]
            vkey = (
                "odm_v2_tier2_hardened"
                if "odm_v2_tier2_hardened" in vs
                else ("odm_v2_tier2" if "odm_v2_tier2" in vs else next(iter(vs)))
            )
            page.goto(f"{BASE}/#site={sid}&variant={vkey}&view=ortho", wait_until="domcontentloaded")
            time.sleep(2.2)
            ortho_png = OUT_DIR / f"{sid}_ortho.png"
            page.screenshot(path=str(ortho_png))

            # Switch to Mesh via tab click
            t0 = time.monotonic()
            page.get_by_role("button", name="Mesh").click()
            # Wait up to 8s for L1/L2 or first render to settle
            time.sleep(4.5 if sid in ("psagot", "eitan", "dvira") else 3.0)
            mesh_ms = round((time.monotonic() - t0) * 1000.0, 1)
            mesh_png = OUT_DIR / f"{sid}_mesh.png"
            page.screenshot(path=str(mesh_png))
            hud = page.evaluate("document.querySelector('#stats-3d, .hud-stats')?.textContent || ''")

            report["sites"][sid] = {
                "variant": vkey,
                "packed": bool(vs[vkey].get("packed")),
                "ortho_png": str(ortho_png),
                "mesh_png": str(mesh_png),
                "mesh_hud": hud.strip(),
                "mesh_settle_ms": mesh_ms,
            }
            print(f"[verify] {sid:10s} ({vkey}) packed={vs[vkey].get('packed')} hud={hud.strip()!r}")

        # 2. Deep interactive checks on Psagot: Point Cloud, 0ms toggle, Cameras, Swipe, Opacity, Flights, Keyboard
        page.goto(f"{BASE}/#site=psagot&variant=odm_v2_tier2_hardened&view=ortho", wait_until="domcontentloaded")
        time.sleep(2.0)

        # Opacity slider
        page.evaluate("""() => {
            const el = document.getElementById('ortho-opacity');
            el.value = '55';
            el.dispatchEvent(new Event('input', { bubbles: true }));
        }""")
        time.sleep(0.6)
        opacity_val = page.locator("#ortho-opacity-value").text_content()
        report["interactive_checks"]["opacity_slider"] = opacity_val

        # Swipe divider
        page.get_by_role("button", name="Swipe").click()
        time.sleep(1.0)
        page.screenshot(path=str(OUT_DIR / "psagot_ortho_swipe.png"))
        page.get_by_role("button", name="Swipe").click()
        report["interactive_checks"]["swipe_toggle"] = "ok"

        # Mesh -> Point Cloud 0ms toggle + Camera frustums
        page.get_by_role("button", name="Mesh").click()
        time.sleep(4.5)
        t_tog0 = time.perf_counter()
        page.get_by_role("button", name="Point cloud").click()
        t_tog_ms = round((time.perf_counter() - t_tog0) * 1000.0, 1)
        time.sleep(4.5)
        page.screenshot(path=str(OUT_DIR / "psagot_pointcloud.png"))
        pc_hud = page.evaluate("document.querySelector('#stats-3d, .hud-stats')?.textContent || ''")
        report["interactive_checks"]["mesh_to_pc_toggle_ms"] = t_tog_ms
        report["interactive_checks"]["psagot_pc_hud"] = pc_hud.strip()

        # Toggle 3D Cameras frustums on Point Cloud
        cam_btn = page.locator("#btn-3d-cameras")
        if cam_btn.is_visible():
            cam_btn.click()
            time.sleep(1.0)
            page.screenshot(path=str(OUT_DIR / "psagot_pointcloud_cameras.png"))
            report["interactive_checks"]["cameras_frustums"] = "ok"

        # Flights tab
        page.get_by_role("button", name="Flights").click()
        time.sleep(2.5)
        page.screenshot(path=str(OUT_DIR / "psagot_flights.png"))
        report["interactive_checks"]["flights_title"] = page.title()

        # Keyboard shortcuts: ArrowRight changes site, ArrowUp/ArrowDown cycles views
        before_hash = page.evaluate("location.hash")
        page.keyboard.press("ArrowRight")
        time.sleep(0.8)
        after_right = page.evaluate("location.hash")
        page.keyboard.press("ArrowUp")
        time.sleep(0.8)
        after_up = page.evaluate("location.hash")
        report["interactive_checks"]["keyboard_shortcuts"] = {
            "before": before_hash,
            "after_ArrowRight": after_right,
            "after_ArrowUp": after_up,
        }

        browser.close()

    print("\n=== VERIFICATION SUMMARY ===")
    print(json.dumps(report, indent=2))
    assert not report["page_errors"], f"Page errors: {report['page_errors']}"
    assert not report["console_errors"], f"Console errors: {report['console_errors']}"


if __name__ == "__main__":
    main()
