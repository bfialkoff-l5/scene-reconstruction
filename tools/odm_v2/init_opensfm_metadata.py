#!/usr/bin/env python3
"""Thin CLI wrapper. Canonical implementation: scene_recon.region.odm_v2.init_opensfm_metadata."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from scene_recon.region.odm_v2.init_opensfm_metadata import main

if __name__ == "__main__":
    main()
