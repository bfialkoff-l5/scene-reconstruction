"""LoMa inference CLI. Execute this file directly in the model environment.

python infer.py --images IMAGES --pairs pairs.txt --cache CACHE \
    --loma-source /opt/LoMa --source-commit COMMIT [--stage all|extract|match]

The source checkout and its dependencies must already be installed. Instantiating
LoMa downloads upstream weights into TORCH_HOME if they are not already cached.
"""
import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from .common import SCHEMA_VERSION, atomic_npz, digest, feature_path, file_hash, normalized_to_pixels, pair_path, read_pairs
except ImportError:
    from common import SCHEMA_VERSION, atomic_npz, digest, feature_path, file_hash, normalized_to_pixels, pair_path, read_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--loma-source", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--model", choices=["loma-b", "loma-r"], default="loma-b")
    parser.add_argument("--keypoints", type=int, default=2048)
    parser.add_argument("--detector-resize", type=int, default=1024)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--stage", choices=["all", "extract", "match"], default="all")
    parser.add_argument("--limit-pairs", type=int)
    args = parser.parse_args()
    git = ["git", "-c", "safe.directory=" + str(args.loma_source.resolve()), "-C", str(args.loma_source)]
    commit = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if commit != args.source_commit:
        raise ValueError("LoMa source commit differs from requested pin")
    if subprocess.check_output(git + ["status", "--porcelain"], text=True).strip():
        raise ValueError("LoMa source checkout is dirty")
    sys.path.insert(0, str(args.loma_source / "src"))
    import torch
    from loma import LoMa, LoMaB, LoMaR
    from loma.loma import filter_matches
    cfg = (LoMaB if args.model == "loma-b" else LoMaR)(compile=False, num_keypoints=args.keypoints)
    spec = {"schema": SCHEMA_VERSION, "backend": args.model, "source_commit": commit,
            "model_config": dataclasses.asdict(cfg), "detector_resize": args.detector_resize,
            "descriptor_resize": [784, 784], "threshold": args.threshold,
            "pixel_convention": "zero-index-centres-align-corners-false",
            "descriptor_dtype": "float16-cache-float32-inference"}
    fingerprint = digest(spec)
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest = args.cache / "backend.json"
    if manifest.exists() and json.loads(manifest.read_text())["fingerprint"] != fingerprint:
        raise ValueError("Cache belongs to different settings; choose a new cache")
    manifest.write_text(json.dumps({**spec, "fingerprint": fingerprint}, indent=2) + "\n")
    pairs = read_pairs(args.pairs)
    if args.limit_pairs is not None:
        pairs = pairs[:args.limit_pairs]
    names = sorted({name for pair in pairs for name in pair})
    model = LoMa(cfg).eval()
    model._detector.resize = args.detector_resize
    checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    weight_hashes = {path.name: {"sha256": file_hash(path), "bytes": path.stat().st_size}
                     for path in sorted(checkpoints.glob("*")) if path.is_file()}
    weights_manifest = args.cache / "weights.json"
    if weights_manifest.exists() and json.loads(weights_manifest.read_text()) != weight_hashes:
        raise ValueError("Weight cache changed since first inference; choose a new artifact cache")
    weights_manifest.write_text(json.dumps(weight_hashes, indent=2) + "\n")
    print(json.dumps({"event": "model_ready", "images": len(names), "pairs": len(pairs), "device": str(next(model.parameters()).device)}), flush=True)
    if args.stage in ("all", "extract"):
        for index, name in enumerate(names):
            source = args.images / name
            source_hash = file_hash(source)
            path = feature_path(args.cache, name)
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    if str(saved["source_hash"]) != source_hash or str(saved["fingerprint"]) != fingerprint:
                        raise ValueError("Stale feature cache: " + name)
                continue
            start = time.monotonic()
            keypoints, descriptors, height, width = model.detect_and_describe(str(source), args.keypoints)
            norm = keypoints[0].float().cpu().numpy()
            desc = descriptors[0].float().cpu().numpy()
            pixels = normalized_to_pixels(norm, width, height)
            if not np.isfinite(pixels).all() or not np.isfinite(desc).all():
                raise ValueError("Non-finite features: " + name)
            with Image.open(source) as image:
                rgb = np.asarray(image.convert("RGB"))
            ij = np.rint(pixels).astype(int)
            colors = rgb[np.clip(ij[:, 1], 0, height - 1), np.clip(ij[:, 0], 0, width - 1)]
            atomic_npz(path, name=name, source_hash=source_hash, fingerprint=fingerprint,
                       keypoints=pixels, model_keypoints=norm, descriptors=desc.astype(np.float16),
                       colors=colors, width=width, height=height)
            print(json.dumps({"event": "extracted", "index": index + 1, "name": name, "features": len(pixels), "seconds": time.monotonic() - start}), flush=True)
    if args.stage in ("all", "match"):
        # Two-image cache bounds RAM; descriptor files are small compared to model weights.
        from functools import lru_cache
        @lru_cache(maxsize=8)
        def load(name):
            with np.load(feature_path(args.cache, name), allow_pickle=False) as saved:
                if str(saved["fingerprint"]) != fingerprint:
                    raise ValueError("Stale feature cache: " + name)
                if str(saved["source_hash"]) != file_hash(args.images / name):
                    raise ValueError("Source image changed: " + name)
                return (torch.from_numpy(saved["model_keypoints"].copy())[None],
                        torch.from_numpy(saved["descriptors"].astype(np.float32))[None], str(saved["source_hash"]))
        for index, (a, b) in enumerate(pairs):
            path = pair_path(args.cache, a, b)
            ka, da, ha = load(a)
            kb, db, hb = load(b)
            if path.exists():
                with np.load(path, allow_pickle=False) as previous:
                    if str(previous["fingerprint"]) != fingerprint or str(previous["source_hash_a"]) != ha or str(previous["source_hash_b"]) != hb:
                        raise ValueError("Stale pair cache: " + a + " " + b)
                continue
            with torch.inference_mode():
                scores = model(ka, kb, da, db)["scores"]
                m0, _, confidence, _ = filter_matches(scores, args.threshold)
            valid = m0[0] >= 0
            ids = torch.where(valid)[0]
            matches = torch.stack([ids, m0[0][valid]], dim=1).cpu().numpy().astype(np.int32)
            atomic_npz(path, image_a=a, image_b=b, fingerprint=fingerprint,
                       source_hash_a=ha, source_hash_b=hb, matches=matches,
                       scores=confidence[0][valid].float().cpu().numpy())
            if index % 25 == 0 or index + 1 == len(pairs):
                print(json.dumps({"event": "matched", "index": index + 1, "total": len(pairs), "matches": len(matches)}), flush=True)
    print(json.dumps({"event": "complete", "fingerprint": fingerprint}), flush=True)


if __name__ == "__main__":
    main()
