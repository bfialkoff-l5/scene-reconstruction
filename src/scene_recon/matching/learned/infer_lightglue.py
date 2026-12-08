"""Pinned official SuperPoint/LightGlue -> versioned neutral feature/match cache.

Execute directly inside the GPU model environment; dependencies and source are
installed separately. Feature IDs are per-image and remain stable across pairs.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

try:
    from .common import SCHEMA_VERSION, atomic_npz, digest, feature_path, file_hash, pair_path, read_pairs, validate_matches
except ImportError:
    from common import SCHEMA_VERSION, atomic_npz, digest, feature_path, file_hash, pair_path, read_pairs, validate_matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('images', 'pairs', 'cache', 'lightglue-source'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--keypoints', type=int, default=2048)
    parser.add_argument('--resize', type=int, default=1024)
    parser.add_argument('--threshold', type=float, default=0.1)
    parser.add_argument('--stage', choices=['all', 'extract', 'match'], default='all')
    args = parser.parse_args()
    git = ['git', '-c', 'safe.directory=' + str(args.lightglue_source.resolve()), '-C', str(args.lightglue_source)]
    commit = subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip()
    if commit != args.source_commit or subprocess.check_output(git + ['status', '--porcelain'], text=True).strip():
        raise ValueError('LightGlue source must be clean and match requested commit')
    sys.path.insert(0, str(args.lightglue_source))
    import torch
    import kornia
    from lightglue import SuperPoint, LightGlue
    from lightglue.utils import load_image
    torch.set_grad_enabled(False)
    extractor = SuperPoint(max_num_keypoints=args.keypoints).eval().cuda()
    matcher = LightGlue(features='superpoint', filter_threshold=args.threshold).eval().cuda()
    spec = {'schema': SCHEMA_VERSION, 'backend': 'superpoint-lightglue', 'source_commit': commit,
            'extractor_config': vars(extractor.conf), 'matcher_config': vars(matcher.conf),
            'preprocess_config': {**extractor.preprocess_conf, 'resize': args.resize},
            'pixel_convention': 'zero-index-centres-align-corners-false',
            'descriptor_dtype': 'float16-cache-float32-inference',
            'torch': torch.__version__, 'kornia': kornia.__version__,
            'gpu': torch.cuda.get_device_name(0)}
    fingerprint = digest(spec)
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest = args.cache / 'backend.json'
    if manifest.exists() and json.loads(manifest.read_text())['fingerprint'] != fingerprint:
        raise ValueError('Different cache settings: choose a new cache')
    manifest.write_text(json.dumps({**spec, 'fingerprint': fingerprint}, indent=2) + '\n')
    weights = {p.name: {'sha256': file_hash(p), 'bytes': p.stat().st_size}
               for p in sorted((Path(torch.hub.get_dir()) / 'checkpoints').glob('*'))
               if p.name in ('superpoint_v1.pth', 'superpoint_lightglue_v0-1_arxiv.pth')}
    if len(weights) != 2:
        raise ValueError('Expected both official checkpoint files for provenance')
    wp = args.cache / 'weights.json'
    if wp.exists() and json.loads(wp.read_text()) != weights:
        raise ValueError('Model weights changed')
    wp.write_text(json.dumps(weights, indent=2) + '\n')
    pairs = read_pairs(args.pairs)
    names = sorted({n for p in pairs for n in p})
    print(json.dumps({'event': 'model_ready', 'images': len(names), 'pairs': len(pairs), 'fingerprint': fingerprint}), flush=True)
    if args.stage in ('all', 'extract'):
        for index, name in enumerate(names):
            source = args.images / name
            sha = file_hash(source)
            target = feature_path(args.cache, name)
            if target.exists():
                with np.load(target, allow_pickle=False) as old:
                    if str(old['fingerprint']) != fingerprint or str(old['source_hash']) != sha:
                        raise ValueError('Stale feature cache: ' + name)
                continue
            started = time.monotonic()
            # Upstream extract restores resized detections with (k+.5)/scale-.5.
            features = extractor.extract(load_image(source).cuda(), resize=args.resize)
            pixels = features['keypoints'][0].float().cpu().numpy()
            desc = features['descriptors'][0].float().cpu().numpy()
            scores = features['keypoint_scores'][0].float().cpu().numpy()
            with Image.open(source) as im:
                rgb = np.asarray(im.convert('RGB'))
            height, width = rgb.shape[:2]
            np.testing.assert_allclose(features['image_size'][0].cpu().numpy(), [width, height])
            if not np.isfinite(pixels).all() or not np.isfinite(desc).all():
                raise ValueError('Non-finite features: ' + name)
            ij = np.rint(pixels).astype(int)
            colors = rgb[np.clip(ij[:, 1], 0, height - 1), np.clip(ij[:, 0], 0, width - 1)]
            atomic_npz(target, name=name, source_hash=sha, fingerprint=fingerprint,
                       keypoints=pixels, descriptors=desc.astype(np.float16), colors=colors,
                       keypoint_scores=scores, width=width, height=height)
            print(json.dumps({'event': 'extracted', 'index': index + 1, 'name': name, 'features': len(pixels), 'seconds': time.monotonic()-started}), flush=True)
    if args.stage in ('all', 'match'):
        @lru_cache(maxsize=8)
        def load(name):
            with np.load(feature_path(args.cache, name), allow_pickle=False) as z:
                sha = str(z['source_hash'])
                if str(z['fingerprint']) != fingerprint or file_hash(args.images / name) != sha:
                    raise ValueError('Stale feature cache: ' + name)
                data = {'keypoints': torch.from_numpy(z['keypoints'].copy())[None].cuda(),
                        'descriptors': torch.from_numpy(z['descriptors'].astype(np.float32))[None].cuda(),
                        'image_size': torch.tensor([[int(z['width']), int(z['height'])]], dtype=torch.float32, device='cuda')}
                return data, sha
        for index, (a, b) in enumerate(pairs):
            fa, ha = load(a); fb, hb = load(b)
            target = pair_path(args.cache, a, b)
            if target.exists():
                with np.load(target, allow_pickle=False) as old:
                    if str(old['fingerprint']) != fingerprint or str(old['source_hash_a']) != ha or str(old['source_hash_b']) != hb:
                        raise ValueError('Stale pair cache')
                continue
            output = matcher({'image0': fa, 'image1': fb})
            matches = output['matches'][0].cpu().numpy().astype(np.int32)
            scores = output['scores'][0].float().cpu().numpy()
            validate_matches(matches, fa['keypoints'].shape[1], fb['keypoints'].shape[1])
            atomic_npz(target, image_a=a, image_b=b, fingerprint=fingerprint,
                       source_hash_a=ha, source_hash_b=hb, matches=matches, scores=scores)
            if index % 25 == 0 or index + 1 == len(pairs):
                print(json.dumps({'event': 'matched', 'index': index+1, 'total': len(pairs), 'matches': len(matches)}), flush=True)
    print(json.dumps({'event': 'complete', 'fingerprint': fingerprint}), flush=True)


if __name__ == '__main__':
    main()
