"""Native Brown-camera -> neutral artifacts -> robust matches -> tracks smoke.

Run inside ODM with no model environment on PYTHONPATH. Synthetic geometry tests
coordinate and feature-ID contracts rather than learned matching quality.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from .common import atomic_npz, feature_path, file_hash, pair_path
except ImportError:
    from common import atomic_npz, feature_path, file_hash, pair_path


def main():
    from opensfm import dataset, pygeometry
    from opensfm.actions import create_tracks
    rng = np.random.default_rng(141)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        images = root / "images"
        images.mkdir()
        cache = root / "cache"
        cache.mkdir()
        camera = pygeometry.Camera.create_brown(.8, 1.001, np.array([.01, -.02]), np.array([-.06, .02, .003, .001, -.0005]))
        camera.id = "brown-test"
        xyz = rng.uniform([-2, -1, 7], [2, 1, 12], (80, 3))
        names = ["a.png", "b.png", "c.png"]
        pairs = [("a.png", "b.png"), ("a.png", "c.png"), ("b.png", "c.png")]
        for name in names:
            Image.new("RGB", (640, 480), color=(120, 140, 150)).save(images / name)
        data = dataset.DataSet(str(root))
        data.save_camera_models({camera.id: camera})
        camera_bytes = (root / "camera_models.json").read_bytes()
        verification_file = root / "verification-cameras.json"
        verification_file.write_bytes(camera_bytes)
        for index, name in enumerate(names):
            data.save_exif(name, {"width": 640, "height": 480, "camera": camera.id})
            projected = camera.project_many(xyz - np.array([index * .6, 0, 0]))
            pixels = projected * 640 + np.array([320, 240]) - .5
            atomic_npz(feature_path(cache, name), name=name, fingerprint="test", source_hash=file_hash(images / name),
                       keypoints=pixels.astype(np.float32), descriptors=rng.standard_normal((80, 256)).astype(np.float16),
                       colors=np.full((80, 3), 128, dtype=np.uint8), width=640, height=480)
        (cache / "backend.json").write_text(json.dumps({"fingerprint": "test"}))
        (root / "pairs.txt").write_text("\n".join(" ".join(pair) for pair in pairs))
        for a, b in pairs:
            indices = np.column_stack([np.arange(80), np.arange(80)]).astype(np.int32)
            # Deliberately corrupt 15 correspondences; RANSAC must reject these.
            indices[-15:, 1] = np.roll(indices[-15:, 1], 3)
            atomic_npz(pair_path(cache, a, b), fingerprint="test", source_hash_a=file_hash(images / a),
                       source_hash_b=file_hash(images / b), matches=indices, scores=np.full(80, .9, dtype=np.float32))
        command = [sys.executable, str(Path(__file__).with_name("export_opensfm.py")),
                   "--dataset", str(root), "--cache", str(cache), "--pairs", str(root / "pairs.txt"),
                   "--workers", "2", "--observation-sigma-pixels", "1",
                   "--verification-camera-models", str(verification_file)]
        subprocess.run(command, check=True)
        # A source change must fail before tracks can silently combine old pixels
        # with new images. Restore exact bytes, not merely visually equal pixels.
        image_bytes = (images / names[0]).read_bytes()
        Image.new("RGB", (640, 480), color=(121, 140, 150)).save(images / names[0])
        stale = subprocess.run(command, capture_output=True, text=True)
        assert stale.returncode != 0 and "Source image differs" in stale.stderr, stale.stderr
        (images / names[0]).write_bytes(image_bytes)
        pair_file = pair_path(cache, *pairs[0])
        with np.load(pair_file, allow_pickle=False) as artifact:
            pair_fields = {name: artifact[name].copy() for name in artifact.files}
        atomic_npz(pair_file, **{**pair_fields, "fingerprint": "changed"})
        stale = subprocess.run(command, capture_output=True, text=True)
        assert stale.returncode != 0 and "Stale pair cache" in stale.stderr, stale.stderr
        atomic_npz(pair_file, **pair_fields)
        subprocess.run([sys.executable, str(Path(__file__).with_name("build_tracks.py")),
                        "--dataset", str(root), "--cache", str(cache), "--pairs", str(root / "pairs.txt")], check=True)
        assert data.load_tracks_manager().num_tracks() >= 60
        assert json.loads((root / "learned-tracks.json").read_text())["uses_reference_poses"] is False
        create_tracks.run_dataset(data)
        tracks = data.load_tracks_manager()
        assert tracks.num_tracks() >= 60, tracks.num_tracks()
        for name in names:
            saved = data.load_features(name)
            assert saved.descriptors.dtype == np.float32
            assert saved.points.shape == (80, 4)
        report = json.loads((root / "learned-matching.json").read_text())
        assert report["verification_camera_models"] == str(verification_file)
        assert (root / "camera_models.json").read_bytes() == camera_bytes
        assert all(60 <= pair["verified"] <= 68 for pair in report["pairs"]), report["pairs"]
        print(json.dumps({"test": "native Brown export/verification/tracks", "tracks": tracks.num_tracks(),
                          "inliers": [pair["verified"] for pair in report["pairs"]]}))


if __name__ == "__main__":
    main()
