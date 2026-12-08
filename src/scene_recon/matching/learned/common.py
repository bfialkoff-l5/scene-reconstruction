"""Versioned, pickle-free interchange contract for learned matching backends."""
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_path(cache, name):
    return Path(cache) / "features" / (hashlib.sha256(name.encode()).hexdigest() + ".npz")


def pair_path(cache, a, b):
    return Path(cache) / "pairs" / (digest([a, b]) + ".npz")


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def read_pairs(path):
    """Whitespace-delimited image names; order is canonical and duplicates removed."""
    pairs = set()
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 2 or fields[0] == fields[1]:
            raise ValueError("Expected two distinct image names: " + line)
        pairs.add(tuple(sorted(fields)))
    return sorted(pairs)


def normalized_to_pixels(keypoints, width, height):
    """align_corners=False normalized grid -> zero-index pixel centres.

    LoMa's public helper omits the half pixel; its detector/descriptor use
    grid_sample(align_corners=False), so normalized 0 is at (size-1)/2.
    """
    return ((np.asarray(keypoints) + 1) * np.array([width, height]) / 2 - 0.5).astype(np.float32)


def opensfm_points(pixels, width, height, observation_sigma_pixels=1.0):
    xy = (np.asarray(pixels) + 0.5 - np.array([width, height]) / 2) / max(width, height)
    # Learned features have no detector scale/orientation. OpenSfM uses this scale
    # as a bundle-adjustment observation standard deviation, so it is explicit.
    points = np.zeros((len(xy), 4), dtype=np.float32)
    points[:, :2] = xy
    if not np.isfinite(observation_sigma_pixels) or observation_sigma_pixels <= 0:
        raise ValueError("Observation sigma must be finite and positive")
    points[:, 2] = observation_sigma_pixels / max(width, height)
    return points


def validate_matches(matches, count_a, count_b):
    matches = np.asarray(matches)
    if matches.ndim != 2 or matches.shape[1] != 2 or not np.issubdtype(matches.dtype, np.integer):
        raise ValueError("Matches must be integer N-by-2 feature indices")
    if matches.size and (matches.min() < 0 or matches[:, 0].max() >= count_a or matches[:, 1].max() >= count_b):
        raise ValueError("Out-of-range feature indices")
    if len(np.unique(matches[:, 0])) != len(matches) or len(np.unique(matches[:, 1])) != len(matches):
        raise ValueError("Pair matches must be one-to-one")
