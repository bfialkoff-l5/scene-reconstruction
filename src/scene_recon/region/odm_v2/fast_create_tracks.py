#!/usr/bin/env python3
"""
Strictly lossless accelerated replacement for `opensfm create_tracks`.

Eliminates three pure-implementation bottlenecks in OpenSfM's `tracking.py`:
  1. Serial disk I/O in `load_features` and `load_matches` -> parallel `ThreadPoolExecutor`
     with O(1) `images_set` membership (replacing O(N) `if im2 in images:` list scans).
  2. Python tuple-keyed `UnionFind` hashing millions of `(image_name, feat_id)` pairs ->
     flat `int32` C++ Union-Find with path compression + union-by-rank and O(1) stamp-based
     duplicate-image rejection (`_good_track`).
  3. Zero changes to track semantics: produces the exact same equivalence classes and
     exact same `_good_track(len >= min_length and distinct images)` filter as OpenSfM.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from timeit import default_timer as timer
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_UF_CPP_SRC = r"""
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

inline int32_t uf_find(std::vector<int32_t>& parent, int32_t x) {
    int32_t root = x;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[x] != root) {
        int32_t nxt = parent[x];
        parent[x] = root;
        x = nxt;
    }
    return root;
}

inline void uf_union(std::vector<int32_t>& parent, std::vector<uint8_t>& rank, int32_t a, int32_t b) {
    int32_t ra = uf_find(parent, a);
    int32_t rb = uf_find(parent, b);
    if (ra == rb) return;
    if (rank[ra] < rank[rb]) {
        parent[ra] = rb;
    } else if (rank[ra] > rank[rb]) {
        parent[rb] = ra;
    } else {
        parent[rb] = ra;
        rank[ra]++;
    }
}

}  // namespace

extern "C" {

// Computes exact good tracks from flat edge lists.
// Output buffers must have capacity >= total_nodes (or call with out_track_ids == nullptr to query counts?
// Even simpler: max total good-track observations <= num_touched_nodes <= total_nodes).
int64_t build_good_tracks_cpp(
    int32_t num_images,
    const int32_t* image_offsets,  // (num_images + 1,) total_nodes = image_offsets[num_images]
    int64_t num_edges,
    const int32_t* edge_u,         // (num_edges,) global node ids
    const int32_t* edge_v,         // (num_edges,) global node ids
    int32_t min_length,
    int32_t* out_track_id,         // capacity >= total_nodes
    int32_t* out_img_idx,          // capacity >= total_nodes
    int32_t* out_feat_id,          // capacity >= total_nodes
    int32_t* out_num_tracks        // scalar output
) {
    const int32_t total_nodes = image_offsets[num_images];
    if (total_nodes <= 0 || num_edges <= 0) {
        *out_num_tracks = 0;
        return 0;
    }

    std::vector<int32_t> parent(total_nodes);
    std::vector<uint8_t> rank(total_nodes, 0);
    std::vector<uint8_t> touched(total_nodes, 0);
    for (int32_t i = 0; i < total_nodes; ++i) {
        parent[i] = i;
    }

    for (int64_t e = 0; e < num_edges; ++e) {
        const int32_t u = edge_u[e];
        const int32_t v = edge_v[e];
        if (u < 0 || u >= total_nodes || v < 0 || v >= total_nodes) continue;
        touched[u] = 1;
        touched[v] = 1;
        uf_union(parent, rank, u, v);
    }

    // Count component sizes for touched nodes
    std::vector<int32_t> comp_count(total_nodes, 0);
    int32_t num_touched = 0;
    for (int32_t i = 0; i < total_nodes; ++i) {
        if (!touched[i]) continue;
        const int32_t r = uf_find(parent, i);
        comp_count[r]++;
        num_touched++;
    }

    // Build CSR offsets for components with size >= min_length
    std::vector<int32_t> root_to_cid(total_nodes, -1);
    std::vector<int32_t> comp_offsets;
    comp_offsets.reserve(num_touched / std::max(2, min_length) + 1);
    comp_offsets.push_back(0);
    int32_t num_cand_comps = 0;
    for (int32_t i = 0; i < total_nodes; ++i) {
        if (comp_count[i] >= min_length) {
            root_to_cid[i] = num_cand_comps++;
            comp_offsets.push_back(comp_offsets.back() + comp_count[i]);
        }
    }

    const int32_t total_cand_obs = comp_offsets.back();
    std::vector<int32_t> comp_nodes(total_cand_obs);
    std::vector<int32_t> write_pos(comp_offsets.begin(), comp_offsets.begin() + num_cand_comps);

    // Map each node to its (img_idx, feat_id) while scattering into CSR buckets
    std::vector<int32_t> comp_imgs(total_cand_obs);
    std::vector<int32_t> comp_feats(total_cand_obs);
    for (int32_t im = 0; im < num_images; ++im) {
        const int32_t lo = image_offsets[im];
        const int32_t hi = image_offsets[im + 1];
        for (int32_t node = lo; node < hi; ++node) {
            if (!touched[node]) continue;
            const int32_t r = parent[node];  // already compressed by uf_find above
            const int32_t cid = root_to_cid[r];
            if (cid < 0) continue;
            const int32_t pos = write_pos[cid]++;
            comp_imgs[pos] = im;
            comp_feats[pos] = node - lo;
        }
    }

    // Filter out components with duplicate images (exact `_good_track` check)
    std::vector<int32_t> seen_stamp(num_images, -1);
    int32_t good_tid = 0;
    int64_t out_n = 0;
    for (int32_t cid = 0; cid < num_cand_comps; ++cid) {
        const int32_t lo = comp_offsets[cid];
        const int32_t hi = comp_offsets[cid + 1];
        bool ok = true;
        for (int32_t p = lo; p < hi; ++p) {
            const int32_t im = comp_imgs[p];
            if (seen_stamp[im] == cid) {
                ok = false;
                break;
            }
            seen_stamp[im] = cid;
        }
        if (!ok) continue;
        for (int32_t p = lo; p < hi; ++p) {
            out_track_id[out_n] = good_tid;
            out_img_idx[out_n] = comp_imgs[p];
            out_feat_id[out_n] = comp_feats[p];
            out_n++;
        }
        good_tid++;
    }

    *out_num_tracks = good_tid;
    return out_n;
}

}  // extern "C"
"""

_UF_LIB_CACHE: Optional[ctypes.CDLL] = None


def _uf_so_path(cache_dir: Optional[str] = None) -> str:
    h = hashlib.sha256(_UF_CPP_SRC.encode("utf-8")).hexdigest()[:16]
    d = cache_dir or os.environ.get("TMPDIR", "/tmp")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"odm_v2_fast_tracks_uf_{h}.so")


def prebuild_so(cache_dir: Optional[str] = None) -> Optional[str]:
    """Compile the C++17 Union-Find shared library into `cache_dir` (or `$TMPDIR`) if not cached.

    Allows host-side precompilation into `<workspace>/.tmp` so compiler-less containers
    such as stock `opendronemap/odm:3.6.1-gpu` can load the cached `.so` directly.
    """
    so_path = _uf_so_path(cache_dir)
    if os.path.exists(so_path):
        return so_path

    cxx = shutil.which("g++") or shutil.which("c++")
    if not cxx:
        return None

    target_dir = os.path.dirname(so_path)
    fd_src, src_path = tempfile.mkstemp(prefix="fast_uf_", suffix=".cpp", dir=target_dir)
    tmp_so = f"{so_path}.{os.getpid()}.tmp"
    try:
        with os.fdopen(fd_src, "w", encoding="utf-8") as f:
            f.write(_UF_CPP_SRC)
        res = subprocess.run(
            [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", src_path, "-o", tmp_so],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile fast_create_tracks C++ UF:\n{res.stderr}")
        os.replace(tmp_so, so_path)
    finally:
        for p in (src_path, tmp_so):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
    return so_path


def _get_uf_lib() -> Optional[ctypes.CDLL]:
    global _UF_LIB_CACHE
    if _UF_LIB_CACHE is not None:
        return _UF_LIB_CACHE

    so_path = prebuild_so()
    if not so_path or not os.path.exists(so_path):
        return None

    try:
        lib = ctypes.CDLL(so_path)
    except OSError:
        return None
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    lib.build_good_tracks_cpp.argtypes = [
        ctypes.c_int32, c_i32p, ctypes.c_int64, c_i32p, c_i32p, ctypes.c_int32,
        c_i32p, c_i32p, c_i32p, c_i32p,
    ]
    lib.build_good_tracks_cpp.restype = ctypes.c_int64
    _UF_LIB_CACHE = lib
    return lib


def build_good_tracks_from_matches(
    images: List[str],
    num_features_per_image: List[int],
    matches: Dict[Tuple[str, str], np.ndarray],
    min_length: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute exact good tracks `(track_ids, img_indices, feat_ids, num_tracks)` via flat C++ UF.

    Mathematically identical to OpenSfM `tracking.create_tracks_manager` UnionFind + `_good_track`.
    """
    im_to_idx = {im: i for i, im in enumerate(images)}
    offsets = np.zeros(len(images) + 1, dtype=np.int32)
    for i, nf in enumerate(num_features_per_image):
        offsets[i + 1] = offsets[i] + int(nf)
    total_nodes = int(offsets[-1])

    # Flatten all match edges into global node IDs
    u_chunks = []
    v_chunks = []
    for (im1, im2), pair_m in matches.items():
        if len(pair_m) == 0:
            continue
        i1 = im_to_idx.get(im1)
        i2 = im_to_idx.get(im2)
        if i1 is None or i2 is None:
            continue
        arr = np.asarray(pair_m, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        u_chunks.append(arr[:, 0] + offsets[i1])
        v_chunks.append(arr[:, 1] + offsets[i2])

    if not u_chunks or total_nodes == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty, 0

    edge_u = np.ascontiguousarray(np.concatenate(u_chunks), dtype=np.int32)
    edge_v = np.ascontiguousarray(np.concatenate(v_chunks), dtype=np.int32)

    lib = _get_uf_lib()
    if lib is not None:
        out_tid = np.empty(total_nodes, dtype=np.int32)
        out_im = np.empty(total_nodes, dtype=np.int32)
        out_fid = np.empty(total_nodes, dtype=np.int32)
        out_nt = ctypes.c_int32(0)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        n_obs = int(
            lib.build_good_tracks_cpp(
                ctypes.c_int32(len(images)),
                offsets.ctypes.data_as(c_i32p),
                ctypes.c_int64(len(edge_u)),
                edge_u.ctypes.data_as(c_i32p),
                edge_v.ctypes.data_as(c_i32p),
                ctypes.c_int32(min_length),
                out_tid.ctypes.data_as(c_i32p),
                out_im.ctypes.data_as(c_i32p),
                out_fid.ctypes.data_as(c_i32p),
                ctypes.byref(out_nt),
            )
        )
        return out_tid[:n_obs], out_im[:n_obs], out_fid[:n_obs], int(out_nt.value)

    # Pure-Python fallback (exact same algorithm)
    parent = list(range(total_nodes))
    touched = set()

    def find(x: int) -> int:
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            nxt = parent[x]
            parent[x] = r
            x = nxt
        return r

    for u, v in zip(edge_u.tolist(), edge_v.tolist()):
        touched.add(u)
        touched.add(v)
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru

    groups: Dict[int, List[int]] = {}
    for node in touched:
        groups.setdefault(find(node), []).append(node)

    out_tid_l: List[int] = []
    out_im_l: List[int] = []
    out_fid_l: List[int] = []
    good_tid = 0
    for nodes in groups.values():
        if len(nodes) < min_length:
            continue
        im_ids = [int(np.searchsorted(offsets, nd, side="right")) - 1 for nd in nodes]
        if len(im_ids) != len(set(im_ids)):
            continue
        for nd, im_idx in zip(nodes, im_ids):
            out_tid_l.append(good_tid)
            out_im_l.append(im_idx)
            out_fid_l.append(nd - int(offsets[im_idx]))
        good_tid += 1

    return (
        np.array(out_tid_l, dtype=np.int32),
        np.array(out_im_l, dtype=np.int32),
        np.array(out_fid_l, dtype=np.int32),
        good_tid,
    )


def run_fast_create_tracks(opensfm_dir: str, threads: int = 16) -> Dict[str, float]:
    from opensfm import dataset, io, pymap
    from opensfm.actions import create_tracks as osfm_create_tracks

    t0 = timer()
    data = dataset.DataSet(opensfm_dir)
    images = list(data.images())
    images_set = set(images)
    n_workers = max(1, min(threads, len(images)))

    # 1. Parallel load_features
    def _load_feat(im: str):
        fd = data.load_features(im)
        if not fd:
            return im, None, None, None, None
        pts = fd.points[:, :3]
        cols = fd.colors
        seg = fd.semantic.segmentation if fd.semantic else None
        inst = fd.semantic.instances if (fd.semantic and fd.semantic.has_instances()) else None
        return im, pts, cols, seg, inst

    features: Dict[str, np.ndarray] = {}
    colors: Dict[str, np.ndarray] = {}
    segmentations: Dict[str, np.ndarray] = {}
    instances: Dict[str, np.ndarray] = {}

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for im, pts, cols, seg, inst in pool.map(_load_feat, images):
            if pts is None:
                continue
            features[im] = pts
            colors[im] = cols
            if seg is not None:
                segmentations[im] = seg
            if inst is not None:
                instances[im] = inst

    t_feat = timer()

    # 2. Parallel load_matches (with O(1) images_set membership)
    def _load_m(im1: str):
        try:
            m = data.load_matches(im1)
        except IOError:
            return []
        return [(im1, im2, arr) for im2, arr in m.items() if im2 in images_set and len(arr) > 0]

    matches: Dict[Tuple[str, str], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for items in pool.map(_load_m, images):
            for im1, im2, arr in items:
                matches[(im1, im2)] = arr

    t_match = timer()

    # 3. Flat C++ Union-Find + good track filtering
    valid_images = [im for im in images if im in features]
    n_feats = [len(features[im]) for im in valid_images]
    min_length = int(data.config["min_track_length"])

    tids, im_idxs, fids, num_tracks = build_good_tracks_from_matches(
        valid_images, n_feats, matches, min_length
    )

    # Populate native OpenSfM TracksManager (exact same observations & binary tracks.csv)
    NO_VALUE = pymap.Observation.NO_SEMANTIC_VALUE
    tracks_manager = pymap.TracksManager()
    feat_list = [features[im] for im in valid_images]
    col_list = [colors[im] for im in valid_images]
    seg_list = [segmentations.get(im) for im in valid_images]
    inst_list = [instances.get(im) for im in valid_images]

    tid_strs = [str(i) for i in range(num_tracks)]
    for tid, im_i, fid in zip(tids.tolist(), im_idxs.tolist(), fids.tolist()):
        pts = feat_list[im_i]
        cols = col_list[im_i]
        x, y, s = pts[fid]
        r, g, b = cols[fid]
        seg_arr = seg_list[im_i]
        inst_arr = inst_list[im_i]
        seg_v = int(seg_arr[fid]) if seg_arr is not None else NO_VALUE
        inst_v = int(inst_arr[fid]) if inst_arr is not None else NO_VALUE
        obs = pymap.Observation(
            float(x), float(y), float(s), int(r), int(g), int(b), int(fid), seg_v, inst_v
        )
        tracks_manager.add_observation(valid_images[im_i], tid_strs[tid], obs)

    t_tracks = timer()
    data.save_tracks_manager(tracks_manager)
    osfm_create_tracks.write_report(
        data,
        tracks_manager,
        t_feat - t0,
        t_match - t_feat,
        t_tracks - t_match,
    )
    t_end = timer()
    logger.info(
        "fast_create_tracks done in %.2fs (load_feat=%.2fs, load_match=%.2fs, "
        "build_tm=%.2fs, save=%.2fs) | shots=%d, tracks=%d, obs=%d",
        t_end - t0,
        t_feat - t0,
        t_match - t_feat,
        t_tracks - t_match,
        t_end - t_tracks,
        tracks_manager.num_shots(),
        tracks_manager.num_tracks(),
        len(tids),
    )
    return {
        "load_features": t_feat - t0,
        "load_matches": t_match - t_feat,
        "compute_tracks": t_tracks - t_match,
        "save_and_report": t_end - t_tracks,
        "total": t_end - t0,
        "num_tracks": num_tracks,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(description="Lossless accelerated OpenSfM create_tracks")
    ap.add_argument("--opensfm-dir", required=True)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    run_fast_create_tracks(args.opensfm_dir, threads=args.threads)


if __name__ == "__main__":
    main()
