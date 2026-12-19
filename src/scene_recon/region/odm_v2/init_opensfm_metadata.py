#!/usr/bin/env python3
"""
Initialize OpenSfM metadata (image_list.txt, exif/*.exif, camera_models*.json,
reference_lla.json, config.yaml) from ODM's `dataset` stage outputs.

Runs inside `opendronemap/odm:3.6.1-gpu`. Never injects rotation priors and explicitly sets
`bundle_use_rotation_prior: false` in `opensfm/config.yaml`.
"""
import argparse
import json
import os
import shutil

import yaml
from opendm import camera as odm_camera
from opendm.osfm import OSFMContext


def load_coords_and_proj(odm_input_dir: str):
    georef_dir = os.path.join(odm_input_dir, "odm_georeferencing")
    coords_path = os.path.join(georef_dir, "coords.txt")
    proj_path = os.path.join(georef_dir, "proj.txt")

    with open(coords_path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    e0, n0 = [float(x) for x in lines[1].split()[:2]]

    with open(proj_path, "r") as f:
        proj4 = f.read().strip()

    return e0, n0, proj4


def build_camera_models_with_priors(cameras_dict: dict) -> dict:
    out = {}
    for cid, c in cameras_dict.items():
        d = dict(c)
        for k in ["focal_x", "focal_y", "focal", "c_x", "c_y", "k1", "k2", "k3", "p1", "p2"]:
            if k in d:
                d[f"{k}_prior"] = d[k]
        out[cid] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odm-input", default="/datasets/odm_input")
    ap.add_argument("--vlad-file", default="/datasets/sift_vlad_64.npz")
    ap.add_argument("--gps-accuracy", type=float, default=3.5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--local-bundle-radius", type=int, default=3)
    ap.add_argument("--feature-process-size", type=int, default=0, help="0 = auto max(width, height)")
    ap.add_argument("--undistort-max-size", type=int, default=0, help="0 = auto max(width, height)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    odm_input = os.path.abspath(args.odm_input)
    osfm_dir = os.path.join(odm_input, "opensfm")
    images_dir = os.path.join(odm_input, "images")
    images_json_path = os.path.join(odm_input, "images.json")
    cameras_json_path = os.path.join(odm_input, "cameras.json")

    os.makedirs(osfm_dir, exist_ok=True)
    exif_dir = os.path.join(osfm_dir, "exif")
    if args.overwrite and os.path.exists(exif_dir):
        shutil.rmtree(exif_dir)
    os.makedirs(exif_dir, exist_ok=True)

    with open(images_json_path, "r") as f:
        photos = json.load(f)
    with open(cameras_json_path, "r") as f:
        cameras_raw = json.load(f)

    # Sort photos deterministically by filename so matching_order_neighbors links sequential flight frames
    photos.sort(key=lambda p: p["filename"])

    # Determine primary camera id and dimensions
    cam_id = next(iter(cameras_raw.keys()))
    cam_cfg = cameras_raw[cam_id]
    max_dim = max(int(cam_cfg["width"]), int(cam_cfg["height"]))
    feat_size = args.feature_process_size if args.feature_process_size > 0 else max_dim
    undist_size = args.undistort_max_size if args.undistort_max_size > 0 else max_dim

    # 1. Write opensfm/image_list.txt
    image_list_path = os.path.join(osfm_dir, "image_list.txt")
    with open(image_list_path, "w") as f:
        for p in photos:
            f.write(os.path.join(images_dir, p["filename"]) + "\n")

    # 2. Write opensfm/exif/*.exif (explicitly NO rotation priors / opk_angles)
    for p in photos:
        w = int(p.get("width") or cam_cfg["width"])
        h = int(p.get("height") or cam_cfg["height"])
        proj_type = p.get("camera_projection") or cam_cfg.get("projection_type", "brown")
        focal_ratio = float(p.get("focal_ratio") or 0.85)
        exif_doc = {
            "make": p.get("camera_make") or "",
            "model": p.get("camera_model") or "",
            "width": w,
            "height": h,
            "projection_type": proj_type,
            "focal_ratio": focal_ratio,
            "orientation": int(p.get("orientation") or 1),
            "capture_time": 0.0,
            "camera": cam_id,
        }
        if p.get("latitude") is not None and p.get("longitude") is not None:
            gps = {
                "latitude": float(p["latitude"]),
                "longitude": float(p["longitude"]),
                "dop": float(args.gps_accuracy),
            }
            if p.get("altitude") is not None:
                gps["altitude"] = float(p["altitude"])
            exif_doc["gps"] = gps

        with open(os.path.join(exif_dir, f"{p['filename']}.exif"), "w") as f:
            json.dump(exif_doc, f, indent=4)

    # 3. Write camera_models.json & camera_models_overrides.json
    cam_models = build_camera_models_with_priors(cameras_raw)
    for fname in ["camera_models.json", "camera_models_overrides.json"]:
        with open(os.path.join(osfm_dir, fname), "w") as f:
            json.dump(cam_models, f, indent=2)

    # 4. Write reference_lla.json using ODM's exact helper
    e0, n0, proj4 = load_coords_and_proj(odm_input)
    octx = OSFMContext(osfm_dir)
    octx.write_reference_lla(e0, n0, proj4)

    # 5. Write verified region-odm-v2 opensfm/config.yaml
    cfg = {
        "align_method": "auto",
        "align_orientation_prior": "vertical",
        "bundle_outlier_filtering_type": "AUTO",
        "bundle_use_gps": True,
        "bundle_use_rotation_prior": False,
        "feature_min_frames": 12000,
        "feature_process_size": int(feat_size),
        "feature_root": True,
        "feature_type": "SIFT",
        "flann_algorithm": "KDTREE",
        "local_bundle_radius": int(args.local_bundle_radius),
        "matcher_type": "FLANN",
        "matching_gps_distance": 0,
        "matching_gps_neighbors": 80,
        "matching_graph_rounds": 0,
        "matching_order_neighbors": 20,
        "matching_vlad_gps_distance": 350,
        "matching_vlad_gps_neighbors": 0,
        "matching_vlad_neighbors": 64,
        "optimize_camera_parameters": False,
        "processes": int(args.threads),
        "reconstruction_algorithm": "incremental",
        "retriangulation_ratio": 1.25,
        "sift_peak_threshold": 0.035,
        "triangulation_min_ray_angle": 1.0,
        "triangulation_type": "ROBUST",
        "undistorted_image_format": "tif",
        "undistorted_image_max_size": int(undist_size),
        "use_altitude_tag": True,
        "use_exif_size": False,
        "vlad_file": args.vlad_file,
    }
    config_path = os.path.join(osfm_dir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=True)

    # Verify rotation_priors.json is absent
    rp_path = os.path.join(odm_input, "rotation_priors.json")
    if os.path.exists(rp_path):
        os.remove(rp_path)

    print(
        f"Initialized OpenSfM metadata in {osfm_dir}: {len(photos)} photos, "
        f"cam='{cam_id}' ({cam_cfg['width']}x{cam_cfg['height']}), "
        f"UTM offset=({e0}, {n0}), proj='{proj4}', dop={args.gps_accuracy}, "
        f"bundle_use_rotation_prior=False, local_bundle_radius={args.local_bundle_radius}"
    )


if __name__ == "__main__":
    main()
