"""Cold multi-flight indexing, reduced quality scoring and distance backbones.

Metadata footprints are retrieval estimates, never measured surface support.
Everything is keyed by flight, stream and frame; caches live inside the run.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import cv2
import numpy as np

from .consolidation import consolidate, enforce_cruise_budget
from .schema import atomic_json

SCORING_VERSION = 'region-reduced-quality-v2-adaptive'

# Unified adaptive visual-tracking backbone constants
ADAPTIVE_ORB_FEATURES = 1000
ADAPTIVE_LOWE_RATIO = 0.80
ADAPTIVE_FMAT_RANSAC_PX = 2.0
ADAPTIVE_MIN_INLIERS = 65
ADAPTIVE_MIN_GRID_4X3 = 5
ADAPTIVE_CONSOL_MIN_INLIERS = 120
ADAPTIVE_CONSOL_MIN_GRID_4X3 = 7
ADAPTIVE_MAX_DTHETA_DEG = 8.0
ADAPTIVE_DEFAULT_MAX_IMAGES = 2400

def digest_file(path: Path) -> str:
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def frame_name(flight: str, stream: str, frame: int) -> str:
    if frame<0 or any(c in flight+stream for c in '/\\\0') or not flight or not stream:
        raise ValueError('Frame identity requires nonempty path-safe flight/stream and nonnegative frame')
    return f'{flight}__{stream}__{frame:06d}.png'

def camera_rotations(roll, pitch, yaw):
    """Vectorized exact repository CameraPose convention: camera right/down/forward."""
    roll,pitch,yaw=np.broadcast_arrays(np.asarray(roll,float),np.asarray(pitch,float),np.asarray(yaw,float))
    n=np.pi/2+pitch;f=np.column_stack((np.sin(yaw)*np.sin(n),np.cos(yaw)*np.sin(n),-np.cos(n)));f/=np.linalg.norm(f,axis=1)[:,None]
    right=np.cross(f,[0.,0.,1.]);bad=np.linalg.norm(right,axis=1)<1e-8
    right[bad]=np.cross(f[bad],np.column_stack((np.sin(yaw[bad]),np.cos(yaw[bad]),np.zeros(sum(bad)))))
    right/=np.linalg.norm(right,axis=1)[:,None];down=np.cross(f,right);down/=np.linalg.norm(down,axis=1)[:,None]
    c,s=np.cos(roll)[:,None],np.sin(roll)[:,None]
    return np.stack((c*right+s*down,-s*right+c*down,f),axis=2)

def inspect_inputs(mission: dict) -> list[dict]:
    root=Path(mission['raw_root']);out=[];identities=set();shared=None
    for flight in sorted(mission['flight_ids']):
        folder=root/flight
        pairs=[(p,folder/'_derived_v2'/f'gt_{p.stem}.csv') for p in sorted(folder.glob('*.mp4'))]
        pairs=[(p,c) for p,c in pairs if c.is_file()]
        if not pairs:raise ValueError(f'No video with matching _derived_v2/gt_<stream>.csv: {folder}')
        matrix=list(csv.reader((folder/'intrinsicK.csv').open()));K=np.array([[float(x) for x in r[:3]] for r in matrix[:3]]);D=np.array([float(x) for x in matrix[3][:5]])
        for video,poses in pairs:
            cap=cv2.VideoCapture(str(video))
            if not cap.isOpened():raise ValueError(f'Cannot open video {video}')
            width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));fps=float(cap.get(cv2.CAP_PROP_FPS));frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
            if min(width,height,frames)<=0 or not np.isfinite(fps) or fps<=0:raise ValueError(f'Invalid video dimensions/timing {video}')
            model=(width,height,*K.ravel(),*D)
            if shared is None:shared=model
            elif not np.allclose(model,shared,rtol=0,atol=1e-9):raise ValueError('Shared physical camera requested but source modes/calibrations conflict')
            with poses.open() as f:raw=list(csv.DictReader(f))
            needed=['FrameNumber','easting','northing','altamsl','roll_rad','pitch_rad','yaw_rad']
            if not raw or any(k not in raw[0] for k in needed):raise ValueError(f'Missing required frame/pose columns {poses}')
            raw.sort(key=lambda r:int(r['FrameNumber']));numbers=np.array([int(r['FrameNumber']) for r in raw])
            if len(set(numbers))!=len(numbers) or numbers.min()<0 or numbers.max()>=frames:raise ValueError(f'Duplicate/out-of-video CSV frames {poses}')
            if (flight,video.stem) in identities:raise ValueError('Duplicate flight/stream input identity')
            identities.add((flight,video.stem));values=np.array([[float(r[k]) for k in needed[1:]] for r in raw])
            if not np.isfinite(values).all():raise ValueError(f'Nonfinite telemetry {poses}')
            zones=sorted({r.get('utm_zone','') for r in raw})
            out.append(dict(flight=flight,stream=video.stem,video_path=str(video),csv_path=str(poses),intrinsics_path=str(folder/'intrinsicK.csv'),width=width,height=height,fps=fps,video_frames=frames,csv_frames=len(numbers),utm_zones=zones,camera=dict(K=K.tolist(),D=D.tolist(),width=width,height=height),frame_numbers=numbers,values=values,telemetry_time=np.array([float(r.get('TimeUS',0))/1e6 for r in raw])))
    zones={z for r in out for z in r['utm_zones'] if z}
    if len(zones)>1:raise ValueError(f'Conflicting projected telemetry zones: {zones}')
    return out

def score_pixels(image: np.ndarray) -> tuple[int,float,float]:
    height,width=image.shape[:2]
    if max(width,height)>640:image=cv2.resize(image,(round(width*640/max(width,height)),round(height*640/max(width,height))),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);count=len(cv2.ORB_create(nfeatures=500).detect(gray,None));sharp=float(cv2.Laplacian(gray,cv2.CV_32F).var());exposure=float(np.mean((gray>5)&(gray<250)))
    return count,sharp,exposure

def _quality(flight: dict, target: np.ndarray, folder: Path) -> np.ndarray:
    signature=hashlib.sha256(json.dumps(dict(version=SCORING_VERSION,video=flight['video_sha256'],frames=target.tolist(),resize=640,orb=500,opencv=cv2.__version__),sort_keys=True).encode()).hexdigest();path=folder/f"{flight['flight']}__{flight['stream']}-quality.npz"
    if path.exists():
        f=np.load(path)
        if str(f['signature'])==signature:return f['quality']
        raise ValueError(f'Quality cache dependency mismatch; start a new run: {path}')
    wanted={int(n):i for i,n in enumerate(target)};result=np.full((len(target),3),np.nan);cap=cv2.VideoCapture(flight['video_path'])
    if not cap.isOpened():raise ValueError('Cannot decode input video')
    start=int(target.min()) if len(target) else 0
    if start and not cap.set(cv2.CAP_PROP_POS_FRAMES,start):start=0
    try:
        for frame in range(start,int(target.max())+1):
            if not cap.grab():raise RuntimeError(f'Video ended before frame {frame}: {flight["video_path"]}')
            if frame in wanted:
                ok,im=cap.retrieve()
                if not ok:raise RuntimeError(f'Failed frame decode {frame}')
                result[wanted[frame]]=score_pixels(im)
    finally:cap.release()
    if not np.isfinite(result).all():raise RuntimeError('Incomplete quality cache')
    temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,signature=signature,frames=target,quality=result);temp.replace(path);return result

def quality_value(raw: np.ndarray) -> np.ndarray:
    """Common absolute scales, never independent flight-wise min/max ranks."""
    return .5*np.minimum(raw[:,0]/500,1)+.35*np.minimum(np.log1p(raw[:,1])/np.log1p(2000),1)+.15*raw[:,2]

def _terrain_reference(mission, flights):
    raw=float(np.median([np.percentile(f['values'][:,2],5) for f in flights]));path=mission.get('terrain_retrieval_only');report=dict(raw_takeoff_numeric_height=raw,datum='Unverified absolute height; no datum shift applied',use='retrieval only; never fitting geometry')
    if path:
        import rasterio
        with rasterio.open(path) as ds:
            if str(ds.crs)!=mission['projected_crs']:raise ValueError(f'Terrain/mission CRS conflict: {ds.crs}')
            samples=np.concatenate([f['values'][::max(1,len(f['values'])//100),:2] for f in flights]);heights=np.array([float(v[0]) for v in ds.sample(samples)]);valid=np.isfinite(heights)
            if ds.nodata is not None:valid&=heights!=ds.nodata
            if not valid.any():raise ValueError('Configured retrieval terrain has no valid values near mission')
            value=float(np.median(heights[valid]));report.update(terrain_height_median=value,terrain_numeric_minus_takeoff_m=value-raw)
        # Keep both numeric conventions when absolute compatibility is unresolved.
        return raw,np.unique([raw,value]),report
    report['terrain']='not configured; broad takeoff-height retrieval planes'
    return raw,np.array([raw]),report

def approximate_footprints(centers, rotations, camera, heights, maximum_angle=70., margin_fraction=.06):
    """Bounded 3x3 raw-ray plane intersections across uncertain heights."""
    K,D=np.array(camera['K']),np.array(camera['D']);w,h=camera['width'],camera['height'];margin=margin_fraction*max(w,h);pixels=np.array([[x,y] for y in np.linspace(margin,h-1-margin,3) for x in np.linspace(margin,w-1-margin,3)],float);r=cv2.undistortPointsIter(pixels[:,None],K,D,None,None,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-10))[:,0];rays=np.column_stack([r,np.ones(len(r))]);rays/=np.linalg.norm(rays,axis=1)[:,None];directions=np.einsum('nij,sj->nsi',rotations,rays);down=-directions[:,:,2];good=down>=np.cos(np.radians(maximum_angle));hits=[]
    for z in heights:
        distance=(centers[:,2,None]-z)/np.where(down>1e-8,down,np.nan);valid=good&(distance>0);xy=centers[:,None,:2]+distance[:,:,None]*directions[:,:,:2];hits.append(np.where(valid[:,:,None],xy,np.nan))
    hits=np.concatenate(hits,axis=1);polygons=[];bounds=np.full((len(centers),4),np.nan)
    for i,points in enumerate(hits):
        finite=points[np.isfinite(points).all(1)]
        if len(finite)<3:polygons.append([]);continue
        hull=cv2.convexHull(finite.astype(np.float32))[:,0];polygons.append(hull.tolist());bounds[i]=[*hull.min(0),*hull.max(0)]
    return bounds,polygons

def distance_backbone(centers, eligible, quality, frame_numbers, fps, spacing=4.):
    """No culling by cell saturation: every eligible flight keeps its own baseline."""
    candidates=np.flatnonzero(eligible);chosen=[];cursor=0;radius=max(1,round(.1*fps))
    while cursor<len(candidates):
        anchor=int(candidates[cursor])
        if chosen and np.linalg.norm(centers[anchor,:2]-centers[chosen[-1],:2])<spacing:cursor+=1;continue
        near=candidates[np.abs(frame_numbers[candidates]-frame_numbers[anchor])<=radius]
        near=near[np.linalg.norm(centers[near,:2]-centers[anchor,:2],axis=1)<=max(1.5,spacing*.4)]
        if chosen:near=near[np.linalg.norm(centers[near,:2]-centers[chosen[-1],:2],axis=1)>=spacing]
        near=near[near>=anchor]
        best=int(max(near,key=lambda i:(quality[i],-abs(int(frame_numbers[i])-int(frame_numbers[anchor]))))) if len(near) else anchor
        chosen.append(best);cursor=int(np.searchsorted(candidates,best,side='right'))
    return chosen


def agl_spacing_bounds(agl_m: float) -> tuple[float, float]:
    """AGL-scaled physical spacing bounds [d_min, d_max] in meters."""
    h = max(20.0, float(agl_m))
    d_min = max(1.8, 0.025 * h)
    d_max = min(6.5, 0.085 * h)
    if d_max < d_min:
        d_max = d_min
    return d_min, d_max


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """3D angular change (degrees) between two 3x3 rotation matrices."""
    tr = float(np.trace(np.asarray(R_a, dtype=np.float64).T @ np.asarray(R_b, dtype=np.float64)))
    cos_a = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
    return float(math.degrees(math.acos(cos_a)))


def build_selection_roi_mask(width: int, height: int) -> np.ndarray:
    """Binary uint8 ROI mask excluding TL/TR propeller corners (390x345 @ 1080p) + top 20% horizon."""
    mask = np.full((int(height), int(width)), 255, dtype=np.uint8)
    top_cut = int(round(0.20 * height))
    if top_cut > 0:
        mask[:top_cut, :] = 0
    prop_w = int(round((390.0 / 1920.0) * width))
    prop_h = int(round((345.0 / 1080.0) * height))
    if prop_w > 0 and prop_h > 0:
        mask[:prop_h, :prop_w] = 0
        mask[:prop_h, max(0, width - prop_w):] = 0
    return mask


def extract_orb_640(
    image: np.ndarray,
    *,
    roi_mask: np.ndarray | None = None,
    nfeatures: int = ADAPTIVE_ORB_FEATURES,
) -> tuple[np.ndarray, np.ndarray | None, int, int]:
    """Resize to max_side=640 and extract deterministic ORB keypoints (N,2 float32) & descriptors."""
    h, w = image.shape[:2]
    if max(w, h) > 640:
        scale = 640.0 / float(max(w, h))
        nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        nw, nh = w, h
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if roi_mask is None:
        roi_mask = build_selection_roi_mask(nw, nh)
    elif roi_mask.shape != (nh, nw):
        roi_mask = cv2.resize(roi_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    orb = cv2.ORB_create(nfeatures=int(nfeatures))
    kps, des = orb.detectAndCompute(gray, roi_mask)
    if not kps or des is None or len(kps) == 0:
        return np.empty((0, 2), dtype=np.float32), None, nw, nh
    pts = np.array([kp.pt for kp in kps], dtype=np.float32)
    return pts, des, nw, nh


def match_orb_fmat_pair(
    pts1: np.ndarray,
    des1: np.ndarray | None,
    pts2: np.ndarray,
    des2: np.ndarray | None,
    width: int,
    height: int,
    *,
    lowe_ratio: float = ADAPTIVE_LOWE_RATIO,
    ransac_px: float = ADAPTIVE_FMAT_RANSAC_PX,
) -> tuple[int, int]:
    """Deterministic ORB(1000) + Lowe(0.80) + FMat(2.0px) match -> (n_inliers, grid_4x3_occupied)."""
    if des1 is None or des2 is None or len(pts1) < 8 or len(pts2) < 8:
        return 0, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(des1, des2, k=2)
    good_q = []
    good_t = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < float(lowe_ratio) * n.distance:
            good_q.append(m.queryIdx)
            good_t.append(m.trainIdx)
    if len(good_q) < 10:
        return 0, 0
    p1 = np.ascontiguousarray(pts1[np.asarray(good_q, dtype=np.int32)], dtype=np.float32)
    p2 = np.ascontiguousarray(pts2[np.asarray(good_t, dtype=np.int32)], dtype=np.float32)
    cv2.setRNGSeed(0)
    try:
        F, inliers = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, float(ransac_px), 0.99)
    except cv2.error:
        return 0, 0
    if F is None or inliers is None:
        return 0, 0
    mask = inliers.ravel().astype(bool)
    n_inl = int(np.count_nonzero(mask))
    if n_inl == 0:
        return 0, 0
    in_pts = p2[mask]
    gx = np.clip((in_pts[:, 0] * (4.0 / max(1.0, float(width)))).astype(np.int32), 0, 3)
    gy = np.clip((in_pts[:, 1] * (3.0 / max(1.0, float(height)))).astype(np.int32), 0, 2)
    grid_occ = int(len(set(zip(gx.tolist(), gy.tolist()))))
    return n_inl, grid_occ


def adaptive_visual_backbone_from_features(
    centers: np.ndarray,
    rotations: np.ndarray,
    eligible: np.ndarray,
    quality: np.ndarray,
    frame_numbers: np.ndarray,
    ground_z: np.ndarray | float,
    orb_features: dict[int, tuple[np.ndarray, np.ndarray | None]],
    width: int,
    height: int,
    *,
    min_inliers: int = ADAPTIVE_MIN_INLIERS,
    min_grid: int = ADAPTIVE_MIN_GRID_4X3,
    max_dtheta_deg: float = ADAPTIVE_MAX_DTHETA_DEG,
    use_visual: bool = True,
) -> tuple[list[int], list[dict]]:
    """Online closed-loop adaptive backbone with lookahead hysteresis (`prev_safe`).

    Returns `(selected_indices, meta_list)` where each metadata dict carries:
    `role` (`tracking_bridge` | `turn_bridge` | `cruise`), `d_min_m`, `d_max_m`,
    `orb_inliers_prev`, `orb_grid_prev`.
    """
    candidates = np.flatnonzero(eligible)
    if len(candidates) == 0:
        return [], []
    if np.ndim(ground_z) == 0:
        gz_arr = np.full(len(centers), float(ground_z), dtype=np.float64)
    else:
        gz_arr = np.asarray(ground_z, dtype=np.float64)

    def _bounds(idx: int) -> tuple[float, float]:
        return agl_spacing_bounds(float(centers[idx, 2]) - float(gz_arr[idx]))

    anchor = int(candidates[0])
    d_min0, d_max0 = _bounds(anchor)
    chosen = [anchor]
    metas: list[dict] = [
        dict(role="cruise", d_min_m=round(d_min0, 3), d_max_m=round(d_max0, 3),
             orb_inliers_prev=None, orb_grid_prev=None)
    ]

    pos = 0
    n_cands = len(candidates)
    while pos < n_cands - 1:
        a = chosen[-1]
        d_min, d_max = _bounds(a)
        a_feat = orb_features.get(a)
        prev_safe: int | None = None
        prev_safe_stats: tuple[int, int] | None = None
        emitted: int | None = None
        emitted_role = "cruise"
        emitted_stats: tuple[int, int] | None = None

        scan = pos + 1
        while scan < n_cands:
            c = int(candidates[scan])
            ds = float(np.linalg.norm(centers[c, :2] - centers[a, :2]))
            dtheta = rotation_angle_deg(rotations[a], rotations[c])

            if ds < d_min and dtheta < max_dtheta_deg:
                scan += 1
                continue

            if use_visual and a_feat is not None and c in orb_features:
                c_feat = orb_features[c]
                n_inl, grid_occ = match_orb_fmat_pair(
                    a_feat[0], a_feat[1], c_feat[0], c_feat[1], width, height
                )
                healthy = (n_inl >= int(min_inliers)) and (grid_occ >= int(min_grid))
            else:
                n_inl, grid_occ = int(min_inliers), int(min_grid)
                healthy = True

            if dtheta >= max_dtheta_deg:
                if prev_safe is not None and not healthy:
                    emitted, emitted_role, emitted_stats = prev_safe, "turn_bridge", prev_safe_stats
                else:
                    emitted, emitted_role, emitted_stats = c, "turn_bridge", (n_inl, grid_occ)
                break

            if not healthy:
                if prev_safe is not None:
                    emitted, emitted_role, emitted_stats = prev_safe, "tracking_bridge", prev_safe_stats
                else:
                    emitted, emitted_role, emitted_stats = c, "tracking_bridge", (n_inl, grid_occ)
                break

            if ds >= d_max:
                emitted, emitted_role, emitted_stats = c, "cruise", (n_inl, grid_occ)
                break

            prev_safe = c
            prev_safe_stats = (n_inl, grid_occ)
            scan += 1

        if emitted is None:
            if prev_safe is not None and prev_safe != a:
                emitted, emitted_role, emitted_stats = prev_safe, "cruise", prev_safe_stats
            else:
                break

        d_min_e, d_max_e = _bounds(emitted)
        chosen.append(emitted)
        metas.append(
            dict(
                role=emitted_role,
                d_min_m=round(d_min_e, 3),
                d_max_m=round(d_max_e, 3),
                orb_inliers_prev=emitted_stats[0] if emitted_stats is not None else None,
                orb_grid_prev=emitted_stats[1] if emitted_stats is not None else None,
            )
        )
        pos = int(np.searchsorted(candidates, emitted))

    return chosen, metas


def _extract_flight_orb_candidates(
    flight: dict,
    cand_indices: np.ndarray,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray | None]], int, int]:
    """Single sequential decode over candidate indices returning 640px ORB features."""
    if len(cand_indices) == 0:
        return {}, 640, 360
    wanted = {int(flight["frame_numbers"][i]): int(i) for i in cand_indices}
    cap = cv2.VideoCapture(flight["video_path"])
    if not cap.isOpened():
        raise ValueError(f"Cannot decode input video for adaptive selection: {flight['video_path']}")
    start = min(wanted)
    stop = max(wanted)
    if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
        start = 0
    feats: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    nw, nh = 640, 360
    roi_mask = None
    try:
        for frame in range(start, stop + 1):
            if not cap.grab():
                raise RuntimeError(f"Video ended before frame {frame}: {flight['video_path']}")
            idx = wanted.get(frame)
            if idx is None:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise RuntimeError(f"Failed frame decode {frame}")
            if roi_mask is None:
                h0, w0 = im.shape[:2]
                if max(w0, h0) > 640:
                    sc = 640.0 / float(max(w0, h0))
                    nw, nh = max(16, int(round(w0 * sc))), max(16, int(round(h0 * sc)))
                else:
                    nw, nh = w0, h0
                roi_mask = build_selection_roi_mask(nw, nh)
            pts, des, nw, nh = extract_orb_640(im, roi_mask=roi_mask)
            feats[idx] = (pts, des)
    finally:
        cap.release()
    return feats, nw, nh

def explicit_pairs(rows: list[dict], mission: dict) -> list[list[str]]:
    """Temporal continuity plus pooled per-flight footprint ties, never global frame rank."""
    if len({r['name'] for r in rows})!=len(rows):raise ValueError('Nonunique region image identities')
    centers=np.array([r.get('retrieval_center_utm',r['center_utm']) for r in rows]);boxes=np.array([r.get('footprint_bounds_utm',[np.nan]*4) for r in rows],dtype=float);quality=np.array([r.get('quality',{}).get('score',0) for r in rows]);pairs=set();groups={}
    for i,r in enumerate(rows):groups.setdefault((r['flight'],r['stream']),[]).append(i)
    def add(i,j):
        if i!=j:pairs.add(tuple(sorted((rows[i]['name'],rows[j]['name']))))
    for group in groups.values():
        ordered=sorted(group,key=lambda i:rows[i]['frame'])
        for k,i in enumerate(ordered):
            for j in ordered[max(0,k-4):k+5]:add(i,j)
    for i,row in enumerate(rows):
        distance=np.linalg.norm(centers[:,:2]-centers[i,:2],axis=1)
        # Metadata uncertainty broadens footprint retrieval; no hard heading exclusion.
        overlap=np.maximum(0,np.minimum(boxes[:,2:],boxes[i,2:])-np.maximum(boxes[:,:2],boxes[i,:2]));overlap=np.prod(overlap,axis=1);score=distance-20*np.log1p(np.nan_to_num(overlap)/100)-10*quality
        for key,group in groups.items():
            rank=sorted(group,key=lambda j:(score[j],rows[j]['name']))
            for j in rank[:(8 if key!=(row['flight'],row['stream']) else 32)]:add(i,j)
            if not np.isfinite(boxes[i]).all():continue
            # Ground-distributed ties prevent one GPS-neighbor cluster hiding another pass.
            samples=np.array([[x,y] for x in np.linspace(boxes[i,0],boxes[i,2],3) for y in np.linspace(boxes[i,1],boxes[i,3],3)])
            for target in samples:
                group_indices=np.asarray(group,dtype=int);gb=boxes[group_indices];eligible=group_indices[np.isfinite(gb).all(1)&(gb[:,:2]-30<=target).all(1)&(gb[:,2:]+30>=target).all(1)]
                if key==(row['flight'],row['stream']):
                    eligible=np.array([j for j in eligible if abs(float(rows[j].get('timestamp',rows[j]['frame']/60))-float(row.get('timestamp',row['frame']/60)))>3.],dtype=int)
                if len(eligible):
                    costs=np.linalg.norm((boxes[eligible,:2]+boxes[eligible,2:])/2-target,axis=1)+.05*distance[eligible]-quality[eligible];add(i,int(eligible[np.argmin(costs)]))
    return [list(p) for p in sorted(pairs)]

def extract_records(rows: list[dict], images: Path) -> None:
    images.mkdir(parents=True,exist_ok=True);groups={}
    for row in rows:
        row['image_path']=str(images/row['name'])
        if not Path(row['image_path']).exists():groups.setdefault(row['video_path'],[]).append(row)
    for video,wanted in groups.items():
        byframe={r['frame']:r for r in wanted};cap=cv2.VideoCapture(video);start=min(byframe)
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES,start):start=0
        try:
            for frame in range(start,max(byframe)+1):
                if not cap.grab():raise RuntimeError(f'Cannot extract frame {frame} from {video}')
                if frame not in byframe:continue
                ok,im=cap.retrieve();row=byframe[frame]
                if not ok or im.shape[:2]!=(row['camera']['height'],row['camera']['width']):raise RuntimeError('Frame decode/calibration dimension mismatch')
                target=Path(row['image_path']);temp=target.with_name(target.stem+'.tmp.png')
                if not cv2.imwrite(str(temp),im):raise RuntimeError(f'Failed to write {temp}')
                temp.replace(target)
        finally:cap.release()
    for row in rows:row['image_sha256']=digest_file(Path(row['image_path']))

def _smoke_scope(flights, candidates, limit):
    """Derive a small overlapping raw two-flight slice, without saved frame IDs."""
    entries=[(fi,int(i)) for fi,ix in enumerate(candidates) for i in ix]
    if len(entries)<2:raise ValueError('No qualified raw smoke candidates')
    if len(flights)==1:
        f=flights[0];center=int(candidates[0][len(candidates[0])//2])
        p=f['values'][:,:2];arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        halfspan=max(8,(limit-2)*4/2)
        return {0:np.abs(arc-arc[center])<=halfspan}, dict(flights=[f['flight']],
            center_frames=[int(f['frame_numbers'][center])],
            scope='Automatic raw single-stream spatial window; explicit smoke-only scope')
    best=None;bestscore=-np.inf
    # Coarse fixed source sampling keeps this metadata-only and bounded.
    coarse=entries[::max(1,len(entries)//1000)]
    for fi,i in coarse:
        f=flights[fi];box=f['bounds'][i]
        if not np.isfinite(box).all():continue
        center=(box[:2]+box[2:])/2
        for fj in range(fi+1,len(flights)):
            g=flights[fj];ix=candidates[fj]
            if not len(ix):continue
            boxes=g['bounds'][ix];interior=(boxes[:,:2]<=center).all(1)&(boxes[:,2:]>=center).all(1)
            if not interior.any():continue
            possible=ix[interior];j=int(min(possible,key=lambda n:np.linalg.norm((g['bounds'][n,:2]+g['bounds'][n,2:])/2-center)))
            a=np.r_[center,f['ground']]-f['values'][i,:3];b=np.r_[center,g['ground']]-g['values'][j,:3];angle=np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1)));score=min(angle,20)-.3*abs(angle-15)-.01*np.linalg.norm(f['values'][i,:2]-g['values'][j,:2])
            if score>bestscore:bestscore=score;best=(fi,i,fj,j,float(angle))
    if best is None:raise ValueError('No predicted overlapping pair from distinct raw flights for smoke')
    scopes={};halfspan=max(8,(limit/2-2)*4/2)
    for fi,center in [(best[0],best[1]),(best[2],best[3])]:
        p=flights[fi]['values'][:,:2];arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];scopes[fi]=(np.abs(arc-arc[center])<=halfspan)
    return scopes,dict(flights=[flights[best[0]]['flight'],flights[best[2]]['flight']],center_frames=[int(flights[best[0]]['frame_numbers'][best[1]]),int(flights[best[2]]['frame_numbers'][best[3]])],predicted_pair_angle_deg=best[4],scope='Automatic raw spatial windows around two-flight overlap; explicit smoke-only scope')

def prepare_selection(run: Path, mission: dict) -> dict:
    run=Path(run);folder=run/'selection';folder.mkdir(parents=True,exist_ok=True);flights=inspect_inputs(mission);ground,ground_alternatives,terrain_report=_terrain_reference(mission,flights);params=mission['selection'];planes=np.unique(np.concatenate([g+np.array(params['initial_nominal_ground_height_bracket_m']) for g in ground_alternatives]));coarse=[]
    for f in flights:
        f['video_sha256']=digest_file(Path(f['video_path']));f['csv_sha256']=digest_file(Path(f['csv_path']));f['intrinsics_sha256']=digest_file(Path(f['intrinsics_path']));v=f['values'];f['R']=camera_rotations(v[:,3],v[:,4],v[:,5]);f['ground']=ground;f['angles']=np.degrees(np.arccos(np.clip(-f['R'][:,2,2],-1,1)));f['ground_eligible']=(v[:,2]>ground+15)&(f['angles']<=85);step=max(1,round(f['fps']*params['candidate_time_step_s']));ix=np.arange(0,len(v),step);bounds,polys=approximate_footprints(v[ix,:3],f['R'][ix],f['camera'],planes,params['direct_view_max_off_vertical_deg'],params['direct_view_interior_margin_fraction']);f['bounds']=np.full((len(v),4),np.nan);f['bounds'][ix]=bounds;f['polygons']={int(i):p for i,p in zip(ix,polys)};coarse.append(ix[f['ground_eligible'][ix]&(f['angles'][ix]<=params['direct_view_max_off_vertical_deg'])&np.isfinite(bounds).all(1)])
    smoke=mission.get('execution',{}).get('smoke',False);limit=mission.get('execution',{}).get('max_initial_images');scope,smoke_report=(_smoke_scope(flights,coarse,int(limit or 30)) if smoke else ({i:np.ones(len(f['values']),bool) for i,f in enumerate(flights)},None))
    for fi,f in enumerate(flights):f['scope']=scope.get(fi,np.zeros(len(f['values']),bool))
    # AOI denominator freezes all coarse eligible raw footprints before quality/backbone selection.
    polygons=[]
    for fi,f in enumerate(flights):
        for i in coarse[fi]:
            if f['scope'][i]:polygons.append(f['polygons'][int(i)])
    if not polygons:raise ValueError('No non-grazing raw candidate footprints define the AOI')
    points=np.concatenate([np.array(p) for p in polygons]);bounds=np.r_[points.min(0),points.max(0)];grid=float(params['coverage_grid_m']);origin=np.floor(bounds[:2]/grid)*grid;shape=np.ceil((bounds[2:]-origin)/grid).astype(int)
    if np.prod(shape)>20_000_000:raise ValueError(f'AOI grid exceeds supported in-memory cell budget: {shape.tolist()}; explicit resource replan required')
    mask=np.zeros((int(shape[1]),int(shape[0])),np.uint8)
    for poly in polygons:cv2.fillPoly(mask,[np.floor((np.array(poly)-origin)/grid).astype(np.int32)],1)
    world=dict(origin_utm=[float(round((bounds[0]+bounds[2])/2)),float(round((bounds[1]+bounds[3])/2)),0.],crs=mission['projected_crs'],height_convention='RawCSValtamslnumeric/unverified; noapplieddatumshift',terrain_retrieval=terrain_report)
    aoi=dict(bounds_utm=bounds.tolist(),grid_origin_utm=origin.tolist(),grid_m=grid,grid_shape=shape.tolist(),qualified_potential_cells=int(mask.sum()),policy='Frozenunionallscopedcoarse non-grazing retrieval polygons before selection; uncertain height bracket, not measured coverage',smoke_scope=smoke_report);(run/'aoi.json').write_text(json.dumps(aoi,indent=2));np.savez_compressed(folder/'aoi-grid.npz',mask=mask,origin_utm=origin,grid_m=grid);(run/'world.json').write_text(json.dumps(world,indent=2))
    cv2.setNumThreads(1)
    def score(fi):
        f=flights[fi];ix=np.flatnonzero(f['scope']);raw=np.full((len(f['values']),3),np.nan)
        if len(ix):raw[ix]=_quality(f,f['frame_numbers'][ix],folder)
        return raw
    with ThreadPoolExecutor(max_workers=min(len(flights),max(1,mission.get('execution',{}).get('threads',4)//2))) as pool:qualities=list(pool.map(score,range(len(flights))))
    rows=[];inventory=[];index_paths=[]
    orb_by_name: dict[str, tuple[np.ndarray, np.ndarray | None, int, int]] = {}
    for fi,(f,raw) in enumerate(zip(flights,qualities)):
        q=np.full(len(raw),-np.inf);valid=np.isfinite(raw).all(1);q[valid]=quality_value(raw[valid]);eligible=f['ground_eligible']&f['scope']&valid
        use_visual = max(int(f['width']), int(f['height'])) >= 320
        step = max(1, round(f['fps'] * params.get('candidate_time_step_s', 0.1)))
        # Subsample eligible frames to candidate_time_step_s (keep first/last eligible too)
        elig_all = np.flatnonzero(eligible)
        if len(elig_all) > 0:
            sub_mask = np.zeros(len(eligible), dtype=bool)
            sub_mask[elig_all[::step]] = True
            sub_mask[elig_all[-1]] = True
            elig_sub = eligible & sub_mask
        else:
            elig_sub = eligible
        cand_ix = np.flatnonzero(elig_sub)
        if use_visual and len(cand_ix) > 0:
            orb_feats, nw_orb, nh_orb = _extract_flight_orb_candidates(f, cand_ix)
        else:
            orb_feats, nw_orb, nh_orb = {}, int(f['width']), int(f['height'])
        selected, sel_metas = adaptive_visual_backbone_from_features(
            f['values'][:, :3],
            f['R'],
            elig_sub,
            q,
            f['frame_numbers'],
            f['ground'],
            orb_feats,
            nw_orb,
            nh_orb,
            use_visual=use_visual,
        )
        indexfile=folder/f"{f['flight']}__{f['stream']}-index.npz";np.savez_compressed(indexfile,frame_numbers=f['frame_numbers'],values=f['values'],rotations_cam_to_utm=f['R'],quality_raw=raw,quality_score=q,scope=f['scope'],ground_eligible=f['ground_eligible'],coarse_bounds=f['bounds'],off_vertical_deg=f['angles']);index_paths.append(str(indexfile))
        # Detailed retrieval footprints only for retained backbone candidates.
        sb,sp=approximate_footprints(f['values'][selected,:3],f['R'][selected],f['camera'],planes,params['direct_view_max_off_vertical_deg'],params['direct_view_interior_margin_fraction'])
        for k,(i,smeta) in enumerate(zip(selected,sel_metas)):
            number=int(f['frame_numbers'][i]);nm=frame_name(f['flight'],f['stream'],number);direct=f['angles'][i]<=params['direct_view_max_off_vertical_deg'] and np.isfinite(sb[k]).all()
            if use_visual and i in orb_feats:
                orb_by_name[nm] = (orb_feats[i][0], orb_feats[i][1], nw_orb, nh_orb)
            rows.append(dict(name=nm,flight=f['flight'],stream=f['stream'],frame=number,video_path=f['video_path'],image_path=str(run/'images'/nm),center_utm=f['values'][i,:3].tolist(),rotation_prior=cv2.Rodrigues(f['R'][i].T)[0].ravel().tolist(),timestamp=number/f['fps'],telemetry_timestamp=float(f['telemetry_time'][i]),camera=f['camera'],source_video_sha256=f['video_sha256'],quality=dict(feature_count=int(raw[i,0]),sharpness=float(raw[i,1]),exposure_fraction=float(raw[i,2]),score=float(q[i]),reduced_max_side=640),selection_role='backbone_direct' if direct else 'backbone_context',role=smeta['role'],d_min_m=smeta['d_min_m'],d_max_m=smeta['d_max_m'],orb_inliers_prev=smeta['orb_inliers_prev'],orb_grid_prev=smeta['orb_grid_prev'],off_vertical_deg=float(f['angles'][i]),footprint_bounds_utm=sb[k].tolist() if np.isfinite(sb[k]).all() else [None]*4,footprint_utm=sp[k]))
        role_counts = {r_k: sum(1 for m in sel_metas if m['role'] == r_k) for r_k in ('cruise', 'tracking_bridge', 'turn_bridge')}
        inventory.append({k:v for k,v in f.items() if k not in ['frame_numbers','values','telemetry_time','R','angles','ground_eligible','bounds','polygons','scope'] }|dict(index_path=str(indexfile),quality_scored_frames=int(valid.sum()),ground_eligible_frames=int(sum(eligible)),initial_selected=len(selected),role_counts=role_counts))
    if len({r['name'] for r in rows})!=len(rows):raise ValueError('Flight/stream/frame names collide; input IDs must be disambiguated')
    if smoke and limit is not None and len(rows)>limit:raise ValueError(f'Automatic smoke source scope still gives {len(rows)} backbone images > declared{limit}; narrow explicit smoke source scope rather than discard backbone')
    if not rows:raise ValueError('No eligible per-flight backbone images remain after ground/scope trimming')
    proposals=sorted(rows,key=lambda r:r['name'])

    def _verify_consol_pair(row_a: dict, row_b: dict) -> bool:
        fa = orb_by_name.get(row_a['name'])
        fb = orb_by_name.get(row_b['name'])
        if fa is None or fb is None:
            return True
        n_inl, grid_occ = match_orb_fmat_pair(fa[0], fa[1], fb[0], fb[1], fa[2], fa[3])
        return (n_inl >= ADAPTIVE_CONSOL_MIN_INLIERS) and (grid_occ >= ADAPTIVE_CONSOL_MIN_GRID_4X3)

    verify_fn = _verify_consol_pair if orb_by_name else None
    rows,consolidation=consolidate(proposals,aoi,planes,params,verify_pair_fn=verify_fn)
    max_images=int(mission.get('execution',{}).get('max_images', ADAPTIVE_DEFAULT_MAX_IMAGES))
    if not smoke and len(rows) > max_images:
        rows, budget_report = enforce_cruise_budget(rows, max_images=max_images, verify_pair_fn=verify_fn)
        consolidation['cruise_budget_guard'] = budget_report
        consolidation['selected_count'] = len(rows)
        consolidation['removed_count'] = len(proposals) - len(rows)
    atomic_json(folder/'backbone-candidates.json',proposals)
    atomic_json(folder/'consolidation.json',consolidation)
    selected_counts={}
    for row in rows:
        key=(row['flight'],row['stream']);selected_counts[key]=selected_counts.get(key,0)+1
    for entry in inventory:
        entry['backbone_candidates']=entry['initial_selected']
        entry['initial_selected']=selected_counts.get((entry['flight'],entry['stream']),0)
    pairs=explicit_pairs(rows,mission)
    max_pairs=mission['execution'].get('max_pairs',200000)
    if not smoke and (len(rows)>max_images or len(pairs)>max_pairs):raise ValueError(f'Full scene {len(rows)} images/{len(pairs)} pairs exceeds declared {max_images} images/{max_pairs} pairs; explicit resource replan required, no backbone was trimmed')
    estimate_gb=(mission['execution']['estimated_fixed_storage_gib']*(1<<30)+len(rows)*mission['execution']['estimated_storage_mib_per_image']*(1<<20))/1e9 if mission.get('schema')=='region-odm-v1' else 40+len(rows)*.12+len(pairs)*.00005;free_gb=shutil.disk_usage(run).free/1e9;reserve=float(mission.get('execution',{}).get('min_free_gb',30))
    if estimate_gb>free_gb-reserve:raise ValueError(f'Region cost estimate {len(rows)}images/{len(pairs)}pairs/{estimate_gb:.1f}GB peak exceeds free{free_gb:.1f}GB minus reserve{reserve}; explicitresource replan required, coverage was not silently reduced')
    extract_records(rows,run/'images');required_outputs=[r['image_path'] for r in rows]+index_paths+[str(folder/'aoi-grid.npz'),str(run/'aoi.json'),str(run/'world.json'),str(folder/'selection.json'),str(folder/'inventory.json'),str(folder/'backbone-candidates.json'),str(folder/'consolidation.json')];result=dict(required_outputs=required_outputs,rows=rows,pairs=pairs,world=world,inventory=inventory,index_paths=index_paths,aoi=aoi,ground_retrieval_heights=planes.tolist(),resources=dict(images=len(rows),pairs=len(pairs),estimated_peak_storage_gb=estimate_gb,free_storage_gb=free_gb),quality_policy=SCORING_VERSION,consolidation=consolidation,selection_policy='Per-flight quality/distance proposals; deterministic regional geometric redundancy removal; shared-camera temporal/footprint matching',source_scope=smoke_report);(folder/'selection.json').write_text(json.dumps(result,indent=2));(run/'selection.json').write_text(json.dumps(result,indent=2));(run/'pairs.json').write_text(json.dumps(dict(pairs=pairs),indent=2));(folder/'inventory.json').write_text(json.dumps(inventory,indent=2));return result
