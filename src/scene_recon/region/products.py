"""Native whole-region depth, surfaces and coordinate-safe product delivery.

Called inside the pinned native runtime. All paths derive from this run and its
checkpoint. No historical reconstruction, selection or calibration is consulted.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import time
import zipfile

import cv2
import numpy as np

BIN = Path('/code/SuperBuild/install/bin')


def mapping(value):
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, 'model_dump'):
        return value.model_dump()
    return dict(value)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def execute(args, log, *, cwd=None):
    """Persist actual command and completion; a failed command never completes a stage."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    record = {'command': list(map(str, args)), 'started_unix': start, 'cwd': str(cwd) if cwd else None}
    dump(log.with_suffix('.command.json'), record)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with log.open('w') as output:
        process = subprocess.Popen(list(map(str, args)), stdout=output, stderr=subprocess.STDOUT,
                                   cwd=cwd, env=env)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    record.update(exit_code=process.returncode, elapsed_s=time.time() - start,
                  peak_rss_bytes=int(usage.ru_maxrss)*1024)
    dump(log.with_suffix('.command.json'), record)
    if process.returncode:
        raise RuntimeError(f'Native command failed ({process.returncode}): {shlex.join(record["command"])}; log {log}')
    return record


def camera_pixels(camera):
    """OpenSfM Brown normalization uses max dimension and pixel-center origin."""
    w, h = int(camera['width']), int(camera['height'])
    if camera.get('projection_type') != 'brown':
        raise ValueError('Region products require the final shared Brown camera')
    size = max(w, h)
    K = np.array([[camera['focal_x'] * size, 0, (w - 1) / 2 + camera['c_x'] * size],
                  [0, camera['focal_y'] * size, (h - 1) / 2 + camera['c_y'] * size], [0, 0, 1.]])
    D = np.array([camera.get(k, 0.) for k in ['k1', 'k2', 'p1', 'p2', 'k3']])
    if not np.isfinite(K).all() or not np.isfinite(D).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError('Invalid Brown intrinsics')
    return K, D, w, h


def expanded_canvas(K, D, w, h):
    """Preserve raw boundary rays at near-native square-focal sampling."""
    focal = float(max(K[0, 0], K[1, 1]))
    x = np.linspace(0, w - 1, max(w, 256))
    y = np.linspace(0, h - 1, max(h, 256))
    edge = np.concatenate([np.c_[x, x * 0], np.c_[x, x * 0 + h - 1],
                           np.c_[y * 0, y], np.c_[y * 0 + w - 1, y]])
    rays = cv2.undistortPointsIter(edge.reshape(-1, 1, 2), K, D, None, None,
                                 (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12))[:, 0]
    redistorted = cv2.projectPoints(np.c_[rays, np.ones(len(rays))], np.zeros(3), np.zeros(3), K, D)[0][:, 0]
    if not np.isfinite(rays).all() or np.max(np.linalg.norm(redistorted - edge, axis=1)) > .01:
        raise ValueError('Brown boundary inversion failed; refusing a truncated canvas')
    width, height = (2 * np.ceil(np.max(abs(rays), axis=0) * focal + 3).astype(int)).tolist()
    if width * height > 16 * w * h:
        raise ValueError('Rectification expands beyond supported resource budget')
    return np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]]), width, height


def world_frame(checkpoint):
    frame = checkpoint.get('world', checkpoint.get('world_frame'))
    if isinstance(frame, (str, Path)):
        frame = json.loads(Path(frame).read_text())
    frame = mapping(frame)
    origin = np.array(frame['origin_utm'], float)
    crs = frame.get('crs', f'EPSG:{frame["epsg"]}' if 'epsg' in frame else None)
    if origin.shape != (3,) or not np.isfinite(origin).all() or not crs:
        raise ValueError('Explicit metric export origin and projected CRS are required')
    from rasterio.crs import CRS
    parsed=CRS.from_user_input(crs)
    if not parsed.is_projected or not math.isclose(parsed.linear_units_factor[1],1.,rel_tol=1e-9):
        raise ValueError('Products require projected metre coordinates')
    frame.update(origin_utm=origin.tolist(), crs=crs)
    return frame


def _record_paths(run, checkpoint):
    run = Path(run['path'] if isinstance(run, dict) else run)
    checkpoint = mapping(checkpoint)
    rec_path = Path(checkpoint.get('reconstruction', checkpoint.get('reconstruction_path')))
    tracks_path = Path(checkpoint.get('active_tracks_path',
                                      checkpoint.get('tracks', checkpoint.get('tracks_path'))))
    if checkpoint.get('observation_graph'):
        graph = checkpoint['observation_graph']
        if (tracks_path.resolve() != Path(graph['active_tracks_path']).resolve() or
                sha(tracks_path) != graph['active_tracks_sha256']):
            raise ValueError('Product seed observations differ from the accepted native graph')
    return run, checkpoint, rec_path, tracks_path


def build_serializer(root):
    source = Path(__file__).with_name('assets') / 'write_scene.cpp'
    binary = root / 'runtime' / ('write_scene-' + sha(source)[:16])
    if not binary.exists():
        binary.parent.mkdir(parents=True, exist_ok=True)
        # Native SuperBuild keeps its pinned OpenCV outside the system pkg-config path.
        execute(['g++', '-std=c++17', '-O2', '-D_USE_OPENCV',
                 '-I' + str(BIN.parent / 'include/OpenMVS/MVS'),
                 '-I' + str(BIN.parent / 'include/opencv4'), source, '-o', binary,
                 '-L' + str(BIN.parent / 'lib'), '-Wl,-rpath,' + str(BIN.parent / 'lib'), '-lopencv_core'],
                binary.parent / 'compile.log')
    return binary


def prepare_scene(run, checkpoint, rows, mission, kind):
    from opensfm import pymap
    run, checkpoint, rec_path, tracks_path = _record_paths(run, checkpoint)
    mission = mapping(mission)
    inputs={'reconstruction':sha(rec_path),'tracks':sha(tracks_path),'source':sha(Path(__file__)),
            'depth':mission.get('probe_depth' if kind=='probe' else 'final_depth',{}),
            'world':world_frame(checkpoint)}
    key=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()[:16]
    root = run / 'products-work' / (Path(checkpoint.get('checkpoint_dir', checkpoint.get('path', rec_path.parent))).name + '-' + kind + '-' + key)
    root.mkdir(parents=True, exist_ok=True)
    frame = world_frame(checkpoint)
    rec = json.loads(rec_path.read_text())
    rec = rec[0] if isinstance(rec, list) and len(rec) == 1 else rec
    if not isinstance(rec, dict) or len(rec['cameras']) != 1:
        raise ValueError('Expected one connected reconstruction and one physical Brown camera')
    camera = next(iter(rec['cameras'].values()))
    K, D, w, h = camera_pixels(camera)
    rectK, width, height = expanded_canvas(K, D, w, h)
    raw_rows = {r['name']: mapping(r) for r in rows}
    image_paths = checkpoint.get('images', {})
    if not isinstance(image_paths, dict):
        image_paths = {r['name']: r['image_path'] for r in image_paths}
    names = sorted(rec['shots'])
    image_dir = root / 'images'; image_dir.mkdir(exist_ok=True)
    mx, my = cv2.initUndistortRectifyMap(K, D, None, rectK, (width, height), cv2.CV_32FC1)
    valid = ((mx >= 0) & (my >= 0) & (mx <= w - 1) & (my <= h - 1)).astype(np.uint8) * 255
    images = []
    dependency = {'reconstruction_sha256': sha(rec_path), 'tracks_sha256': sha(tracks_path),
                  'world': frame, 'camera': camera, 'rectified_K': rectK.tolist(), 'dimensions': [width, height]}
    fingerprint = hashlib.sha256(json.dumps(dependency, sort_keys=True).encode()).hexdigest()
    prior_path = root / 'scene-manifest.json'
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
    for i, name in enumerate(names):
        raw = Path(image_paths.get(name) or raw_rows[name]['image_path'])
        out = image_dir / f'{i:06d}.png'; mask = image_dir / f'{i:06d}.mask.png'
        if prior.get('dependency_hash') != fingerprint or not out.exists() or not mask.exists():
            im = cv2.imread(str(raw))
            if im is None or im.shape[:2] != (h, w):
                raise ValueError(f'Raw image absent or wrong calibrated dimensions: {raw}')
            if not cv2.imwrite(str(out), cv2.remap(im, mx, my, cv2.INTER_LINEAR)) or not cv2.imwrite(str(mask), valid):
                raise IOError(out)
        shot = rec['shots'][name]
        R = cv2.Rodrigues(np.array(shot['rotation']))[0]
        center = -R.T @ np.array(shot['translation'])
        images.append({'name': name, 'raw_path': str(raw), 'rectified_path': str(out), 'mask_path': str(mask),
                       'rotation': shot['rotation'], 'center': center.tolist(), 'R': R.tolist(), 'K': rectK.tolist()})
    tm = pymap.TracksManager.instanciate_from_file(str(tracks_path))
    index = {n: i for i, n in enumerate(names)}
    vertices = []
    depths = [[] for _ in names]
    for tid, point in sorted(rec['points'].items()):
        xyz = np.array(point['coordinates'])
        observations = tm.get_track_observations(tid)
        visible = []
        for name in observations:
            if name not in index:
                continue
            i = index[name]; row = images[i]
            q = np.array(row['R']) @ (xyz - row['center'])
            uv = rectK[:2, :2] @ (q[:2] / q[2]) + rectK[:2, 2] if q[2] > 0 else [-1, -1]
            if q[2] > 0 and 0 <= uv[0] < width and 0 <= uv[1] < height:
                visible.append(i); depths[i].append(float(q[2]))
        if len(visible) >= 2:
            vertices.append((str(tid), xyz.tolist(), sorted(visible)))
    if len(vertices) < 30:
        raise ValueError('Insufficient actual multiview sparse seeds for dense reconstruction')
    for i, row in enumerate(images):
        if not depths[i]:
            raise ValueError(f'Image {row["name"]} has no positive scene seeds')
        row['depth_range'] = [max(.01, min(depths[i]) * .5), float(np.median(depths[i])), max(depths[i]) * 1.5]
    scene_txt = root / 'scene.txt'
    with scene_txt.open('w') as output:
        output.write(f'{len(images)} {len(vertices)}\n')
        for row in images:
            values = [row['rectified_path'], row['mask_path'], width, height, *rectK.ravel(),
                      *np.array(row['R']).ravel(), *row['center'], *row['depth_range']]
            if any(any(c.isspace() for c in str(p)) for p in values[:2]):
                raise ValueError('Native serialized image paths must not contain whitespace')
            output.write(' '.join(map(str, values)) + '\n')
        for tid, xyz, views in vertices:
            output.write(' '.join(map(str, [*xyz, len(views), *views])) + '\n')
    serializer = build_serializer(run)
    execute([serializer, scene_txt, root / 'scene.mvs'], root / 'serialize.log')
    manifest = {**dependency, 'dependency_hash': fingerprint, 'images': images, 'names': names,
                'width': width, 'height': height, 'seed_count': len(vertices), 'scene': str(root / 'scene.mvs'),
                'serializer_source_sha256': sha(Path(__file__).with_name('assets') / 'write_scene.cpp')}
    dump(prior_path, manifest)
    return root, manifest


def read_cloud(path, writable=False):
    kinds = {'float': '<f4', 'float32': '<f4', 'double': '<f8', 'uchar': 'u1',
             'uint8': 'u1', 'uint': '<u4', 'int': '<i4', 'ushort': '<u2'}
    fields = []; active = False; count = None
    with Path(path).open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('Not a PLY cloud')
        while True:
            line = stream.readline().decode().strip(); words = line.split()
            if not line:
                raise ValueError('Truncated PLY header')
            if line.startswith('format ') and words[1] != 'binary_little_endian':
                raise ValueError('Native binary little-endian PLY required')
            if line.startswith('element '):
                active = words[1] == 'vertex'
                if active: count = int(words[2])
            if line.startswith('property ') and active:
                if words[1] == 'list':
                    raise ValueError('Unexpected variable-length vertex data')
                fields.append((words[2], kinds[words[1]]))
            if line == 'end_header':
                offset = stream.tell(); break
    return np.memmap(path, mode='r+' if writable else 'r', dtype=fields, offset=offset, shape=(count,))


def depth_dimensions(width,height,level,maximum,minimum):
    longest=max(width,height)
    target=min(longest,max(minimum,min(maximum,int(longest/2**level))))
    scale=target/longest
    return max(1,math.floor(width*scale+.5)),max(1,math.floor(height*scale+.5))


def available_memory():
    mem=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    total=int(mem['MemTotal'].strip().split()[0])*1024
    available=int(mem['MemAvailable'].strip().split()[0])*1024
    return total,available


def stereo_memory_policy(width,height,image_count,probe_stats,settings,total_ram,available_ram,mesh_settings=None):
    fraction=float(settings.get('memory_fraction',.75))
    allowed=settings.get('allowed_max_resolutions')
    if not allowed or any(int(v)<320 for v in allowed) or allowed!=sorted(set(allowed),reverse=True):
        raise ValueError('Declare descending unique allowed_max_resolutions >=320 for final stereo')
    if int(settings.get('min_resolution',320))>min(allowed):raise ValueError('Stereo minimum resolution exceeds an allowed maximum')
    if not .1<=fraction<=.9:raise ValueError('Invalid stereo memory fraction')
    budget=min(total_ram,available_ram)*fraction
    density=float(probe_stats['fused_points'])/int(probe_stats['depth_pixels'])
    views=float(probe_stats['mean_fusion_views'])
    probe_rss=probe_stats.get('peak_rss_bytes')
    if probe_rss is None or not math.isfinite(float(probe_rss)) or probe_rss<=0:
        raise ValueError('Accepted probe lacks measured native peak RSS; refusing an unverified final-density fallback')
    candidates=[]
    for maximum in allowed:
        w,h=depth_dimensions(width,height,0,int(maximum),int(settings.get('min_resolution',320)))
        pixels=image_count*w*h;points=math.ceil(pixels*density)
        maps=pixels*24;point_bytes=144+12*views
        theoretical=512*1024**2+1.3*(maps+points*point_bytes)
        empirical=1.2*probe_rss*pixels/int(probe_stats['depth_pixels'])
        peak=max(theoretical,empirical)
        mesh_plan=mesh_resource_plan(points,{'final_products':mesh_settings or {}},available_bytes=min(total_ram,available_ram))
        candidates.append({'max_resolution':int(maximum),'resolution_level':0,
            'min_resolution':int(settings.get('min_resolution',320)),'effective_dimensions':[w,h],
            'total_depth_pixels':pixels,'predicted_fused_points':points,
            'all_map_and_index_memory_floor_bytes':int(maps),'estimated_peak_rss_bytes':int(peak),
            'theoretical_peak_rss_bytes':int(theoretical),'empirical_peak_rss_bytes':int(empirical),
            'dominant_dense_estimate':'empirical_probe_RSS' if empirical>=theoretical else 'allocation_model',
            'within_dense_budget':peak<=budget,'mesh_plan':mesh_plan,
            'within_budget':peak<=budget and mesh_plan['within_budget']})
    chosen=next((c for c in candidates if c['within_budget']),None)
    return {'mode':'highest_declared_safe_whole_scene','available_ram_bytes':available_ram,'total_ram_bytes':total_ram,
            'memory_fraction':fraction,'memory_budget_bytes':int(budget),'probe_statistics':probe_stats,
            'model':'max(512MiB + 1.3*(24*depth_pixels + predicted_points*(144+12*mean_fusion_views)), 1.2*actual_probe_peak_RSS*candidate_pixels/probe_pixels)',
            'calibration_measurement':{'actual_smoke_depth_pixels':7261440,'actual_smoke_points':972397,
                                       'actual_smoke_peak_rss_bytes':696565760},
            'candidates':candidates,'chosen':chosen,'all_images_and_extent_preserved':True,
            'native_rectified_images_and_texture_sampling_preserved':True,
            'quality_notice':'Stereo geometry can be lower resolution than source images. Selected dimensions are explicit; this is not native-resolution depth when downsampled.',
            'estimate_limits':'Probe density and fusion views extrapolate to final scene; 30% allocation margin and physical-RAM reserve are heuristic safeguards, not a memory guarantee.'}


def probe_density_statistics(assessment):
    root=Path(assessment['path'])
    maps=[dmap_header(p) for p in sorted(root.glob('depth*.dmap')) if p.stem[5:].isdigit()]
    cloud=read_cloud(root/'dense.ply')
    if not maps or not len(cloud) or 'views' not in cloud.dtype.names:
        raise ValueError('Final density preflight needs completed actual probe depth maps and fused-view counts')
    total_views=0
    for start in range(0,len(cloud),250000):total_views+=int(np.sum(cloud['views'][start:start+250000],dtype=np.uint64))
    command=json.loads((root/'dense.command.json').read_text())
    return {'path':str(root),'depth_pixels':sum(a['w']*a['h'] for a in maps),'depth_maps':len(maps),
            'fused_points':len(cloud),'mean_fusion_views':total_views/len(cloud),
            'peak_rss_bytes':command.get('peak_rss_bytes'),
            'probe_native_command_sha256':sha(root/'dense.command.json'),
            'probe_completion_sha256':sha(root/'probe-completion.json')}


def dense_arguments(root,settings,threads,level,maximum,minimum):
    return [BIN / 'OpenMVS/DensifyPointCloud', '--input-file', root / 'scene.mvs',
            '--output-file', root / 'dense.mvs', '--working-folder', root, '--archive-type', '1',
            '--max-threads', threads, '--cuda-device', '-2', '--resolution-level', level,
            '--max-resolution', maximum, '--min-resolution', minimum,
            '--number-views', settings.get('neighbor_views', 8), '--number-views-fuse', settings.get('minimum_fusion_views', 2),
            '--ignore-mask-label', '0', '--estimate-roi', '0', '--crop-to-roi', '0',
            '--tower-mode', '0', '--geometric-iters', settings.get('geometric_iterations',2),
            '--estimate-colors', '2', '--estimate-normals', '2']


def dense(root, mission, kind, probe_assessment=None):
    settings = mission.get('probe_depth' if kind == 'probe' else 'final_depth', {})
    threads = int(mission.get('execution', {}).get('threads', 16))
    level = int(settings.get('resolution_level', 2 if kind == 'probe' else 0))
    maximum = int(settings.get('max_resolution', 1024 if kind == 'probe' else 2048))
    manifest=json.loads((root/'scene-manifest.json').read_text())
    minimum=int(settings.get('min_resolution',320 if kind=='probe' else 640))
    if kind=='final' and not mission.get('execution',{}).get('smoke'):
        if probe_assessment is None:raise ValueError('Final stereo requires the accepted full-region probe for memory preflight')
        stats=probe_density_statistics(probe_assessment)
        total_ram,free_ram=available_memory()
        policy=stereo_memory_policy(manifest['width'],manifest['height'],len(manifest['images']),stats,settings,total_ram,free_ram,
                                    mesh_settings=mission.get('final_products',{}))
        identity=hashlib.sha256(json.dumps({'probe':stats,'settings':settings,'canvas':[manifest['width'],manifest['height']],
                                           'image_count':len(manifest['images']),
                                           'mesh_settings':mission.get('final_products',{})},sort_keys=True).encode()).hexdigest()
        policy['inputs_hash']=identity
        saved=root/'stereo-policy.json'
        if saved.exists():
            previous=json.loads(saved.read_text())
            if previous.get('inputs_hash')!=identity:raise ValueError('Stereo/probe dependencies changed; refuse stale depth resume')
            policy=previous
            if policy['chosen'] and policy['chosen']['estimated_peak_rss_bytes']>min(total_ram,free_ram)*settings.get('memory_fraction',.75):
                raise RuntimeError('Previously chosen stereo density no longer fits available RAM; explicit resource replan required')
            if policy['chosen'] and not mesh_resource_plan(policy['chosen']['predicted_fused_points'],mission,
                                                          available_bytes=min(total_ram,free_ram))['within_budget']:
                raise RuntimeError('Previously chosen stereo density no longer fits mesh RAM budget; explicit resource replan required')
        else:dump(saved,policy)
        if policy['chosen'] is None:raise RuntimeError('No declared whole-region stereo resolution fits available RAM; explicit resource replan required')
        choice=policy['chosen'];level=choice['resolution_level'];maximum=choice['max_resolution'];minimum=choice['min_resolution']
    else:
        policy={'mode':'explicit_smoke' if mission.get('execution',{}).get('smoke') else 'fixed_probe',
                'chosen':{'resolution_level':level,'max_resolution':maximum,'min_resolution':minimum,
                          'effective_dimensions':list(depth_dimensions(manifest['width'],manifest['height'],level,maximum,minimum))}}
        dump(root/'stereo-policy.json',policy)
    # Freeze effective dimensions before any native depth map can be created.
    # Resume above reuses this exact choice, never a new RAM-dependent width.
    dump(root/'dense-memory-plan.json',policy)
    effective=depth_dimensions(manifest['width'],manifest['height'],level,maximum,minimum)
    depth_storage=len(manifest['images'])*effective[0]*effective[1]*32
    reserve=float(mission.get('execution',{}).get('min_free_gb',30))*2**30
    available=shutil.disk_usage(root).free
    disk_plan={'available_bytes':available,'depth_stage_estimated_bytes':int(depth_storage),
               'minimum_remaining_bytes':int(reserve),'within_budget':available>=depth_storage+reserve}
    dump(root/'dense-disk-plan.json',disk_plan)
    if not disk_plan['within_budget']:raise RuntimeError('Depth disk budget exceeded; explicit resource replan required')
    # Binary native scene retains fused point visibility for true 3D graph-cut meshing.
    args=dense_arguments(root,settings,threads,level,maximum,minimum)
    record = execute(args, root / 'dense.log')
    cloud = read_cloud(root / 'dense.ply')
    if len(cloud) < 30 or not (root / 'dense.mvs').exists():
        raise ValueError('Native dense stage did not produce a usable fused cloud/scene')
    actual_maps=[dmap_header(p) for p in root.glob('depth*.dmap') if p.stem[5:].isdigit()]
    if not actual_maps or any((a['w'],a['h'])!=effective for a in actual_maps):
        raise ValueError('Actual native depth dimensions disagree with frozen memory plan')
    policy['actual_native_result']={'depth_maps':len(actual_maps),'depth_pixels':sum(a['w']*a['h'] for a in actual_maps),
        'fused_points':len(cloud),'native_peak_rss_bytes':record['peak_rss_bytes'],
        'mean_fusion_views_count':float(np.mean(cloud['views'])) if 'views' in cloud.dtype.names else None}
    dump(root/'stereo-policy.json',policy);dump(root/'dense-memory-plan.json',policy)
    dump(root / 'dense-completion.json', {**record, 'point_count': len(cloud), 'cloud_sha256': sha(root / 'dense.ply'),
                                        'native_scene_archive': 'binary_full_dense_with_visibility'})
    return cloud


def aoi_grid(run, mission, frame, resolution=1.):
    """One frozen CRS extent for all probes/products; never infer it from dense success."""
    aoi_path = Path(run) / 'aoi.json'
    aoi = json.loads(aoi_path.read_text()) if aoi_path.exists() else mission.get('aoi', {})
    bounds = aoi.get('bounds_utm', aoi.get('bounds'))
    if bounds is None:
        raise ValueError('Frozen AOI bounds_utm required before depth; cannot crop to reconstructed success')
    x0, y0, x1, y1 = map(float, bounds)
    if not np.isfinite(bounds).all() or x1 <= x0 or y1 <= y0 or resolution <= 0:
        raise ValueError('Invalid frozen AOI grid')
    width, height = math.ceil((x1 - x0) / resolution), math.ceil((y1 - y0) / resolution)
    if width * height > int(mission.get('budgets', {}).get('max_raster_pixels', 1_000_000_000)):
        raise ValueError('Frozen AOI grid exceeds declared raster pixel budget; no silent crop')
    from rasterio.transform import from_origin
    return {'bounds': [x0, y1 - height * resolution, x0 + width * resolution, y1],
            'width': width, 'height': height, 'resolution': resolution,
            'transform': from_origin(x0, y1, resolution, resolution), 'crs': frame['crs'],
            'polygon': aoi.get('polygon_utm')}


def dmap_header(path):
    with Path(path).open('rb') as stream:
        signature, flags, pad, iw, ih, w, h, near, far = struct.unpack('<2sBBIIIIff', stream.read(28))
        if signature != b'DR' or not flags & 1:
            raise ValueError(f'Invalid native depth map: {path}')
        name = stream.read(struct.unpack('<H', stream.read(2))[0]).decode()
        count = struct.unpack('<I', stream.read(4))[0]
        ids = np.frombuffer(stream.read(count * 4), '<u4').copy()
        K = np.frombuffer(stream.read(72), '<f8').reshape(3, 3).copy()
        R = np.frombuffer(stream.read(72), '<f8').reshape(3, 3).copy()
        C = np.frombuffer(stream.read(24), '<f8').copy()
        offset = stream.tell()
    expected = offset + w * h * (4 + (12 if flags & 2 else 0) + (4 if flags & 4 else 0) + (4 if flags & 8 else 0))
    if expected != Path(path).stat().st_size or not len(ids):
        raise ValueError('Depth map byte layout inconsistent')
    return dict(path=Path(path), name=name, ids=ids, K=K, R=R, C=C, w=w, h=h, offset=offset)


def depth_camera_matrix(K, source_width, source_height, depth_width, depth_height):
    """OpenMVS uses one scale from longest dimensions, despite minor-axis rounding."""
    scale=max(depth_width,depth_height)/max(source_width,source_height)
    expected=np.array(K,float).copy()
    expected[:2,:2]*=scale
    expected[:2,2]=(expected[:2,2]+.5)*scale-.5
    return expected


def bilinear_depth(depth, uv):
    values = np.zeros(len(uv)); valid = np.zeros(len(uv), bool)
    finite = np.isfinite(uv).all(1)
    safe = np.where(finite[:, None], uv, 0)
    x, y = np.floor(safe).astype(np.int64).T
    inside = finite & (x >= 0) & (y >= 0) & (x + 1 < depth.shape[1]) & (y + 1 < depth.shape[0])
    ii = np.flatnonzero(inside)
    xx, yy = x[ii], y[ii]
    neighbors = np.c_[depth[yy, xx], depth[yy, xx + 1], depth[yy + 1, xx], depth[yy + 1, xx + 1]]
    ok = np.isfinite(neighbors).all(1) & (neighbors > 0).all(1)
    ii, neighbors = ii[ok], neighbors[ok]
    dx, dy = uv[ii, 0] - x[ii], uv[ii, 1] - y[ii]
    values[ii] = (neighbors * np.c_[(1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy]).sum(1)
    valid[ii] = True
    return values, valid


def source_ground_sampling(xyz, R, C, K, D, step=.1):
    """Worst horizontal direction metres/raw-pixel at sampled surface height.

    This is local projective sampling, conditional on pose/calibration and a
    horizontal tangent; it is not measured sharpness or surface-normal truth.
    """
    xyz=np.asarray(xyz,float);rotation=cv2.Rodrigues(np.asarray(R,float))[0];translation=-np.asarray(R)@C
    baseline=cv2.projectPoints(xyz,rotation,translation,K,D)[0][:,0]
    columns=[]
    for axis in [0,1]:
        shifted=xyz.copy();shifted[:,axis]+=step
        columns.append((cv2.projectPoints(shifted,rotation,translation,K,D)[0][:,0]-baseline)/step)
    singular=np.linalg.svd(np.stack(columns,axis=2),compute_uv=False)
    return np.divide(1.,singular[:,-1],out=np.full(len(xyz),np.inf),where=singular[:,-1]>1e-9)


def _cell_ids(xyz, grid, origin):
    x0, y0, x1, y1 = grid['bounds']; step = grid['resolution']
    gx = np.floor((xyz[:, 0] + origin[0] - x0) / step).astype(np.int64)
    gy = np.floor((y1 - xyz[:, 1] - origin[1]) / step).astype(np.int64)
    inside = np.isfinite(xyz).all(1) & (gx >= 0) & (gy >= 0) & (gx < grid['width']) & (gy < grid['height'])
    return gy * grid['width'] + gx, inside


def eligible_aoi(run, grid):
    """Resample frozen south-up retrieval union to north-up 1m measurement grid."""
    source=Path(run)/'selection/aoi-grid.npz'
    if source.exists():
        data=np.load(source,allow_pickle=False);mask=data['mask'];origin=data['origin_utm'];step=float(data['grid_m'])
        result=np.zeros((grid['height'],grid['width']),bool)
        x=grid['bounds'][0]+(np.arange(grid['width'])+.5)*grid['resolution']
        ix=np.floor((x-origin[0])/step).astype(int);validx=(ix>=0)&(ix<mask.shape[1])
        for start in range(0,grid['height'],512):
            y=grid['bounds'][3]-(np.arange(start,min(start+512,grid['height']))+.5)*grid['resolution']
            iy=np.floor((y-origin[1])/step).astype(int);validy=(iy>=0)&(iy<mask.shape[0])
            block=np.zeros((len(y),len(x)),bool)
            block[np.ix_(validy,validx)]=mask[np.ix_(iy[validy],ix[validx])]>0
            result[start:start+len(y)]=block
        return result
    if grid.get('polygon'):
        from rasterio.features import rasterize
        geom={'type':'Polygon','coordinates':[grid['polygon']]}
        return rasterize([(geom,1)],out_shape=(grid['height'],grid['width']),transform=grid['transform']).astype(bool)
    return np.ones((grid['height'],grid['width']),bool)


def depth_support(root, manifest, run, mission, cloud):
    """Bounded sampled support: <=3 points/cell and <=12 eligible maps/point.

    Cloud occupancy is streamed; geometry agreement is sampled and correlated.
    Candidate maps are retrieved by coarse spatial footprints, then true FOV.
    No full-cloud by all-camera matrix or per-point fusion IDs are fabricated.
    """
    frame = manifest['world']; origin = np.array(frame['origin_utm'])
    rawK,rawD,_,_=camera_pixels(manifest['camera'])
    grid = aoi_grid(run, mission, frame)
    total = grid['width'] * grid['height']
    eligible=eligible_aoi(run,grid).ravel()
    denominator=int(eligible.sum())
    if not denominator:raise ValueError('Frozen AOI has no eligible cells')
    counts = np.zeros(total, np.uint32)
    sample_count = np.zeros(total, np.uint8)
    sample_xyz = np.zeros((total, 3, 3), np.float32)
    low = np.full(total, np.inf, np.float32); high = np.full(total, -np.inf, np.float32)
    for start in range(0, len(cloud), 250000):
        chunk = cloud[start:start+250000]
        xyz = np.c_[chunk['x'], chunk['y'], chunk['z']]
        cell, inside = _cell_ids(xyz, grid, origin)
        inside[inside] &= eligible[cell[inside]]
        cell, xyz = cell[inside], xyz[inside]
        if not len(cell):continue
        np.add.at(counts, cell, 1); np.minimum.at(low, cell, xyz[:, 2]); np.maximum.at(high, cell, xyz[:, 2])
        # First three distinct records per cell, stable for this frozen cloud.
        order = np.argsort(cell, kind='stable'); sorted_cells = cell[order]
        first = np.r_[0, np.flatnonzero(np.diff(sorted_cells)) + 1]
        for rank in range(3):
            positions = first + rank
            good = positions < len(order)
            positions, begin = positions[good], first[good]
            good = sorted_cells[positions] == sorted_cells[begin]
            positions = positions[good]; cells = sorted_cells[positions]
            admit = sample_count[cells] < 3
            cells, positions = cells[admit], positions[admit]
            sample_xyz[cells, sample_count[cells]] = xyz[order[positions]]
            sample_count[cells] += 1
    headers = [dmap_header(p) for p in sorted(root.glob('depth*.dmap')) if p.stem[5:].isdigit()]
    if not headers:
        raise ValueError('No saved native depth maps available for actual support audit')
    seen = set()
    for a in headers:
        idx = int(a['ids'][0]); row = manifest['images'][idx]
        if idx in seen: raise ValueError('Repeated depth map reference camera')
        seen.add(idx)
        expected=depth_camera_matrix(row['K'],manifest['width'],manifest['height'],a['w'],a['h'])
        if max(np.max(abs(a['K']-expected)), np.max(abs(a['R']-row['R'])), np.linalg.norm(a['C']-row['center'])) > 1e-6:
            raise ValueError('Native depth header/checkpoint camera parity failed')
    occupied = np.flatnonzero(counts)
    if not len(occupied): raise ValueError('No measured dense support in frozen AOI')
    zrange = [float(low[occupied].min()), float(high[occupied].max())]
    # Spatial retrieval on 32m tiles. Bounds enclose rays at both scene heights.
    tile_size = 32.; tile_index = {}
    x0, y0, x1, y1 = grid['bounds']
    for i, a in enumerate(headers):
        uv = np.array([[0,0],[a['w']-1,0],[a['w']-1,a['h']-1],[0,a['h']-1],
                       [a['w']/2,0],[a['w']/2,a['h']-1],[0,a['h']/2],[a['w']-1,a['h']/2]])
        rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(a['K']).T @ a['R']
        extent = []
        for z in zrange:
            with np.errstate(divide='ignore', invalid='ignore'):
                distance = (z-a['C'][2])/rays[:, 2]
            extent.extend((a['C']+rays[distance>0]*distance[distance>0,None])[:, :2].tolist())
        if not extent: continue
        extent = np.array(extent) + origin[:2]
        if rays[:,2].min()<=0<=rays[:,2].max():
            lo,hi=np.array([x0,y0]),np.array([x1,y1])
        else:
            lo = np.maximum(extent.min(0)-2, [x0,y0]); hi = np.minimum(extent.max(0)+2, [x1,y1])
        if np.any(lo>hi): continue
        for tx in range(math.floor((lo[0]-x0)/tile_size), math.floor((hi[0]-x0)/tile_size)+1):
            for ty in range(math.floor((lo[1]-y0)/tile_size), math.floor((hi[1]-y0)/tile_size)+1):
                tile_index.setdefault((tx,ty), []).append(i)
    qualified = np.zeros(total, bool); valid_views = np.zeros(total, np.uint8)
    agree_views = np.zeros(total, np.uint8); occluded = np.zeros(total, np.uint8); conflict = np.zeros(total, np.uint8)
    angle = np.zeros(total, np.float32); gsd = np.zeros(total, np.float32)
    budget = int(mission.get('validation', {}).get('dense_audit_max_total_depth_samples', 20_000_000))
    checked = 0; budget_limited = np.zeros(total, bool)
    # Work tile by tile; bounded arrays, no whole AOI x all cameras matrix.
    cell_tiles = {}
    for cell in occupied:
        gy, gx = divmod(int(cell), grid['width'])
        utmxy = [x0+(gx+.5), y1-(gy+.5)]
        tile = (math.floor((utmxy[0]-x0)/tile_size), math.floor((utmxy[1]-y0)/tile_size))
        cell_tiles.setdefault(tile, []).append(cell)
    for tile, cells in sorted(cell_tiles.items()):
        candidates = tile_index.get(tile, [])
        for start in range(0, len(cells), 2000):
            cc = np.array(cells[start:start+2000]); nn = sample_count[cc]
            local_cell = np.repeat(cc, nn)
            xyz = np.concatenate([sample_xyz[c,:sample_count[c]] for c in cc]).astype(float)
            if checked + len(xyz)*12 > budget:
                budget_limited[cc] = True; continue
            chosen = np.full((len(xyz),12),-1,np.int32); slots=np.zeros(len(xyz),np.uint8)
            center = np.median(xyz,axis=0)
            ranked=sorted(candidates,key=lambda i:(np.linalg.norm(headers[i]['C']-center),i))
            for i in ranked:
                need=np.flatnonzero(slots<12)
                if not len(need): break
                a=headers[i]; q=(xyz[need]-a['C'])@a['R'].T
                with np.errstate(divide='ignore',invalid='ignore'): uv=(q@a['K'].T)[:,:2]/q[:,2,None]
                good=(q[:,2]>0)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<a['w']-1)&(uv[:,1]<a['h']-1)
                jj=need[good];chosen[jj,slots[jj]]=i;slots[jj]+=1
            checked += int((chosen>=0).sum())
            agrees=np.zeros_like(chosen,bool); nvalid=np.zeros(len(xyz),np.uint8)
            nocc=nvalid.copy();nfree=nvalid.copy(); dirs=np.zeros((len(xyz),12,3),np.float32)
            sampling=np.full(len(xyz),np.inf)
            for i in np.unique(chosen[chosen>=0]):
                ii,slot=np.where(chosen==i);a=headers[i];q=(xyz[ii]-a['C'])@a['R'].T
                uv=(q@a['K'].T)[:,:2]/q[:,2,None]
                depth=np.memmap(a['path'],mode='r',dtype='<f4',offset=a['offset'],shape=(a['h'],a['w']))
                observed,valid=bilinear_depth(depth,uv);tol=np.maximum(.5,.01*q[:,2]);delta=observed-q[:,2]
                ok=valid&(abs(delta)<=tol);agrees[ii,slot]=ok;nvalid[ii]+=valid
                nocc[ii]+=valid&(delta < -tol);nfree[ii]+=valid&(delta > tol)
                rays=a['C']-xyz[ii];dirs[ii,slot]=rays/np.linalg.norm(rays,axis=1)[:,None]
                if ok.any():
                    sampling[ii[ok]]=np.minimum(sampling[ii[ok]],source_ground_sampling(xyz[ii[ok]],a['R'],a['C'],rawK,rawD))
                del depth
            dot=np.ones(len(xyz))
            for i in range(12):
                for j in range(i):
                    both=agrees[:,i]&agrees[:,j]
                    dot[both]=np.minimum(dot[both],np.sum(dirs[both,i]*dirs[both,j],axis=1))
            angles=np.degrees(np.arccos(np.clip(dot,-1,1)));na=agrees.sum(1)
            good=(na>=2)&(angles>=2.)
            np.logical_or.at(qualified,local_cell,good)
            np.maximum.at(valid_views,local_cell,nvalid);np.maximum.at(agree_views,local_cell,na.astype(np.uint8))
            np.maximum.at(occluded,local_cell,nocc);np.maximum.at(conflict,local_cell,nfree)
            np.maximum.at(angle,local_cell,angles)
            finite=np.isfinite(sampling);np.maximum.at(gsd,local_cell[finite],sampling[finite])
    qualified &= counts>=3
    shape=(grid['height'],grid['width'])
    arrays=dict(count=counts.reshape(shape),qualified=qualified.reshape(shape),aoi_eligible=eligible.reshape(shape),
                sampled=sample_count.reshape(shape),valid_depth_views=valid_views.reshape(shape),
                agreeing_depth_views=agree_views.reshape(shape),foreground_occlusion=occluded.reshape(shape),
                possible_free_space_conflicts=conflict.reshape(shape),max_angle_deg=angle.reshape(shape),
                sampled_gsd_m=gsd.reshape(shape),height_range_m=np.where(counts,high-low,0).reshape(shape),
                budget_limited=budget_limited.reshape(shape))
    heights=np.full(total,np.nan,np.float32)
    for cell in occupied:heights[cell]=np.median(sample_xyz[cell,:sample_count[cell],2])+origin[2]
    arrays['height_median_m']=heights.reshape(shape)
    np.savez_compressed(root/'support.npz',**arrays)
    metadata={'grid':{k:v for k,v in grid.items() if k!='transform'},'depth_maps':len(headers),
              'cloud_points':len(cloud),'occupied_cells':int((counts>0).sum()),'qualified_cells':int(qualified.sum()),
              'total_cells':denominator,'bounding_grid_cells':total,'qualified_fraction':float(qualified.sum()/denominator),
              'supported_coverage_percentage':float(100*qualified.sum()/denominator),'depth_samples_checked':checked,
              'budget_limited_cells':int(budget_limited.sum()),'sample_points_per_cell_max':3,'eligible_maps_per_sample_max':12,
              'interpretation':'Sampled correlated depth consistency, not survey accuracy or original fusion-camera provenance.',
              'gsd_interpretation':'Best agreeing-view worst-horizontal-direction metres/raw-pixel from finite projection derivatives at sampled height. Assumes horizontal tangent and estimated poses/calibration; not empirical sharpness or accuracy.',
              'qualification':'At least three measured points and a sampled point agreeing with >=2 maps separated >=2 degrees.',
              'deficits':{'missing_measured_geometry':int(((counts==0)&eligible).sum()),
                          'insufficient_points':int(((counts>0)&(counts<3)).sum()),
                          'insufficient_depth_support':int(((counts>=3)&~qualified&~budget_limited).sum()),
                          'budget_unverified':int(budget_limited.sum())}}
    available_gsd=gsd[(gsd>0)&eligible]
    metadata['source_sampling_m_per_raw_pixel']={'sampled_cells':len(available_gsd),
          'median':float(np.median(available_gsd)) if len(available_gsd) else None,
          'p95':float(np.percentile(available_gsd,95)) if len(available_gsd) else None}
    dump(root/'support-summary.json',metadata)
    # Complete spatial deficit raster lives in support.npz; JSON groups it into
    # deterministic 16m tiles for retrieval without millions of JSON records.
    deficits=[]
    bad=eligible&~qualified
    for ty in range(0,shape[0],16):
        for tx in range(0,shape[1],16):
            hh,ww=min(16,shape[0]-ty),min(16,shape[1]-tx)
            yy,xx=np.mgrid[ty:ty+hh,tx:tx+ww];ids=(yy*shape[1]+xx).ravel();ids=ids[bad[ids]]
            if not len(ids):continue
            gy,gx=np.divmod(ids,shape[1]);measured=counts[ids]>0
            reason='missing_measured_geometry' if not measured.any() else 'insufficient_depth_support'
            if budget_limited[ids].any():reason='budget_unverified'
            elif measured.any() and np.mean(conflict[ids]>0)>.5:reason='conflicting_depth_layers'
            elif measured.any() and np.mean(occluded[ids]>0)>.5:reason='foreground_occlusion'
            z=heights[ids];z=z[np.isfinite(z)]
            deficits.append({'id':len(deficits),'type':reason,'repairable_by_views':reason in ['missing_measured_geometry','insufficient_depth_support','foreground_occlusion'],
                'center_utm':[float(x0+(np.median(gx)+.5)),float(y1-(np.median(gy)+.5))],
                'height_median_m':float(np.median(z)) if len(z) else None,'deficit_cells':len(ids),
                'measured_points':int(counts[ids].sum()),'max_agreeing_depth_views':int(agree_views[ids].max()),
                'priority':float(len(ids)),'cell_window':[tx,ty,ww,hh]})
    dump(root/'deficits.json',{'coordinate_frame':frame['crs'],'grid':metadata['grid'],
          'deficits':deficits,'complete_deficit_map':str(root/'support.npz'),'grouping':'16x16 measurement cells; no uncovered cell omitted'})
    return arrays,grid,metadata


def mesh_resource_plan(count, mission, available_bytes=None):
    """Conservative cost guard, using actual fused count before graph-cut.

    Native plane capability proof measured 22,721 triangulation vertices from
    61,159 fused points at 2.5px. A 25% vertex-count margin is applied. The
    explicit 1/r² model is an estimate, not a promise; native failure is fatal.
    Full measured cloud is never thinned or overwritten by this mesh LOD choice.
    """
    if available_bytes is None:
        mem=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
        available_bytes=int(mem['MemAvailable'].strip().split()[0])*1024
    options=mission.get('final_products',{})
    minimum=float(options.get('mesh_projected_separation_px',2.5))
    maximum=float(options.get('mesh_max_projected_separation_px',6.))
    fraction=float(options.get('mesh_memory_fraction',.65))
    if not 0<minimum<=maximum or not .1<=fraction<=.9:raise ValueError('Invalid declared mesh memory policy')
    limit=available_bytes*fraction
    measured_fraction=22721/61159
    separation=minimum
    def estimate(value):
        vertex_fraction=min(1.,measured_fraction*1.25*(2.5/value)**2)
        vertices=math.ceil(count*vertex_fraction)
        # 120B/fused point for visibility-rich native cloud plus 1600B/CGAL
        # vertex and 512MiB process overhead; deliberately conservative heuristic.
        return vertices,512*1024**2+count*120+vertices*1600
    vertices,needed=estimate(separation)
    while needed>limit and separation<maximum:
        separation=min(maximum,round(separation+.25,8));vertices,needed=estimate(separation)
    return {'fused_points':count,'available_ram_bytes':int(available_bytes),'mesh_memory_fraction':fraction,
            'memory_budget_bytes':int(limit),'projected_separation_px':separation,
            'declared_default_separation_px':minimum,'declared_max_separation_px':maximum,
            'adapted':separation!=minimum,'estimated_triangulation_vertices':vertices,
            'estimated_peak_bytes':int(needed),'within_budget':needed<=limit,
            'thinning_calibration':{'native_fused_points':61159,'native_vertices':22721,'separation_px':2.5,
                                    'vertex_safety_multiplier':1.25,'dense_bytes_per_point':120,'bytes_per_vertex':1600},
            'quality_effect':'Only full3D mesh projected sampling can become coarser; full measured LAZ, AOI and dense depth are preserved.'}


def validate_surface_geometry(candidate, reference, cloud_bounds):
    """Reject a whole deformed surface; never clip/refit it back into a box.

    Bounds allow max(1m,1% scene span) per axis. A deterministic <=250k raw
    surface reference / <=50k query limits the nearest-surface check. Candidate
    median/p95 distances may exceed raw self-sampling distances by <=0.5/1m.
    These are deformation guards, not independent surface-accuracy tests.
    """
    from scipy.spatial import cKDTree
    candidate=np.asarray(candidate,float);reference=np.asarray(reference,float)
    reasons=[];result={'valid':False,'reasons':reasons,'candidate_vertices':len(candidate)}
    finite=np.isfinite(candidate).all(1)
    if not finite.all():reasons.append('nonfinite_vertices')
    if not len(candidate) or not finite.any():
        reasons.append('empty_or_entirely_invalid_surface');return result
    bounds=np.array(cloud_bounds,float)
    margin=np.maximum(1.,.01*(bounds[1]-bounds[0]))
    actual=np.array([candidate[finite].min(0),candidate[finite].max(0)])
    result.update(candidate_bounds_local=actual.tolist(),measured_cloud_bounds_local=bounds.tolist(),bbox_margin_m=margin.tolist())
    if (actual[0]<bounds[0]-margin).any() or (actual[1]>bounds[1]+margin).any():
        reasons.append('outside_measured_geometry_bounds')
    if reasons:return result
    pick=lambda n,limit:np.linspace(0,n-1,min(n,limit),dtype=np.int64)
    if not len(reference) or not np.isfinite(reference).all():
        raise ValueError('Raw graph-cut reference geometry invalid')
    tree=cKDTree(reference[pick(len(reference),250000)])
    raw_distance=tree.query(reference[pick(len(reference),50000)],workers=1)[0]
    distance=tree.query(candidate[pick(len(candidate),50000)],workers=1)[0]
    raw_median,raw_p95=np.percentile(raw_distance,[50,95]);median,p95=np.percentile(distance,[50,95])
    result.update(sampled_raw_self_median_m=float(raw_median),sampled_raw_self_p95_m=float(raw_p95),
                  sampled_candidate_median_m=float(median),sampled_candidate_p95_m=float(p95),
                  max_raw_reference_points=250000,max_query_vertices=50000)
    if median>raw_median+.5 or p95>raw_p95+1.:
        reasons.append('excessive_distance_from_raw_surface')
    result['valid']=not reasons
    return result


def write_points(path, points, shift=None):
    dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')]
    header='ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(points))+'\n'
    header+=''.join(f'property {"float" if typ=="<f4" else "uchar"} {name}\n' for name,typ in dtype)+'end_header\n'
    with Path(path).open('wb') as stream:
        stream.write(header.encode())
        for start in range(0,len(points),250000):
            source=points[start:start+250000];out=np.zeros(len(source),dtype=dtype)
            for name,typ in dtype:
                if name in source.dtype.names:out[name]=source[name]
            if shift is not None:
                for i,name in enumerate(['x','y','z']):out[name]+=shift[i]
            stream.write(out.tobytes())


def native_surfaces(root, manifest, mission, cloud):
    """Full 3D graph-cut mesh and native 2.5D alternative, same frozen cameras."""
    from scipy.spatial.transform import Rotation
    from opendm import mesh
    threads=int(mission.get('execution',{}).get('threads',16))
    smoke=mission.get('execution',{}).get('smoke',False)
    surfaces={}
    full=root/'surface-3d';full.mkdir(exist_ok=True)
    plan=mesh_resource_plan(len(cloud),mission)
    dump(full/'memory-plan.json',plan)
    if not plan['within_budget']:
        raise RuntimeError(f'Full3D meshing estimated {plan["estimated_peak_bytes"]/2**30:.1f} GiB exceeds '
            f'{plan["memory_budget_bytes"]/2**30:.1f} GiB budget even at declared maximum '
            f'{plan["declared_max_separation_px"]}px. Full cloud remains intact; explicit resource replan required.')
    execute([BIN/'OpenMVS/ReconstructMesh','--input-file',root/'dense.mvs',
             '--output-file',full/'mesh.mvs','--working-folder',root,'--archive-type','1',
             '--max-threads',threads,'--cuda-device','-2','--close-holes','0',
             '--remove-spurious','0','--remove-spikes','0','--smooth','0',
             '--min-point-distance',plan['projected_separation_px'],
             '--target-face-num',50000 if smoke else 2000000,'--crop-to-roi','0'],full/'reconstruct.log')
    native_log=(full/'reconstruct.log').read_text(errors='replace')
    match=re.search(r'(\d+) points -> (\d+) vertices',native_log)
    peak=re.search(r'VmPeak:\s*(\d+) kB',native_log)
    plan.update(actual_triangulation_vertices=int(match.group(2)) if match else None,
                actual_native_peak_virtual_bytes=int(peak.group(1))*1024 if peak else None)
    dump(full/'memory-plan.json',plan)
    raw=read_cloud(full/'mesh.ply');raw_xyz=np.c_[raw['x'],raw['y'],raw['z']]
    cloud_bounds=np.array([[np.min(cloud[n]) for n in ['x','y','z']],
                           [np.max(cloud[n]) for n in ['x','y','z']]])
    raw_validity=validate_surface_geometry(raw_xyz,raw_xyz,cloud_bounds)
    if not raw_validity['valid']:raise ValueError(f'Native graph-cut mesh invalid: {raw_validity}')
    refinement={'raw_graphcut_geometry':raw_validity,'accepted':False,'chosen_surface':'mesh.ply'}
    try:
        execute([BIN/'OpenMVS/RefineMesh','--input-file',full/'mesh.mvs','--output-file',full/'refined.mvs',
                 '--working-folder',root,'--archive-type','1','--max-threads',threads,'--cuda-device','-2',
                 '--resolution-level','2' if smoke else '1','--scales','1','--close-holes','0',
                 '--max-views','8'],full/'refine.log')
        refined=read_cloud(full/'refined.ply');refined_xyz=np.c_[refined['x'],refined['y'],refined['z']]
        refinement['candidate_geometry']=validate_surface_geometry(refined_xyz,raw_xyz,cloud_bounds)
        if refinement['candidate_geometry']['valid']:
            refinement.update(accepted=True,chosen_surface='refined.ply')
    except (RuntimeError,ValueError,OSError) as error:
        refinement['native_refinement_error']=str(error)
    dump(full/'refinement-decision.json',refinement)
    surfaces['3d']=full/refinement['chosen_surface']
    flat=root/'surface-25d';flat.mkdir(exist_ok=True)
    mins=np.array([np.min(cloud[n]) for n in ['x','y','z']]);shift=np.maximum(0,10-mins);shift[2]=0
    # Translation works around native renderdem's all-negative coordinate bounds.
    # Restore world XYZ before source camera texturing; no XY cloud collapse.
    write_points(flat/'positive-cloud.ply',cloud,shift)
    cell=1.0 if smoke else .3
    start=time.time()
    mesh.create_25dmesh(str(flat/'positive-cloud.ply'),str(flat/'mesh.ply'),[cell*1.5,cell*2.2,cell*3],
                       dsm_resolution=cell,depth=11,maxVertexCount=50000 if smoke else 2000000,
                       samples=1,available_cores=threads,method='gridded',smooth_dsm=True)
    vertices=read_cloud(flat/'mesh.ply',writable=True)
    for i,name in enumerate(['x','y','z']):vertices[name]-=shift[i]
    vertices.flush();del vertices
    dump(flat/'mesh-completion.json',{'elapsed_s':time.time()-start,'temporary_translation':shift.tolist(),
                                     'coordinates_restored':True,'native_25d_cell_m':cell,
                                     'primary_cloud_collapsed_to_XY_medians':False})
    surfaces['25d']=flat/'mesh.ply'
    nvm=[]
    for row in manifest['images']:
        q=Rotation.from_matrix(np.array(row['R'])).as_quat()[[3,0,1,2]]
        nvm.append(' '.join(map(str,[row['rectified_path'],row['K'][0][0],*q,*row['center'],0,0])))
    nvm_path=root/'views.nvm'
    nvm_path.write_text('NVM_V3\n\n'+str(len(nvm))+'\n'+'\n'.join(nvm)+'\n\n0\n\n0\n')
    cm=mission.get('final_products',{}).get('ortho_target_cm_per_pixel',5.)
    frame=manifest['world'];origin=frame['origin_utm']
    from rasterio.crs import CRS
    # The pinned native ortho binary lacks its EPSG database lookup path;
    # pass the declared CRS as an explicit PROJ definition, never a fixed UTM zone.
    native_crs=CRS.from_user_input(frame['crs']).to_proj4()
    result={}
    for method,ply in surfaces.items():
        directory=ply.parent
        if len(read_cloud(ply))<3:raise ValueError('Native meshing returned an empty surface')
        args=[BIN/'texrecon',nvm_path,ply,directory/'model','-d','gmi','-o','gauss_clamping',
              '-t','none','--no_intermediate_results',f'--num_threads={threads}',
              '--max_texture_size=4096','--skip_hole_filling']
        if method=='25d':args.append('--nadir_mode')
        execute(args,directory/'texture.log')
        asset_manifest=validate_mesh_assets(directory/'model.obj')
        dump(directory/'asset-manifest.json',asset_manifest)
        execute([BIN/'odm_orthophoto','-inputFiles',directory/'model.obj','-logFile',directory/'ortho-native.log',
                 '-outputFile',directory/'ortho-native.tif','-resolution',pixels_per_m(cm),
                 '-outputCornerFile',directory/'corners.txt','-inpaintThreshold','0',
                 '-utm_north_offset',origin[1],'-utm_east_offset',origin[0],'-a_srs',native_crs,
                 '-co','TILED=YES','-co','COMPRESS=DEFLATE','-co','BIGTIFF=IF_SAFER'],directory/'ortho.log')
        result[method]={'obj':str(directory/'model.obj'),'native_ortho':str(directory/'ortho-native.tif'),
                        'assets':asset_manifest,'target_cm_per_pixel':cm}
        if method=='3d':result[method].update(mesh_memory_plan=plan,refinement_decision=refinement)
    return result


def pixels_per_m(cm):
    if not math.isfinite(float(cm)) or float(cm)<=0:raise ValueError('Positive cm/pixel required')
    return 100./float(cm)


def validate_mesh_assets(obj):
    """Reject missing or escaping material/texture dependencies before packaging."""
    obj=Path(obj);root=obj.parent.resolve();required={obj.resolve()}
    faces=0;vertices=0
    for line in obj.read_text().splitlines():
        if line.startswith('v '):vertices+=1
        if line.startswith('f '):faces+=1
        if line.startswith('mtllib '):
            required.add((root/line.split(maxsplit=1)[1]).resolve())
    if not vertices or not faces:raise ValueError('Textured OBJ has no real mesh faces')
    materials=[p for p in required if p.suffix.lower()=='.mtl']
    if not materials:raise ValueError('Textured OBJ has no material library')
    for material in materials:
        if not material.exists():raise ValueError(f'Missing mesh material: {material}')
        for line in material.read_text().splitlines():
            if line.startswith(('map_Kd ','map_Ka ','map_Ks ','map_d ','map_Bump ','bump ')):
                # Native texrecon emits plain relative paths without map options.
                required.add((material.parent/line.split(maxsplit=1)[1]).resolve())
    for path in required:
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'Missing or escaping mesh asset: {path}')
    if not any(p.suffix.lower() not in ['.obj','.mtl'] for p in required):
        raise ValueError('OBJ material contains no texture assets')
    return {'vertices':vertices,'faces':faces,'files':[str(p) for p in sorted(required)]}


def export_laz(root, manifest, destination):
    origin=manifest['world']['origin_utm']
    matrix=f'1 0 0 {origin[0]} 0 1 0 {origin[1]} 0 0 1 {origin[2]} 0 0 0 1'
    pipeline={'pipeline':[str(root/'dense.ply'),{'type':'filters.transformation','matrix':matrix},
              {'type':'filters.assign','value':['Red = Red * 257','Green = Green * 257','Blue = Blue * 257']},
              {'type':'writers.las','filename':str(destination),'a_srs':manifest['world']['crs'],
               'scale_x':.001,'scale_y':.001,'scale_z':.001,'offset_x':'auto','offset_y':'auto','offset_z':'auto',
               'minor_version':4,'dataformat_id':7}]}
    dump(root/'laz-pipeline.json',pipeline)
    execute([BIN/'pdal','pipeline',root/'laz-pipeline.json'],root/'laz.log')
    info=subprocess.check_output([str(BIN/'pdal'),'info','--summary',str(destination)],text=True)
    result=json.loads(info)
    if int(result['summary']['num_points'])!=len(read_cloud(root/'dense.ply')):
        raise ValueError('LAZ conversion lost measured cloud points')
    dump(root/'laz-validation.json',result)
    return result


def _raster_profile(grid, count, dtype):
    return dict(driver='GTiff',width=grid['width'],height=grid['height'],count=count,dtype=dtype,
                transform=grid['transform'],crs=grid['crs'],tiled=True,compress='deflate',BIGTIFF='IF_SAFER')


def write_support_layers(deliver, arrays, grid):
    import rasterio
    from rasterio.enums import Resampling
    status=np.where(arrays['count']>0,2,1).astype('uint8');status[arrays['qualified']]=3
    status[~arrays['aoi_eligible']]=0
    with rasterio.open(deliver/'support.tif','w',**_raster_profile(grid,1,'uint8')) as ds:
        ds.write(status,1);ds.set_band_description(1,'0 outside AOI; 1 unsupported; 2 measured/unverified; 3 sampled qualified')
        ds.update_tags(sampled_confidence='correlated native depth maps; not survey accuracy',cell_size_m=grid['resolution'])
        ds.build_overviews([f for f in [2,4,8,16] if f<=max(ds.width,ds.height)],Resampling.nearest)
    names=['count','sampled','valid_depth_views','agreeing_depth_views','max_angle_deg','sampled_gsd_m',
           'height_range_m','foreground_occlusion','possible_free_space_conflicts','budget_limited']
    with rasterio.open(deliver/'confidence.tif','w',**_raster_profile(grid,len(names),'float32')) as ds:
        for i,name in enumerate(names,1):ds.write(arrays[name].astype('float32'),i);ds.set_band_description(i,name)
        ds.update_tags(semantics='Sampled correlated consistency; not fusion provenance or geographic accuracy')
        ds.build_overviews([f for f in [2,4,8,16] if f<=max(ds.width,ds.height)],Resampling.nearest)


def align_supported_ortho(source, destination, grid, support_path):
    """Windowed common-grid export. Unsupported cells are alpha=0, never filled."""
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import ColorInterp,Resampling
    valid_pixels=0
    with rasterio.open(source) as raw, rasterio.open(support_path) as support:
        with WarpedVRT(raw,crs=grid['crs'],transform=grid['transform'],width=grid['width'],
                       height=grid['height'],resampling=Resampling.bilinear) as src, \
             WarpedVRT(support,crs=grid['crs'],transform=grid['transform'],width=grid['width'],
                       height=grid['height'],resampling=Resampling.nearest) as mask, \
             rasterio.open(destination,'w',**_raster_profile(grid,4,'uint8')) as out:
            out.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue,ColorInterp.alpha)
            for _,window in out.block_windows(1):
                rgb=src.read([1,2,3],window=window);valid=(src.dataset_mask(window=window)>0)&(mask.read(1,window=window)>=2)
                valid_pixels+=int(valid.sum())
                out.write(rgb,window=window,indexes=[1,2,3]);out.write(valid.astype('uint8')*255,4,window=window)
            out.update_tags(measured_support_mask='support.tif: whole 1m cells with >=1 measured point; not every pixel measured',
                            unsupported_pixels='alpha=0; no extrapolation presented as observed',source_ortho=str(source))
            out.update_tags(actual_supported_valid_pixels=valid_pixels)
            out.build_overviews([f for f in [2,4,8,16] if f<=max(out.width,out.height)],Resampling.average)
    with rasterio.open(destination) as ds:
        if ds.transform!=grid['transform'] or ds.width!=grid['width'] or ds.height!=grid['height']:
            raise ValueError('Output orthophoto does not match declared common grid')
    if not valid_pixels:raise ValueError('Orthophoto has no valid measured-support pixels; refusing empty product')


def report_assets(deliver, support_summary, surfaces, manifest, arrays, grid):
    import rasterio
    from PIL import Image
    panels=[]
    for method in ['3d','25d']:
        with rasterio.open(deliver/f'ortho_{method}.tif') as ds:
            scale=min(1.,600/max(ds.width,ds.height));w=max(1,round(ds.width*scale));h=max(1,round(ds.height*scale))
            rgb=ds.read([1,2,3],out_shape=(3,h,w),resampling=rasterio.enums.Resampling.bilinear)
            mask=ds.read(4,out_shape=(h,w),resampling=rasterio.enums.Resampling.nearest)
            rgb=np.moveaxis(rgb,0,2);rgb=np.where(mask[:,:,None]>0,rgb,255).astype('uint8')
            path=deliver/f'overview_{method}.jpg';Image.fromarray(rgb).save(path,quality=92)
            panels.append(f'<h2>{method} native surface</h2><img src="{path.name}" alt="Bounded full-region overview">')
    # Dynamic weak-area and preservation tiles, never historical fixed ROIs.
    candidates=[]
    weakness=arrays['aoi_eligible']&~arrays['qualified']
    for mask,role in [(weakness,'deficit'),(arrays['qualified'],'supported-control')]:
        yy,xx=np.where(mask)
        if not len(xx):continue
        for fraction in [.2,.8]:
            rank=min(len(xx)-1,int(len(xx)*fraction));y,x=int(yy[rank]),int(xx[rank])
            center=[grid['bounds'][0]+(x+.5)*grid['resolution'],grid['bounds'][3]-(y+.5)*grid['resolution']]
            if all(np.linalg.norm(np.array(center)-p['center_utm'])>=10 for p in candidates):
                candidates.append({'role':role,'center_utm':center,'size_m':20})
    from rasterio.windows import from_bounds
    for index,tile in enumerate(candidates):
        x,y=tile['center_utm']
        panels.append(f'<h2>20m {tile["role"]} tile at {x:.2f}, {y:.2f}</h2>')
        for method in ['3d','25d']:
            with rasterio.open(deliver/f'ortho_{method}.tif') as ds:
                window=from_bounds(x-10,y-10,x+10,y+10,transform=ds.transform)
                rgb=ds.read([1,2,3],window=window,out_shape=(3,600,600),boundless=True,fill_value=255,
                            resampling=rasterio.enums.Resampling.bilinear)
                mask=ds.read(4,window=window,out_shape=(600,600),boundless=True,fill_value=0)
                rgb=np.where(mask[:,:,None]>0,np.moveaxis(rgb,0,2),255).astype('uint8')
                name=f'qa_{index}_{method}.jpg';Image.fromarray(rgb).save(deliver/name,quality=92)
                panels.append(f'<p>{method}</p><img src="{name}" alt="20m bounded native-color tile">')
    dump(deliver/'qa-tiles.json',{'max_read_side_px':600,'tiles':candidates,'colors':'native; no registration or contrast fitting'})
    text=('Full cloud is colored measured dense geometry. 3D mesh retains three-dimensional layers; 2.5D is a native terrain-like alternative. '
          'Orthos share one frozen AOI/grid; alpha=0 marks 1m cells without measured support. '
          'Colored mesh/raster coverage does not independently prove geometry. Confidence is sampled from correlated depth maps. '
          'Output pixel size does not imply source detail or surveyed accuracy. Height convention is recorded in transform.json.')
    summary=html.escape(json.dumps(support_summary,indent=2))
    mesh_cost=html.escape(json.dumps(surfaces['3d'].get('mesh_memory_plan'),indent=2))
    refinement=html.escape(json.dumps(surfaces['3d'].get('refinement_decision'),indent=2))
    stereo=html.escape((deliver/'stereo-policy.json').read_text())
    (deliver/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Regional reconstruction</title>'
          '<style>body{font:16px system-ui;max-width:1000px;margin:2em auto}img{max-width:100%}pre{white-space:pre-wrap}</style>'
          '<h1>Regional reconstruction products</h1><p>'+text+'</p>'+''.join(panels)+'<h2>Measured support</h2><pre>'+summary+
          '</pre><h2>Explicit full3D mesh sampling and memory decision</h2><pre>'+mesh_cost+
          '</pre><h2>Photometric mesh refinement acceptance</h2><pre>'+refinement+
          '</pre><h2>Actual stereo geometry density; native texture inputs retained</h2><pre>'+stereo+'</pre>')


def probe(run, checkpoint, rows, mission):
    mission=mapping(mission)
    root,manifest=prepare_scene(run,checkpoint,rows,mission,'probe')
    cloud=dense(root,mission,'probe')
    run_path=Path(run['path'] if isinstance(run,dict) else run)
    arrays,grid,summary=depth_support(root,manifest,run_path,mission,cloud)
    result={'path':str(root),'cloud':str(root/'dense.ply'),'support':str(root/'support.npz'),
            'support_summary':str(root/'support-summary.json'),'grid':summary['grid'],
            'metrics':summary,'qualified_cells':summary['qualified_cells'],'deficits':summary['deficits'],
            'checkpoint_dependency_hash':manifest['dependency_hash'],'deficits_path':str(root/'deficits.json'),
            'required_outputs':[str(root/n) for n in ['scene-manifest.json','dense.ply','support.npz','support-summary.json','deficits.json']]}
    dump(root/'probe-completion.json',result)
    return result


def finalize(run, checkpoint, rows, mission):
    import csv
    mission=mapping(mission)
    root,manifest=prepare_scene(run,checkpoint,rows,mission,'final')
    cloud=dense(root,mission,'final',mapping(checkpoint).get('probe_assessment'))
    run_path=Path(run['path'] if isinstance(run,dict) else run)
    arrays,coarse,summary=depth_support(root,manifest,run_path,mission,cloud)
    deliver=run_path/'deliverables';deliver.mkdir(exist_ok=True)
    stereo=json.loads((root/'stereo-policy.json').read_text())
    dump(deliver/'stereo-policy.json',stereo)
    export_laz(root,manifest,deliver/'cloud.laz')
    surfaces=native_surfaces(root,manifest,mission,cloud)
    write_support_layers(deliver,arrays,coarse)
    cm=next(iter(surfaces.values()))['target_cm_per_pixel']
    fine=aoi_grid(run_path,mission,manifest['world'],float(cm)/100.)
    for method,source in surfaces.items():
        align_supported_ortho(source['native_ortho'],deliver/f'ortho_{method}.tif',fine,deliver/'support.tif')
    transform={**manifest['world'],'mesh_coordinates':'exported local XYZ, metres',
               'local_to_crs':'CRS_XYZ = mesh_XYZ + origin_utm; native_to_export already applied before products',
               'matrix':[[1,0,0,manifest['world']['origin_utm'][0]],
                         [0,1,0,manifest['world']['origin_utm'][1]],
                         [0,0,1,manifest['world']['origin_utm'][2]],[0,0,0,1]]}
    dump(deliver/'transform.json',transform)
    with zipfile.ZipFile(deliver/'mesh.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for path in surfaces['3d']['assets']['files']:archive.write(path,Path(path).name)
        archive.write(deliver/'transform.json','transform.json')
        archive.writestr('README.txt','Import model.obj with its adjacent MTL/textures. Units: metres.\nApply transform.json origin to overlay with cloud.laz and orthos. Height convention is explicit in the transform metadata.\n')
    dump(deliver/'camera.json',{'model':manifest['camera'],'physical_cameras':1,'pixel_domain':'original raw distorted',
                               'rectified_K':manifest['rectified_K'],'checkpoint_dependency':manifest['dependency_hash'],
                               'calibration_policy':mission.get('calibration'),
                               'checkpoint_quality_history':mapping(checkpoint).get('metrics')})
    keys=['name','flight','stream','frame','timestamp','selection_role','selection_reason','registered','image_path']
    with (deliver/'selected_frames.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        for row in rows:
            entry={k:mapping(row).get(k,'') for k in keys};entry['registered']=entry['name'] in manifest['names'];writer.writerow(entry)
    provenance=json.loads((run_path/'mission.json').read_text()) if (run_path/'mission.json').exists() else None
    dump(deliver/'run.json',{'checkpoint':mapping(checkpoint),'mission':mission,'scene_dependency_hash':manifest['dependency_hash'],
                           'world':manifest['world'],'actual_dense_points':len(cloud),'support':summary,
                           'mesh_memory_plan':surfaces['3d']['mesh_memory_plan'],
                           'mesh_refinement_decision':surfaces['3d']['refinement_decision'],
                           'stereo_geometry_policy':stereo,
                           'common_ortho_grid':{k:v for k,v in fine.items() if k!='transform'},
                           'run_identity_and_provenance':provenance,
                           'native_commands':[json.loads(p.read_text()) for p in sorted(root.rglob('*.command.json'))],
                           'product_adapter_sha256':sha(Path(__file__)),
                           'smoke':bool(mission.get('execution',{}).get('smoke'))})
    report_assets(deliver,summary,surfaces,manifest,arrays,coarse)
    with (deliver/'checksums.sha256').open('w') as stream:
        for path in sorted(deliver.iterdir()):
            if path.is_file() and path.name!='checksums.sha256':stream.write(f'{sha(path)}  {path.name}\n')
    result={'path':str(deliver),'work':str(root),'cloud':str(deliver/'cloud.laz'),'mesh':str(deliver/'mesh.zip'),
            'ortho_3d':str(deliver/'ortho_3d.tif'),'ortho_25d':str(deliver/'ortho_25d.tif'),
            'support':str(deliver/'support.tif'),'confidence':str(deliver/'confidence.tif'),
            'report':str(deliver/'report.html'),'metrics':summary,'point_count':len(cloud),
            'stereo_geometry_policy':stereo,
            'checkpoint_dependency_hash':manifest['dependency_hash'],
            'required_outputs':[str(deliver/n) for n in ['cloud.laz','mesh.zip','ortho_3d.tif','ortho_25d.tif',
                'support.tif','confidence.tif','camera.json','selected_frames.csv','report.html','run.json','stereo-policy.json','checksums.sha256']]}
    dump(root/'final-completion.json',result)
    return result
