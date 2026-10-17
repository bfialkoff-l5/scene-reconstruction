"""Render saved textured geometry on a fixed grid with bounded native tiles."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import Window, transform as window_transform


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save(p, d):
    p = Path(p)
    temporary = p.with_suffix(p.suffix + '.tmp')
    temporary.write_text(json.dumps(d, indent=2, allow_nan=False) + '\n')
    temporary.replace(p)


def clip_polygon(poly, bounds):
    """Sutherland-Hodgman clipping interpolates XYZ and UV together."""
    for axis, boundary, greater in [(0, bounds[0], True), (0, bounds[2], False),
                                    (1, bounds[1], True), (1, bounds[3], False)]:
        if not len(poly):
            break
        out = []
        previous = poly[-1]
        inside_previous = previous[axis] >= boundary if greater else previous[axis] <= boundary
        for current in poly:
            inside = current[axis] >= boundary if greater else current[axis] <= boundary
            if inside != inside_previous:
                t = (boundary - previous[axis]) / (current[axis] - previous[axis])
                intersection = previous + t * (current - previous)
                intersection[axis] = boundary
                out.append(intersection)
            if inside:
                out.append(current)
            previous, inside_previous = current, inside
        poly = np.asarray(out)
    return poly


def prepare_mesh(obj, cache):
    cache.mkdir(exist_ok=True)
    digest = sha(obj)
    record = cache / 'manifest.json'
    if record.exists() and json.loads(record.read_text())['source_sha256'] == digest:
        meta = json.loads(record.read_text())
    else:
        counts = {'v': 0, 'vt': 0, 'f': 0}
        with obj.open() as f:
            for line in f:
                token = line.split(' ', 1)[0]
                if token in counts:
                    counts[token] += 1
        arrays = {'v': ((counts['v'], 3), 'f8'), 'vt': ((counts['vt'], 2), 'f8'),
                  'fv': ((counts['f'], 3), 'i4'), 'ft': ((counts['f'], 3), 'i4'),
                  'material': ((counts['f'],), 'i4')}
        data = {k: np.lib.format.open_memmap(cache / f'{k}.npy', mode='w+', dtype=d, shape=s)
                for k, (s, d) in arrays.items()}
        vi = ti = fi = 0
        materials, libraries = [], []
        current = None
        with obj.open() as f:
            for line in f:
                values = line.split()
                if not values:
                    continue
                kind = values[0]
                if kind == 'v':
                    data['v'][vi] = list(map(float, values[1:4])); vi += 1
                elif kind == 'vt':
                    data['vt'][ti] = list(map(float, values[1:3])); ti += 1
                elif kind == 'mtllib':
                    libraries.extend(values[1:])
                elif kind == 'usemtl':
                    current = values[1]
                    if current not in materials:
                        materials.append(current)
                elif kind == 'f':
                    assert len(values) == 4 and current is not None, 'Require textured triangles'
                    for j, token in enumerate(values[1:]):
                        a = token.split('/'); v, t = int(a[0]), int(a[1])
                        data['fv'][fi, j] = v - 1 if v > 0 else vi + v
                        data['ft'][fi, j] = t - 1 if t > 0 else ti + t
                    data['material'][fi] = materials.index(current); fi += 1
        assert (vi, ti, fi) == (counts['v'], counts['vt'], counts['f'])
        for a in data.values():
            a.flush()
        xyz = data['v'][data['fv']]
        bbox = np.c_[xyz[:, :, :2].min(1), xyz[:, :, :2].max(1)]
        np.save(cache / 'bbox.npy', bbox)
        meta = {'source_sha256': digest, 'counts': counts, 'materials': materials, 'libraries': libraries}
        save(record, meta)
    data = {k: np.load(cache / f'{k}.npy', mmap_mode='r') for k in ['v', 'vt', 'fv', 'ft', 'material', 'bbox']}
    return data, meta


def tile_mesh(path, bounds, data, meta):
    box = data['bbox']
    ids = np.flatnonzero((box[:, 0] <= bounds[2]) & (box[:, 2] >= bounds[0]) &
                         (box[:, 1] <= bounds[3]) & (box[:, 3] >= bounds[1]))
    vertices = faces = 0
    material = -1
    used_materials = set()
    with path.open('w') as f:
        f.write(f'mtllib {path.stem}.mtl\n')
        for i in ids:
            poly = np.c_[data['v'][data['fv'][i]], data['vt'][data['ft'][i]]]
            if not ((poly[:, 0] >= bounds[0]).all() and (poly[:, 0] <= bounds[2]).all() and
                    (poly[:, 1] >= bounds[1]).all() and (poly[:, 1] <= bounds[3]).all()):
                poly = clip_polygon(poly, bounds)
            if len(poly) < 3:
                continue
            area = np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1))
            if abs(area) < 1e-12:
                continue
            if data['material'][i] != material:
                material = int(data['material'][i]); f.write(f'usemtl {meta["materials"][material]}\n')
            used_materials.add(meta['materials'][material])
            start = vertices + 1
            for x, y, z, u, v in poly:
                f.write(f'v {x:.9f} {y:.9f} {z:.9f}\nvt {u:.10f} {v:.10f}\n')
            for j in range(1, len(poly) - 1):
                f.write(f'f {start}/{start} {start+j}/{start+j} {start+j+1}/{start+j+1}\n'); faces += 1
            vertices += len(poly)
    # Empty material groups confuse the native renderer's texture-depth check.
    # Keep exactly the original material definitions used by this tile's faces.
    blocks = {}
    for library in meta['libraries']:
        current = None
        for line in (path.parent / library).read_text().splitlines(keepends=True):
            if line.startswith('newmtl '):
                current = line.split(maxsplit=1)[1].strip(); blocks[current] = []
            if current is not None:
                blocks[current].append(line)
    assert used_materials.issubset(blocks), 'Missing material definition'
    path.with_suffix('.mtl').write_text(''.join(''.join(lines) for name, lines in blocks.items() if name in used_materials))
    return {'source_intersecting_faces': len(ids), 'clipped_faces': faces, 'vertices': vertices}


def command(args, log, timeout=600):
    start = time.monotonic()
    record = {'command': list(map(str, args)), 'timeout_s': timeout, 'started_unix': time.time()}
    save(log.with_suffix('.command.json'), record)
    with log.open('w') as f:
        p = subprocess.Popen(record['command'], stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                             env=dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1'))
        while True:
            pid, status, usage = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            if time.monotonic() - start > timeout:
                os.killpg(p.pid, signal.SIGKILL)
                pid, status, usage = os.wait4(p.pid, 0)
                record['timed_out'] = True
                break
            time.sleep(.2)
        p.returncode = os.waitstatus_to_exitcode(status)
    record.update(exit_code=p.returncode, elapsed_s=time.monotonic()-start, peak_RSS_bytes=usage.ru_maxrss*1024)
    save(log.with_suffix('.command.json'), record)
    if p.returncode:
        raise RuntimeError(f'Native tile failed: {record}; see {log}')
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--obj', type=Path, required=True)
    p.add_argument('--scene-manifest', type=Path, required=True)
    p.add_argument('--aoi', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--support', type=Path)
    p.add_argument('--resolution', type=float, default=.05)
    p.add_argument('--tile-size', type=int, default=4096)
    p.add_argument('--limit-tiles', type=int)
    args = p.parse_args()
    assert args.resolution > 0 and 256 <= args.tile_size <= 4096
    args.out.mkdir(parents=True, exist_ok=True)
    tiles = args.out / 'tiles'; tiles.mkdir(exist_ok=True)
    manifest = json.loads(args.scene_manifest.read_text()); world = manifest['world']
    bounds = json.loads(args.aoi.read_text())['bounds_utm']; origin = world['origin_utm']
    transform = from_origin(bounds[0], bounds[3], args.resolution, args.resolution)
    width = math.ceil((bounds[2]-bounds[0])/args.resolution)
    height = math.ceil((bounds[3]-bounds[1])/args.resolution)
    identity = {'mesh_sha256': sha(args.obj), 'bounds': bounds, 'resolution': args.resolution,
                'origin': origin, 'crs': world['crs'], 'tile_size': args.tile_size,
                'support_sha256': sha(args.support) if args.support else None, 'code_sha256': sha(Path(__file__))}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    record_path = args.out / 'render.json'
    if record_path.exists():
        assert json.loads(record_path.read_text())['identity_hash'] == identity_hash, 'Changed rendering inputs'
    save(record_path, {'status': 'running', 'identity_hash': identity_hash, 'identity': identity,
                       'grid': {'width': width, 'height': height, 'transform': list(transform)}})
    data, meta = prepare_mesh(args.obj, args.out / 'mesh-cache')
    assets = json.loads((args.obj.parent / 'asset-manifest.json').read_text())['files']
    for name in assets:
        source = Path(name)
        if source.suffix == '.obj':
            continue
        link = tiles / source.name
        if not link.exists():
            link.symlink_to(source)
    support = None
    if args.support:
        with np.load(args.support) as z:
            support = ((z['count'] > 0) & z['aoi_eligible']).astype('uint8')
        support_transform = from_origin(bounds[0], bounds[3], 1., 1.)
    profile = dict(driver='GTiff', count=4, dtype='uint8', crs=world['crs'], tiled=True,
                   compress='deflate', BIGTIFF='IF_SAFER')
    completed = []
    for row in range(0, height, args.tile_size):
        for col in range(0, width, args.tile_size):
            if args.limit_tiles and len(completed) >= args.limit_tiles:
                print('Limited proof tiles complete', flush=True); return
            window = Window(col, row, min(args.tile_size, width-col), min(args.tile_size, height-row))
            wt = window_transform(window, transform); w, h = int(window.width), int(window.height)
            name = f'tile-{row:06d}-{col:06d}'
            core, done = tiles / f'{name}-core.tif', tiles / f'{name}.json'
            if done.exists():
                previous = json.loads(done.read_text())
                assert previous['identity_hash'] == identity_hash and sha(core) == previous['core_sha256']
                completed.append((core, window)); continue
            padding = args.resolution * 2
            local = [wt.c-origin[0]-padding, wt.f-h*args.resolution-origin[1]-padding,
                     wt.c+w*args.resolution-origin[0]+padding, wt.f-origin[1]+padding]
            obj = tiles / f'{name}.obj'; info = tile_mesh(obj, local, data, meta)
            rgba = np.zeros((4, h, w), dtype='uint8')
            native_record = None
            if info['clipped_faces']:
                native = tiles / f'{name}-native.tif'
                from rasterio.crs import CRS
                native_record = command(['/code/SuperBuild/install/bin/odm_orthophoto', '-inputFiles', obj,
                    '-logFile', tiles / f'{name}-native.log', '-outputFile', native,
                    '-resolution', 1/args.resolution, '-outputCornerFile', tiles / f'{name}-corners.txt',
                    '-inpaintThreshold', 0, '-utm_north_offset', origin[1], '-utm_east_offset', origin[0],
                    '-a_srs', CRS.from_user_input(world['crs']).to_proj4(),
                    '-co', 'TILED=YES', '-co', 'COMPRESS=DEFLATE', '-co', 'BIGTIFF=IF_SAFER'], tiles / f'{name}.log')
                with rasterio.open(native) as src:
                    assert src.width <= args.tile_size+8 and src.height <= args.tile_size+8, 'Tile extent escaped'
                    assert src.crs == rasterio.crs.CRS.from_user_input(world['crs'])
                    reproject(source=rasterio.band(src, [1, 2, 3, 4]), destination=rgba,
                              src_transform=src.transform, src_crs=src.crs, dst_transform=wt,
                              dst_crs=world['crs'], src_alpha=4, dst_alpha=4, resampling=Resampling.bilinear)
            if support is not None:
                valid = np.zeros((h, w), 'uint8')
                reproject(support, valid, src_transform=support_transform, src_crs=world['crs'],
                          dst_transform=wt, dst_crs=world['crs'], resampling=Resampling.nearest)
                rgba[:, valid == 0] = 0
            with rasterio.open(core, 'w', width=w, height=h, transform=wt, **profile) as dst:
                dst.write(rgba); dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha)
            save(done, {'identity_hash': identity_hash, 'geometry': info, 'native': native_record,
                        'core_sha256': sha(core), 'window': [col, row, w, h], 'visible_pixels': int((rgba[3]>0).sum())})
            completed.append((core, window))
            print(name, info['clipped_faces'], 'faces', int((rgba[3]>0).sum()), 'visible pixels', flush=True)
    destination = args.out / 'ortho.tif'; temporary = args.out / 'ortho.partial.tif'
    with rasterio.open(temporary, 'w', width=width, height=height, transform=transform, **profile) as dst:
        dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha)
        for core, window in completed:
            with rasterio.open(core) as src:
                dst.write(src.read(), window=window)
        dst.build_overviews([2, 4, 8, 16, 32], Resampling.average)
    temporary.replace(destination)
    save(record_path, {'status': 'complete', 'identity_hash': identity_hash, 'identity': identity,
         'tiles': len(completed), 'ortho': str(destination), 'ortho_sha256': sha(destination),
         'grid': {'width': width, 'height': height, 'transform': list(transform)},
         'geometry_changed': False, 'derived_rendering_triangles_clipped_with_UV_interpolation': True})
    print('Tiled orthophoto complete', destination, flush=True)


if __name__ == '__main__':
    main()
