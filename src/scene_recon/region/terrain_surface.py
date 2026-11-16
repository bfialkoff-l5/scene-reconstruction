"""Experimental local-affine regularization of DSM minus bare-earth terrain.

No cameras, cloud points, holdout labels or reference XY observations are fitted.
Range-binned Gaussian normal-equation moments avoid a Python neighborhood loop.
Finite holes and the native output grid are retained. This is not a default or
an assertion that terrain/photographic geometry provides correct object heights.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy import ndimage

SCHEMA = 'terrain-local-affine-surface-v1'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def finite_mask(values, nodata=None):
    valid = np.isfinite(values)
    if nodata is not None and np.isfinite(nodata):
        valid &= values != nodata
    return valid


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3. - 2. * x)


def edge_barriers(residual, valid, jump_m):
    """Mark strong second differences, never a constant linear grade.

    Both cells beside an abrupt step become barriers. Complete barrier chains
    partition the fit domains; local incomplete chains also receive a zero/taper
    guard. No semantic claim is made about whether an edge is real or noisy.
    """
    edge = np.zeros(valid.shape, bool)
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = a.copy()
        c = a.copy()
        a[axis], b[axis], c[axis] = slice(None, -2), slice(1, -1), slice(2, None)
        a, b, c = tuple(a), tuple(b), tuple(c)
        complete = valid[a] & valid[b] & valid[c]
        curvature = residual[a] - 2. * residual[b] + residual[c]
        edge[b] |= complete & (abs(curvature) > jump_m)
    return edge


def _affine_intercept(values, weights, sigma, truncate):
    """Intercept of weighted local plane, using exact Gaussian kernel moments.

    Coordinates are relative pixel offsets. Derivative kernels recover their
    moments; this avoids ill-conditioned global UTM normal equations. The
    identities remain valid for the common finite truncated Gaussian kernel.
    """
    sy, sx = sigma

    def filt(a, order=(0, 0)):
        return ndimage.gaussian_filter(a, sigma, order=order, mode='constant',
                                       cval=0., truncate=truncate)

    mass = filt(weights)
    mx = sx ** 2 * filt(weights, (0, 1))
    my = sy ** 2 * filt(weights, (1, 0))
    mxx = sx ** 4 * filt(weights, (0, 2)) + sx ** 2 * mass
    myy = sy ** 4 * filt(weights, (2, 0)) + sy ** 2 * mass
    mxy = sx ** 2 * sy ** 2 * filt(weights, (1, 1))
    wr = weights * values
    mr = filt(wr)
    mxr = sx ** 2 * filt(wr, (0, 1))
    myr = sy ** 2 * filt(wr, (1, 0))
    safe = np.maximum(mass, 1e-300)
    x, y, r = mx / safe, my / safe, mr / safe
    xx = mxx / safe - x * x
    yy = myy / safe - y * y
    xy = mxy / safe - x * y
    xr = mxr / safe - x * r
    yr = myr / safe - y * r
    det = xx * yy - xy * xy
    mineig = .5 * (xx + yy - np.sqrt(np.maximum(0., (xx - yy) ** 2 + 4 * xy ** 2)))
    good = (mass > 1e-4) & (mineig >= .25) & (det > 1e-8)
    bx = np.divide(xr * yy - yr * xy, det, out=np.zeros_like(det), where=good)
    by = np.divide(yr * xx - xr * xy, det, out=np.zeros_like(det), where=good)
    intercept = r - bx * x - by * y
    good &= np.isfinite(intercept)
    return intercept, good


def regularize_residual(residual, valid=None, *, spacing=(1., 1.), sigma_xy_m=10.,
                        sigma_residual_m=3., max_correction_m=3., edge_jump_m=3.,
                        taper_m=5., workers=2, progress=None):
    """Return a finite correction field and diagnostics, without changing input.

    A step barrier separates connected fit regions. Missing cells are never fit
    or filled. A smooth distance taper reaches zero at missing/barrier/exterior
    cells. Local plane fits preserve constant/linear residuals even with holes.
    Range centers are spaced sigmaResidual/2 and linearly interpolated; this is
    an explicit approximation to the nonlinear range kernel, not to affine data.
    """
    residual = np.asarray(residual, dtype=np.float64)
    if residual.ndim != 2 or min(residual.shape) < 3:
        raise ValueError('Need a two-dimensional lattice of at least 3x3')
    valid = np.isfinite(residual) if valid is None else np.asarray(valid, bool) & np.isfinite(residual)
    if valid.shape != residual.shape:
        raise ValueError('Mask shape differs from residual')
    settings = [*spacing, sigma_xy_m, sigma_residual_m, max_correction_m, edge_jump_m, taper_m]
    if not np.isfinite(settings).all() or min(settings) <= 0 or workers < 1:
        raise ValueError('All metric parameters and worker count must be positive')
    sigma = (sigma_xy_m / spacing[0], sigma_xy_m / spacing[1])
    if min(sigma) < .5:
        raise ValueError('Spatial sigma must be at least half a lattice pixel')
    values = np.where(valid, residual, 0.)
    barriers = edge_barriers(values, valid, edge_jump_m)
    domain = valid & ~barriers
    labels, count = ndimage.label(domain, ndimage.generate_binary_structure(2, 1))
    sizes = np.bincount(labels.ravel())
    objects = ndimage.find_objects(labels)
    bin_step = sigma_residual_m / 2.
    truncate = 3.
    hy, hx = (int(math.ceil(truncate * s)) for s in sigma)
    jobs = []
    # Per-component and per-range-bin crops keep small isolated regions cheap.
    for label, box in enumerate(objects, 1):
        if box is None or sizes[label] < 9:
            continue
        rr, cc = np.nonzero(labels[box] == label)
        rr, cc = rr + box[0].start, cc + box[1].start
        rv = values[rr, cc]
        base = float(rv.min())
        fraction = (rv - base) / bin_step
        lower = np.floor(fraction).astype(np.int32)
        fraction -= lower
        maximum = int(lower.max()) + 1
        if maximum > 512:
            raise ValueError('Residual range exceeds 512 range bins; refusing an unbounded fit')
        for index in range(maximum + 1):
            weight = np.where(lower == index, 1. - fraction,
                              np.where(lower + 1 == index, fraction, 0.))
            selected = weight > 1e-12
            if not selected.any():
                continue
            r, c, w = rr[selected], cc[selected], weight[selected]
            y0, y1 = max(0, int(r.min()) - hy), min(values.shape[0], int(r.max()) + hy + 1)
            x0, x1 = max(0, int(c.min()) - hx), min(values.shape[1], int(c.max()) + hx + 1)
            jobs.append((label, base + index * bin_step, (y0, y1, x0, x1), r, c, w))

    def calculate(job):
        label, center, (y0, y1, x0, x1), r, c, blend = job
        v = values[y0:y1, x0:x1]
        include = labels[y0:y1, x0:x1] == label
        range_offset = (v - center) / sigma_residual_m
        weights = np.exp(-.5 * np.minimum(range_offset ** 2, 1500.)) * include
        fitted, good = _affine_intercept(v, weights, sigma, truncate)
        ok = good[r - y0, c - x0]
        return r[ok], c[ok], blend[ok], fitted[r[ok] - y0, c[ok] - x0]

    fitted_sum = np.zeros(values.shape)
    blend_sum = np.zeros(values.shape)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # map preserves reduction order, independent of worker scheduling.
        for index, (r, c, blend, fitted) in enumerate(pool.map(calculate, jobs)):
            fitted_sum[r, c] += blend * fitted
            blend_sum[r, c] += blend
            if progress and (index % 10 == 0 or index + 1 == len(jobs)):
                progress(dict(stage='range moments', jobs_done=index + 1, jobs=len(jobs)))
    supported = domain & (blend_sum >= 1. - 1e-8)
    delta = np.zeros(values.shape)
    delta[supported] = fitted_sum[supported] / blend_sum[supported] - values[supported]
    # Numerical plane residuals must not become measurable alterations.
    delta[abs(delta) < 1e-10] = 0.
    delta = np.clip(delta, -max_correction_m, max_correction_m)
    distance = ndimage.distance_transform_edt(np.pad(domain, 1), sampling=spacing)[1:-1, 1:-1]
    delta *= smoothstep(distance / taper_m)
    delta[~supported] = 0.
    summary = dict(valid_cells=int(valid.sum()),barrier_cells=int(barriers.sum()),
                   fit_components=int(count),range_jobs=len(jobs),range_bin_spacing_m=bin_step,
                   fitted_cells=int(supported.sum()),changed_cells=int((delta != 0).sum()),
                   maximum_absolute_correction_m=float(np.max(abs(delta))),
                   gaussian_truncate_sigma=truncate,minimum_covariance_eigenvalue_pixel2=.25,
                   barrier_policy='Residual second-difference > edgeJump marks zero-correction cells and separates four-connected fitting regions; incomplete barrier chains also receive a local taper.',
                   hole_policy='Missing lattice cells are excluded and stay missing; finite holes in the native DSM are independently preserved and tapered on the native grid.')
    return delta, summary


def sample_bilinear(array, row, col, nodata=None):
    """Strict four-corner finite interpolation, also used for independent DTM."""
    array = np.asarray(array)
    row, col = np.broadcast_arrays(row, col)
    j, i = np.floor(row).astype(int), np.floor(col).astype(int)
    inside = (j >= 0) & (i >= 0) & (j < array.shape[0] - 1) & (i < array.shape[1] - 1)
    jj, ii = np.clip(j, 0, array.shape[0] - 2), np.clip(i, 0, array.shape[1] - 2)
    corners = np.stack([array[jj, ii], array[jj, ii+1], array[jj+1, ii], array[jj+1, ii+1]])
    valid = inside & finite_mask(corners, nodata).all(0)
    dy, dx = row - j, col - i
    weights = np.stack([(1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy])
    out = np.sum(corners * weights, axis=0)
    out[~valid] = np.nan
    return out, valid


def read_lattice(dataset, spacing_m):
    """Read bounded native row strips, sampling exact one-metre pixel centers."""
    from osgeo import gdal
    g = dataset.GetGeoTransform()
    nx = int(math.floor(dataset.RasterXSize * g[1] / spacing_m))
    ny = int(math.floor(dataset.RasterYSize * -g[5] / spacing_m))
    if min(nx, ny) < 3:
        raise ValueError('DSM footprint is too small for processing spacing')
    band = dataset.GetRasterBand(1)
    nodata = band.GetNoDataValue()
    out = np.full((ny, nx), np.nan)
    valid = np.zeros((ny, nx), bool)
    col = (np.arange(nx) + .5) * spacing_m / g[1] - .5
    for start in range(0, ny, 64):
        end = min(ny, start + 64)
        row = (np.arange(start, end) + .5) * spacing_m / -g[5] - .5
        top = max(0, int(np.floor(row.min())))
        bottom = min(dataset.RasterYSize, int(np.floor(row.max())) + 2)
        a = np.frombuffer(band.ReadRaster(0, top, dataset.RasterXSize, bottom-top,
                                         buf_type=gdal.GDT_Float32), '<f4').reshape(bottom-top, dataset.RasterXSize)
        mask = np.frombuffer(band.GetMaskBand().ReadRaster(0, top, dataset.RasterXSize, bottom-top), np.uint8).reshape(a.shape)
        a = a.copy();a[mask == 0] = np.nan
        value, ok = sample_bilinear(a, row[:, None] - top, col[None, :], nodata)
        out[start:end], valid[start:end] = value, ok
    return out, valid, (g[0], spacing_m, 0., g[3], 0., -spacing_m)


def limited_add(base, correction, cap):
    """Float32 addition with a strict cap even at a rounding boundary."""
    result = (base.astype(np.float64) + np.clip(correction, -cap, cap)).astype(np.float32)
    actual = result.astype(np.float64) - base
    high, low = actual > cap, actual < -cap
    result[high] = np.nextafter(result[high], np.float32(-np.inf))
    result[low] = np.nextafter(result[low], np.float32(np.inf))
    return result


def apply_native(dataset, output, delta, lattice_transform, *, taper_m, cap_m, progress=None):
    """Stream native blocks; preserve extent, projection, mask and missing values."""
    from osgeo import gdal
    g = dataset.GetGeoTransform()
    if dataset.RasterCount != 1 or dataset.GetRasterBand(1).DataType != gdal.GDT_Float32:
        raise ValueError('Require one-band Float32 native DSM; refuse implicit datatype changes')
    previous_mask_option = gdal.GetConfigOption('GDAL_TIFF_INTERNAL_MASK')
    gdal.SetConfigOption('GDAL_TIFF_INTERNAL_MASK', 'YES')
    try:
        result = gdal.GetDriverByName('GTiff').CreateCopy(str(output), dataset, strict=1,
            options=['TILED=YES', 'COMPRESS=DEFLATE', 'BIGTIFF=IF_SAFER', 'NUM_THREADS=1'])
    finally:
        gdal.SetConfigOption('GDAL_TIFF_INTERNAL_MASK', previous_mask_option)
    if result is None:
        raise RuntimeError('Failed to create isolated DSM copy')
    src, dst = dataset.GetRasterBand(1), result.GetRasterBand(1)
    nodata = src.GetNoDataValue()
    hy, hx = int(math.ceil(taper_m / -g[5])) + 2, int(math.ceil(taper_m / g[1])) + 2
    changed = valid_count = prevented_nodata_collisions = 0
    largest = 0.
    for y0 in range(0, dataset.RasterYSize, 512):
        h = min(512, dataset.RasterYSize - y0)
        for x0 in range(0, dataset.RasterXSize, 512):
            w = min(512, dataset.RasterXSize - x0)
            left, top = max(0, x0-hx), max(0, y0-hy)
            right, bottom = min(dataset.RasterXSize, x0+w+hx), min(dataset.RasterYSize, y0+h+hy)
            a = np.frombuffer(src.ReadRaster(left, top, right-left, bottom-top, buf_type=gdal.GDT_Float32), '<f4').reshape(bottom-top, right-left)
            mask = np.frombuffer(src.GetMaskBand().ReadRaster(left, top, right-left, bottom-top), np.uint8).reshape(a.shape)
            valid = finite_mask(a, nodata) & (mask != 0)
            # Padding marks actual exterior boundary. Artificial strip borders
            # are beyond taper radius, so cannot affect the output tile.
            distance = ndimage.distance_transform_edt(np.pad(valid, 1), sampling=(-g[5], g[1]))[1:-1, 1:-1]
            ys, xs = slice(y0-top, y0-top+h), slice(x0-left, x0-left+w)
            base, good = a[ys, xs], valid[ys, xs]
            yy = g[3] + (np.arange(y0, y0+h) + .5) * g[5]
            xx = g[0] + (np.arange(x0, x0+w) + .5) * g[1]
            rr = (yy - lattice_transform[3]) / lattice_transform[5] - .5
            cc = (xx - lattice_transform[0]) / lattice_transform[1] - .5
            rr, cc = np.broadcast_arrays(rr[:, None], cc[None, :])
            correction = ndimage.map_coordinates(delta, [rr, cc], order=1, mode='constant', cval=0., prefilter=False)
            correction *= smoothstep(distance[ys, xs] / taper_m)
            updated = base.copy()
            updated[good] = limited_add(base[good], correction[good], cap_m)
            collision = good & ~finite_mask(updated, nodata)
            prevented_nodata_collisions += int(collision.sum())
            updated[collision] = base[collision]
            actual = updated[good].astype(float) - base[good]
            largest = max(largest, float(np.max(abs(actual), initial=0.)))
            changed += int(np.count_nonzero(actual))
            valid_count += int(good.sum())
            if updated[~good].tobytes() != base[~good].tobytes():
                raise AssertionError('Native invalid values changed')
            error = dst.WriteRaster(x0, y0, w, h, updated.astype('<f4', copy=False).tobytes(), buf_type=gdal.GDT_Float32)
            if error != gdal.CE_None:
                raise RuntimeError(f'Native raster write failed at ({x0}, {y0}): {error}')
            written_mask = np.frombuffer(dst.GetMaskBand().ReadRaster(x0, y0, w, h), np.uint8).reshape(h, w)
            if not np.array_equal(written_mask, mask[ys, xs]):
                raise AssertionError('Native raster mask changed')
        if progress:
            progress(dict(stage='native-grid correction', rows_done=y0+h, rows=dataset.RasterYSize))
    error = result.FlushCache()
    if error not in (None, gdal.CE_None):
        raise RuntimeError(f'Native raster flush failed: {error}')
    if result.GetGeoTransform() != dataset.GetGeoTransform() or result.GetProjection() != dataset.GetProjection():
        raise AssertionError('Native grid metadata changed')
    dst = None
    result = None
    if Path(str(output) + '.msk').exists() or Path(str(output) + '.aux.xml').exists():
        raise RuntimeError('Output depends on an external sidecar; refusing single-file publication')
    return dict(native_valid_pixels=valid_count, native_changed_pixels=changed,
                native_maximum_absolute_correction_m=largest,
                native_grid_extent_projection_preserved=True, native_missing_values_preserved=True,
                native_mask_verified=True, prevented_nodata_collisions=prevented_nodata_collisions)


def run(args):
    from osgeo import gdal
    import scipy
    from .terrain_height_prior import TerrainHeightPrior
    # Avoid exception-mode toggles: the GDAL Python facade imports its optional
    # NumPy array extension, which has an ABI mismatch in the pinned image.
    # RasterIO is independent of that extension; check its write return codes.
    start = time.time()
    inputs = [Path(args.dsm), Path(args.terrain_gpkg), Path(args.transform_json)]
    inputs += [p for suffix in ('.msk', '.aux.xml')
               if (p := Path(str(args.dsm) + suffix)).exists()]
    output, receipt = Path(args.output), Path(args.receipt)
    if output.resolve() == receipt.resolve() or output.resolve() in [p.resolve() for p in inputs] or receipt.resolve() in [p.resolve() for p in inputs]:
        raise ValueError('Output/receipt must be separate from every input')
    parameters = {name: getattr(args, name) for name in ['spacing_m', 'sigma_xy_m', 'sigma_residual_m',
        'max_correction_m', 'edge_jump_m', 'taper_m', 'workers', 'crs', 'dtm_height_offset_m']}
    identity = dict(schema=SCHEMA, inputs={str(p.resolve()): sha(p) for p in inputs}, parameters=parameters,
                    adapter_sha256=sha(__file__), terrain_adapter_sha256=sha(Path(__file__).with_name('terrain_height_prior.py')),
                    native_image=os.environ.get('SCAN_NATIVE_IMAGE'),
                    runtime=dict(numpy=np.__version__, scipy=scipy.__version__, gdal=gdal.VersionInfo()))
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if not previous.get('complete') or previous.get('identity') != identity or previous.get('output') != str(output.resolve()):
            raise ValueError('Completed regularizer identity changed; use a new output/receipt')
        if not output.exists() or sha(output) != previous.get('output_sha256'):
            raise ValueError('Completed regularized DSM missing or modified')
        return previous
    if output.exists():
        raise ValueError('Unreceipted output exists; refuse to overwrite')
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + '.partial.tif')
    if temporary.exists():
        raise ValueError('Incomplete temporary output exists; inspect before retrying')
    source_stat = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in inputs}
    ds = gdal.Open(str(args.dsm), gdal.GA_ReadOnly)
    if ds is None:
        raise ValueError('Cannot read native DSM')
    g = ds.GetGeoTransform()
    if g[2] != 0 or g[4] != 0 or g[1] <= 0 or g[5] >= 0:
        raise ValueError('Require north-up native DSM in local metric XY')
    origin = np.asarray(json.loads(Path(args.transform_json).read_text())['mesh_to_global_utm_translation'], float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('Expected a finite three-dimensional local-to-UTM translation')
    coarse, valid, cg = read_lattice(ds, args.spacing_m)
    corners = np.array([[cg[0], cg[3]], [cg[0]+coarse.shape[1]*cg[1], cg[3]+coarse.shape[0]*cg[5]]]) + origin[:2]
    terrain = TerrainHeightPrior.from_gpkg(args.terrain_gpkg, corners, args.crs, 10., args.dtm_height_offset_m)
    gx = cg[0] + (np.arange(coarse.shape[1]) + .5) * cg[1] + origin[0]
    gy = cg[3] + (np.arange(coarse.shape[0]) + .5) * cg[5] + origin[1]
    tg = terrain.transform
    heights, terrain_valid = sample_bilinear(terrain.array, ((gy-tg[3])/tg[5]-.5)[:,None],
                                           ((gx-tg[0])/tg[1]-.5)[None,:], terrain.nodata)
    heights += args.dtm_height_offset_m
    valid &= terrain_valid
    residual = coarse + origin[2] - heights
    def progress(value):
        print(json.dumps(dict(value, elapsed_seconds=time.time()-start)), flush=True)
    delta, diagnostic = regularize_residual(residual, valid, spacing=(args.spacing_m, args.spacing_m),
        sigma_xy_m=args.sigma_xy_m, sigma_residual_m=args.sigma_residual_m,
        max_correction_m=args.max_correction_m, edge_jump_m=args.edge_jump_m,
        taper_m=args.taper_m, workers=args.workers, progress=progress)
    native = apply_native(ds, temporary, delta, cg, taper_m=args.taper_m,
                          cap_m=args.max_correction_m, progress=progress)
    ds = None
    # Input content was hashed before use; metadata changes during execution
    # cause failure. The original DSM is additionally fully rehashed afterward.
    if any((p.stat().st_size, p.stat().st_mtime_ns) != source_stat[str(p)] for p in inputs):
        raise ValueError('Input changed during regularization')
    if sha(args.dsm) != identity['inputs'][str(Path(args.dsm).resolve())]:
        raise ValueError('Native source DSM content changed during regularization')
    with temporary.open('rb') as stream:
        os.fsync(stream.fileno())
    output_sha = sha(temporary)
    os.replace(temporary, output)
    sync_directory(output.parent)
    result = dict(identity=identity, output=str(output.resolve()), output_sha256=output_sha,
        complete=True, processing_transform=list(cg), processing_shape=list(coarse.shape),
        translation=origin.tolist(), terrain_crop_sha256=hashlib.sha256(terrain.array.tobytes()).hexdigest(),
        terrain_metadata=terrain.metadata, diagnostic=diagnostic, native=native,
        elapsed_seconds=time.time()-start,
        limitations=['Experimental regularization; no automatic promotion or surveyed-accuracy claim.',
            'Bare-earth terrain is not canopy/roof truth; a zero datum offset is explicit and unverified.',
            'Range-bin interpolation approximates the nonlinear range kernel; affine residual invariance is separately tested.',
            'Step/finite guards can preserve native artifacts as well as genuine structures; downstream paired/photo/coverage validation is required.',
            'No holdouts, window labels, reference XY or three-flight per-vertex gate enter fitting.'])
    atomic_json(receipt, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['dsm', 'terrain-gpkg', 'transform-json', 'output', 'receipt']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--crs', required=True)
    for name, default in [('spacing-m', 1.), ('sigma-xy-m', 10.), ('sigma-residual-m', 3.),
                          ('max-correction-m', 3.), ('edge-jump-m', 3.), ('taper-m', 5.),
                          ('dtm-height-offset-m', 0.)]:
        parser.add_argument('--'+name, type=float, default=default)
    parser.add_argument('--workers', type=int, default=2)
    result = run(parser.parse_args())
    print(json.dumps({k: result[k] for k in ['complete', 'output', 'output_sha256', 'diagnostic', 'native', 'elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
