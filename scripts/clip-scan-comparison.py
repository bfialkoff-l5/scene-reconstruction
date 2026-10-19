#!/usr/bin/env python3
"""Put paired fast renders on the accepted baseline's fixed AOI and pixel grid.

Native automatic crop outputs are retained. This only clips existing rendered
pixels; it neither adjusts geometry nor fits or registers image content.
"""
import argparse
import hashlib
import json
from pathlib import Path
from osgeo import gdal


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-run',type=Path,required=True)
    parser.add_argument('--fast-run','--product-run',dest='fast_run',type=Path,required=True)
    parser.add_argument('--baseline-mode',choices=('fast','dense'),default='fast')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    baseline=args.baseline_run/f'deliverables/{args.baseline_mode}-ortho.tif'
    cutline=args.baseline_run/args.baseline_mode/'odm_input/odm_georeferencing/odm_georeferenced_model.bounds.gpkg'
    native=args.fast_run/'odm_input/odm_orthophoto/odm_orthophoto.tif'
    source=native.with_name('odm_orthophoto.original.tif')
    receipt=json.loads((args.fast_run/'result.json').read_text())
    if sha(native)!=receipt['ortho_sha256']:
        raise ValueError('Native fast product changed')
    inputs=dict(native_crop_sha256=sha(native),render_sha256=sha(source),
                baseline_sha256=sha(baseline),cutline_sha256=sha(cutline))
    metadata=args.output.with_suffix('.json')
    if metadata.exists():
        previous=json.loads(metadata.read_text())
        if previous['inputs']!=inputs or previous['sha256']!=sha(args.output):
            raise ValueError('Completed fixed-AOI product differs')
        print('Verified fixed-AOI product',args.output)
        return
    if args.output.exists():
        raise ValueError('Partial fixed-AOI output exists')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    ds=gdal.Open(str(baseline)); gt=ds.GetGeoTransform()
    if gt[2]!=0 or gt[4]!=0:
        raise ValueError('Expected north-up baseline grid')
    bounds=[gt[0],gt[3]+gt[5]*ds.RasterYSize,gt[0]+gt[1]*ds.RasterXSize,gt[3]]
    gdal.SetCacheMax(256<<20)
    output=gdal.Warp(str(args.output),str(source),format='GTiff',
        dstSRS=ds.GetProjection(),outputBounds=bounds,width=ds.RasterXSize,height=ds.RasterYSize,
        cutlineDSName=str(cutline),cropToCutline=False,dstAlpha=True,
        resampleAlg='bilinear',warpMemoryLimit=128<<20,multithread=False,
        creationOptions=['TILED=YES','COMPRESS=DEFLATE','PREDICTOR=2','BIGTIFF=IF_SAFER','NUM_THREADS=2'])
    if output is None:
        raise ValueError('Fixed-AOI warp failed')
    output.BuildOverviews('AVERAGE',[2,4,8,16,32])
    output=None
    out=gdal.Open(str(args.output))
    if out.RasterXSize!=ds.RasterXSize or out.RasterYSize!=ds.RasterYSize or max(abs(a-b) for a,b in zip(out.GetGeoTransform(),gt))>1e-9:
        raise ValueError('Fixed output grid mismatch')
    metadata.write_text(json.dumps(dict(schema='scan-fixed-aoi-preview-v1',inputs=inputs,
        sha256=sha(args.output),output=str(args.output),native_crop=str(native),
        source_render=str(source),baseline=str(baseline),cutline=str(cutline),
        width=out.RasterXSize,height=out.RasterYSize,geotransform=gt,
        fitted_image_alignment=False,new_geometry_or_pixels_invented=False),indent=2)+'\n')
    print('Completed fixed-AOI preview',args.output)


if __name__=='__main__':
    main()
