#!/usr/bin/env python3
"""Bounded deterministic georeferenced crop review; no fitted image alignment."""
import argparse
import gzip
import json
from pathlib import Path
from html import escape

import numpy as np
from osgeo import gdal
from PIL import Image, ImageDraw


def main():
    gdal.SetCacheMax(128<<20)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('controls','baseline','scan','reference','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--control',type=Path)
    parser.add_argument('--baseline-label',default='Accepted baseline fast ortho')
    parser.add_argument('--scan-label',default='SCAN XY BA')
    parser.add_argument('--product-label',default='fast-ortho preview')
    parser.add_argument('--windows-json',type=Path,help='Previously recorded bounds; does not select or weight SCAN controls')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    controls=json.load(gzip.open(args.controls,'rt'))
    cells=sorted({tuple(r['geographic_cell']) for r in controls if r['split']=='both_holdout'})
    candidates=np.array([np.median([r['world_xyz'][:2] for r in controls
        if tuple(r['geographic_cell'])==cell and r['split']=='both_holdout'],axis=0) for cell in cells])
    baseline_ds=gdal.Open(str(args.baseline))
    valid=[]
    for center in candidates:
        crop=gdal.Warp('',baseline_ds,format='MEM',dstSRS='EPSG:32636',
            outputBounds=[center[0]-40,center[1]-40,center[0]+40,center[1]+40],
            width=32,height=32,resampleAlg='nearest')
        rgb=np.stack([np.frombuffer(crop.GetRasterBand(b).ReadRaster(buf_type=gdal.GDT_Byte),np.uint8)
                      for b in (1,2,3)],axis=-1)
        if np.mean(np.any(rgb>0,axis=1))>=.9:
            valid.append(center)
    xy=np.array(valid)
    if not len(xy):
        raise ValueError('No both-heldout windows within baseline coverage')
    # Six geographically spread centers picked without inspecting raster content.
    lo,hi=np.percentile(xy,[10,90],axis=0)
    picked=[]
    for fy in (.2,.8):
        for fx in (.1,.5,.9):
            target=lo+(hi-lo)*[fx,fy]
            order=np.argsort(np.linalg.norm(xy-target,axis=1),kind='stable')
            remaining=[int(i) for i in order if int(i) not in picked]
            if remaining:
                picked.append(remaining[0])
    sources=[(args.baseline_label,args.baseline)]
    if args.control:
        sources.append(('Image-only BA control',args.control))
    sources.extend([(args.scan_label,args.scan),('Reference map',args.reference)])
    datasets=[gdal.Open(str(path)) for _,path in sources]
    if any(ds is None for ds in datasets):
        raise ValueError('Unreadable source')
    gt=baseline_ds.GetGeoTransform()
    bounds=[gt[0],gt[3]+baseline_ds.RasterYSize*gt[5],
            gt[0]+baseline_ds.RasterXSize*gt[1],gt[3]]
    coverage=[]
    baseline_mask=None
    for i,((label,_),ds) in enumerate(zip(sources,datasets)):
        if label=='Reference map':
            continue
        thumbnail=gdal.Warp('',ds,format='MEM',dstSRS='EPSG:32636',outputBounds=bounds,
                            width=600,height=600,resampleAlg='nearest')
        rgb=np.stack([np.frombuffer(thumbnail.GetRasterBand(b).ReadRaster(buf_type=gdal.GDT_Byte),
                     np.uint8).reshape(600,600) for b in (1,2,3)],axis=-1)
        mask=np.any(rgb>0,axis=-1)
        if baseline_mask is None:
            baseline_mask=mask
        name=f'overview-{i+1}.png'
        Image.fromarray(rgb).save(args.output/name)
        coverage.append(dict(label=label,image=name,nonblack_pixels=int(mask.sum()),
            baseline_nonblack_lost_fraction=float(np.mean(~mask[baseline_mask])),
            scope='Approximate coverage on a common 600x600 nearest-neighbor thumbnail; not a full-resolution pixel audit.'))
    windows=[dict(name=f'grid-{n}',bounds_utm=[xy[i,0]-40,xy[i,1]-40,xy[i,0]+40,xy[i,1]+40])
             for n,i in enumerate(picked,1)]
    recorded=None
    if args.windows_json:
        recorded=json.loads(args.windows_json.read_text())
        windows=recorded['windows']
    records=[]
    for n,window in enumerate(windows,1):
        bounds=window['bounds_utm']
        span=np.array(bounds[2:])-bounds[:2]
        if not np.isfinite(bounds).all() or np.any(span<=0):
            raise ValueError('Invalid recorded window')
        center=(np.array(bounds[:2])+bounds[2:])/2
        width,height=np.maximum(1,np.rint(360*span/max(span)).astype(int))
        panel=Image.new('RGB',(360*len(sources),398),'#18202b')
        draw=ImageDraw.Draw(panel)
        for col,((label,path),ds) in enumerate(zip(sources,datasets)):
            crop=gdal.Warp('',ds,format='MEM',dstSRS='EPSG:32636',outputBounds=bounds,
                width=int(width),height=int(height),resampleAlg='bilinear',multithread=False,
                warpMemoryLimit=64*1024*1024,dstAlpha=True,overviewLevel='NONE')
            if crop is None:
                raise ValueError('Crop failed')
            # ReadRaster avoids the pinned GDAL array extension's NumPy-1 ABI;
            # all buffers are bounded to at most 360x360 bytes per band.
            rgb=np.stack([np.frombuffer(crop.GetRasterBand(b).ReadRaster(buf_type=gdal.GDT_Byte),
                dtype=np.uint8).reshape(height,width) for b in (1,2,3)],axis=-1)
            panel.paste(Image.fromarray(rgb),(360*col+(360-width)//2,22+(360-height)//2))
            draw.text((360*col+6,5),label,fill='white')
            # Common fixed map grid, without any per-image transformation.
            draw.line((360*col+180,22,360*col+180,382),fill='#ff3864',width=1)
            draw.line((360*col,202,360*(col+1)-1,202),fill='#ff3864',width=1)
        draw.text((6,385),f'{window["name"]}: UTM 36N {center[0]:.0f}, {center[1]:.0f}; {span[0]:.1f} x {span[1]:.1f} m; fixed map coordinates',fill='white')
        filename=f'crop-{n:02d}.png'
        panel.save(args.output/filename)
        records.append(dict(name=window['name'],image=filename,center_utm_xy=center.tolist(),bounds_utm=bounds,source_panel_pixels=[int(width),int(height)]))
    manifest=dict(policy='Up to six 80m crops, centers at median control positions in both-heldout 100m map blocks with at least 90% baseline coverage on a 32px thumbnail; deterministic spread near a 3x2 grid; no semantic selection or fitted image alignment.',
        output_panel_pixels=[360,360],crop_overview_policy='NONE: same full-resolution bilinear sampling for every source; avoids pyramid-induced sharpness differences',sources=[dict(label=label,path=str(path),
            width=ds.RasterXSize,height=ds.RasterYSize) for (label,path),ds in zip(sources,datasets)],
        crops=records,coverage=coverage,vertical_datum=f'Unverified. No SCAN altitude prior; product: {args.product_label}. Accepted baseline unchanged.')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if recorded is not None:
        manifest['policy']='Reused previously recorded review bounds, without fitted image alignment or SCAN control selection changes.'
        manifest['recorded_windows']=recorded
        (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (args.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>SCAN ortho comparison</title><style>body{background:#18202b;color:white;font:16px sans-serif}img{max-width:100%;display:block;margin:20px 0}</style><h1>SCAN ortho comparison</h1><p>'+escape(manifest['policy'])+'</p><p>'+escape(manifest['vertical_datum'])+'</p>'+''.join(f'<img src="{r["image"]}">' for r in records))
    print(args.output/'index.html')


if __name__=='__main__':
    main()
