#!/usr/bin/env python3
"""Bounded common-grid product review; diagnostic local shifts are never applied."""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np
from osgeo import gdal
from PIL import Image,ImageDraw


def crop(ds,bounds,size):
    out=gdal.Warp('',ds,format='MEM',dstSRS='EPSG:32636',outputBounds=bounds,
        width=size,height=size,resampleAlg='bilinear',overviewLevel='NONE',
        multithread=False,warpMemoryLimit=32<<20,dstAlpha=True)
    if out is None:raise ValueError('Bounded raster read failed')
    bands=[np.frombuffer(out.GetRasterBand(b).ReadRaster(buf_type=gdal.GDT_Byte),np.uint8).reshape(size,size) for b in (1,2,3)]
    rgb=np.stack(bands,axis=-1)
    alpha=np.frombuffer(out.GetRasterBand(out.RasterCount).ReadRaster(buf_type=gdal.GDT_Byte),np.uint8).reshape(size,size)
    # Native ortho cutline alpha can stay opaque over zero-RGB renderer holes.
    # Treat that exact background value as absent visible imagery too.
    return rgb,(alpha>0)&np.any(rgb!=0,axis=-1)


def displacement(source,reference,mask,metres_per_pixel):
    # Uniform feature treatment, with descriptor and local geometric validity
    # checks. The affine model is diagnostic only; no output image is transformed.
    detector=cv2.SIFT_create(nfeatures=1500)
    valid=mask.astype(np.uint8)*255
    a,da=detector.detectAndCompute(cv2.cvtColor(source,cv2.COLOR_RGB2GRAY),valid)
    b,db=detector.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_RGB2GRAY),valid)
    if da is None or db is None:return dict(valid=False,reason='Insufficient descriptors')
    matches=cv2.BFMatcher().knnMatch(da,db,k=2)
    good=[m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance<.7*n.distance]
    if len(good)<8:return dict(valid=False,reason='Fewer than eight descriptor matches',matches=len(good))
    src=np.array([a[m.queryIdx].pt for m in good],np.float32)
    dst=np.array([b[m.trainIdx].pt for m in good],np.float32)
    cv2.setRNGSeed(20261115)
    matrix,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.,maxIters=3000,confidence=.999)
    if matrix is None:return dict(valid=False,reason='No local geometric fit')
    keep=inliers.ravel().astype(bool);n=int(keep.sum())
    scale=float(np.hypot(matrix[0,0],matrix[1,0]));yaw=float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0])))
    extent=np.ptp(src[keep],axis=0)*metres_per_pixel
    delta=(dst[keep]-src[keep])*metres_per_pixel
    vector=np.median(delta,axis=0)
    if n<8 or n/len(good)<.3 or not .95<=scale<=1.05 or abs(yaw)>3 or min(extent)<15 or np.linalg.norm(vector)>20:
        return dict(valid=False,reason='Local fit fails support/scale/rotation/displacement guards',inliers=n,matches=len(good),scale=scale,yaw_deg=yaw)
    return dict(valid=True,inliers=n,matches=len(good),east_correction_m=float(vector[0]),north_correction_m=float(-vector[1]),
        median_match_displacement_m=float(np.median(np.linalg.norm(delta,axis=1))),
        residual_spread_m=float(np.median(np.linalg.norm(delta-vector,axis=1))),scale=scale,yaw_deg=yaw,
        caution='Feature-based diagnostic versus a 0.5m reference, not surveyed accuracy; seasonal appearance and elevated objects can affect it.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();spec=json.loads(args.manifest.read_text());out=args.output;out.mkdir(parents=True,exist_ok=True)
    gdal.SetCacheMax(128<<20);cv2.setNumThreads(1)
    products=spec['products'];datasets={p['id']:gdal.Open(p['path']) for p in products}
    metadata={}
    for p in products:
        ds=datasets[p['id']];gt=ds.GetGeoTransform()
        metadata[p['id']]=dict(path=p['path'],width=ds.RasterXSize,height=ds.RasterYSize,
            geotransform=gt,projection=ds.GetProjection(),bands=ds.RasterCount)
    (out/'raster-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    records=[];contact=[]
    for index,w in enumerate(spec['windows']):
        bounds=w['bounds_utm'];span=np.array(bounds[2:])-bounds[:2]
        if np.any(span<=0) or not np.isfinite(bounds).all() or max(span)>200:
            raise ValueError('Window exceeds the bounded 200m review policy')
        if abs(span[0]-span[1])>1e-6:raise ValueError('Review windows must be square')
        arrays={};masks={};files={}
        for product in products:
            pid=product['id'];rgb,mask=crop(datasets[pid],bounds,512)
            arrays[pid]=rgb;masks[pid]=mask
            filename=f'{index:02d}-{pid}.png';Image.fromarray(rgb).save(out/filename);files[pid]=filename
        reference=spec['reference_id'];diagnostics={}
        # Measure at 0.5m to match the coarsest source, regardless of display zoom.
        measure_size=max(32,int(round(span[0]/.5)))
        ref,ref_mask=crop(datasets[reference],bounds,measure_size)
        for product in products:
            pid=product['id']
            if pid==reference:continue
            rgb,mask=crop(datasets[pid],bounds,measure_size)
            diagnostics[pid]=displacement(rgb,ref,mask&ref_mask,span[0]/measure_size)
        record=dict(w,files=files,coverage={p:float(m.mean()) for p,m in masks.items()},diagnostics=diagnostics)
        records.append(record)
        if index<6:
            panel=Image.new('RGB',(256*len(products),280),'#17212b');draw=ImageDraw.Draw(panel)
            for col,p in enumerate(products):
                panel.paste(Image.fromarray(arrays[p['id']]).resize((256,256)),(col*256,24))
                draw.text((col*256+4,5),p['label'],fill='white')
            fn=f'contact-{index:02d}.png';panel.save(out/fn);contact.append(fn)
    summary={}
    for p in products:
        pid=p['id'];valid=[w['diagnostics'][pid] for w in records if pid in w['diagnostics'] and w['diagnostics'][pid]['valid']]
        summary[pid]=dict(valid_windows=len(valid),total_windows=len(records),
            median_window_displacement_m=float(np.median([v['median_match_displacement_m'] for v in valid])) if valid else None)
    paired=[w for w in records if all(w['diagnostics'].get(p,{}).get('valid') for p in ('control','candidate'))]
    paired_summary=dict(common_valid_windows=len(paired),total_windows=len(records),
        windows=[dict(name=w['name'],control_m=w['diagnostics']['control']['median_match_displacement_m'],
                      candidate_m=w['diagnostics']['candidate']['median_match_displacement_m']) for w in paired])
    result=dict(review_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),policy='Fixed geographic windows, bounded <=512px reads; no fitted image alignment applied. Display 512px; displacement measured at reference 0.5m scale. Product labels identify each surface method; compare matching methods when attributing an effect.',
        products=products,metadata=metadata,windows=records,summary=summary,paired_summary=paired_summary,contact_sheets=contact,
        default_pair=spec.get('default_pair',['control','candidate']),
        coverage_definition='Fraction with nonzero alpha AND at least one nonzero RGB channel. Exact black renderer background is excluded; this measures visible imagery, not geometric truth. Very dark nonzero imagery remains valid.',
        warning='Summary populations can differ. Compare individual common valid windows, report failures, and visually check seam/coverage behavior. These diagnostics alone do not certify improvement.')
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    payload=json.dumps(result).replace('<','\\u003c')
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dvira reconstruction comparison</title>
<style>body{margin:0;background:#111923;color:#e7edf5;font:15px system-ui}header,section{padding:16px}header{position:sticky;top:0;background:#111923;z-index:2;border-bottom:1px solid #40536b}h1{font-size:20px;margin:0 0 8px}p{max-width:1100px;line-height:1.5}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap}select,button{background:#24334a;color:white;padding:8px;border:1px solid #687a92;border-radius:5px}input{width:220px}.panels{display:flex;gap:16px;flex-wrap:wrap}.panel{width:min(512px,95vw)}.stage{position:relative;width:100%;aspect-ratio:1;background:#000}.stage img{position:absolute;width:100%;height:100%;object-fit:contain;image-rendering:auto}.grid{pointer-events:none;position:absolute;inset:0;background:linear-gradient(transparent 49.9%,#f5727480 50%,transparent 50.1%),linear-gradient(90deg,transparent 49.9%,#f5727480 50%,transparent 50.1%)}#detail{font-family:monospace;white-space:pre-wrap;max-width:1100px}a{color:#a9d4ff}.badge{color:#ffd59a}small{color:#b3c4d6}</style>
<header><h1>Dvira: reconstruction product comparison</h1><div class="controls"><label>Window <select id="window"></select></label><button id="previous">←</button><button id="next">→</button><label>Reconstruction opacity <input id="opacity" type="range" min="0" max="100" value="100"></label><button id="blink">Blink A/B</button><button id="matching">Control / candidate</button><button id="boundary">Boundary test</button><a href="/static/review/index.html#site=dvira&variant=scan&view=ortho">Return to full viewer</a></div></header>
<section><p class="badge">COMPARISON_LABEL</p><p>All panels use identical map coordinates. Lower opacity exposes the reference underneath. No local shift, rotation or warp has been applied. Display windows are bounded; use the main viewer for full-site navigation.</p><div class="panels"><div class="panel"><select id="left"></select><div class="stage"><img class="ref"><img id="a"><div class="grid"></div></div></div><div class="panel"><select id="right"></select><div class="stage"><img class="ref"><img id="b"><div class="grid"></div></div></div></div><p id="location"></p><p><a href="surface-report.html">Read the findings and surface-based measurements</a></p><details><summary>Per-window measurement details</summary><div id="detail"></div></details><p><a href="manifest.json">Coordinates, source identities and per-window diagnostics</a> · <a href="raster-metadata.json">Raster metadata</a></p><p><small>The reference is 0.5m imagery. Feature-fit displacement is diagnostic and can be affected by seasonal appearance and elevated objects. Failed fits remain reported. Assess road continuity, doubled edges, seams and holes alongside these numbers.</small></p></section>
<script>const data=PAYLOAD;const $=id=>document.getElementById(id);$('boundary').hidden=!data.products.some(p=>p.id==='fixed');let timer=null;data.windows.forEach((w,i)=>$('window').add(new Option(w.name,i)));for(const id of ['left','right'])data.products.forEach(p=>$(id).add(new Option(p.label,p.id)));$('left').value=data.default_pair[0];$('right').value=data.default_pair[1];function update(){const w=data.windows[+$('window').value];document.querySelectorAll('.ref').forEach(im=>im.src=w.files.reference);$('a').src=w.files[$('left').value];$('b').src=w.files[$('right').value];for(const id of ['a','b'])$(id).style.opacity=$('opacity').value/100;$('location').textContent=w.name+' · UTM36N '+w.bounds_utm.join(', ')+' · '+(w.reason||'Recorded geographic window');$('detail').textContent=JSON.stringify({coverage:w.coverage,reference_displacement_diagnostics:w.diagnostics},null,2);}for(const id of ['window','left','right'])$(id).onchange=update;$('opacity').oninput=update;$('matching').onclick=()=>{$('left').value='control';$('right').value='candidate';update();};$('boundary').onclick=()=>{$('left').value='candidate';$('right').value='fixed';update();};function step(n){$('window').value=(+$('window').value+n+data.windows.length)%data.windows.length;update();}$('previous').onclick=()=>step(-1);$('next').onclick=()=>step(1);$('blink').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('blink').textContent='Blink A/B';update();return;}let flip=false;timer=setInterval(()=>{flip=!flip;const w=data.windows[+$('window').value];$('a').src=w.files[$(flip?'right':'left').value];},650);$('blink').textContent='Stop blinking';};document.onkeydown=e=>{if(['INPUT','SELECT'].includes(e.target.tagName))return;if(e.key==='ArrowRight')step(1);if(e.key==='ArrowLeft')step(-1);};update();</script></html>'''
    comparison=' versus '.join(p['label'] for key in result['default_pair'] for p in products if p['id']==key)
    (out/'index.html').write_text(html.replace('COMPARISON_LABEL',escape(comparison)).replace('PAYLOAD',payload))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
