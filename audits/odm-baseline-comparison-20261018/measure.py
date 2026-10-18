"""Read-only baseline comparison: streamed 1m masks and small fixed RGB patches.

No full-resolution raster arrays, fitting of reconstruction, or file mutation.
"""
from pathlib import Path
import json, math, time
import cv2
import numpy as np
from osgeo import gdal
from PIL import Image, ImageDraw

gdal.SetCacheMax(64<<20)
cv2.setNumThreads(1)
BASE=Path('/opt/dlami/nvme/eitan_recon/region-runs')
OUT=BASE/'eitan-integrated-certification-20261018-v1/baseline-comparison'
OUT.mkdir(exist_ok=True)
PATHS={
 'old_fast':BASE/'eitan-consolidated-five-proven-20261018/odm_input/odm_orthophoto/odm_orthophoto.tif',
 'new_fast':BASE/'eitan-integrated-five-20261018-v1/fast/odm_input/odm_orthophoto/odm_orthophoto.tif',
 'old_dense':BASE/'eitan-consolidated-five-proven-dense-20261018/odm_input/odm_orthophoto/odm_orthophoto.tif',
 'new_dense':BASE/'eitan-integrated-five-20261018-v1/dense/odm_input/odm_orthophoto/odm_orthophoto.tif'}
DATA={k:gdal.Open(str(p)) for k,p in PATHS.items()}
BOUNDS={}
for k,ds in DATA.items():
    gt=ds.GetGeoTransform();assert ds.RasterCount==4 and gt[2]==gt[4]==0
    BOUNDS[k]=[gt[0],gt[3]+ds.RasterYSize*gt[5],gt[0]+ds.RasterXSize*gt[1],gt[3]]
union=[math.floor(min(b[0] for b in BOUNDS.values())),math.floor(min(b[1] for b in BOUNDS.values())),math.ceil(max(b[2] for b in BOUNDS.values())),math.ceil(max(b[3] for b in BOUNDS.values()))]


def read_band(ds,i,x=0,y=0,w=None,h=None):
    w=ds.RasterXSize if w is None else w;h=ds.RasterYSize if h is None else h
    raw=ds.GetRasterBand(i).ReadRaster(x,y,w,h,buf_type=gdal.GDT_Byte)
    if raw is None:raise RuntimeError('GDAL read failed')
    return np.frombuffer(raw,np.uint8).reshape(h,w)


def native_mask(key,xs,ys):
    ds=DATA[key];gt=ds.GetGeoTransform()
    ix=np.floor((np.asarray(xs)-gt[0])/gt[1]).astype(int)
    iy=np.floor((np.asarray(ys)-gt[3])/gt[5]).astype(int)
    vx=(ix>=0)&(ix<ds.RasterXSize);vy=(iy>=0)&(iy<ds.RasterYSize)
    out=np.zeros((len(ys),len(xs)),bool)
    if not vx.any() or not vy.any():return out
    x0,x1=int(ix[vx].min()),int(ix[vx].max());y0,y1=int(iy[vy].min()),int(iy[vy].max())
    assert max(x1-x0+1,y1-y0+1)<=650, 'Read exceeds native alpha block budget'
    pixels=read_band(ds,4,x0,y0,x1-x0+1,y1-y0+1)
    out[np.ix_(vy,vx)]=pixels[np.ix_(iy[vy]-y0,ix[vx]-x0)]>127
    return out


def mask_at(key,x,y):
    return bool(native_mask(key,[x],[y])[0,0])


def coverage():
    counts={k:dict(old_valid=0,new_valid=0,both=0,lost=0,gained=0) for k in ('fast','dense')}
    w,h=int(union[2]-union[0]),int(union[3]-union[1])
    lost_tiles={'fast':[],'dense':[]}
    # Never retain the complete mask grid as an array.
    for y in range(0,h,32):
        for x in range(0,w,32):
            xs=union[0]+np.arange(x,min(x+32,w))+.5;ys=union[3]-np.arange(y,min(y+32,h))-.5
            masks={k:native_mask(k,xs,ys) for k in DATA}
            for kind,c in counts.items():
                a,b=masks['old_'+kind],masks['new_'+kind]
                for key,mask in [('old_valid',a),('new_valid',b),('both',a&b),('lost',a&~b),('gained',b&~a)]:c[key]+=int(mask.sum())
                if np.sum(a&~b)>64:lost_tiles[kind].append(dict(center_utm=[float(np.mean(xs)),float(np.mean(ys))],lost_m2=int(np.sum(a&~b)),old_valid_m2=int(a.sum()),new_valid_m2=int(b.sum())))
        if y%320==0:print('mask rows',y,'/',h,flush=True)
    for c in counts.values():
        c['old_area_retained_fraction']=c['both']/c['old_valid'];c['new_area_change_fraction']=c['new_valid']/c['old_valid']-1
    return dict(grid_m=1,threshold_alpha=127,units='approximately m2; nearest samples at 1m grid centres, not surveyed or independently verified photographic support',bounds_utm=union,products=counts,worst_loss_tiles={k:sorted(v,key=lambda r:-r['lost_m2'])[:8] for k,v in lost_tiles.items()})


def patch(key,x,y,side=16):
    ds=gdal.Warp('',DATA[key],format='MEM',outputBounds=[x-side/2,y-side/2,x+side/2,y+side/2],width=320,height=320,srcAlpha=True,dstAlpha=True,resampleAlg='bilinear',warpMemoryLimit=16)
    rgba=np.dstack([read_band(ds,i) for i in (1,2,3,4)])
    return rgba


def ssim(a,b,mask):
    a=a.astype(np.float32);b=b.astype(np.float32)
    ma=cv2.GaussianBlur(a,(11,11),1.5);mb=cv2.GaussianBlur(b,(11,11),1.5)
    va=np.maximum(0,cv2.GaussianBlur(a*a,(11,11),1.5)-ma*ma);vb=np.maximum(0,cv2.GaussianBlur(b*b,(11,11),1.5)-mb*mb)
    cov=cv2.GaussianBlur(a*b,(11,11),1.5)-ma*mb
    value=((2*ma*mb+6.5025)*(2*cov+58.5225))/((ma*ma+mb*mb+6.5025)*(va+vb+58.5225))
    return float(np.mean(value[mask]))


def measure(a,b):
    valid=(a[:,:,3]>250)&(b[:,:,3]>250)
    # Pixel black is reported separately; transparency alone can include interpolated fill.
    result=dict(old_valid_fraction=float(np.mean(a[:,:,3]>127)),new_valid_fraction=float(np.mean(b[:,:,3]>127)),common_valid_fraction=float(valid.mean()))
    if valid.mean()<.8:return dict(result,status='insufficient_common_valid_area')
    gray_a=cv2.cvtColor(a[:,:,:3],cv2.COLOR_RGB2GRAY);gray_b=cv2.cvtColor(b[:,:,:3],cv2.COLOR_RGB2GRAY)
    sift=cv2.SIFT_create(nfeatures=1200)
    ka,da=sift.detectAndCompute(gray_a,valid.astype(np.uint8)*255);kb,db=sift.detectAndCompute(gray_b,valid.astype(np.uint8)*255)
    result.update(old_keypoints=len(ka),new_keypoints=len(kb))
    if da is None or db is None:return dict(result,status='insufficient_features')
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    def ratio(d1,d2):return {m.queryIdx:m.trainIdx for pair in matcher.knnMatch(d1,d2,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance}
    ab,ba=ratio(da,db),ratio(db,da);pairs=[(i,j) for i,j in ab.items() if ba.get(j)==i]
    result['mutual_ratio_matches']=len(pairs)
    if len(pairs)<12:return dict(result,status='insufficient_matches')
    src=np.float32([ka[i].pt for i,j in pairs]);dst=np.float32([kb[j].pt for i,j in pairs])
    affine,inliers=cv2.estimateAffine2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2,maxIters=3000,confidence=.999,refineIters=10)
    if affine is None:return dict(result,status='affine_failed')
    good=inliers.ravel().astype(bool);n=int(good.sum());fraction=n/len(pairs);hull=float(cv2.contourArea(cv2.convexHull(src[good]))/(320*320)) if n>=3 else 0
    result.update(inliers=n,inlier_fraction=fraction,inlier_hull_fraction=hull)
    if n<12 or fraction<.5 or hull<.05:return dict(result,status='weak_geometry')
    pred=src@affine[:,:2].T+affine[:,2];resid=np.linalg.norm(pred-dst,axis=1)[good]
    centre=np.array([159.5,159.5]);shift=affine[:,:2]@centre+affine[:,2]-centre
    u,scale,vt=np.linalg.svd(affine[:,:2]);rot=u@vt
    if np.linalg.det(rot)<0:return dict(result,status='reflection')
    aligned=cv2.warpAffine(gray_b,affine,(320,320),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    aligned_mask=cv2.warpAffine((b[:,:,3]>250).astype(np.uint8),affine,(320,320),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    mask=cv2.erode(((a[:,:,3]>250)&(aligned_mask>0)).astype(np.uint8),np.ones((11,11),np.uint8))>0
    if mask.mean()<.6:return dict(result,status='insufficient_aligned_area')
    la=cv2.Laplacian(gray_a,cv2.CV_32F);lb=cv2.Laplacian(aligned,cv2.CV_32F)
    # Interpolation affects high frequencies; compare also unaligned, equal-grid gradients.
    edge_a=cv2.magnitude(cv2.Sobel(gray_a,cv2.CV_32F,1,0),cv2.Sobel(gray_a,cv2.CV_32F,0,1))
    edge_b=cv2.magnitude(cv2.Sobel(gray_b,cv2.CV_32F,1,0),cv2.Sobel(gray_b,cv2.CV_32F,0,1))
    result.update(status='measured',affine_old_to_new_pixels=affine.tolist(),centre_displacement_m=float(np.linalg.norm(shift)*.05),centre_displacement_xy_m=(shift*.05).tolist(),rotation_deg=float(math.degrees(math.atan2(rot[1,0],rot[0,0]))),principal_scales=scale.tolist(),inlier_residual_median_px=float(np.median(resid)),aligned_ssim=ssim(gray_a,aligned,mask),raw_ssim=ssim(gray_a,gray_b,valid),gradient_energy_ratio=float(np.mean(edge_b[valid]**2)/max(1e-6,np.mean(edge_a[valid]**2))),old_black_fraction=float(np.mean((gray_a<4)&valid)),new_black_fraction=float(np.mean((gray_b<4)&valid)))
    return result


def quantiles(values):
    return {k:float(v) for k,v in zip(('p10','median','p90','min','max'),np.percentile(values,[10,50,90,0,100]))} if values else None


def main():
    started=time.time();report=dict(schema='eitan-fixed-patch-ortho-comparison-v1',paths={k:str(v) for k,v in PATHS.items()},coverage=coverage(),patches=[],limits='Raster correspondence and texture measures are not independent geographic truth; vegetation/seam choices can differ. Alpha validity does not prove geometric support.')
    (OUT/'coverage.json').write_text(json.dumps(report['coverage'],indent=2)+'\n');print('Coverage',json.dumps(report['coverage']),flush=True)
    # Freeze regular sites from the earlier accepted FAST extent, regardless of new texture.
    b=BOUNDS['old_fast'];sites=[]
    for iy,y in enumerate(np.linspace(b[1]+40,b[3]-40,7)):
        for ix,x in enumerate(np.linspace(b[0]+40,b[2]-40,7)):
            if mask_at('old_fast',x,y):sites.append((f'grid-{iy}-{ix}',float(x),float(y)))
    regions=json.loads(Path('/workspace/experiments/20261015-diagnosis/geometry.json').read_text())['regions']
    sites += [(f'weak-{r["id"]}',(r['bounds_utm'][0]+r['bounds_utm'][2])/2,(r['bounds_utm'][1]+r['bounds_utm'][3])/2) for r in regions]
    for kind in ('fast','dense'):
        for label,x,y in sites:
            a,b=patch('old_'+kind,x,y),patch('new_'+kind,x,y)
            metrics=measure(a,b);entry=dict(product=kind,site=label,center_utm=[x,y],side_m=16,pixel_size_m=.05,**metrics);report['patches'].append(entry)
            if metrics['status']=='measured' or label.startswith('weak'):
                images=[Image.fromarray(z[:,:,:3]).resize((200,200)) for z in (a,b)]
                canvas=Image.new('RGB',(400,225),(25,25,25));draw=ImageDraw.Draw(canvas);draw.text((4,5),f'{kind} {label}: old / new',fill='white')
                canvas.paste(images[0],(0,25));canvas.paste(images[1],(200,25));canvas.save(OUT/f'{kind}-{label}.jpg',quality=92)
            print(kind,label,metrics['status'],metrics.get('centre_displacement_m'),flush=True)
    report['summary']={}
    for kind in ('fast','dense'):
        rows=[r for r in report['patches'] if r['product']==kind];valid=[r for r in rows if r['status']=='measured']
        report['summary'][kind]=dict(sites=len(rows),measured=len(valid),status_counts={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})},metrics={k:quantiles([r[k] for r in valid]) for k in ('centre_displacement_m','rotation_deg','inlier_residual_median_px','aligned_ssim','raw_ssim','gradient_energy_ratio')})
    report['elapsed_seconds']=time.time()-started
    (OUT/'measurements.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('Summary',json.dumps(report['summary']),flush=True)


if __name__=='__main__':main()
