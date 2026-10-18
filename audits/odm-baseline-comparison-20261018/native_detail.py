"""Unresampled native-pixel texture proxies; avoids comparison-warp phase bias."""
from measure import DATA,OUT,read_band
import cv2,json
import numpy as np

report=json.loads((OUT/'measurements.json').read_text());rows=[]
for entry in report['patches']:
    kind=entry['product'];x,y=entry['center_utm'];images=[]
    for prefix in ('old_','new_'):
        ds=DATA[prefix+kind];gt=ds.GetGeoTransform();cx=int((x-gt[0])/gt[1]);cy=int((y-gt[3])/gt[5]);x0,y0=cx-160,cy-160
        if x0<0 or y0<0 or x0+320>ds.RasterXSize or y0+320>ds.RasterYSize:break
        rgba=np.dstack([read_band(ds,i,x0,y0,320,320) for i in (1,2,3,4)]);images.append(rgba)
    if len(images)!=2:continue
    a,b=images;valid=cv2.erode(((a[:,:,3]>250)&(b[:,:,3]>250)).astype(np.uint8),np.ones((9,9),np.uint8))>0
    if valid.mean()<.8:continue
    gray=[cv2.cvtColor(im[:,:,:3],cv2.COLOR_RGB2GRAY).astype(np.float32) for im in images]
    metrics={}
    for sigma in (0.,1.,2.):
        energy=[]
        for im in gray:
            if sigma:im=cv2.GaussianBlur(im,(0,0),sigma)
            dx=cv2.Sobel(im,cv2.CV_32F,1,0);dy=cv2.Sobel(im,cv2.CV_32F,0,1);energy.append(float(np.mean((dx*dx+dy*dy)[valid])))
        metrics[str(sigma)]=energy[1]/max(energy[0],1e-6)
    rows.append(dict(product=kind,site=entry['site'],new_to_old_gradient_energy_ratio_by_sigma_px=metrics))
summary={}
for kind in ('fast','dense'):
    summary[kind]={}
    for sigma in ('0.0','1.0','2.0'):
        v=[r['new_to_old_gradient_energy_ratio_by_sigma_px'][sigma] for r in rows if r['product']==kind]
        summary[kind][sigma]=dict(sites=len(v),median=float(np.median(v)),p10=float(np.percentile(v,10)),p90=float(np.percentile(v,90)))
result=dict(method='Native 320px windows centred to nearest native pixel, no image warp/resampling; mean Sobel gradient energy after Gaussian sigma 0/1/2 native pixels. Texture proxy, not accuracy or guaranteed perceptual sharpness.',summary=summary,sites=rows)
(OUT/'native-detail.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2));print('weak windows',json.dumps([r for r in rows if r['site'].startswith('weak')]))
