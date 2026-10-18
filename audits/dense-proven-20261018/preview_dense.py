"""Bounded same-world previews of accepted fast and frozen-camera dense orthos."""
import json
from pathlib import Path
import cv2
import numpy as np
from osgeo import gdal

SOURCE = Path('/opt/dlami/nvme/eitan_recon/region-runs/eitan-consolidated-five-proven-20261018')
RUN = SOURCE.with_name('eitan-consolidated-five-proven-dense-20261018')
OUT = RUN/'review'
OUT.mkdir(exist_ok=True)
paths = [SOURCE/'odm_input/odm_orthophoto/odm_orthophoto.tif', RUN/'deliverables/ortho.tif']
datasets = [gdal.Open(str(p)) for p in paths]
assert all(datasets)
windows = json.loads((SOURCE/'review/ortho/metadata.json').read_text())['windows']

def read(ds, bounds, limit):
    factor = limit/max(bounds[2]-bounds[0], bounds[3]-bounds[1])
    w=max(1,round((bounds[2]-bounds[0])*factor))
    h=max(1,round((bounds[3]-bounds[1])*factor))
    vrt=gdal.Warp('',ds,format='VRT',dstSRS='EPSG:32636',outputBounds=bounds,
                  width=w,height=h,resampleAlg='near',srcAlpha=ds.RasterCount==4,dstAlpha=True)
    raw=vrt.ReadRaster(0,0,w,h,buf_type=gdal.GDT_Byte)
    array=np.frombuffer(raw,dtype=np.uint8).reshape(vrt.RasterCount,h,w)
    rgb=np.moveaxis(array[:3],0,2).copy()
    rgb[array[-1]==0]=255
    canvas=np.full((limit,limit,3),255,np.uint8)
    canvas[:h,:w]=rgb[:,:,::-1]
    return canvas

for window in windows:
    canvas=np.full((345,640,3),255,np.uint8)
    for i,(ds,label) in enumerate(zip(datasets,['Accepted fast ortho','Dense ortho, same cameras'])):
        canvas[25:,i*320:(i+1)*320]=read(ds,window['bounds_utm'],320)
        cv2.putText(canvas,label,(i*320+4,18),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,0,0),1,cv2.LINE_AA)
    assert cv2.imwrite(str(OUT/(window['name']+'.png')),canvas)
ds=datasets[-1];gt=ds.GetGeoTransform()
bounds=[gt[0],gt[3]+ds.RasterYSize*gt[5],gt[0]+ds.RasterXSize*gt[1],gt[3]]
assert cv2.imwrite(str(OUT/'dense-overview.png'),read(ds,bounds,500))
(OUT/'metadata.json').write_text(json.dumps({
    'policy':'At most320x320 output pixels per source/window, full overview at most500x500; no fitted registration',
    'windows':windows,'rasters':[{'path':str(p),'width':ds.RasterXSize,'height':ds.RasterYSize,
         'geotransform':ds.GetGeoTransform()} for p,ds in zip(paths,datasets)]},indent=2)+'\n')
print(OUT)
