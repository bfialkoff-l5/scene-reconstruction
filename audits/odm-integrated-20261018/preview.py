"""Bounded evaluation previews; never materializes a full native ortho array."""
from pathlib import Path
import argparse,json,math
import numpy as np
from osgeo import gdal
from PIL import Image,ImageDraw

BASE=Path('/opt/dlami/nvme/eitan_recon/region-runs')
REGIONS=[(664687.663,3492564.917,664707.662,3492584.917),
         (664553.870,3492816.715,664573.869,3492836.715)]


def rgb(ds,win=None,maxside=600,overview=False):
    band=ds.GetRasterBand(1)
    if overview:
        candidates=[(band.GetOverview(i).XSize,i) for i in range(band.GetOverviewCount()) if max(band.GetOverview(i).XSize,band.GetOverview(i).YSize)<=2400]
        if not candidates:raise ValueError('No bounded native overview; refusing full-resolution overview read')
        _,index=min(candidates)
        size=(band.GetOverview(index).XSize,band.GetOverview(index).YSize)
        scale=min(1,maxside/max(size));w,h=[max(1,round(v*scale)) for v in size]
        channels=[np.frombuffer(ds.GetRasterBand(i).GetOverview(index).ReadRaster(buf_xsize=w,buf_ysize=h,buf_type=gdal.GDT_Byte),np.uint8).reshape(h,w) for i in (1,2,3)]
    else:
        x,y,w0,h0=win
        if min(w0,h0)<=0 or max(w0,h0)>600:raise ValueError('Fixed native window exceeds bounded read budget')
        w,h=min(w0,256),min(h0,256)
        channels=[np.frombuffer(ds.GetRasterBand(i).ReadRaster(x,y,w0,h0,buf_xsize=w,buf_ysize=h,buf_type=gdal.GDT_Byte),np.uint8).reshape(h,w) for i in (1,2,3)]
    return Image.fromarray(np.dstack(channels).astype(np.uint8))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--flights',choices=['single','five'],required=True);a=parser.parse_args()
    files=[BASE/f'eitan-consolidated-{a.flights}-proven-20261018/odm_input/odm_orthophoto/odm_orthophoto.tif',
           BASE/f'eitan-integrated-{a.flights}-20261018-v1/fast/odm_input/odm_orthophoto/odm_orthophoto.tif']
    out=BASE/'eitan-integrated-certification-20261018-v1';out.mkdir(exist_ok=True)
    datasets=[gdal.Open(str(p)) for p in files]
    metadata=[dict(path=str(p),width=ds.RasterXSize,height=ds.RasterYSize,overview_count=ds.GetRasterBand(1).GetOverviewCount(),geotransform=ds.GetGeoTransform()) for p,ds in zip(files,datasets)]
    print(json.dumps(metadata,indent=2))
    kinds=['window1','window4']
    if all(ds.GetRasterBand(1).GetOverviewCount() for ds in datasets):
        kinds.insert(0,'overview')
    for kind in kinds:
        images=[]
        for ds in datasets:
            if kind=='overview':image=rgb(ds,overview=True)
            else:
                bounds=REGIONS[0 if kind=='window1' else 1];gt=ds.GetGeoTransform();inv=gdal.InvGeoTransform(gt)
                corners=[gdal.ApplyGeoTransform(inv,x,y) for x in bounds[::2] for y in bounds[1::2]]
                x0=max(0,math.floor(min(c[0] for c in corners)));y0=max(0,math.floor(min(c[1] for c in corners)))
                x1=min(ds.RasterXSize,math.ceil(max(c[0] for c in corners)));y1=min(ds.RasterYSize,math.ceil(max(c[1] for c in corners)))
                image=rgb(ds,(x0,y0,x1-x0,y1-y0))
            images.append(image)
        canvas=Image.new('RGB',(sum(i.width for i in images),max(i.height for i in images)+25),(30,30,30));draw=ImageDraw.Draw(canvas);x=0
        for label,im in zip(('Earlier proven recipe','Integrated cold run'),images):
            canvas.paste(im,(x,25));draw.text((x+5,5),label,fill='white');x+=im.width
        canvas.save(out/f'{a.flights}-{kind}.png')
    (out/f'{a.flights}-raster-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':main()
