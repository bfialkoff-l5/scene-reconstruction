import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

parser=argparse.ArgumentParser()
parser.add_argument('--ortho',required=True,type=Path)
parser.add_argument('--out',required=True,type=Path)
args=parser.parse_args();args.out.mkdir(exist_ok=True)
records=[]
with rasterio.open(args.ortho) as ds:
    scale=min(1.,600/max(ds.width,ds.height));w,h=round(ds.width*scale),round(ds.height*scale)
    def emit(name,window=None,shape=None):
        rgb=ds.read([1,2,3],window=window,out_shape=(3,*shape),resampling=Resampling.bilinear)
        alpha=ds.read(4,window=window,out_shape=shape,resampling=Resampling.nearest)
        color=np.where(alpha[:,:,None]>0,np.moveaxis(rgb,0,2),255).astype('uint8')
        Image.fromarray(color).save(args.out/f'{name}.jpg',quality=93)
        records.append({'name':name,'shape':shape,'visible_fraction':float((alpha>0).mean())})
    emit('overview',shape=(h,w))
    for name,x,y,size in [('fork-context',664550,3492850,100),('former-hole',664696,3492563,30),('center-control',664650,3492720,30)]:
        window=from_bounds(x-size/2,y-size/2,x+size/2,y+size/2,ds.transform)
        emit(name,window=window,shape=(600,600))
    (args.out/'preview.json').write_text(json.dumps({'source':str(args.ortho),'max_read_side_px':600,'width':ds.width,'height':ds.height,'crs':str(ds.crs),'resolution':ds.res,'previews':records},indent=2)+'\n')
