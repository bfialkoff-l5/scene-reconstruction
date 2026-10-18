"""Check whether the saved pre-crop fast ortho contains cropped-away areas."""
from measure import DATA,OUT,BASE,union,native_mask
from osgeo import gdal
import numpy as np,json
path=BASE/'eitan-integrated-five-20261018-v1/fast/odm_input/odm_orthophoto/odm_orthophoto.original.tif'
ds=gdal.Open(str(path));print('uncropped bands',ds.RasterCount,flush=True);assert ds.RasterCount>=4
DATA['uncut']=ds
counts=dict(old_valid=0,new_uncut_within_old=0,current_fast_lost=0,current_fast_lost_present_in_uncut=0)
w,h=int(union[2]-union[0]),int(union[3]-union[1])
for y in range(0,h,32):
 for x in range(0,w,32):
  xs=union[0]+np.arange(x,min(x+32,w))+.5;ys=union[3]-np.arange(y,min(y+32,h))-.5
  a=native_mask('old_fast',xs,ys);b=native_mask('new_fast',xs,ys);c=native_mask('uncut',xs,ys)
  counts['old_valid']+=int(a.sum());counts['new_uncut_within_old']+=int((a&c).sum());counts['current_fast_lost']+=int((a&~b).sum());counts['current_fast_lost_present_in_uncut']+=int((a&~b&c).sum())
counts['old_valid_fraction_present_in_new_uncut']=counts['new_uncut_within_old']/counts['old_valid'];counts['lost_fraction_recoverable_from_existing_uncut']=counts['current_fast_lost_present_in_uncut']/counts['current_fast_lost']
report=dict(method='Same common 1m alpha grid; compare existing original.tif before automatic cropping. Read-only, no export or reconstruction rerun.',source=str(path),counts=counts)
(OUT/'uncropped.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
