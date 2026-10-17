"""Independent coarse DTM diagnostic; never fit or choose calibration with it."""
import argparse
import json
from pathlib import Path
import gc
import numpy as np
import rasterio

p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--aoi',type=Path,required=True);p.add_argument('--world',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();bounds=json.loads(a.aoi.read_text())['bounds_utm'];world=json.loads(a.world.read_text());origin=np.array(world['origin_utm']);edge=20.
w=int(np.ceil((bounds[2]-bounds[0])/edge));h=int(np.ceil((bounds[3]-bounds[1])/edge))

def cells(path):
    rec=json.loads(path.read_text());rec=rec[0] if isinstance(rec,list) else rec
    X=np.array([v['coordinates'] for v in rec['points'].values()]);del rec;gc.collect();X+=origin
    ij=np.floor((X[:,:2]-np.array(bounds[:2]))/edge).astype(int)
    good=(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h)&np.isfinite(X).all(1)
    ids=ij[good,1]*w+ij[good,0];z=X[good,2];del X,ij
    order=np.argsort(ids);ids,z=ids[order],z[order];unique,start,count=np.unique(ids,return_index=True,return_counts=True)
    result={int(k):{'median':float(np.median(z[s:s+c])),'count':int(c),'spread':float(np.percentile(z[s:s+c],90)-np.percentile(z[s:s+c],10))}
            for k,s,c in zip(unique,start,count) if c>=10}
    return result

old=cells(a.baseline);new=cells(a.candidate);common=sorted(set(old)&set(new))
xy=np.array([[bounds[0]+(k%w+.5)*edge,bounds[1]+(k//w+.5)*edge] for k in common])
with rasterio.open('/data/geo-resources/DSM/israelDTM.gpkg') as ds:
    assert str(ds.crs)==world['crs'];terrain=np.array([v[0] for v in ds.sample(xy,masked=True)],float)
    terrain_resolution=list(ds.res)
models={}
for name,data in [('baseline',old),('candidate',new)]:
    zz=np.array([data[k]['median'] for k in common]);diff=zz-terrain;offset=float(np.median(diff));res=diff-offset
    models[name]={'common_20m_cells':len(common),'median_height_offset_m':offset,
        'median_abs_after_offset_m':float(np.median(abs(res))),'p95_abs_after_offset_m':float(np.percentile(abs(res),95)),
        'cell_height_percentiles_5_50_95_m':np.percentile(zz,[5,50,95]).tolist()}
a.out.write_text(json.dumps({'diagnostic_only':True,'terrain_used_for_optimization_or_selection':False,
    'terrain_pixel_size_m':terrain_resolution,'caveat':'Sparse landmarks include vegetation; coarse terrain and unresolved height datum are not survey truth. Both models evaluated on identical 20m cells.',
    'baseline':str(a.baseline),'candidate':str(a.candidate),'models':models},indent=2)+'\n')
print(a.out.read_text())
