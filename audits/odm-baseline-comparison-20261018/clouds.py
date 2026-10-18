"""Stream-decimate completed LAZs and compare 4m-cell median heights; no fitting."""
from pathlib import Path
import json,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BASE=Path('/opt/dlami/nvme/eitan_recon/region-runs')
OUT=BASE/'eitan-integrated-certification-20261018-v1/baseline-comparison'
FILES={'old':BASE/'eitan-consolidated-five-proven-dense-20261018/deliverables/cloud.laz','new':BASE/'eitan-integrated-five-20261018-v1/deliverables/cloud.laz'}


def sample(pair):
    name,source=pair;target=OUT/(name+'-cloud-sample.csv')
    pipeline={'pipeline':[{'type':'readers.las','filename':str(source)},{'type':'filters.decimation','step':100},{'type':'writers.text','filename':str(target),'order':'X,Y,Z','keep_unspecified':False,'precision':4}]}
    result=subprocess.run(['/code/SuperBuild/install/bin/pdal','pipeline','--stdin','--stream'],input=json.dumps(pipeline),text=True,capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr)
    points=np.loadtxt(target,delimiter=',',skiprows=1)
    xy=np.floor(points[:,:2]/4).astype(np.int64);ids=xy[:,0]*10_000_000+xy[:,1];order=np.argsort(ids);ids=ids[order];pts=points[order];unique,start,count=np.unique(ids,return_index=True,return_counts=True)
    cells={int(k):dict(xy_cell=xy[order[s]].tolist(),z=float(np.median(pts[s:s+n,2])),samples=int(n)) for k,s,n in zip(unique,start,count) if n>=3}
    return name,cells,len(points)


def quant(values):
    return {k:float(v) for k,v in zip(('p10','median','p90','p95','max'),np.percentile(values,[10,50,90,95,100]))}


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(sample,FILES.items()))
    cells={k:v for k,v,n in results};common=sorted(cells['old'].keys()&cells['new'].keys())
    delta=np.array([cells['new'][k]['z']-cells['old'][k]['z'] for k in common])
    rows=[dict(cell_utm_xy_m=[v*4+2 for v in cells['old'][k]['xy_cell']],old_z_m=cells['old'][k]['z'],new_z_m=cells['new'][k]['z'],delta_z_m=float(dz)) for k,dz in zip(common,delta)]
    regions=json.loads(Path('/workspace/experiments/20261015-diagnosis/geometry.json').read_text())['regions'];regional=[]
    for r in regions:
        b=r['bounds_utm'];subset=[x['delta_z_m'] for x in rows if b[0]<=x['cell_utm_xy_m'][0]<=b[2] and b[1]<=x['cell_utm_xy_m'][1]<=b[3]]
        regional.append(dict(region=r['id'],common_4m_cells=len(subset),signed_delta_z_m=quant(subset) if subset else None,absolute_delta_z_m=quant(np.abs(subset)) if subset else None))
    report=dict(method='Every 100th point streamed from each LAZ; median Z in fixed global 4m XY cells with >=3 sampled points in both clouds. No alignment fitted/applied.',sample_points={k:n for k,v,n in results},common_cells=len(common),signed_delta_z_m=quant(delta),absolute_delta_z_m=quant(np.abs(delta)),fraction_cells_abs_difference_below_05m=float(np.mean(abs(delta)<.5)),fraction_cells_abs_difference_below_1m=float(np.mean(abs(delta)<1)),regions=regional,worst_cells=sorted(rows,key=lambda r:-abs(r['delta_z_m']))[:20],limits='Cells can mix terrain and canopy; independent decimation and point visibility affect medians. This is surface consistency, not surveyed accuracy.')
    (OUT/'clouds.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('worst_cells','regions')},indent=2))


if __name__=='__main__':main()
