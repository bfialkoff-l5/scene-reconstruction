"""All-point streaming 4m cloud statistics, to avoid decimation noise."""
from clouds import FILES,OUT,quant
from concurrent.futures import ThreadPoolExecutor
import json,struct,subprocess,math
import numpy as np
from osgeo import gdal

bounds=[]
for path in FILES.values():
    with path.open('rb') as stream:h=stream.read(227)
    maxx,minx,maxy,miny=struct.unpack_from('<dddd',h,179);bounds.append([minx,miny,maxx,maxy])
origin=[math.floor(min(b[i] for b in bounds)/4)*4 for i in (0,1)]
width=math.ceil((max(b[2] for b in bounds)-origin[0])/4);height=math.ceil((max(b[3] for b in bounds)-origin[1])/4)
assert width*height<2_000_000,'Unexpected cloud extent'


def run(pair):
    name,path=pair;target=OUT/(name+'-cloud-grid.tif')
    writer=dict(type='writers.gdal',filename=str(target),resolution=4,origin_x=origin[0],origin_y=origin[1],width=width,height=height,binmode=True,output_type=['mean','count','stdev'],data_type='float',nodata=-9999)
    result=subprocess.run(['/code/SuperBuild/install/bin/pdal','pipeline','--stdin','--stream'],input=json.dumps({'pipeline':[{'type':'readers.las','filename':str(path)},writer]}),capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr)
    ds=gdal.Open(str(target));bands={}
    for i in range(1,ds.RasterCount+1):
        band=ds.GetRasterBand(i);desc=band.GetDescription().lower();bands[desc]=np.frombuffer(band.ReadRaster(buf_type=gdal.GDT_Float64),np.float64).reshape(ds.RasterYSize,ds.RasterXSize)
    assert set(bands)=={'mean','count','stdev'},list(bands)
    return name,bands


with ThreadPoolExecutor(max_workers=2) as pool:data=dict(pool.map(run,FILES.items()))
a,b=data['old'],data['new'];valid=(a['count']>=100)&(b['count']>=100)&(a['mean']!=-9999)&(b['mean']!=-9999);delta=b['mean']-a['mean']
report=dict(method='All LAZ points streamed into identical global 4m cells, exact per-cell mean/count/stdev; no interpolation, no fitted alignment. Compare cells with >=100 points in both.',grid_origin=origin,width=width,height=height,groups={})
for label,mask in [('all',valid),('smooth_in_old',valid&(a['stdev']<.3)),('rough_in_old',valid&(a['stdev']>=.3))]:
    z=delta[mask];report['groups'][label]=dict(cells=int(mask.sum()),signed_delta_m=quant(z),absolute_delta_m=quant(abs(z)),fraction_abs_below_05m=float(np.mean(abs(z)<.5)),fraction_abs_below_1m=float(np.mean(abs(z)<1)))
# Native GDAL output is north-up; cell indices are recorded for later inspection.
indices=np.argwhere(valid);worst=indices[np.argsort(abs(delta[valid]))[-20:][::-1]]
report['worst_cells']=[dict(center_utm=[origin[0]+(int(col)+.5)*4,origin[1]+(height-int(row)-.5)*4],delta_mean_z_m=float(delta[row,col]),old_std_z_m=float(a['stdev'][row,col]),new_std_z_m=float(b['stdev'][row,col]),old_count=int(a['count'][row,col]),new_count=int(b['count'][row,col])) for row,col in worst]
report['limits']='Vertical consistency relative to baseline, not ground truth. Rough cells can mix canopy and terrain; point-density/visibility changes affect mean height.'
(OUT/'cloud-grid.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='worst_cells'},indent=2))
