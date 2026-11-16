"""Experimental bounded plane sweep with whole-flight-withheld photo scoring.

Conditional on frozen all-flight camera estimates and existing SfM tracks; this
is not unseen-flight pose validation, surveyed accuracy or a surface update.
"""
import argparse
from collections import Counter, OrderedDict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .schema import atomic_json
from .scan_controls import sha

SCHEMA='photo-height-probe-v1'
PARAMETERS=dict(cell_m=40.,max_site_points=200,per_window=20,patch_width=17,
    radius_m=20.,step_m=.5,min_flights=3,min_elevation_cosine=.15,
    min_patch_std=3.,minimum_zncc=.3,alternative_separation_m=2.,
    minimum_peak_margin=.05,maximum_basin_width_m=4.,agreement_m=2.,
    dtm_min_relative_m=-15.,dtm_max_relative_m=35.,maximum_read_pixels=512)
def rank(value):return hashlib.sha256(str(value).encode()).hexdigest()
def flight(name):return name.split('__')[0]

def project_perspective(xyz,origin,rotation,width,height,focal):
    p=(np.asarray(xyz)-origin)@np.asarray(rotation).T
    z=p[...,2]
    uv=p[...,:2]/np.where(z[...,None]>1e-9,z[...,None],np.nan)
    return uv*(focal*max(width,height))+np.array([(width-1)/2.,(height-1)/2.])

def plane_sweep(origin,directions,anchor,normal,offsets):
    """Plane n dot (X-anchor)=offset; every source pixel stays on its own ray."""
    normal=np.asarray(normal,float);directions=np.asarray(directions,float)
    den=directions@normal
    numerator=(np.asarray(anchor)-origin)@normal+np.asarray(offsets)
    t=numerator[:,None]/np.where(abs(den)>1e-9,den,np.nan)[None,:]
    out=origin+directions[None,:,:]*t[:,:,None]
    out[t<=0]=np.nan
    return out

def correlation(a,b):
    a=np.asarray(a,float).ravel();b=np.asarray(b,float).ravel()
    if not np.isfinite(a).all() or not np.isfinite(b).all():return np.nan
    if min(a.std(),b.std())<PARAMETERS['min_patch_std']:return np.nan
    a=a-a.mean();b=b-b.mean()
    return float(np.dot(a,b)/np.sqrt(np.dot(a,a)*np.dot(b,b)))

def choose_height(offsets,curves):
    """Training-only gate. No held-out scores accepted by this function."""
    curves=np.asarray(curves,float);offsets=np.asarray(offsets,float)
    if curves.ndim!=2 or len(curves)==0:return dict(accepted=False,reason='no_training_views')
    valid=np.isfinite(curves).all(0)
    if valid.sum()<9:return dict(accepted=False,reason='insufficient_training_candidates')
    score=np.full(len(offsets),np.nan);score[valid]=curves[:,valid].mean(0)
    i=int(np.nanargmax(score));peak=float(score[i])
    ids=np.flatnonzero(valid)
    if i in [ids[0],ids[-1]]:return dict(accepted=False,reason='search_boundary',best_index=i,best_offset_m=float(offsets[i]))
    far=valid&(abs(offsets-offsets[i])>=PARAMETERS['alternative_separation_m'])
    margin=peak-float(np.max(score[far])) if far.any() else 0.
    # Connected high-score basin; do not combine disconnected repeated-pattern peaks.
    a=b=i
    while a>0 and np.isfinite(score[a-1]) and score[a-1]>=peak-.05:a-=1
    while b+1<len(score) and np.isfinite(score[b+1]) and score[b+1]>=peak-.05:b+=1
    width=float(offsets[b]-offsets[a])
    reason='accepted'
    if peak<PARAMETERS['minimum_zncc']:reason='weak_match'
    elif margin<PARAMETERS['minimum_peak_margin']:reason='ambiguous_alternative'
    elif width>PARAMETERS['maximum_basin_width_m']:reason='broad_height_basin'
    return dict(accepted=reason=='accepted',reason=reason,best_index=i,
        best_offset_m=float(offsets[i]),training_zncc=peak,peak_margin=margin,basin_width_m=width)

def evaluate_fold(offsets,curves,heldout):
    result=choose_height(offsets,[v for k,v in sorted(curves.items()) if k!=heldout])
    result['heldout_flight']=heldout
    if not result['accepted']:return result
    v=np.asarray(curves[heldout],float);i=result['best_index'];zero=int(np.argmin(abs(offsets)))
    if not np.isfinite(v[i]) or not np.isfinite(v[zero]):
        result['validation_missing']='heldout_patch_missing';return result
    optimum=choose_height(offsets,[v])
    result.update(heldout_baseline_zncc=float(v[zero]),heldout_selected_zncc=float(v[i]),
        heldout_gain=float(v[i]-v[zero]),heldout_optimum=optimum)
    if optimum['accepted']:
        difference=abs(result['best_offset_m']-optimum['best_offset_m'])
        result.update(height_disagreement_m=float(difference),height_agreement=bool(difference<=PARAMETERS['agreement_m']))
    return result

class Patches:
    """Small RasterIO windows only. No full-resolution source images loaded."""
    def __init__(self,root):
        from osgeo import gdal
        self.gdal=gdal;self.root=Path(root);self.cache=OrderedDict();self.hashes={};self.counts=Counter()
        gdal.SetCacheMax(128*2**20)
    def patch(self,name,pixels):
        import cv2
        p=np.asarray(pixels,float)
        if not np.isfinite(p).all():self.counts['nonfinite_projection']+=1;return None
        if name not in self.cache:
            path=self.root/name;ds=self.gdal.Open(str(path))
            if ds is None:raise ValueError('Source image missing: '+str(path))
            self.cache[name]=ds
            if name not in self.hashes:self.hashes[name]=sha(path)
            if len(self.cache)>12:self.cache.popitem(last=False)
        self.cache.move_to_end(name);ds=self.cache[name]
        lo=np.floor(p.min(0)).astype(int)-1;hi=np.ceil(p.max(0)).astype(int)+2
        if (lo<0).any() or hi[0]>ds.RasterXSize or hi[1]>ds.RasterYSize:
            self.counts['outside_image']+=1;return None
        size=hi-lo
        if size.max()>PARAMETERS['maximum_read_pixels']:
            self.counts['read_exceeds_512']+=1;return None
        bands=[]
        for b in range(1,min(ds.RasterCount,4)+1):
            raw=ds.GetRasterBand(b).ReadRaster(int(lo[0]),int(lo[1]),int(size[0]),int(size[1]),buf_type=self.gdal.GDT_Byte)
            a=np.frombuffer(raw,np.uint8).reshape(size[1],size[0])
            bands.append(cv2.remap(a,(p[:,0]-lo[0]).astype(np.float32).reshape(17,17),
                (p[:,1]-lo[1]).astype(np.float32).reshape(17,17),cv2.INTER_LINEAR))
        rgb=np.stack(bands[:3],2)
        if (rgb.max(2)==0).any() or (len(bands)==4 and (bands[3]==0).any()):
            self.counts['invalid_image_pixels']+=1;return None
        gray=rgb.astype(float).mean(2)
        if gray.std()<PARAMETERS['min_patch_std']:
            self.counts['low_contrast']+=1;return None
        return gray

def prepare(args):
    from opensfm import dataset,io,features
    from .scan_bundle import freeze_graph
    from .scan_controls import main_component
    root=args.baseline;data=dataset.DataSet(str(root/'sparse/odm_input/opensfm'))
    baseline=data.load_reconstruction()[0]
    graph,_,_=freeze_graph(baseline,data.load_tracks_manager(),main_component(root,set(baseline.shots)),data.config)
    rec=io.reconstructions_from_json(json.loads(args.geometry.read_text()))[0]
    rect=io.reconstructions_from_json(json.loads(args.rectified.read_text()))[0]
    origin=np.asarray(json.loads(args.transform.read_text())['mesh_to_global_utm_translation'])
    np.testing.assert_allclose(origin,json.loads((root/'deliverables/transform.json').read_text())['mesh_to_global_utm_translation'],atol=1e-6,rtol=0)
    observations={};inventory=Counter()
    for name,ids,uvs in graph:
        if name not in rec.shots or name+'.tif' not in rect.shots:continue
        for point,uv in zip(ids,uvs):
            point=str(point)
            if point not in rec.points:continue
            observations.setdefault(point,[]).append(dict(shot=name,uv=np.asarray(uv).tolist()))
    candidates=[]
    for point,views in observations.items():
        raw_flights=len({flight(v['shot']) for v in views})
        inventory['raw_tracks_'+str(raw_flights)+'_flights']+=1
        if raw_flights<PARAMETERS['min_flights']:continue
        xyz=rec.points[point].coordinates;by_flight={}
        for view in views:
            shot=rec.shots[view['shot']];und=rect.shots[view['shot']+'.tif']
            delta=shot.pose.get_origin()-xyz;cos=delta[2]/np.linalg.norm(delta)
            if cos<PARAMETERS['min_elevation_cosine'] or shot.pose.transform(xyz)[2]<=0:continue
            pixel=features.denormalized_image_coordinates(np.array([und.camera.project(shot.camera.pixel_bearing(view['uv']))]),und.camera.width,und.camera.height)[0]
            if min(pixel[0],pixel[1],und.camera.width-1-pixel[0],und.camera.height-1-pixel[1])<10:continue
            f=flight(view['shot']);key=(-float(cos),view['shot'])
            if f not in by_flight or key<by_flight[f][0]:by_flight[f]=(key,dict(view,flight=f,elevation_cosine=float(cos)))
        inventory['tracks_'+str(len(by_flight))+'_eligible_flights']+=1
        if len(by_flight)<PARAMETERS['min_flights']:continue
        chosen=sorted([v[1] for v in by_flight.values()],key=lambda v:(-v['elevation_cosine'],v['shot']))
        candidates.append(dict(point=point,xyz=np.asarray(xyz).tolist(),xy_utm=(xyz[:2]+origin[:2]).tolist(),reference=chosen[0],targets=sorted(chosen[1:],key=lambda v:v['flight'])))
    windows=json.loads(args.windows.read_text())['windows'][:6]
    candidates.sort(key=lambda v:rank(v['point']))
    cells={}
    for c in candidates:
        cell=tuple(map(int,np.floor(np.asarray(c['xy_utm'])/PARAMETERS['cell_m'])));cells.setdefault(cell,c)
    selected=[];seen=set()
    for cell,c in sorted(cells.items(),key=lambda kv:rank(str(kv[0])))[:PARAMETERS['max_site_points']]:selected.append(dict(c,sample_reason='sitewide_40m_cell'));seen.add(c['point'])
    coverage={}
    for w in windows:
        x0,y0,x1,y1=w['bounds_utm'];eligible=[c for c in candidates if x0<=c['xy_utm'][0]<=x1 and y0<=c['xy_utm'][1]<=y1]
        coverage[w['name']]=dict(eligible_tracks=len(eligible),selected_points=0)
        for c in eligible[:PARAMETERS['per_window']]:
            if c['point'] not in seen:selected.append(dict(c,sample_reason=w['name']));seen.add(c['point'])
    for c in selected:
        c['windows']=[w['name'] for w in windows if w['bounds_utm'][0]<=c['xy_utm'][0]<=w['bounds_utm'][2] and w['bounds_utm'][1]<=c['xy_utm'][1]<=w['bounds_utm'][3]]
        for w in c['windows']:coverage[w]['selected_points']+=1
    inputs={str(p.resolve()):sha(p) for p in [args.geometry,args.rectified,args.mesh,args.transform,args.terrain,args.windows,root/'sparse/odm_input/opensfm/reconstruction.json',root/'sparse/odm_input/opensfm/tracks.csv',root/'sparse/odm_input/opensfm/config.yaml',root/'sparse/odm_input/opensfm/reports/reconstruction.json',root/'deliverables/transform.json']+[Path(__file__).with_name(k+'.py') for k in ['surface_check','scan_bundle','scan_controls','terrain_height_prior','schema']]}
    manifest=dict(schema=SCHEMA,parameters=PARAMETERS,inputs=inputs,source_sha256=sha(__file__),native_image=__import__('os').environ.get('SCAN_NATIVE_IMAGE'),crs=args.crs,
        paths={k:str(getattr(args,k).resolve()) for k in ['baseline','geometry','rectified','mesh','transform','terrain','windows','images']},
        inventory=dict(inventory),eligible_multiflight_tracks=len(candidates),sitewide_cells=len(cells),window_coverage=coverage,points=selected,
        selection='SHA256-ranked tracks per40m cell plus first20 SHA256-ranked eligible tracks in each frozen window. One highest-elevation view per flight; source highest-elevation overall. Selection uses geometry/observations only, no pixel scores.',
        limitations=['Existing SfM tracks and cameras used all flights during reconstruction. Only height selection withholds target-flight image scores. This is conditional image consistency, not unseen-flight pose or absolute XY validation.','Locations without >=3 eligible flights are reported as uncovered; a success on these tracks cannot establish dense recovery in untracked regions.'])
    path=args.output/'sample.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('Frozen sample identity changed')
    atomic_json(path,manifest);print(json.dumps({k:manifest[k] for k in ['inventory','eligible_multiflight_tracks','sitewide_cells','window_coverage']},indent=2),flush=True)

def probe(args):
    from opensfm import io,features
    from .surface_check import Surface,load_triangles
    from .terrain_height_prior import TerrainHeightPrior
    import cv2
    cv2.setNumThreads(1);start=time.time();sample_path=args.output/'sample.json';m=json.loads(sample_path.read_text())
    if m['native_image']!=__import__('os').environ.get('SCAN_NATIVE_IMAGE'):raise ValueError('Native engine differs from frozen sample')
    if m['source_sha256']!=sha(__file__):raise ValueError('Probe source differs from frozen sample')
    for path,digest in m['inputs'].items():
        if sha(path)!=digest:raise ValueError('Frozen input changed: '+path)
    result_path=args.output/'results.json'
    if result_path.exists():
        previous=json.loads(result_path.read_text())
        if previous['sample_sha256']!=sha(sample_path):raise ValueError('Completed sample changed')
        for name,digest in previous['source_images'].items():
            if sha(Path(m['paths']['images'])/name)!=digest:raise ValueError('Source image changed')
        print('Verified completed probe');return
    paths=m['paths'];rec=io.reconstructions_from_json(json.loads(Path(paths['geometry']).read_text()))[0]
    rect=io.reconstructions_from_json(json.loads(Path(paths['rectified']).read_text()))[0]
    origin=np.asarray(json.loads(Path(paths['transform']).read_text())['mesh_to_global_utm_translation'])
    if not m['points']:raise ValueError('No eligible multi-flight locations')
    terrain=TerrainHeightPrior.from_gpkg(paths['terrain'],np.array([p['xy_utm'] for p in m['points']]),m['crs'],10.,0.)
    surface=Surface(load_triangles(paths['mesh']));reader=Patches(paths['images']);records=[]
    offsets=np.arange(-PARAMETERS['radius_m'],PARAMETERS['radius_m']+.1,PARAMETERS['step_m']);all_flights=sorted({v['flight'] for p in m['points'] for v in [p['reference']]+p['targets']})
    closure=0.
    for number,point in enumerate(m['points']):
        row=dict(point=point['point'],windows=point['windows'],sample_reason=point['sample_reason'],xy_utm=point['xy_utm'],reference=point['reference']['shot'],curves={},folds=[])
        view=point['reference'];raw=rec.shots[view['shot']];source=rect.shots[view['shot']+'.tif'];camera=source.camera
        if camera.projection_type!='perspective' or abs(camera.k1)+abs(camera.k2)>1e-12:raise ValueError('Only native undistorted perspective supported')
        uv=camera.project(raw.camera.pixel_bearing(view['uv']));center=features.denormalized_image_coordinates(np.array([uv]),camera.width,camera.height)[0]
        grid=np.stack(np.meshgrid(np.arange(-8,9)+center[0],np.arange(-8,9)+center[1]),-1).reshape(-1,2)
        norm=features.normalized_image_coordinates(grid,camera.width,camera.height)
        rotation=source.pose.get_rotation_matrix();C=source.pose.get_origin();directions=np.array([rotation.T@camera.pixel_bearing(v) for v in norm])
        closure=max(closure,float(np.max(abs(project_perspective(C+directions*100,C,rotation,camera.width,camera.height,camera.focal)-grid))))
        if closure>1e-6:raise ValueError('Projection/pixel convention mismatch')
        source_patch=reader.patch(view['shot']+'.tif',grid)
        hit=surface.intersect(C,rotation.T@camera.pixel_bearing(uv))
        if source_patch is None:row['missing']='invalid_reference_patch'
        elif hit is None:row['missing']='missing_native_surface_hit'
        else:
            xy=hit[:2]+origin[:2]
            try:
                h=terrain.height(xy)-origin[2];sx=(terrain.height(xy+[2,0])-terrain.height(xy-[2,0]))/4.;sy=(terrain.height(xy+[0,2])-terrain.height(xy-[0,2]))/4.
            except ValueError:row['missing']='missing_terrain';records.append(row);continue
            normal=np.array([-sx,-sy,1.]);cloud=plane_sweep(C,directions,hit,normal,offsets)
            heights=cloud[:,144,2];allowed=np.isfinite(heights)&(heights>=h+PARAMETERS['dtm_min_relative_m'])&(heights<=h+PARAMETERS['dtm_max_relative_m'])
            # Optional native-surface baseline: every patch pixel uses its exact mesh hit.
            hits=[surface.intersect(C,v) for v in directions];actual=np.array(hits) if all(v is not None for v in hits) else None
            row.update(native_hit=hit.tolist(),terrain_height_local_m=h,plane_normal=normal.tolist(),landmark_height_local_m=point['xyz'][2])
            for target in point['targets']:
                shot=rect.shots[target['shot']+'.tif'];cam=shot.camera
                if cam.projection_type!='perspective' or abs(cam.k1)+abs(cam.k2)>1e-12:raise ValueError('Target not undistorted perspective')
                pixels=project_perspective(cloud,shot.pose.get_origin(),shot.pose.get_rotation_matrix(),cam.width,cam.height,cam.focal)
                curve=np.full(len(offsets),np.nan)
                for i in np.flatnonzero(allowed):
                    patch=reader.patch(target['shot']+'.tif',pixels[i])
                    if patch is not None:curve[i]=correlation(source_patch,patch)
                actual_score=None
                if actual is not None:
                    pixel=project_perspective(actual,shot.pose.get_origin(),shot.pose.get_rotation_matrix(),cam.width,cam.height,cam.focal);patch=reader.patch(target['shot']+'.tif',pixel)
                    if patch is not None:
                        score=correlation(source_patch,patch);actual_score=float(score) if np.isfinite(score) else None
                delta=hit-shot.pose.get_origin();first=surface.intersect(shot.pose.get_origin(),delta/np.linalg.norm(delta))
                visibility_distance=float(np.linalg.norm(first-hit)) if first is not None else None
                observed=features.denormalized_image_coordinates(np.array([cam.project(rec.shots[target['shot']].camera.pixel_bearing(target['uv']))]),cam.width,cam.height)[0]
                geometry_errors=np.linalg.norm(pixels[:,144,:]-observed,axis=1)
                row['curves'][target['flight']]=dict(shot=target['shot'],native_first_hit_distance_m=visibility_distance,geometric_center_error_px=[float(v) if np.isfinite(v) else None for v in geometry_errors],scores=[float(v) if np.isfinite(v) else None for v in curve],actual_mesh_zncc=actual_score)
            curves={k:np.array([np.nan if v is None else v for v in c['scores']]) for k,c in row['curves'].items()}
            for f in sorted(curves):
                fold=evaluate_fold(offsets,curves,f)
                fold['heldout_native_first_hit_distance_m']=row['curves'][f]['native_first_hit_distance_m']
                if 'heldout_gain' in fold and row['curves'][f]['actual_mesh_zncc'] is not None:fold['heldout_gain_over_actual_mesh']=fold['heldout_selected_zncc']-row['curves'][f]['actual_mesh_zncc']
                row['folds'].append(fold)
        records.append(row)
        if (number+1)%10==0:
            atomic_json(args.output/'progress.json',dict(stage='photo height probe',points_done=number+1,points_total=len(m['points']),elapsed_seconds=time.time()-start));print(number+1,len(m['points']),flush=True)
    def summarize(rows):
        folds=[f for r in rows for f in r['folds']];accepted=[f for f in folds if f['accepted']];valid=[f for f in accepted if 'heldout_gain' in f];agreed=[f for f in valid if 'height_agreement' in f]
        def stat(v):return dict(n=len(v),median=float(np.median(v)),p10=float(np.percentile(v,10)),p90=float(np.percentile(v,90))) if v else dict(n=0)
        return dict(points=len(rows),missing=dict(Counter(r.get('missing') for r in rows if r.get('missing'))),folds=len(folds),training_accepted=len(accepted),training_rejections=dict(Counter(f['reason'] for f in folds if not f['accepted'])),validated=len(valid),heldout_missing=len(accepted)-len(valid),heldout_gain=stat([f['heldout_gain'] for f in valid]),heldout_gain_over_actual_mesh=stat([f['heldout_gain_over_actual_mesh'] for f in valid if 'heldout_gain_over_actual_mesh' in f]),heldout_improved=sum(f['heldout_gain']>.02 for f in valid),heldout_worsened=sum(f['heldout_gain']<-.02 for f in valid),both_training_and_heldout_unambiguous=len(agreed),height_agreement=sum(f['height_agreement'] for f in agreed),height_disagreement_m=stat([f['height_disagreement_m'] for f in agreed]),selected_offsets_m=stat([f['best_offset_m'] for f in accepted]))
    result=dict(schema=SCHEMA,complete=True,sample_sha256=sha(sample_path),source_sha256=sha(__file__),native_image=__import__('os').environ.get('SCAN_NATIVE_IMAGE'),parameters=PARAMETERS,offsets_m=offsets.tolist(),summary=summarize(records),by_window={w:summarize([r for r in records if w in r['windows']]) for w in m['window_coverage']},by_heldout_flight={f:summarize([dict(r,folds=[v for v in r['folds'] if v['heldout_flight']==f]) for r in records]) for f in all_flights},records=records,source_images=reader.hashes,patch_rejections=dict(reader.counts),maximum_pixel_projection_closure_px=closure,elapsed_seconds=time.time()-start,limitations=m['limitations']+['Plane sweep uses local coarse-DTM slope and constant vertical offsets. Baseline plane and exact native-mesh scores are reported separately; terrain is not canopy truth.','No lateral image alignment or pose/intrinsic fitting. Photo failures can reflect geometry, illumination, occlusion or repeating texture; ambiguous or missing cases are retained.','Point/fold results are correlated and existing BA used these frames; no statistical independence or survey-accuracy claim.'])
    atomic_json(result_path,result);atomic_json(args.output/'progress.json',dict(stage='Complete',points_done=len(records),points_total=len(records)));print(json.dumps(result['summary'],indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','probe']);p.add_argument('--output',type=Path,required=True);p.add_argument('--crs',default='EPSG:32636')
    for k in ['baseline','geometry','rectified','mesh','transform','terrain','windows','images']:p.add_argument('--'+k,type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.stage=='prepare':
        if any(getattr(args,k) is None for k in ['baseline','geometry','rectified','mesh','transform','terrain','windows','images']):p.error('prepare requires every input path')
        prepare(args)
    else:probe(args)
if __name__=='__main__':main()
