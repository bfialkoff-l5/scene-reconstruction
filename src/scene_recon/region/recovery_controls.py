"""Append deterministic recovered-frame controls without changing old holdouts.

Fresh pixels come from the solved rectified camera, not nominal rectification.
All validity/partition policies match the original controls; deterministic image
and map thinning apply to the new acquisition pool. Existing controls and anchor
indices are preserved. Native SCAN altitude is never used as a height prior.
"""
import argparse,csv,gzip,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from .scan_controls import partition,stable_hash,sha
from .schema import atomic_json
from .surface_reconstruction import identity


def run(cfg,output):
    from opensfm import io,features
    root=Path(output);root.mkdir(parents=True,exist_ok=True);base=Path(cfg['original_audit']);recovery=Path(cfg['recovery']);rawfile=Path(cfg['opensfm'])/'reconstruction.json';rectfile=Path(cfg['opensfm'])/'undistorted/reconstruction.json'
    audit=json.loads((base/'audit.json').read_text());policy=audit['policy'];complete=json.loads((recovery/'complete.json').read_text());records=json.load(gzip.open(base/'controls.json.gz','rt'));nold=len(records)
    raw=io.reconstructions_from_json(json.loads(rawfile.read_text()))[0];rect=io.reconstructions_from_json(json.loads(rectfile.read_text()))[0];origin=np.array(json.loads(Path(cfg['transform']).read_text())['mesh_to_global_utm_translation']);bins={};counts=Counter();by_batch={};inputs={str(p):identity(p) for p in [base/'controls.json.gz',base/'audit.json',recovery/'complete.json',rawfile,rectfile,Path(__file__)]}
    marker=root/'recovery-controls-complete.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        if any(saved['inputs'].get(k)!=v for k,v in inputs.items()):raise ValueError('Completed recovery control inputs changed')
        for p,v in saved['inputs'].items():
            if identity(p)!=v:raise ValueError('Completed recovery evidence changed: '+p)
        if identity(root/'controls.json.gz')!=saved['output']:raise ValueError('Completed recovery controls changed')
        return saved
    for result in complete['results']:
        if result['verification']['passed']:by_batch.setdefault(result['evidence'],{})[result['source_frame_index']]=result
    maximum_error=0.
    for directory,frames in sorted(by_batch.items()):
        source=Path(directory)/'scan_matches.csv.gz';inputs[str(source)]=identity(source)
        # Verify the compact evidence against its completed native batch receipt.
        receipt=json.loads((recovery/(Path(directory).name+'.json')).read_text())
        if {k:inputs[str(source)][k] for k in ('bytes','sha256')}!=receipt['files'][str(source)]:raise ValueError('Recovery match evidence changed')
        with gzip.open(source,'rt') as f:
            for m in csv.DictReader(f):
                result=frames.get(int(m['sourceFrameIndex']))
                if result is None or m['lifted_ok']!='true' or m['final_inlier']!='true':continue
                u,v,x,y,z=[float(m[k]) for k in ['actual_u','actual_v','world_x','world_y','world_z']]
                if not np.isfinite([u,v,x,y,z]).all() or not(0<=u<960 and 0<=v<540):continue
                size=policy['geographic_holdout_cell_m']
                if min(x%size,size-x%size,y%size,size-y%size)<policy['geographic_boundary_guard_m']:counts['boundary_excluded']+=1;continue
                name=result['shot'];rawname=name.removesuffix('.tif');shot=raw.shots[rawname];pixel=features.normalized_image_coordinates(np.array([[u,v]]),960,540)[0];bearing=rect.shots[name].camera.pixel_bearing(pixel);norm=shot.camera.project(bearing);back=rect.shots[name].camera.project(shot.camera.pixel_bearing(norm));error=float(np.linalg.norm(back-pixel)*960);maximum_error=max(maximum_error,error)
                if error>.01:raise ValueError('Recovered raw/rectified camera roundtrip exceeds .01px')
                split,cell=partition(policy,audit['site'],result['flight'],result['stream'],result['frame'],[x,y]);direction=shot.pose.get_rotation_matrix().T@shot.camera.pixel_bearing(norm)
                if np.linalg.norm(direction[:2])<1e-8:continue
                priority=stable_hash(policy['seed'],result['flight'],result['stream'],result['frame'],'RECOVERED_RECTIFIED',m['match_id']);key=(rawname,int(u*4/960),int(v*4/540))
                candidate=dict(shot=rawname,flight=result['flight'],stream=result['stream'],frame=result['frame'],match_id='recovered-'+m['match_id'],actual_uv=[u,v],world_xyz=[x,y,z],priority=priority,source=str(source),source_frame_index=result['source_frame_index'],refined_normalized_uv=norm.tolist(),center_utm=(shot.pose.get_origin()+origin).tolist(),direction_utm=direction.tolist(),split=split,geographic_cell=list(cell),base_weight=1.,sigma_xy_m=policy['sigma_xy_m'],sigma_z_m=policy['sigma_z_m'],camera_roundtrip_px=error,pixel_contract='Solved rectified perspective bearing -> shared raw Brown camera projection')
                if key not in bins or priority<bins[key]['priority']:bins[key]=candidate
    density=Counter();added=[]
    for r in sorted(bins.values(),key=lambda r:r['priority']):
        key=tuple(math.floor(x/policy['map_density_cell_m']) for x in r['world_xyz'][:2])
        if density[key]>=policy['max_per_map_density_cell'] or nold+len(added)>=policy['max_controls']:counts['density_or_total_budget_excluded']+=1;continue
        density[key]+=1;added.append(r)
    records.extend(added)
    with gzip.open(root/'controls.json.gz','wt') as f:json.dump(records,f,separators=(',',':'))
    # Keep original audit fields expected by the established BA; no new rigid fit.
    audit['recovered_controls']=dict(inputs=inputs,original_controls_unchanged=nold,added_controls=len(added),new_split_counts=dict(Counter(r['split'] for r in added)),maximum_pixel_roundtrip_px=maximum_error,policy='Original controls and indices retained; same4x4 image bins and25m density/16cap applied separately to new recovered-frame pool; combined20k cap. UniformXY uncertainty, original holdouts retained, no SCANZ prior.',counts=dict(counts))
    atomic_json(root/'audit.json',audit);atomic_json(root/'recovery-controls-complete.json',dict(output=identity(root/'controls.json.gz'),**audit['recovered_controls']));print('Recovered controls',len(added),dict(Counter(r['split'] for r in added)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()
