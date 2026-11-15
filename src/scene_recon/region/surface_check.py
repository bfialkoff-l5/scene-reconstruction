"""Held-out SCAN rays intersect actual surfaces: full XY, without SCAN height GT."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import numpy as np

from .scan_controls import sha,stats
from .schema import atomic_json


def load_triangles(path):
    with Path(path).open('rb') as stream:
        header=[]
        for _ in range(50):
            line=stream.readline().decode('ascii').strip();header.append(line)
            if line=='end_header':break
        else:raise ValueError('PLY header too long')
        if header[:2]!=['ply','format binary_little_endian 1.0']:
            raise ValueError('Unsupported surface encoding')
        nv=int(next(v.split()[-1] for v in header if v.startswith('element vertex ')))
        nf=int(next(v.split()[-1] for v in header if v.startswith('element face ')))
        properties=[v for v in header if v.startswith('property ')]
        if properties!=['property float32 x','property float32 y','property float32 z','property list uint8 uint32 vertex_indices']:
            raise ValueError('Unsupported surface properties; do not guess at binary layout')
        vertices=np.fromfile(stream,dtype='<f4',count=nv*3).reshape(nv,3)
        faces=np.fromfile(stream,dtype=np.dtype([('n','u1'),('i','<u4',(3,))]),count=nf)
        if len(faces)!=nf or np.any(faces['n']!=3) or np.any(faces['i']>=nv) or not np.isfinite(vertices).all():
            raise ValueError('Invalid triangular surface')
    return vertices[faces['i']].astype(np.float64)


class Surface:
    def __init__(self,triangles,leaf_size=32):
        self.triangles=np.asarray(triangles,dtype=np.float64)
        lower=self.triangles.min(axis=1);upper=self.triangles.max(axis=1);centers=(lower+upper)/2
        self.nodes=[]
        def build(ids):
            index=len(self.nodes);lo=lower[ids].min(axis=0);hi=upper[ids].max(axis=0)
            self.nodes.append(None)
            if len(ids)<=leaf_size:self.nodes[index]=(lo,hi,None,None,ids)
            else:
                axis=int(np.argmax(hi-lo));middle=len(ids)//2
                order=np.argpartition(centers[ids,axis],middle);ids=ids[order]
                a,b=build(ids[:middle]),build(ids[middle:]);self.nodes[index]=(lo,hi,a,b,None)
            return index
        build(np.arange(len(self.triangles)))

    def intersect(self,origin,direction):
        origin=np.asarray(origin,dtype=float);direction=np.asarray(direction,dtype=float)
        nearest=np.inf;stack=[0]
        def box(lo,hi):
            t0,t1=0.,nearest
            for axis in range(3):
                if abs(direction[axis])<1e-12:
                    if origin[axis]<lo[axis] or origin[axis]>hi[axis]:return False
                else:
                    a=(lo[axis]-origin[axis])/direction[axis];b=(hi[axis]-origin[axis])/direction[axis]
                    if a>b:a,b=b,a
                    t0=max(t0,a);t1=min(t1,b)
                    if t1<t0:return False
            return True
        while stack:
            lo,hi,left,right,ids=self.nodes[stack.pop()]
            if not box(lo,hi):continue
            if ids is None:stack.extend((left,right));continue
            tri=self.triangles[ids];e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0]
            h=np.cross(direction,e2);det=np.einsum('ij,ij->i',e1,h)
            valid=np.abs(det)>1e-10
            inv=np.divide(1.,det,out=np.zeros_like(det),where=valid)
            s=origin-tri[:,0];u=inv*np.einsum('ij,ij->i',s,h)
            q=np.cross(s,e1);v=inv*(q@direction);t=inv*np.einsum('ij,ij->i',e2,q)
            valid&=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(t>1e-6)&(t<nearest)
            if valid.any():nearest=float(t[valid].min())
        return None if not np.isfinite(nearest) else origin+nearest*direction


def run(args):
    from opensfm import io
    spec=json.loads(args.manifest.read_text());controls=json.load(gzip.open(spec['controls'],'rt'))
    rows=[r for r in controls if r['split']=='both_holdout']
    results={};all_errors={};all_hits={};all_components={};started=time.time()
    for product in spec['products']:
        tick=time.time();label=product['id'];print('Building surface index',label,flush=True)
        rec=io.reconstructions_from_json(json.loads(Path(product['geometry']).read_text()))[0]
        origin=np.array(json.loads(Path(product['transform']).read_text())['mesh_to_global_utm_translation'])
        surface=Surface(load_triangles(product['mesh']))
        bounds=dict(minimum=surface.nodes[0][0].tolist(),maximum=surface.nodes[0][1].tolist())
        errors=[];hits=[];components=[];missing=Counter();roundtrips=[]
        for row in rows:
            shot=rec.shots[row['shot']] if row['shot'] in rec.shots else None
            hit=None
            if shot is not None:
                direction=shot.pose.get_rotation_matrix().T@shot.camera.pixel_bearing(row['refined_normalized_uv'])
                hit=surface.intersect(shot.pose.get_origin(),direction)
            if hit is None:errors.append(None);hits.append(None);components.append(None);missing[row['flight']]+=1
            else:
                world=hit+origin
                delta=world[:2]-row['world_xyz'][:2];axis=direction[:2]/np.linalg.norm(direction[:2])
                components.append(dict(along_view_m=float(delta@axis),cross_view_m=float(delta@np.array([-axis[1],axis[0]]))))
                errors.append(float(np.linalg.norm(delta)))
                hits.append(world.tolist())
                roundtrips.append(float(np.linalg.norm(shot.project(hit)-row['refined_normalized_uv'])*1920))
        roundtrip=dict(maximum_px=max(roundtrips,default=None),
            p90_px=float(np.percentile(roundtrips,90)) if roundtrips else None,
            above_point_one_pixel=int(np.sum(np.array(roundtrips)>.1)))
        print('Raw pixel round trips',label,json.dumps(roundtrip),flush=True)
        all_errors[label]=errors;all_hits[label]=hits
        all_components[label]=components
        valid=[e for e in errors if e is not None]
        results[label]=dict(n=len(rows),hits=len(valid),missing_by_flight=dict(missing),full_xy_error_m=stats(valid),
            along_view_error_m=stats([v['along_view_m'] for v in components if v is not None]),
            cross_view_error_m=stats([v['cross_view_m'] for v in components if v is not None]),
            maximum_raw_pixel_roundtrip_error=max(roundtrips,default=None),
            raw_pixel_roundtrip=roundtrip,
            mesh_bounds_local=bounds,elapsed_seconds=time.time()-tick,
            geometry_sha256=sha(product['geometry']),mesh_sha256=sha(product['mesh']))
        print(label,json.dumps(results[label]),flush=True)
        del surface
    common=[i for i in range(len(rows)) if all(all_errors[p['id']][i] is not None for p in spec['products'])]
    paired=[i for i in range(len(rows)) if all(all_errors[p][i] is not None for p in ('control','candidate'))]
    from .pair_quality import block_bootstrap
    uncertainty=block_bootstrap(np.array([all_errors['control'][i] for i in paired]),
        np.array([all_errors['candidate'][i] for i in paired]),[rows[i]['geographic_cell'] for i in paired])
    comparisons={}
    for a,b in spec.get('comparisons',[['control','candidate']]):
        indices=[i for i in range(len(rows)) if all_errors[a][i] is not None and all_errors[b][i] is not None]
        comparisons[a+'_vs_'+b]=dict(common_hits=len(indices),
            xy_error_m={p:stats([all_errors[p][i] for i in indices]) for p in (a,b)},
            uncertainty=block_bootstrap(np.array([all_errors[a][i] for i in indices]),np.array([all_errors[b][i] for i in indices]),
                                        [rows[i]['geographic_cell'] for i in indices]),
            by_flight={f:{p:stats([all_errors[p][i] for i in indices if rows[i]['flight']==f]) for p in (a,b)}
                       for f in sorted({r['flight'] for r in rows})})
    report=dict(schema='scan-surface-check-v1',controls_sha256=sha(spec['controls']),source_sha256=sha(Path(__file__)),
        pixel_ray_validation_passed=all(v['raw_pixel_roundtrip']['above_point_one_pixel']==0 for v in results.values()),
        pixel_ray_validation_tolerance_px=.1,
        products=results,comparisons=comparisons,common_all_product_hits=len(common),
        common_xy_error_m={p['id']:stats([all_errors[p['id']][i] for i in common]) for p in spec['products']},
        control_candidate_common_hits=len(paired),control_candidate_uncertainty=uncertainty,
        control_candidate_common_xy_error_m={p:stats([all_errors[p][i] for i in paired]) for p in ('control','candidate')},
        common_by_flight={f:{p:stats([all_errors[p][i] for i in paired if rows[i]['flight']==f]) for p in ('control','candidate')}
                          for f in sorted({r['flight'] for r in rows})},
        observations=[dict(shot=r['shot'],flight=r['flight'],reference_xy=r['world_xyz'][:2],
            errors_m={p['id']:all_errors[p['id']][i] for p in spec['products']},
            components={p['id']:all_components[p['id']][i] for p in spec['products']},
            surface_hit_xyz={p['id']:all_hits[p['id']][i] for p in spec['products']}) for i,r in enumerate(rows)],
        elapsed_seconds=time.time()-started,
        metric='Nearest positive camera-ray intersection with the actual untextured mesh, compared in full map XY with held-out SCAN matches. Raw Brown bearing and recorded native UTM origin; no SCAN height assumed.',
        limitations='SCAN correspondence error, occlusions and surface error remain coupled. These are reused development holdouts. Fast surfaces and preserved dense are different products; report missing hits and inspect visuals.')
    atomic_json(args.output,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())


if __name__=='__main__':main()
