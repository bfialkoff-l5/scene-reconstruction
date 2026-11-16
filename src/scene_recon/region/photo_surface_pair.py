"""Compare actual mesh-warped photo patches at a frozen development sample.

No plane fitting, image alignment, height search, point reselection or correction.
Read windows stay bounded by the existing 17x17 photographic probe reader.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .schema import atomic_json
from .scan_controls import sha
from .photo_height_probe import Patches,correlation,project_perspective
from .surface_check import Surface,load_triangles


def run(args):
    from opensfm import io,features
    manifest=json.loads(args.manifest.read_text());sample=json.loads(args.sample.read_text());products={};started=time.time()
    for product in manifest['products']:
        rec=io.reconstructions_from_json(json.loads(Path(product['geometry']).read_text()))[0]
        rect=io.reconstructions_from_json(json.loads(Path(product['rectified']).read_text()))[0]
        surface=Surface(load_triangles(product['mesh']));reader=Patches(product['images']);rows=[]
        for p in sample['points']:
            view=p['reference'];name=view['shot'];raw=rec.shots[name];source=rect.shots[name+'.tif'];cam=source.camera;uv=cam.project(raw.camera.pixel_bearing(view['uv']));center=features.denormalized_image_coordinates(np.array([uv]),cam.width,cam.height)[0];grid=np.stack(np.meshgrid(np.arange(-8,9)+center[0],np.arange(-8,9)+center[1]),-1).reshape(-1,2);norm=features.normalized_image_coordinates(grid,cam.width,cam.height);C=source.pose.get_origin();R=source.pose.get_rotation_matrix();directions=np.array([R.T@cam.pixel_bearing(v) for v in norm]);patch=reader.patch(name+'.tif',grid);hits=[surface.intersect(C,d) for d in directions];entry=dict(point=p['point'],windows=p['windows'],targets=[])
            if patch is None:entry['missing']='invalid_reference_patch'
            elif any(h is None for h in hits):entry['missing']='incomplete_surface_patch'
            else:
                xyz=np.array(hits)
                for target in p['targets']:
                    shot=rect.shots[target['shot']+'.tif'];camera=shot.camera;pixels=project_perspective(xyz,shot.pose.get_origin(),shot.pose.get_rotation_matrix(),camera.width,camera.height,camera.focal);projected=reader.patch(target['shot']+'.tif',pixels);value=correlation(patch,projected) if projected is not None else np.nan;toward=xyz[144]-shot.pose.get_origin();hit=surface.intersect(shot.pose.get_origin(),toward/np.linalg.norm(toward));entry['targets'].append(dict(shot=target['shot'],zncc=float(value) if np.isfinite(value) else None,first_surface_distance_m=float(np.linalg.norm(hit-xyz[144])) if hit is not None else None))
            rows.append(entry)
        products[product['id']]=dict(rows=rows,rejections=dict(reader.counts),geometry_sha256=sha(product['geometry']),mesh_sha256=sha(product['mesh']),source_images=reader.hashes);del surface;print('Photo surface evaluated',product['id'],len(rows),flush=True)
    a={ (r['point'],t['shot']):dict(t,windows=r['windows']) for r in products['control']['rows'] for t in r['targets'] if t['zncc'] is not None};b={ (r['point'],t['shot']):t for r in products['candidate']['rows'] for t in r['targets'] if t['zncc'] is not None};common=sorted(a.keys()&b.keys());gains=[dict(point=k[0],shot=k[1],windows=a[k]['windows'],control_zncc=a[k]['zncc'],candidate_zncc=b[k]['zncc'],gain=b[k]['zncc']-a[k]['zncc']) for k in common]
    def summary(rows):
        values=[r['gain'] for r in rows]
        return dict(common_comparisons=len(rows),median_gain=float(np.median(values)) if values else None,mean_gain=float(np.mean(values)) if values else None,improved_over_point02=sum(v>.02 for v in values),worsened_over_point02=sum(v<-.02 for v in values),median_control_zncc=float(np.median([r['control_zncc'] for r in rows])) if rows else None,median_candidate_zncc=float(np.median([r['candidate_zncc'] for r in rows])) if rows else None)
    windows=sorted({w for r in gains for w in r['windows']});atomic_json(args.output,dict(sample_sha256=sha(args.sample),manifest_sha256=sha(args.manifest),source_sha256=sha(Path(__file__)),products=products,paired=summary(gains),by_window={w:summary([r for r in gains if w in r['windows']]) for w in windows},gains=gains,control_valid=len(a),candidate_valid=len(b),elapsed_seconds=time.time()-started,limitations='Frozen development photographs and all-flight fitted cameras; not independent survey accuracy or unseen-flight validation. Scores include occlusion/illumination ambiguity, reported alongside missing reads and first-surface visibility. Selection used training photo-height signals in some cells. No alignment, manual surface correction or pixel-dependent sample reselection.'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['manifest','sample','output']:p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
if __name__=='__main__':main()
