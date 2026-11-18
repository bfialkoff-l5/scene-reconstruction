"""Export a frozen rectified OpenSfM solve for independent COLMAP dense stereo.

No SfM, camera adjustment, re-undistortion or feature matching. Same source image
pixels, camera/world axes and proposed dense neighbors. COLMAP's +.5 pixel
center convention is explicit and tested against native OpenSfM projections.
"""
import argparse,json,shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from .schema import atomic_json
from .surface_reconstruction import identity


def colmap_pixel(normalized,width,height):
    return np.asarray(normalized)*max(width,height)+np.array([width/2,height/2])


def rectified_observation(raw_camera,rectified_camera,raw_normalized):
    # This pinned native fork copies non-panorama observations verbatim into
    # undistorted/tracks.csv. Their coordinates remain in the raw camera model.
    return rectified_camera.project(raw_camera.pixel_bearing(raw_normalized))


def ensure_stereo_output_dirs(output):
    """COLMAP PatchMatch writes into these folders but does not create them."""
    for name in ['depth_maps','normal_maps','consistency_graphs']:
        folder=Path(output)/'stereo'/name
        folder.mkdir(parents=True,exist_ok=True)
        # Fail before hours of GPU work if the actual worker cannot write here.
        import tempfile
        with tempfile.TemporaryFile(dir=folder):
            pass


def prepare(cfg,output):
    from opensfm import dataset
    output=Path(output);output.mkdir(parents=True,exist_ok=True);ensure_stereo_output_dirs(output);sfm=Path(cfg['opensfm']);source=dataset.DataSet(str(sfm));raw=source.load_reconstruction()[0];data=source.undistorted_dataset();rec=data.load_undistorted_reconstruction()[0];tracks=source.load_tracks_manager();shot_ids=data.load_undistorted_shot_ids();raw_names={rect_name:raw_name for raw_name,children in shot_ids.items() for rect_name in children};names=sorted(rec.shots);index={n:i+1 for i,n in enumerate(names)};cameras=sorted(rec.cameras);camid={n:i+1 for i,n in enumerate(cameras)}
    inputs=dict(config=cfg,raw_geometry=identity(sfm/'reconstruction.json'),rectified=identity(sfm/'undistorted/reconstruction.json'),tracks=identity(sfm/'tracks.csv'),shot_ids=identity(sfm/'undistorted/undistorted_shot_ids.json'),neighbors=identity(cfg['neighbors']),algorithm=identity(__file__))
    if (output/'prepare.json').exists():
        old=json.loads((output/'prepare.json').read_text())
        if old['inputs']!=inputs:raise ValueError('COLMAP workspace inputs changed')
        for p,v in old['files'].items():
            if identity(p)!=v:raise ValueError('COLMAP workspace export changed')
        return old
    sparse=output/'sparse';sparse.mkdir(exist_ok=True);images=output/'images'
    if not images.exists():images.symlink_to((sfm/'undistorted/images').resolve(),target_is_directory=True)
    rows=[]
    for name in cameras:
        camera=rec.cameras[name]
        if camera.projection_type!='perspective' or any(abs(x)>1e-12 for x in [camera.k1,camera.k2]):raise ValueError('Require undistorted pinhole input')
        w,h=camera.width,camera.height;f=camera.focal*max(w,h);rows.append(f'{camid[name]} PINHOLE {w} {h} {f:.17g} {f:.17g} {w/2:.17g} {h/2:.17g}')
    (sparse/'cameras.txt').write_text('\n'.join(rows)+'\n');pointids={p:i+1 for i,p in enumerate(sorted(rec.points))};pointtracks=defaultdict(list);point_error_sums=defaultdict(float);max_error=0.;clipped=0
    with (sparse/'images.txt').open('w') as f:
        for name in names:
            shot=rec.shots[name];raw_name=raw_names[name];raw_shot=raw.shots[raw_name]
            if len(shot_ids[raw_name])!=1:raise ValueError('Require one rectified view per source image')
            np.testing.assert_allclose(shot.pose.get_rotation_matrix(),raw_shot.pose.get_rotation_matrix(),atol=1e-8,rtol=0)
            np.testing.assert_allclose(shot.pose.get_origin(),raw_shot.pose.get_origin(),atol=1e-7,rtol=0)
            R=shot.pose.get_rotation_matrix();q=Rotation.from_matrix(R).as_quat();t=shot.pose.translation;f.write(' '.join(map(str,[index[name],q[3],*q[:3],*t,camid[shot.camera.id],name]))+'\n');observations=[]
            for pid,obs in sorted(tracks.get_shot_observations(raw_name).items()):
                if pid not in pointids:continue
                cp=shot.pose.transform(rec.points[pid].coordinates)
                if cp[2]<=0:continue
                uv=colmap_pixel(rectified_observation(raw_shot.camera,shot.camera,obs.point),shot.camera.width,shot.camera.height)
                if not np.isfinite(uv).all() or not (.5<=uv[0]<=shot.camera.width-.5 and .5<=uv[1]<=shot.camera.height-.5):clipped+=1;continue
                n=len(observations);observations.append((uv[0],uv[1],pointids[pid]));pointtracks[pid].append((index[name],n))
                focal=shot.camera.focal*max(shot.camera.width,shot.camera.height)
                predicted=cp[:2]/cp[2]*focal+[shot.camera.width/2,shot.camera.height/2]
                point_error_sums[pid]+=float(np.linalg.norm(predicted-uv))
                if n%100==0:
                    native=colmap_pixel(shot.camera.project(cp),shot.camera.width,shot.camera.height);focal=shot.camera.focal*max(shot.camera.width,shot.camera.height);check=cp[:2]/cp[2]*focal+[shot.camera.width/2,shot.camera.height/2];max_error=max(max_error,float(np.linalg.norm(native-check)))
            f.write(' '.join(' '.join(map(str,o)) for o in observations)+'\n')
    with (sparse/'points3D.txt').open('w') as f:
        for pid in sorted(pointtracks):
            point=rec.points[pid];rgb=point.color;error=point_error_sums[pid]/len(pointtracks[pid]);f.write(' '.join(map(str,[pointids[pid],*point.coordinates,*rgb,error,*(x for obs in pointtracks[pid] for x in obs)]))+'\n')
    neighbors=json.loads(Path(cfg['neighbors']).read_text());ordered=neighbors['rows'];lookup={r['id']:r['name'] for r in ordered};stereo=output/'stereo';stereo.mkdir(exist_ok=True)
    with (stereo/'patch-match.cfg').open('w') as f:
        for row in ordered:f.write(row['name']+'\n'+', '.join(lookup[j] for j in row['selected'][:12])+'\n')
    (stereo/'fusion.cfg').write_text('\n'.join(names)+'\n')
    if max_error>1e-8:raise ValueError('COLMAP/OpenSfM projection convention mismatch')
    files={str(p):identity(p) for p in [sparse/'cameras.txt',sparse/'images.txt',sparse/'points3D.txt',stereo/'patch-match.cfg',stereo/'fusion.cfg']};report=dict(inputs=inputs,files=files,images=len(names),points=len(pointtracks),clipped_rectified_observations=clipped,maximum_projection_convention_error_px=max_error,pixel_convention='Raw source-camera bearings mapped to rectified perspective; observations outside the actual rectified canvas excluded. COLMAP top-left pixel center(.5,.5), principal point(w/2,h/2); source OpenSfM pixel center(0,0). Same image pixels, +.5 measurement conversion.',camera_adjustment=False);atomic_json(output/'prepare.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()
