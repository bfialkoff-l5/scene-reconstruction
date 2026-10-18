"""Isolated, bounded dense continuation of the user-reviewed native ODM solve."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
import struct

SOURCE = Path('/opt/dlami/nvme/eitan_recon/region-runs/eitan-consolidated-five-proven-20261018')
RUN = SOURCE.with_name('eitan-consolidated-five-proven-dense-20261018')
FROZEN = ['reconstruction.json', 'reconstruction.topocentric.json',
          'undistorted/reconstruction.json', 'undistorted/reconstruction.nvm']

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)

def main():
    RUN.mkdir(exist_ok=True)
    original = {f: sha(SOURCE/'odm_input/opensfm'/f) for f in FROZEN}
    dataset = RUN/'odm_input'
    if not (RUN/'prepared.json').exists():
        assert not dataset.exists(), 'Incomplete preparation requires inspection'
        dataset.mkdir()
        for name in ['cameras.json', 'geo.txt', 'rotation_priors.json', 'images.json', 'img_list.txt']:
            shutil.copy2(SOURCE/'odm_input'/name, dataset/name)
        (dataset/'images').symlink_to(SOURCE/'odm_input/images', target_is_directory=True)
        # Share only read-only bulk inputs. All solve/config/product files are independent copies.
        def copy_sparse(src, dst):
            for item in src.iterdir():
                target = dst/item.name
                if item.is_dir() and item.name in ['features', 'matches', 'images']:
                    target.symlink_to(item, target_is_directory=True)
                elif item.is_dir():
                    target.mkdir()
                    copy_sparse(item, target)
                else:
                    shutil.copy2(item, target)
        (dataset/'opensfm').mkdir()
        copy_sparse(SOURCE/'odm_input/opensfm', dataset/'opensfm')
        # Preserve the exact geographic offset used by the accepted sparse export.
        (dataset/'odm_georeferencing').mkdir()
        for name in ['coords.txt', 'odm_georeferencing_model_geo.txt']:
            src = SOURCE/'odm_input/odm_georeferencing'/name
            if src.exists(): shutil.copy2(src, dataset/'odm_georeferencing'/name)
        dump(RUN/'prepared.json', {'source': str(SOURCE), 'frozen_sha256': original,
             'shared_inputs_read_only': True, 'camera_solution': 'unchanged accepted sparse solve',
             'depth_policy': {'pc_quality': 'medium', 'effective_max_dimension': 640,
                              'rectified_texture_dimensions': [1920,1080],
                              'estimated_fusion_peak_gib': 23, 'container_limit_gib': 40},
             'meshing': 'stock ODM Poisson depth 11; no RefineMesh',
             'user_review': 'User downloaded fast ortho, called it really solid, authorized dense continuation'})
    assert json.loads((RUN/'prepared.json').read_text())['frozen_sha256'] == original
    dump(RUN/'depth-policy.json', {'explicit_max_resolution':640, 'resolution_level':0,
        'minimum_resolution':320, 'stage_override':str(RUN/'openmvs-capped.py'),
        'stage_override_sha256':sha(RUN/'openmvs-capped.py'),
        'reason':'Native minimum-size/pyramid rounding produced 960px maps; enforce actual 640px cap',
        'predicted_fusion_peak_gib':23, 'container_limit_gib':40})
    def check_frozen():
        for name, expected in original.items():
            assert sha(SOURCE/'odm_input/opensfm'/name) == expected, 'Source changed: '+name
            assert sha(dataset/'opensfm'/name) == expected, 'Dense camera solution changed: '+name
    check_frozen()
    command = [sys.executable, '/code/run.py', '--project-path', str(RUN), 'odm_input',
        '--cameras', str(dataset/'cameras.json'), '--feature-quality', 'high', '--feature-type', 'dspsift',
        '--matcher-neighbors', '64', '--matcher-type', 'flann', '--gps-accuracy', '0.5',
        '--sfm-algorithm', 'incremental', '--auto-boundary', '--max-concurrency', '12',
        '--orthophoto-resolution', '5', '--pc-quality', 'medium', '--mesh-octree-depth', '11',
        '--mesh-size', '1000000']
    for stage, extra in [('depth', ['--rerun-from','openmvs','--end-with','openmvs']),
                         ('products', ['--rerun-from','odm_filterpoints'])]:
        marker = RUN/(stage+'-complete.json')
        if marker.exists(): continue
        dump(RUN/'status.json', {'stage': stage, 'started_utc': time.strftime('%FT%TZ',time.gmtime())})
        dump(RUN/(stage+'-command.json'), command+extra)
        with (RUN/(stage+'.log')).open('w') as log:
            result = subprocess.run(command+extra, stdout=log, stderr=subprocess.STDOUT, cwd=RUN)
        check_frozen()
        if result.returncode:
            dump(RUN/'status.json', {'stage': stage, 'failed': True, 'returncode': result.returncode})
            raise RuntimeError(f'{stage} failed: {result.returncode}; inspect log')
        if stage == 'depth':
            maps = list((dataset/'opensfm/undistorted/openmvs/depthmaps').glob('depth*.dmap'))
            assert maps, 'No measured depth maps'
            shapes = set()
            for path in maps:
                with path.open('rb') as stream: header=stream.read(20)
                assert header[:2] == b'DR'
                shapes.add(struct.unpack_from('<II',header,12))
            assert max(max(shape) for shape in shapes) <= 640, shapes
            dump(RUN/'depth-dimensions.json', {'maps':len(maps),'dimensions':sorted(shapes)})
        dump(marker, {'completed_utc': time.strftime('%FT%TZ',time.gmtime()), 'frozen_verified': True})
    deliver = RUN/'deliverables'
    deliver.mkdir(exist_ok=True)
    for name, src in [('ortho.tif', dataset/'odm_orthophoto/odm_orthophoto.tif'),
                      ('cloud.laz', dataset/'odm_georeferencing/odm_georeferenced_model.laz')]:
        assert src.stat().st_size > 0
        if not (deliver/name).exists(): (deliver/name).symlink_to(src)
    mesh = dataset/'odm_texturing'
    assert list(mesh.glob('*.obj')) and list(mesh.glob('*.mtl'))
    with zipfile.ZipFile(deliver/'mesh.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(mesh.iterdir()):
            if path.is_file() and path.suffix.lower() in ['.obj','.mtl','.jpg','.jpeg','.png','.tif']:
                archive.write(path,path.name)
        for name in ['coords.txt','odm_georeferencing_model_geo.txt']:
            path = dataset/'odm_georeferencing'/name
            if path.exists(): archive.write(path,name)
        archive.writestr('README.txt', 'ODM textured 3D model. Keep OBJ, MTL and texture files together. Local UTM metre coordinates; georeferencing offset is recorded in the adjacent coordinate files.\n')
    dump(deliver/'manifest.json', {'source':str(SOURCE), 'dense_run':str(RUN),
         'frozen_sha256': original, 'assets': {p.name:{'bytes':p.stat().st_size,'sha256':sha(p)}
         for p in sorted(deliver.iterdir()) if p.name!='manifest.json'}})
    dump(RUN/'status.json', {'stage':'complete', 'completed_utc':time.strftime('%FT%TZ',time.gmtime()),
         'deliverables':str(deliver), 'frozen_verified':True, 'visual_review_pending':True})

if __name__ == '__main__': main()
