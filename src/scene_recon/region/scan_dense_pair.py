"""Matched dense derivatives of already-converged fixed-camera geometry arms."""
import argparse,json,os,shutil,struct,time
from pathlib import Path
from .odm import clone_dataset,frozen,assert_frozen,native
from .odm_delivery import package
from .scan_controls import sha
from .scan_dense import verify_assets
from .schema import atomic_json
from .solver_report import solver_status


def verify_pair(arm,other):
    results=[];cameras=[]
    for p in (arm,other):
        r=json.load(open(p/'result.json'));status=solver_status((p/'ceres-report.txt').read_text())
        if not status['converged'] or status!=r['solver']:raise ValueError('Both geometry arms must have verified native convergence')
        if r['candidate_sha256']!=sha(p/'reconstruction.json'):raise ValueError('Geometry receipt changed')
        if not r['shared_camera_unchanged'] or not r['baseline_unchanged'] or r['shared_camera_count']!=1:
            raise ValueError('Require preserved baseline and one unchanged shared camera')
        if r['settings']['scan_altitude_prior']:raise ValueError('No verified SCAN height datum')
        results.append(r);cameras.append(json.load(open(p/'reconstruction.json'))[0]['cameras'])
    a,b=results
    for key in ('baseline_sha256','controls_sha256','audit_sha256','native_image'):
        if not a['inputs'].get(key) or a['inputs'][key]!=b['inputs'].get(key):raise ValueError('Pair identity differs: '+key)
    # Landmark joins are optional. If supplied, both arms must use the exact
    # same join asset and representation; unanchored matched arms remain valid.
    for key in ('landmark_anchors_sha256','anchor_representation'):
        if a['inputs'].get(key)!=b['inputs'].get(key):raise ValueError('Pair identity differs: '+key)
    if a['graph']!=b['graph'] or cameras[0]!=cameras[1]:raise ValueError('Pair graph or camera differs')
    return a


def run(args):
    ba=verify_pair(args.arm,args.other)
    gate=json.load(open(args.audit_gate))
    if gate['dense_comparison_authorized'] is not True:raise ValueError('Diagnostic audit does not authorize dense comparison')
    source=args.fast/'odm_input';hashes=frozen(source);receipt=json.load(open(args.fast/'result.json'))
    if receipt['candidate_sha256']!=ba['candidate_sha256']:
        raise ValueError('Fast geometry differs from BA arm')
    derivative=None;export_hashes={}
    if receipt.get('fitted_export'):
        from .geometry_derivative import verify_point_subset
        report=receipt.get('fitted_export')
        if not report or report!=json.load(open(args.fast/'fitted-export.json')) or report['baseline_graph']!=ba['graph']:
            raise ValueError('Fast geometry differs without a verified fitted-export receipt')
        checked=verify_point_subset(json.load(open(args.arm/'reconstruction.json'))[0],
            json.load(open(source/'opensfm/reconstruction.json'))[0],report)
        export_hashes={p:sha(source/'opensfm'/p) for p in ('tracks.csv','undistorted/tracks.csv')}
        derivative=dict(kind='fitted-point-subset-v1',parent_geometry_sha256=ba['candidate_sha256'],
            export_report_sha256=sha(args.fast/'fitted-export.json'),report=report,verification=checked,
            tracks_sha256=export_hashes,validator_sha256=sha(Path(__file__).with_name('geometry_derivative.py')))
    elif hashes['reconstruction.json']!=ba['candidate_sha256']:
        raise ValueError('Fast geometry differs without a verified fitted-export receipt')
    def assert_exports(dataset):
        if {p:sha(dataset/'opensfm'/p) for p in export_hashes}!=export_hashes:
            raise ValueError('Fitted export track files changed')
    root=args.output;root.mkdir(parents=True,exist_ok=True)
    identity=dict(arm_sha256=ba['candidate_sha256'],other_sha256=sha(args.other/'reconstruction.json'),
        geometry=hashes,native_image=os.environ['SCAN_NATIVE_IMAGE'],audit_gate_sha256=sha(args.audit_gate),source_sha256=sha(Path(__file__)),
        baseline_transform_sha256=sha(args.baseline/'deliverables/transform.json'),
        recipe=dict(depth_max_dimension=640,pc_quality='medium',threads=12,memory_gib=40,mesh_depth=11,mesh_size=1000000,refine_mesh=False))
    if derivative is not None:identity['geometry_derivative']=derivative
    if (root/'identity.json').exists() and json.load(open(root/'identity.json'))!=identity:raise ValueError('Dense identity changed')
    atomic_json(root/'identity.json',identity)
    if (root/'result.json').exists():verify_assets(json.load(open(root/'result.json')));print('Verified completed dense arm',flush=True);return
    mission=json.load(open(args.baseline/'mission.json'))['mission'];mission['execution'].update(threads=12,dense_threads=12,memory_gib=40,min_free_gb=50)
    if shutil.disk_usage(root).free<50*2**30:raise ValueError('Need 50GiB reserve')
    def status(stage):atomic_json(root/'status.json',dict(stage=stage,updated_unix=time.time()));print(stage,flush=True)
    target=root/'dense/odm_input';status('clone frozen camera checkpoint');clone_dataset(source,target,hashes)
    assert_exports(source);assert_exports(target)
    if not (root/'depth.json').exists():
        status('dense depth and fusion');native(target,mission,'depth')
        maps=sorted((target/'opensfm/undistorted/openmvs/depthmaps').glob('depth*.dmap'));shapes=set()
        for p in maps:
            with p.open('rb') as f:h=f.read(20)
            if h[:2]!=b'DR':raise ValueError('Invalid depth map')
            shapes.add(struct.unpack_from('<II',h,12))
        if not maps or any(min(s)<=0 or max(s)>640 for s in shapes):raise ValueError('Actual depth dimensions exceed frozen recipe')
        cloud=target/'opensfm/undistorted/openmvs/scene_dense.ply'
        if not cloud.exists():cloud=cloud.with_name('model.ply')
        if not cloud.is_file() or cloud.stat().st_size==0:raise ValueError('Missing fused cloud')
        assert_frozen(target,hashes);assert_frozen(source,hashes)
        assert_exports(source);assert_exports(target)
        atomic_json(root/'depth.json',dict(maps=len(maps),dimensions=sorted(shapes),cloud=str(cloud),cloud_bytes=cloud.stat().st_size,geometry_unchanged=True))
    if not (root/'products.json').exists():
        status('dense mesh textures and ortho');native(target,mission,'dense-products')
        assert_frozen(target,hashes);assert_frozen(source,hashes);atomic_json(root/'products.json',dict(geometry_unchanged=True))
        assert_exports(source);assert_exports(target)
    status('portable cloud and textured mesh packaging')
    (root/'inputs').mkdir(exist_ok=True)
    for name in ('frames.json','camera-seed.json'):shutil.copy2(args.baseline/'inputs'/name,root/'inputs'/name)
    (root/'sparse').mkdir(exist_ok=True)
    if not (root/'sparse/odm_input').exists():(root/'sparse/odm_input').symlink_to(source)
    metrics=dict(kind='Matched fixed-camera SCAN dense experiment',registered_images=ba['registered_cameras'],
        frozen_graph_image_residuals=ba['after_image'],scan_heldout=ba['after_scan'],trial_receipt=str(args.arm/'result.json'))
    atomic_json(root/'sparse/sparse-review.json',metrics)
    # Stage the FAST TIFF inside this output; packaging may hardlink it.
    staged=root/'deliverables/fast-ortho.tif';staged.parent.mkdir(parents=True,exist_ok=True)
    if not staged.exists():shutil.copy2(source/'odm_orthophoto/odm_orthophoto.tif',staged)
    if sha(staged)!=receipt['ortho_sha256']:raise ValueError('Staged fast ortho changed')
    package(root,dict(dataset=str(source)),dict(dataset=str(target)),
        dict(dataset=str(root/'sparse/odm_input'),frozen_sha256=hashes,metrics=metrics,
             height_constraints=ba['settings'].get('terrain_height_prior')),mission)
    assert_frozen(target,hashes);assert_frozen(source,hashes)
    assets={str(p):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in (root/'deliverables').iterdir() if p.is_file()}
    atomic_json(root/'result.json',dict(identity=identity,assets=assets,geometry_unchanged=True,depth=json.load(open(root/'depth.json'))))
    status('complete')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('arm','other','fast','baseline','audit-gate','output'):p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
if __name__=='__main__':main()
