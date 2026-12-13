#!/usr/bin/env python3
"""Preserve this accepted checkpoint; never rerun reconstruction or overwrite it."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import time

REPO=Path(__file__).resolve().parents[1]
BASE=Path('/opt/dlami/nvme/eitan_recon')
FAST=BASE/'region-runs/eitan-consolidated-five-proven-20261018'
SELECTION=BASE/'region-runs/eitan-consolidated-five-selection-20261018'
DENSE=BASE/'region-runs/eitan-consolidated-five-proven-dense-20261018'
RENDER=BASE/'flight-render-20261018'
DEST=Path('/home/ubuntu/eitan-results/20261018-accepted-baseline-v1')
PARTIAL=DEST.with_name(DEST.name+'.partial')
IMAGE='opendronemap/odm@sha256:b53124846c00846fb05cc484fb61a314e55b19ae498e596446f4b82e02abb6d1'
SEED=REPO.parent/'experiments/20261015-corpus-frames/frame-only/odm_input/cameras.json'
GIB=2**30
RESERVE=35*GIB

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def verify(root):
    report=json.loads((root/'PRESERVATION.json').read_text())
    assert report['complete'] is True
    for item in report['files']:
        path=root/item['path']
        assert not path.is_symlink() and path.stat().st_size==item['bytes'],path
        assert sha(path)==item['sha256'],path
    print('Verified existing preserved checkpoint:',root,flush=True)

def verify_engine(path):
    """Docker's pinned reference can be an OCI index, not the config digest."""
    with tarfile.open(path) as archive:
        names=set(archive.getnames());root='blobs/sha256/'+IMAGE.split(':')[1]
        if root not in names:
            manifest=json.load(archive.extractfile('manifest.json'))
            config=archive.extractfile(manifest[0]['Config']).read()
            assert hashlib.sha256(config).hexdigest()==IMAGE.split(':')[1]
            return {'format':'legacy_config_digest','pinned_digest_verified':True}
        checked=set()
        def visit(digest,metadata=True):
            if digest in checked:return
            member='blobs/sha256/'+digest.split(':')[1]
            h=hashlib.sha256();chunks=[]
            with archive.extractfile(member) as stream:
                for chunk in iter(lambda:stream.read(8*1024*1024),b''):
                    h.update(chunk)
                    if metadata:chunks.append(chunk)
            assert h.hexdigest()==digest.split(':')[1],digest
            checked.add(digest)
            if metadata:
                value=json.loads(b''.join(chunks))
                children=value.get('manifests',[])+value.get('layers',[])
                # An OCI manifest has a config descriptor; a config blob itself
                # has a runtime-settings object also named "config".
                if isinstance(value.get('config'),dict) and 'digest' in value['config']:
                    children.append(value['config'])
                for child in children:
                    visit(child['digest'],child.get('mediaType','').endswith('json'))
        visit(IMAGE)
        return {'format':'oci_index_graph','pinned_digest_verified':True,'verified_blobs':len(checked)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-partial',action='store_true',help='Reverify existing partial files and finish preservation')
    args=parser.parse_args()
    if DEST.exists():return verify(DEST)
    assert not PARTIAL.exists() or args.resume_partial, 'Inspect partial preservation; explicitly use --resume-partial'
    assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip(), 'Commit source first'
    revision=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
    assert sha(SEED)=='54e6bafcc5491304d1cabeff5db71c2a499e6c7c35221564f22a45d3363b2347'
    requests=[]
    def tree(source,prefix,exclude=()):
        for path in sorted(source.rglob('*')):
            rel=path.relative_to(source)
            if any(part in exclude for part in rel.parts):continue
            if path.is_file():requests.append((path,Path(prefix)/rel))
    tree(FAST,'fast-run')
    tree(SELECTION,'selection-run',exclude=('images',))
    tree(DENSE/'deliverables','dense-deliverables')
    for name in ['report.json','status.json','prepared.json','depth-policy.json','depth-dimensions.json',
                 'cloud-summary.json','resource-observed.json','launch.json','run_dense.py',
                 'openmvs-original.py','openmvs-capped.py','preview_dense.py','finalize_delivery.py']:
        requests.append((DENSE/name,Path('dense-evidence')/name))
    tree(RENDER/'deliverables','flight-preview')
    for name in ['report.json','status.json','render_flight.py','prepare_native.py','native-projection-check.json',
                 'native-rectification-maps.npz']:
        requests.append((RENDER/name,Path('render-evidence')/name))
    tree(BASE/'render-runtime','render-runtime',exclude=('__pycache__',))
    rows=json.loads((SELECTION/'rows.json').read_text())
    for flight in sorted({r['flight'] for r in rows}):
        folder=Path('/opt/dlami/nvme/eitan_raw')/flight
        requests.append((folder/'intrinsicK.csv',Path('raw-telemetry')/flight/'intrinsicK.csv'))
        for path in sorted((folder/'_derived_v2').glob('gt_*.csv')):
            requests.append((path,Path('raw-telemetry')/flight/'_derived_v2'/path.name))
    requests.append((SEED,Path('original-lab-seed.json')))
    assert len({str(dst) for src,dst in requests})==len(requests)
    image_size=int(subprocess.check_output(['docker','image','inspect',IMAGE,'--format','{{.Size}}'],text=True))
    expected=sum(src.stat().st_size for src,dst in requests)+image_size+256*1024**2
    assert expected<24*GIB, f'Checkpoint exceeds declared 24GiB budget: {expected/GIB}'
    needed=sum(src.stat().st_size for src,dst in requests if not (PARTIAL/dst).exists())
    if not (PARTIAL/'native-engine.tar').exists():needed+=image_size
    assert shutil.disk_usage(DEST.parent).free>needed+256*1024**2+RESERVE, 'Preserve35GiB free on persistent disk'
    PARTIAL.mkdir(exist_ok=args.resume_partial)
    print(f'Preserving {len(requests)} files plus source and engine; estimated {expected/GIB:.2f}GiB; reserve35GiB',flush=True)
    records=[];copied=0;last_progress=0
    for source,relative in requests:
        target=PARTIAL/relative;target.parent.mkdir(parents=True,exist_ok=True)
        before=(source.stat().st_size,source.stat().st_mtime_ns)
        if not target.exists():
            assert shutil.disk_usage(DEST.parent).free>source.stat().st_size+RESERVE
            shutil.copy2(source,target,follow_symlinks=True)
        assert target.stat().st_size==before[0],target
        original_hash=sha(source);assert sha(target)==original_hash,source
        assert before==(source.stat().st_size,source.stat().st_mtime_ns),f'Source changed during copy: {source}'
        records.append({'path':str(relative),'source':str(source),'bytes':target.stat().st_size,'sha256':original_hash})
        copied+=target.stat().st_size
        if copied-last_progress>GIB:
            print(f'Copied and verified {copied/GIB:.2f}GiB',flush=True);last_progress=copied
    code=PARTIAL/'source.tar.gz'
    subprocess.run(['git','-C',str(REPO),'archive','--format=tar.gz','--prefix=source/',f'--output={code}',revision],check=True)
    with tarfile.open(code) as archive:
        assert 'source/src/scene_recon/region/consolidation.py' in archive.getnames()
        assert 'source/audits/flight-render-20261018/render_flight.py' in archive.getnames()
    image=PARTIAL/'native-engine.tar'
    if not image.exists():
        print('Saving pinned native engine',flush=True)
        assert shutil.disk_usage(DEST.parent).free>image_size+RESERVE
        subprocess.run(['docker','image','save','--output',str(image),IMAGE],check=True)
    print('Verifying pinned native engine graph',flush=True)
    image_verification=verify_engine(image)
    for path in [code,image]:
        records.append({'path':path.name,'bytes':path.stat().st_size,'sha256':sha(path),'source':'generated from pinned git/image identity'})
    readme=PARTIAL/'README.txt'
    readme.write_text('Accepted Eitan baseline, 2026-10-18.\n\nfast-run/: complete accepted fast-ortho/sparse run, selected raw images, rectified images, features/matches and provenance.\nselection-run/: one/N-flight selection evidence and exact frame identities; duplicate images omitted.\ndense-deliverables/: independent regular copies of cloud, textured mesh and dense ortho.\nflight-preview/: still comparisons and synchronized MP4.\nraw-telemetry/ and original-lab-seed.json: CSV camera priors and original lab calibration seed.\nsource.tar.gz: exact tracked source at the commit recorded in PRESERVATION.json.\nnative-engine.tar: pinned Docker image; restore with docker load -i native-engine.tar.\n\nAll copied files were SHA256-checked against their sources. Delivery symlinks were dereferenced. See PRESERVATION.json for inventory and hashes.\n\nCamera checkpoints contain both native topocentric and exported UTM-local files; do not mix their conventions. Mesh offset is recorded in dense-deliverables/transform.json. Some execution metadata contains original absolute NVMe paths: restore the same paths or bind-mount fast-run/ at the recorded original run path before reusing native commands. This backup does not make the experimental regional default runner a validated end-to-end procedure.\n\nFull-length raw videos and regenerable dense depth caches are not copied. The accepted selected images are preserved. Raw-flight originals remain on the geoloc server. Persistent disk is separate from ephemeral NVMe, but this is not a backup on a different server.\n')
    records.append({'path':readme.name,'bytes':readme.stat().st_size,'sha256':sha(readme),'source':'preservation instructions'})
    total=sum(x['bytes'] for x in records)
    assert total<24*GIB and shutil.disk_usage(DEST.parent).free>RESERVE
    report={'complete':True,'completed_utc':time.strftime('%FT%TZ',time.gmtime()),'source_commit':revision,
            'native_image':IMAGE,'image_verification':image_verification,
            'recipe_tag':'accepted-eitan-20261018-v1',
            'accepted_fast_ortho_md5':'9f6de55be15a2046fef3e4735d5d22d5',
            'accepted_dense_ortho_md5':'301576b2f261de4aca168bae1fee2f12','selected_images':1588,
            'registered_images':1586,'dense_points':31519911,'total_bytes':total,'files':records,
            'preservation_scope':'Persistent-disk checkpoint with complete accepted sparse/fast inputs; dense/video deliverables and pinned engine; raw full videos and dense depth caches excluded',
            'all_source_copies_sha256_verified':True,'symlink_deliveries_dereferenced':True,
            'integration_status':'Selector integrated; proven ODM reconstruction still invoked through separate recorded audit launchers'}
    (PARTIAL/'PRESERVATION.json').write_text(json.dumps(report,indent=2)+'\n')
    PARTIAL.rename(DEST)
    print(f'Preserved and verified {total/GIB:.2f}GiB at {DEST}',flush=True)

if __name__=='__main__':main()
