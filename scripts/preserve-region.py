#!/usr/bin/env python3
"""Copy completed region products and solved cameras to a verified durable checkpoint.

Raw videos, selected PNGs, dense caches and features are not copied. Recompute
from original flights using the recorded source/image, rather than resume here.
"""
from pathlib import Path
import argparse
import hashlib
import json
import gzip
import tarfile
import shutil
import subprocess
import time


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def verify(destination):
    report=json.loads((destination/'PRESERVATION.json').read_text())
    if report.get('complete') is not True:raise ValueError('Incomplete checkpoint')
    for name,record in report['files'].items():
        p=destination/name
        if p.is_symlink() or p.stat().st_size!=record['bytes'] or sha(p)!=record['sha256']:
            raise ValueError(f'Checkpoint changed: {p}')
    print('Verified checkpoint:',destination,flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--preview',required=True,type=Path)
    p.add_argument('--destination',required=True,type=Path)
    p.add_argument('--include-render-image',action='store_true',help='Save and verify the exact render-only image as a compressed Docker archive')
    p.add_argument('--reserve-gib',type=float,default=35.)
    a=p.parse_args();run=a.run.resolve();preview=a.preview.resolve();dest=a.destination.resolve()
    if not 0<a.reserve_gib:raise ValueError('Reserve must be positive')
    if dest.exists():
        report=verify(dest)
        if report['original_run']!=str(run) or report['original_preview']!=str(preview):raise ValueError('Checkpoint belongs to different sources')
        return
    repo=Path(__file__).resolve().parents[1]
    if subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip():raise ValueError('Commit source before preservation')
    revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if json.loads((run/'status.json').read_text()).get('status')!='complete':raise ValueError('Run is not complete')
    if json.loads((preview/'preview.json').read_text()).get('complete') is not True:raise ValueError('Preview is not complete')
    files={}
    def add(path,name):
        if not path.is_file():raise ValueError(f'Missing checkpoint input: {path}')
        if name in files:raise ValueError(f'Duplicate destination: {name}')
        files[name]=path
    for prefix in ('deliverables','inputs','stages'):
        for path in sorted((run/prefix).rglob('*')):
            if path.is_file():add(path,str(path.relative_to(run)))
    for name in ('mission.json','status.json','rows.json','selection.json','world.json','aoi.json','pairs.json'):
        add(run/name,name)
    for name in ('reconstruction.json','reconstruction.topocentric.json','undistorted/reconstruction.json','undistorted/reconstruction.nvm','tracks.csv','reference_lla.json'):
        add(run/'sparse/odm_input/opensfm'/name,'solved-cameras/'+name)
    add(run/'fast/odm_input/odm_orthophoto/odm_orthophoto.original.tif','fast-before-crop.tif')
    for path in sorted((preview/'deliverables').iterdir()):
        if path.is_file():add(path,'preview/'+path.name)
    add(preview/'preview.json','preview-evidence.json')
    for name in ('native-projection-check.json','report.json'):
        add(preview/name,'render-evidence/'+name)
    partial=dest.with_name(dest.name+'.partial');partial.mkdir(parents=True,exist_ok=True)
    lock=dict(original_run=str(run),original_preview=str(preview),source_commit=revision)
    lockfile=partial/'source.json'
    if lockfile.exists() and json.loads(lockfile.read_text())!=lock:raise ValueError('Partial checkpoint sources differ')
    lockfile.write_text(json.dumps(lock,indent=2)+'\n')
    needed=sum(src.stat().st_size for name,src in files.items() if not (partial/name).exists())
    reserve=int(a.reserve_gib*2**30)
    if shutil.disk_usage(partial).free<needed+reserve+100*2**20:raise ValueError('Checkpoint exceeds free space minus reserve')
    records={};copied=0
    for name,src in files.items():
        target=partial/name;target.parent.mkdir(parents=True,exist_ok=True)
        digest=sha(src)
        if not target.exists():
            if shutil.disk_usage(partial).free<src.stat().st_size+reserve:raise ValueError('Checkpoint reserve reached')
            shutil.copy2(src,target,follow_symlinks=True)
        if target.is_symlink() or sha(target)!=digest:raise ValueError(f'Copy does not match: {target}')
        records[name]=dict(bytes=target.stat().st_size,sha256=digest,source=str(src))
        copied+=target.stat().st_size
    if a.include_render_image:
        image=json.loads((preview/'preview.json').read_text())['inputs']['renderer_image']
        image_archive=partial/'renderer-image.tar.gz'
        if not image_archive.exists():
            pending=image_archive.with_suffix('.pending')
            process=subprocess.Popen(['docker','image','save',image],stdout=subprocess.PIPE)
            try:
                with gzip.open(pending,'wb',compresslevel=1) as zipped:
                    for block in iter(lambda:process.stdout.read(1<<20),b''):
                        if shutil.disk_usage(partial).free<len(block)+reserve:raise ValueError('Render image reached disk reserve')
                        zipped.write(block)
                if process.wait()!=0:raise RuntimeError('Render image save failed')
            finally:
                process.stdout.close()
                if process.poll() is None:process.kill();process.wait()
            pending.rename(image_archive)
        verified=0;has_config=False
        with tarfile.open(image_archive,'r|gz') as saved:
            for item in saved:
                if item.isfile() and item.name.startswith('blobs/sha256/'):
                    digest=hashlib.sha256()
                    stream=saved.extractfile(item)
                    for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
                    if digest.hexdigest()!=Path(item.name).name:raise ValueError('Saved render image blob is corrupt')
                    has_config |= Path(item.name).name==image.split(':')[1]
                    verified+=1
        if not has_config or not verified:raise ValueError('Saved render image lacks its exact config identity')
        records['renderer-image.tar.gz']=dict(bytes=image_archive.stat().st_size,sha256=sha(image_archive),source=image,verified_oci_blobs=verified)
        copied+=image_archive.stat().st_size
    archive=partial/'source.tar.gz'
    subprocess.run(['git','-C',str(repo),'archive','--format=tar.gz','--prefix=source/',f'--output={archive}',revision],check=True)
    records['source.tar.gz']=dict(bytes=archive.stat().st_size,sha256=sha(archive),source=revision)
    (partial/'PRESERVATION.json').write_text(json.dumps(dict(complete=True,**lock,files=records,total_bytes=copied+archive.stat().st_size,
        completed_utc=time.strftime('%FT%TZ',time.gmtime()),scope='Portable products, preview, solved cameras/tracks, input identities and source; raw videos, PNGs, features and depth caches excluded. Not an execution-resume directory. Native engine is separately preserved in the accepted baseline checkpoint.'),indent=2)+'\n')
    for name,src in files.items():
        if sha(src)!=records[name]['sha256']:raise ValueError(f'Source changed during preservation: {src}')
    partial.rename(dest);verify(dest)


if __name__=='__main__':main()
