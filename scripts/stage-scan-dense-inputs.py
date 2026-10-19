#!/usr/bin/env python3
"""Stage verified fast TIFF copies for packaging across read-only Docker mounts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    trial=Path('/home/ubuntu/scene-reconstruction-worktrees/scan-ba-20261019')
    staged={}
    for site in ('eitan','bislah'):
        directory=trial/site/('fast-scan-xy-v3' if site=='eitan' else 'fast-scan-xy')
        receipt=json.loads((directory/'result.json').read_text())
        source=directory/'odm_input/odm_orthophoto/odm_orthophoto.tif'
        expected=receipt['ortho_sha256']
        if sha(source)!=expected: raise ValueError('Reviewed fast source changed')
        target=args.output/site/'deliverables/fast-ortho.tif'
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            pending=target.with_suffix('.pending.tif')
            shutil.copy2(source,pending)
            if sha(pending)!=expected: raise ValueError('Staged copy verification failed')
            pending.replace(target)
        if sha(target)!=expected: raise ValueError('Staged fast input changed')
        staged[site]=dict(source=str(source),target=str(target),sha256=expected)
    (args.output/'fast-input-staging.json').write_text(json.dumps(staged,indent=2)+'\n')
    print('Verified fast TIFFs staged for both dense deliveries')


if __name__=='__main__': main()
