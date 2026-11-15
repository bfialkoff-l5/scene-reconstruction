"""Controlled native sparse reruns with unchanged recipe and cached features."""
import argparse
import fcntl
import json
from pathlib import Path
import time
import numpy as np
from .odm import native,sparse_review,utm_header
from .pair_matching import stage_dataset
from .scan_controls import sha
from .schema import atomic_json


def run(args):
    from opensfm import dataset
    from opensfm.actions import create_tracks
    root=args.output;matching=json.loads((root/'matching.json').read_text())
    if matching.get('no_op'):
        print('No new pairs; retaining original sparse solution',flush=True);return
    lock=(root/('sparse-'+args.arm+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for filename,digest in matching['outputs'].items():
        if sha(root/filename)!=digest:raise ValueError('Matching checkpoint changed')
    identity=dict(arm=args.arm,matching_sha256=sha(root/'matching.json'),source_sha256=sha(Path(__file__)),
        original_mission_sha256=sha(args.run/'mission.json'),native_recipe='region-odm-v1 unchanged; same cached DSPSIFT/high and lab seed; full native incremental reconstruction, not imported geometry')
    receipt=root/('sparse-'+args.arm+'.json')
    if receipt.exists():
        prior=json.loads(receipt.read_text())
        if prior['identity']!=identity:raise ValueError('Sparse experiment changed')
        for filename,digest in prior['outputs'].items():
            if sha(root/filename)!=digest:raise ValueError('Sparse output changed')
        print('Verified completed sparse',args.arm,flush=True);return
    started=time.time();run=root/args.arm;sfm=run/'sparse/odm_input/opensfm'
    if args.arm=='control' and not sfm.exists():stage_dataset(args.run,run)
    data=dataset.DataSet(str(sfm))
    if not (sfm/'tracks.csv').exists():create_tracks.run_dataset(data)
    mission=json.loads((run/'mission.json').read_text())['mission']
    mission['execution'].update(threads=8,dense_threads=8,memory_gib=40,min_free_gb=50)
    print('Starting native sparse',args.arm,flush=True)
    native(sfm.parent,mission,'sparse')
    rows=json.loads((run/'rows.json').read_text())
    metrics=sparse_review(sfm.parent,len(rows),mission)
    # Read native origin; never borrow another run's offset or infer a datum.
    coordinates=sfm.parent/'odm_georeferencing/coords.txt'
    lines=coordinates.read_text().splitlines()
    if lines[0]!=utm_header(mission['projected_crs']):raise ValueError('Native CRS changed')
    east,north=map(float,lines[1].split())
    if not np.isfinite([east,north]).all():raise ValueError('Invalid native origin')
    atomic_json(run/'deliverables/transform.json',dict(crs=mission['projected_crs'],units='metres',
        mesh_to_global_utm_translation=[east,north,0.],vertical='Unverified absolute height; no datum shift applied'))
    files=[sfm/'reconstruction.json',sfm/'reconstruction.topocentric.json',sfm/'tracks.csv',
           run/'sparse/sparse-review.json',run/'deliverables/transform.json']
    atomic_json(receipt,dict(identity=identity,metrics=metrics,
        outputs={str(p.relative_to(root)):sha(p) for p in files},elapsed_seconds=time.time()-started))
    print('Completed native sparse',args.arm,metrics,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--arm',choices=('control','candidate'),required=True)
    run(parser.parse_args())


if __name__=='__main__':main()
