"""Native descriptor verification and conservative existing-track bridges.

New links connect already supported feature tracks. They cannot invalidate an
old track by giving it two different observations from the same image.
"""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import shutil
import time
import numpy as np
from .schema import atomic_json
from .scan_controls import sha


class TrackUnion:
    def __init__(self,owners):
        self.parent={key:key for key in owners}
        self.owners={key:dict(value) for key,value in owners.items()}
        self.history=[]

    def find(self,key):
        while self.parent[key]!=key:key=self.parent[key]
        return key

    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return True
        if len(self.owners[a])<len(self.owners[b]):a,b=b,a
        if any(image in self.owners[a] and self.owners[a][image]!=feature for image,feature in self.owners[b].items()):return False
        added=[image for image in self.owners[b] if image not in self.owners[a]]
        self.parent[b]=a;self.owners[a].update(self.owners[b]);self.history.append((a,b,added))
        return True

    def rollback(self):
        for a,b,added in reversed(self.history):
            self.parent[b]=b
            for image in added:del self.owners[a][image]
        self.history=[]

    def commit(self):self.history=[]


def filter_bridges(matches,feature_tracks,owners,minimum):
    union=TrackUnion(owners);kept={};counts=Counter()
    for (a,b),rows in sorted(matches.items(),key=lambda item:(-len(item[1]),item[0])):
        accepted=[]
        for f1,f2 in np.asarray(rows).reshape(-1,2):
            counts['native_verified_correspondences']+=1
            ta,tb=feature_tracks.get((a,int(f1))),feature_tracks.get((b,int(f2)))
            if ta is None or tb is None:
                counts['outside_original_good_tracks']+=1;continue
            if ta==tb:
                counts['already_same_original_track']+=1;continue
            if not union.union(ta,tb):
                counts['track_conflict']+=1;continue
            accepted.append((int(f1),int(f2)))
        if len(accepted)>=minimum:
            union.commit();kept[a,b]=np.array(accepted,dtype=int)
            counts['retained_correspondences']+=len(accepted)
        else:
            union.rollback();kept[a,b]=np.empty((0,2),dtype=int)
            counts['pair_below_minimum_after_filter']+=1
    return kept,dict(counts)


def track_index(tracks):
    owners={};features={}
    for tid in tracks.get_track_ids():
        obs=tracks.get_track_observations(tid)
        owners[tid]={name:int(o.id) for name,o in obs.items()}
        for name,o in obs.items():
            key=(name,int(o.id))
            if key in features:raise ValueError('Baseline feature belongs to multiple tracks')
            features[key]=tid
    return features,owners


def track_support(tracks,flights):
    total=Counter();cross=Counter()
    for tid in tracks.get_track_ids():
        names=tracks.get_track_observations(tid)
        is_cross=len({flights[name] for name in names})>1
        for name in names:
            total[flights[name]]+=1
            if is_cross:cross[flights[name]]+=1
    return dict(tracks=tracks.num_tracks(),observations=sum(total.values()),
        per_flight={f:dict(observations=n,cross_flight_observations=cross[f],cross_flight_fraction=cross[f]/n) for f,n in total.items()},
        population='All input native good tracks; not the reconstructed/BA-active landmark subset')


def stage_dataset(baseline,run):
    source=baseline/'sparse/odm_input';target=run/'sparse/odm_input'
    if target.exists():raise ValueError('Partial matching dataset exists; inspect or use a new output')
    target.mkdir(parents=True)
    for file in ('geo.txt','rotation_priors.json','images.json','img_list.txt'):
        shutil.copy2(source/file,target/file)
    shutil.copy2(baseline/'inputs/camera-seed.json',target/'cameras.json')
    (target/'images').symlink_to(source/'images',target_is_directory=True)
    sfm=target/'opensfm';sfm.mkdir()
    for file in ('config.yaml','camera_models.json','camera_models_overrides.json','image_list.txt','reference_lla.json','camera_mappings.npz'):
        if (source/'opensfm'/file).exists():shutil.copy2(source/'opensfm'/file,sfm/file)
    for directory in ('features','exif'):
        (sfm/directory).symlink_to(source/'opensfm'/directory,target_is_directory=True)
    shutil.copytree(source/'opensfm/matches',sfm/'matches')
    (run/'inputs').mkdir()
    for file in ('frames.json','camera-seed.json','manifest.json'):
        shutil.copy2(baseline/'inputs'/file,run/'inputs'/file)
    for file in ('mission.json','rows.json','pairs.json'):
        shutil.copy2(baseline/file,run/file)
    return sfm


def run(args):
    from opensfm import dataset,matching
    from opensfm.actions import create_tracks
    started=time.time();root=args.output
    plan_path=root/'plan.json';plan=json.loads(plan_path.read_text())
    identity=dict(plan_sha256=sha(plan_path),source_sha256=sha(Path(__file__)),baseline=str(args.run),
        baseline_tracks_sha256=sha(args.run/'sparse/odm_input/opensfm/tracks.csv'))
    receipt=root/'matching.json'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['identity']!=identity:raise ValueError('Matching inputs changed')
        for filename,digest in old['outputs'].items():
            if sha(root/filename)!=digest:raise ValueError('Matching output changed')
        print('Verified completed matching',receipt,flush=True);return
    if not plan['new_pairs']:
        atomic_json(receipt,dict(identity=identity,no_op=True,outputs={}));return
    source=dataset.DataSet(str(args.run/'sparse/odm_input/opensfm'))
    sfm=stage_dataset(args.run,root/'candidate');data=dataset.DataSet(str(sfm))
    pairs=[tuple(row['images']) for row in plan['new_pairs']]
    names=sorted({name for pair in pairs for name in pair})
    exifs={name:data.load_exif(name) for name in names}
    print('Matching explicit pairs',len(pairs),flush=True)
    raw_path=root/'native-new-matches.npz'
    raw=matching.match_images_with_pairs(data,{'processes':8},exifs,pairs)
    matching.clear_cache();gc.collect()
    # Native robust geometry has already rejected descriptor-only coincidences.
    minimum=int(data.config['robust_matching_min_match'])
    verified={pair:rows for pair,rows in raw.items() if len(rows)>=minimum}
    native_verified_count=len(verified)
    np.savez_compressed(raw_path,**{str(i):rows for i,rows in enumerate(raw.values())})
    atomic_json(root/'native-new-pair-order.json',[list(pair) for pair in raw])
    print('Native geometrically verified pairs',len(verified),flush=True)
    tracks=source.load_tracks_manager();features,owners=track_index(tracks)
    flights={r['name']:r['flight'] for r in json.loads((args.run/'rows.json').read_text())}
    before=track_support(tracks,flights)
    filtered,filter_report=filter_bridges(verified,features,owners,minimum)
    retained_pairs=sum(len(rows)>=minimum for rows in filtered.values())
    del owners,tracks;gc.collect()
    # Save every attempted pair (including failed attempts) without replacing
    # any previous pair. load/save uses the native cache format and orientation.
    by_image={}
    for (a,b),rows in raw.items():
        rows=filtered.get((a,b),np.empty((0,2),dtype=int))
        if a not in by_image:by_image[a]=data.load_matches(a)
        if b in by_image[a]:raise ValueError('New pair would replace an old match entry')
        by_image[a][b]=rows
    for image,entries in by_image.items():data.save_matches(image,entries)
    del raw,verified,filtered,by_image;gc.collect()
    # Verify every old match array survives exactly, including orientation.
    for image in flights:
        old=source.load_matches(image);new=data.load_matches(image)
        if any(other not in new or not np.array_equal(rows,new[other]) for other,rows in old.items()):
            raise ValueError('Established native matches changed')
    create_tracks.run_dataset(data)
    updated=data.load_tracks_manager();updated_features,_=track_index(updated)
    if not features.keys()<=updated_features.keys():
        raise ValueError('New track graph lost established good feature observations')
    # Every old track must remain together, not just retain its individual nodes.
    old_to_new={}
    for feature,old_id in features.items():
        new_id=updated_features[feature]
        if old_id in old_to_new and old_to_new[old_id]!=new_id:raise ValueError('Established track split')
        old_to_new[old_id]=new_id
    after=track_support(updated,flights)
    outputs={str(p.relative_to(root)):sha(p) for p in [sfm/'tracks.csv',raw_path,root/'native-new-pair-order.json']+sorted((sfm/'matches').glob('*'))}
    result=dict(identity=identity,attempted_new_pairs=len(pairs),native_verified_pairs=native_verified_count,
        retained_new_pairs=retained_pairs,
        filtering=filter_report,before_tracks=before,after_tracks=after,
        original_match_arrays_preserved=True,original_good_observations_preserved=True,original_tracks_not_split=True,
        old_tracks_merged=len(old_to_new)-len(set(old_to_new.values())),outputs=outputs,elapsed_seconds=time.time()-started,
        limitation='Bridges only: new links require both endpoints in original good tracks. This tests cross-flight integration before introducing newly detected features or two-view-only geometry.')
    atomic_json(receipt,result);print('Completed match refinement',json.dumps({k:v for k,v in result.items() if k not in ('outputs','before_tracks','after_tracks')}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args)


if __name__=='__main__':main()
