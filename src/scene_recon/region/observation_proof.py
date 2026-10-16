"""Adversarial regression proof for native observation-graph preservation."""
import argparse,json,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from opensfm import io,pymap,pygeometry
from .native_ba import active_tracks,extend_native_rejections,filter_rejected,global_bundle,observation_partition
from .sfm import _flat,_save_edge_state,_load_active,_restore_active,_load_rejected,_admit_final_observations,_prune_active


def prove(output):
    rng=np.random.default_rng(11807);extractor='adversarial-proof-v1'
    camera=pygeometry.Camera.create_brown(.72,1.,[.01,-.02],[-.02,.01,.001,0.,0.]);camera.id='shared';camera.width=1920;camera.height=1080
    xyz=np.column_stack([rng.uniform(-3,3,80),rng.uniform(-2,2,80),rng.uniform(12,16,80)])
    centers=np.array([[0,0,0],[2,.1,0],[4,-.2,.1],[6,.1,.2]])
    obj={'cameras':{'shared':io.camera_to_json(camera)},'shots':{},'points':{str(i):{'coordinates':x.tolist(),'color':[100,100,100]} for i,x in enumerate(xyz)}}
    for j,c in enumerate(centers):obj['shots'][f'flight__camera__{j}.png']={'camera':'shared','rotation':[0,0,0],'translation':(-c).tolist()}
    rec=io.reconstruction_from_json(obj);full=pymap.TracksManager();bad=None;held=[]
    for j,c in enumerate(centers):
        name=f'flight__camera__{j}.png'
        for i,x in enumerate(xyz):
            part='screen' if (j==3 and i==1) else 'audit' if (j==3 and i==2) else 'fit'
            fid=i*1000+j*100
            while observation_partition(name,fid,extractor)!=part:fid+=1
            uv=camera.project(x-c);native=True
            if j==3 and i==0:uv=uv+[1e12,0];bad=(name,fid,str(i));native=False
            if j==3 and i in (1,2):held.append((name,fid,str(i)));native=False
            obs=pymap.Observation(float(uv[0]),float(uv[1]),1/1920.,100,100,100,fid)
            full.add_observation(name,str(i),obs)
            if native:rec.add_observation(name,str(i),obs)
    graph=active_tracks(rec,capture_native=True);rejected=extend_native_rejections(rec,full,{})
    # In production the initial ledger receives FIT candidates only; the valid
    # withheld edge is not a native rejection and remains final-refit eligible.
    for name,fid,_ in held:rejected[name].discard(fid)
    assert all(observation_partition(name,o.id,extractor)=='fit' for name in graph.get_shot_ids() for o in graph.get_shot_observations(name).values())
    assert bad[1] in rejected[bad[0]]
    flat=_flat(rec);assert active_tracks(flat).num_tracks()==graph.num_tracks()
    with tempfile.TemporaryDirectory(prefix='region-edge-proof-',dir='/opt/dlami/nvme/eitan_recon/tmp') as tmp:
        root=Path(tmp);data=SimpleNamespace(data_path=str(root),save_tracks_manager=lambda tm,name:tm.write_to_file(str(root/name)),load_tracks_manager=lambda name:pymap.TracksManager.instanciate_from_file(str(root/name)))
        evidence=_save_edge_state(root,data,flat,rejected,extractor)
        checkpoint={'observation_graph':evidence};loaded=_load_active(checkpoint,data)
        reloaded=io.reconstruction_from_json(io.reconstruction_to_json(flat));_restore_active(reloaded,loaded)
        ledger=_load_rejected(root/'rejected-edges.tsv');filtered=filter_rejected(full,ledger)
        assert bad[2] not in filtered.get_shot_observations(bad[0])
        report=global_bundle(reloaded,full,camera,[],threads=1,iterations=5)
        assert report['observations']==317,report
        assert report['camera_shift_max_m']<1e-5,report
        admitted,removed=_admit_final_observations(reloaded,filtered,extractor,11.52,ledger)
        assert admitted==2 and removed==0,(admitted,removed)
        assert all(tid in active_tracks(reloaded).get_shot_observations(name) for name,_,tid in held)
        assert bad[2] not in active_tracks(reloaded).get_shot_observations(bad[0])
        _prune_active(reloaded,11.52,ledger)
        final=global_bundle(_flat(reloaded),full,camera,[],threads=1,iterations=5)
        assert final['observations']==319,final
        _save_edge_state(root,data,reloaded,ledger,extractor)
        assert bad[1] in _load_rejected(root/'rejected-edges.tsv')[bad[0]]
    result={'passed':True,'candidate_observations':320,'native_active_observations':317,'global_used_observations':report['observations'],'valid_screen_and_audit_observations_admitted_at_final':admitted,'initial_active_graph_fit_only':True,'final_used_observations':final['observations'],'adversarial_rejected_raw_pixel_error':1.92e15,'rejected_fit_edge_survives_flatten_checkpoint_restore_and_final':True,'raw_candidate_graph_preserved':True,'global_report':report['brief_report'],'final_report':final['brief_report']}
    Path(output).write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();prove(a.output)
