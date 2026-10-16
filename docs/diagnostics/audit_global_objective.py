"""Read-only objective-tail audit; no fitting, run writes or image loading."""
import argparse,heapq,json,os,time
from pathlib import Path
import numpy as np
from opensfm import dataset


def audit(run):
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    started=time.perf_counter();path=Path(run)/'sparse/initial';data=dataset.DataSet(str(path/'dataset'))
    rec=data.load_reconstruction()[0];tracks=data.load_tracks_manager()
    thresholds=[3.,5.,11.52,100.,1e3,1e6,1e9,1e12]
    counts={str(t):0 for t in thresholds};costs={str(t):0. for t in thresholds}
    all_cost=0.;behind=0;behind_cost=0.;n=0;largest=[];minimum_abs_z=1e100
    for name,shot in rec.shots.items():
        obs=tracks.get_shot_observations(name);ids=[tid for tid in obs if tid in rec.points]
        if not ids:continue
        X=np.array([rec.points[tid].coordinates for tid in ids]);uv=np.array([obs[tid].point for tid in ids]);camera=shot.pose.transform_many(X)
        residual=np.linalg.norm(shot.project_many(X)-uv,axis=1)*max(shot.camera.width,shot.camera.height)
        # Ceres cost is half rho(||residual||^2); SoftLOneLoss(a=2).
        cost=4.*(np.sqrt(1.+(residual/2.)**2)-1.)
        n+=len(ids);all_cost+=float(cost.sum());negative=camera[:,2]<=0;behind+=int(negative.sum());behind_cost+=float(cost[negative].sum());minimum_abs_z=min(minimum_abs_z,float(np.min(np.abs(camera[:,2]))))
        for threshold in thresholds:
            mask=residual>threshold;counts[str(threshold)]+=int(mask.sum());costs[str(threshold)]+=float(cost[mask].sum())
        top=np.argsort(residual)[-10:]
        for i in top:
            item=(float(residual[i]),name,ids[i],int(obs[ids[i]].id),float(camera[i,2]),float(cost[i]))
            if len(largest)<20:heapq.heappush(largest,item)
            elif item>largest[0]:heapq.heapreplace(largest,item)
    result={'read_only':True,'run':str(run),'elapsed_s':time.perf_counter()-started,'registered_shots':len(rec.shots),'landmarks':len(rec.points),'wrapper_fit_observations':n,'reconstructed_soft_lone_a2_projection_cost':all_cost,'initial_ceres_cost_from_report':2.634375e14,'behind_fit_observations':behind,'behind_projection_cost':behind_cost,'minimum_abs_camera_z_m':minimum_abs_z,'counts_over_raw_px':counts,'soft_lone_projection_cost_over_raw_px':costs,'largest_residuals':[dict(raw_px=x[0],shot=x[1],track=x[2],feature_id=x[3],camera_z_m=x[4],projection_cost=x[5]) for x in sorted(largest,reverse=True)],'native_fixed_outlier_threshold_raw_px':11.52,'exact_native_active_membership_saved':False,'interpretation':'Residual>11.52px gives a lower bound on native-inactive FIT links after final native outlier removal. JSON contains coordinates/colors only, so exact historical active-edge membership cannot be recovered.'}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.run);a.output.write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='largest_residuals'},indent=2))
