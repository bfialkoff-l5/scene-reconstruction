import json
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np
from scene_recon.region.selection import prepare_selection
from scene_recon.region.refinement import project_pixels,temporal_bridge_indices,trajectory_prediction,propose_refinement
from tests.region.test_selection import make_raw

def test_projection_and_automatic_bridge():
    q=np.array([[2.,1.,10],[-1,2,12]]);K=np.array([[100.,0,80],[0,101.,45],[0,0,1]]);D=np.array([-.1,.03,.001,.002,.4]);expected=cv2.projectPoints(q,np.zeros(3),np.zeros(3),K,D)[0][:,0];np.testing.assert_allclose(project_pixels(q,K,D),expected,atol=1e-10)
    frames=np.arange(100);centers=np.column_stack([frames*.5,frames*0,frames*0+50]);indices=temporal_bridge_indices(frames,centers,np.ones(100),np.ones(100,bool),[7],83,20)
    assert len(indices)>=3;assert all(7<i<83 for i in indices);assert all(b>a for a,b in zip(indices,indices[1:]))
    R=np.broadcast_to(np.eye(3),(100,3,3)).copy();pred,rot,distance=trajectory_prediction(frames,centers,R,[dict(frame=30,center_utm=(centers[30]+[2,3,1]).tolist(),rotation_cam_to_utm=np.eye(3).tolist())],20);np.testing.assert_allclose(pred[30],centers[30]+[2,3,1]);np.testing.assert_allclose(rot[30],np.eye(3));assert distance[30]==0

def test_deficit_proposals_search_raw_and_keep_camera_seed(tmp_path,monkeypatch):
    monkeypatch.setattr('scene_recon.region.selection.shutil.disk_usage',lambda _:SimpleNamespace(free=1e12));raw=tmp_path/'raw';make_raw(raw);run=tmp_path/'run';run.mkdir();mission=dict(raw_root=str(raw),flight_ids=['flightA','flightB'],projected_crs='EPSG:32636',selection=dict(initial_nominal_ground_height_bracket_m=[-20,0,20],candidate_time_step_s=.1,direct_view_max_off_vertical_deg=70,direct_view_interior_margin_fraction=.06,coverage_grid_m=5,initial_backbone_spacing_m=4,initial_nominal_pixel_search_padding=25),execution=dict(smoke=False,max_initial_images=None,threads=2,min_free_gb=0),refinement=dict(max_new_images_per_round=12,max_proposals_per_round=30))
    selected=prepare_selection(run,mission);row=selected['rows'][0];origin=np.array(selected['world']['origin_utm']);R=cv2.Rodrigues(np.array(row['rotation_prior']))[0];C=np.array(row['center_utm'])-origin;cam=dict(projection_type='brown',width=160,height=90,focal_x=.75,focal_y=.75,c_x=0,c_y=0,k1=0,k2=0,p1=0,p2=0,k3=0);rec=[dict(cameras=dict(shared=cam),shots={row['name']:dict(rotation=row['rotation_prior'],translation=(-R@C).tolist(),camera='shared')},points={'newpoint':dict(coordinates=(np.array([40,200,0])-origin).tolist())})];path=run/'checkpoint.json';path.write_text(json.dumps(rec));checkpoint=dict(reconstruction_path=str(path),world_frame=selected['world'],accepted_rows=[row]);probe=dict(deficits=[dict(id=0,type='missing_measured_geometry',repairable_by_views=True,center_utm=[40,200],height_median_m=0,priority=100,deficit_cells=100)])
    result=propose_refinement(run,mission,checkpoint,probe,1);assert result['rows'];assert len(result['rows'])<=30;assert all(Path(r['image_path']).exists() for r in result['rows']);assert all(r['camera']['K']==row['camera']['K'] for r in result['rows']);assert all('retrieval_camera' in r for r in result['rows']);assert all(r['potential_gain_not_verified'] for r in result['rows']);assert row['name'] not in [r['name'] for r in result['rows']];assert result['pairs'];assert result['diagnostics']['native_frame_rate_expansion']
    empty=propose_refinement(run,mission,checkpoint,dict(deficits=[]),2);assert empty['rows']==[];assert empty['stop_reason']=='no_qualified_proposals'
