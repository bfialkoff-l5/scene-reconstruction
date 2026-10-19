import csv,json
from pathlib import Path
import cv2
import numpy as np
import pytest
from scene_recon.region.selection import camera_rotations,distance_backbone,explicit_pairs,frame_name,prepare_selection,quality_value,inspect_inputs

def test_camera_convention_and_backbone():
    R=camera_rotations([0,0],[0,-np.pi/2],[0,0]);np.testing.assert_allclose(R[0],[[1,0,0],[0,0,1],[0,-1,0]],atol=1e-15);np.testing.assert_allclose(R[1],np.diag([1,-1,-1]),atol=1e-15)
    C=np.column_stack([np.arange(40)*.5,np.zeros(40),np.ones(40)*50]);q=np.zeros(40);q[9::8]=1
    chosen=distance_backbone(C,np.ones(40,bool),q,np.arange(40),10,4)
    assert len(chosen)>=4;assert all(np.linalg.norm(C[a,:2]-C[b,:2])>=4 for a,b in zip(chosen,chosen[1:]));assert 9 in chosen

def test_identity_pairs_and_context_nan():
    rows=[]
    for flight,stream in [('flightA','stream1'),('flightB','stream2')]:
        for i in range(3):rows.append(dict(name=frame_name(flight,stream,i),flight=flight,stream=stream,frame=i,center_utm=[i,0,50],footprint_bounds_utm=[None]*4 if i==0 else [-10,-10,10,10]))
    pairs=explicit_pairs(rows,{})
    assert len({r['name'] for r in rows})==6;assert all(a!=b for a,b in pairs);assert len(pairs)==len({tuple(p) for p in pairs});assert any('flightA' in a and 'flightB' in b for a,b in pairs)
    np.testing.assert_array_equal(quality_value(np.array([[200,100,1]])),quality_value(np.array([[200,100,1]])))

def make_raw(root):
    rng=np.random.default_rng(8);pattern=rng.integers(10,245,(90,160,3),dtype=np.uint8)
    for flight,stream,offset in [('flightA','stream1',0),('flightB','stream2',10)]:
        folder=root/flight;(folder/'_derived_v2').mkdir(parents=True);video=folder/f'{stream}.mp4';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),12,(160,90))
        for i in range(60):writer.write(np.roll(pattern,i,axis=1))
        writer.release();(folder/'intrinsicK.csv').write_text('120,0,79.5,,\n0,120,44.5,,\n0,0,1,,\n0,0,0,0,0\n')
        with (folder/'_derived_v2'/f'gt_{stream}.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['FrameNumber','TimeUS','easting','northing','altamsl','roll_rad','pitch_rad','yaw_rad','utm_zone'])
            for i in range(60):w.writerow([i,i/12*1e6,i*.8+offset,200,0 if i<6 else 50,0,-np.pi/2,0,'36N'])

def test_cold_raw_two_flight_selection_and_mode_conflict(tmp_path,monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr("scene_recon.region.selection.shutil.disk_usage",lambda path:SimpleNamespace(free=1e12))
    raw=tmp_path/'raw';make_raw(raw);run=tmp_path/'run';run.mkdir();mission=dict(raw_root=str(raw),flight_ids=['flightA','flightB'],projected_crs='EPSG:32636',selection=dict(initial_nominal_ground_height_bracket_m=[-20,0,20],candidate_time_step_s=.1,direct_view_max_off_vertical_deg=70,direct_view_interior_margin_fraction=.06,coverage_grid_m=5,initial_backbone_spacing_m=4),execution=dict(smoke=True,max_initial_images=20,threads=2,min_free_gb=0))
    result=prepare_selection(run,mission);assert 6<=len(result['rows'])<=20;assert len({r['flight'] for r in result['rows']})==2;assert all(Path(r['image_path']).exists() for r in result['rows']);assert (run/'aoi.json').exists();assert (run/'pairs.json').exists();assert all(r['frame']>=6 for r in result['rows']);assert all('__stream' in r['name'] for r in result['rows']);assert result['aoi']['qualified_potential_cells']>0
    (raw/'flightB/intrinsicK.csv').write_text('130,0,79.5,,\n0,120,44.5,,\n0,0,1,,\n0,0,0,0,0\n')
    with pytest.raises(ValueError,match='modes/calibrations conflict'):inspect_inputs(mission)


@pytest.mark.parametrize('flight_ids',[['flightA'],['flightA','flightB']])
@pytest.mark.parametrize('smoke',[False,True])
def test_selection_repeatability_and_consolidation_outputs(tmp_path,monkeypatch,flight_ids,smoke):
    from types import SimpleNamespace
    monkeypatch.setattr("scene_recon.region.selection.shutil.disk_usage",lambda path:SimpleNamespace(free=1e12))
    raw=tmp_path/'raw';make_raw(raw);run=tmp_path/'run';run.mkdir()
    mission=dict(raw_root=str(raw),flight_ids=flight_ids,projected_crs='EPSG:32636',
        selection=dict(initial_nominal_ground_height_bracket_m=[-20,0,20],candidate_time_step_s=.1,
            direct_view_max_off_vertical_deg=70,direct_view_interior_margin_fraction=.06,coverage_grid_m=5,initial_backbone_spacing_m=4),
        execution=dict(smoke=smoke,max_initial_images=20 if smoke else None,threads=2,min_free_gb=0))
    first=prepare_selection(run,mission)
    image_times={r['name']:Path(r['image_path']).stat().st_mtime_ns for r in first['rows']}
    mission['flight_ids']=list(reversed(flight_ids))
    second=prepare_selection(run,mission)
    assert first==second
    assert image_times=={r['name']:Path(r['image_path']).stat().st_mtime_ns for r in second['rows']}
    assert set(r['flight'] for r in first['rows'])<=set(flight_ids)
    for name in ['backbone-candidates.json','consolidation.json']:
        path=run/'selection'/name
        assert str(path) in first['required_outputs'] and path.is_file()
    assert first['consolidation']['candidate_count']>=len(first['rows'])
    assert all(a in image_times and b in image_times for a,b in first['pairs'])


def test_airborne_low_altitude_percentile_does_not_create_a_false_gap():
    from scene_recon.region.selection import ground_eligible
    # Ashkelon's short takeoff occupies <5% of its recording. The flight-wide
    # 5th percentile (134m) is airborne; independent terrain is around 69m.
    heights = np.array([87., 149., 139., 134., 135., 142., 149., 80.])
    angles = np.full(len(heights), 72.)
    np.testing.assert_array_equal(ground_eligible(heights, angles, [134., 69.]),
                                  [True, True, True, True, True, True, True, False])
    assert not ground_eligible([139.], [86.], [134., 69.])[0]


def test_ground_gate_preserves_single_reference_clearance_and_validates_input():
    from scene_recon.region.selection import ground_eligible
    np.testing.assert_array_equal(ground_eligible([114., 115., 116.], [30., 30., 30.], [100.]),
                                  [False, False, True])
    with pytest.raises(ValueError):
        ground_eligible([150.], [30.], [float('nan')])
