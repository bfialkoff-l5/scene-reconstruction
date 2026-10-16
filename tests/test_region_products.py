import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from scene_recon.region.products import (
    align_supported_ortho, aoi_grid, bilinear_depth, camera_pixels,
    eligible_aoi, expanded_canvas, pixels_per_m, validate_mesh_assets, world_frame,
    mesh_resource_plan, source_ground_sampling,
    depth_camera_matrix,
    validate_surface_geometry,
    stereo_memory_policy,depth_dimensions,dense_arguments,
)


def test_raw_and_rectified_rays_preserve_projection():
    import cv2
    camera={'projection_type':'brown','width':1920,'height':1080,'focal_x':1.1,
            'focal_y':1.12,'c_x':.04,'c_y':-.03,'k1':-.23,'k2':.08,'k3':.4,'p1':.002,'p2':-.003}
    K,D,w,h=camera_pixels(camera);P,rw,rh=expanded_canvas(K,D,w,h)
    raw=np.array([[0.,0.],[1919.,1079.],[50.,900.],[960.,540.]])
    ray=cv2.undistortPointsIter(raw[:,None],K,D,None,None,(3,100,1e-12))[:,0]
    rect=ray*P.diagonal()[:2]+P[:2,2]
    assert ((rect>=0)&(rect<[rw,rh])).all()
    assert P[0,0]==max(K[0,0],K[1,1])
    redistorted=cv2.projectPoints(np.c_[ray,np.ones(len(ray))],np.zeros(3),np.zeros(3),K,D)[0][:,0]
    np.testing.assert_allclose(redistorted,raw,atol=.001)


def test_world_frame_requires_explicit_origin_and_projected_crs():
    frame=world_frame({'world_frame':{'origin_utm':[123.,456.,78.],'crs':'EPSG:32636'}})
    assert frame['origin_utm'][2]==78
    with pytest.raises(ValueError):world_frame({'world_frame':{'origin_utm':[1,2,3],'crs':'EPSG:4326'}})
    assert pixels_per_m(5)==20
    assert pixels_per_m(25)==4


def test_union_mask_is_resampled_south_to_north_and_preserves_excluded_corners(tmp_path):
    (tmp_path/'selection').mkdir()
    np.savez(tmp_path/'selection/aoi-grid.npz',mask=np.array([[1,0],[0,1]],np.uint8),origin_utm=[100.,200.],grid_m=2.)
    grid={'width':4,'height':4,'bounds':[100.,200.,104.,204.],'resolution':1.}
    result=eligible_aoi(tmp_path,grid)
    np.testing.assert_array_equal(result,np.array([[0,0,1,1],[0,0,1,1],[1,1,0,0],[1,1,0,0]],bool))


def test_depth_interpolation_rejects_one_invalid_neighbor():
    depth=np.full((4,4),10.,np.float32);depth[1,1]=0
    value,valid=bilinear_depth(depth,np.array([[1.2,1.2],[2.2,2.2],[np.nan,1.]]))
    assert valid.tolist()==[False,True,False]
    assert value[1]==10


def test_mesh_bundle_requires_faces_material_and_every_texture(tmp_path):
    obj=tmp_path/'model.obj';obj.write_text('mtllib model.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
    (tmp_path/'model.mtl').write_text('newmtl material\nmap_Kd texture.png\n')
    with pytest.raises(ValueError):validate_mesh_assets(obj)
    (tmp_path/'texture.png').write_bytes(b'texture fixture')
    manifest=validate_mesh_assets(obj)
    assert manifest['faces']==1 and len(manifest['files'])==3
    (tmp_path/'model.mtl').write_text('map_Kd ../escape.png\n')
    with pytest.raises(ValueError):validate_mesh_assets(obj)


def test_common_grid_ortho_masks_unsupported_cells_without_changing_colors(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    grid={'width':4,'height':4,'bounds':[100.,200.,104.,204.],'resolution':1.,
          'transform':from_origin(100,204,1,1),'crs':'EPSG:32636'}
    profile=dict(driver='GTiff',width=4,height=4,transform=grid['transform'],crs=grid['crs'],dtype='uint8')
    with rasterio.open(tmp_path/'source.tif','w',count=3,**profile) as ds:ds.write(np.full((3,4,4),74,np.uint8))
    mask=np.full((4,4),3,np.uint8);mask[0,0]=1;mask[1,1]=0
    with rasterio.open(tmp_path/'support.tif','w',count=1,**profile) as ds:ds.write(mask,1)
    align_supported_ortho(tmp_path/'source.tif',tmp_path/'final.tif',grid,tmp_path/'support.tif')
    with rasterio.open(tmp_path/'final.tif') as ds:
        assert ds.transform==grid['transform']
        assert ds.read(4)[0,0]==0 and ds.read(4)[1,1]==0 and ds.read(4)[2,2]==255
        assert np.all(ds.read([1,2,3])==74)


def test_aoi_cannot_silently_crop_to_measured_geometry(tmp_path):
    with pytest.raises(ValueError):aoi_grid(tmp_path,{}, {'crs':'EPSG:32636'})
    (tmp_path/'aoi.json').write_text(json.dumps({'bounds_utm':[100,200,110,220]}))
    grid=aoi_grid(tmp_path,{}, {'crs':'EPSG:32636'},.05)
    assert grid['width']==200 and grid['height']==400


def test_raw_sampling_has_expected_metric_scale_and_oblique_penalty():
    import cv2
    K=np.array([[500.,0,320],[0,500,240],[0,0,1]])
    R=np.diag([1.,-1.,-1.]);C=np.array([0.,0.,10.]);xyz=np.array([[0.,0.,0.]])
    np.testing.assert_allclose(source_ground_sampling(xyz,R,C,K,np.zeros(5)),.02,rtol=1e-8)
    C2=C*2
    np.testing.assert_allclose(source_ground_sampling(xyz,R,C2,K,np.zeros(5)),.04,rtol=1e-8)


def test_mesh_memory_policy_adapts_only_native_sampling_and_fails_past_declared_maximum():
    policy={'final_products':{'mesh_projected_separation_px':2.5,'mesh_max_projected_separation_px':6.,'mesh_memory_fraction':.65}}
    small=mesh_resource_plan(100000,policy,available_bytes=40*2**30)
    assert small['within_budget'] and not small['adapted']
    large=mesh_resource_plan(140_000_000,policy,available_bytes=60*2**30)
    assert large['within_budget'] and large['adapted'] and 2.5<large['projected_separation_px']<=6
    exhausted=mesh_resource_plan(400_000_000,policy,available_bytes=20*2**30)
    assert not exhausted['within_budget'] and exhausted['projected_separation_px']==6
    assert exhausted['fused_points']==400_000_000


def test_native_depth_camera_uses_isotropic_scale_when_minor_dimension_rounds():
    K=np.array([[2146.2204840589848,0,983.5],[0,2146.2204840589848,561.5],[0,0,1.]])
    result=depth_camera_matrix(K,1968,1124,246,141)
    np.testing.assert_allclose(result,[[268.2775605073731,0,122.5],[0,268.2775605073731,69.75],[0,0,1.]])
    assert result[0,0]==result[1,1]


def test_exploded_or_locally_deformed_refinement_is_rejected_whole():
    pytest.importorskip('scipy',reason='Native surface engine supplies SciPy; also run this regression in pinned native runtime')
    x,y=np.meshgrid(np.arange(20.),np.arange(20.));raw=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    bounds=np.array([[0.,0.,0.],[19.,19.,0.]])
    assert validate_surface_geometry(raw+.02,raw,bounds)['valid']
    exploded=raw.copy();exploded[10]=[36000.,-22000.,-117000.]
    result=validate_surface_geometry(exploded,raw,bounds)
    assert not result['valid'] and 'outside_measured_geometry_bounds' in result['reasons']
    # Still within measured bounds, but lifted away from measured surface.
    tall_bounds=np.array([[0.,0.,-5.],[19.,19.,5.]])
    displaced=raw.copy();displaced[:,2]+=2
    result=validate_surface_geometry(displaced,raw,tall_bounds)
    assert not result['valid'] and 'excessive_distance_from_raw_surface' in result['reasons']
    np.testing.assert_array_equal(raw[:,2],0.)


def test_actual_2430_camera_budget_selects_highest_safe_density_and_drives_native_arguments():
    settings={'allowed_max_resolutions':[2048,1536,1024,768,640,512],'memory_fraction':.75,'min_resolution':320}
    stats={'fused_points':45240058,'depth_pixels':337833180,'mean_fusion_views':4.86576161794,'peak_rss_bytes':20*2**30}
    policy=stereo_memory_policy(1974,1128,2430,stats,settings,60*2**30,54*2**30)
    choice=policy['chosen'];assert choice['max_resolution']==640
    assert choice['effective_dimensions']==[640,366]
    assert policy['candidates'][0]['all_map_and_index_memory_floor_bytes']>120*2**30
    assert all(not c['within_budget'] for c in policy['candidates'] if c['max_resolution']>640)
    args=list(map(str,dense_arguments(Path('/native-scene'),settings,16,choice['resolution_level'],choice['max_resolution'],choice['min_resolution'])))
    assert args[args.index('--max-resolution')+1]=='640'
    assert args[args.index('--resolution-level')+1]=='0'
    assert args[args.index('--min-resolution')+1]=='320'
    assert args[args.index('--archive-type')+1]=='1'
    failed=stereo_memory_policy(1974,1128,2430,stats,settings,16*2**30,12*2**30)
    assert failed['chosen'] is None


def test_empirical_full_probe_rss_and_downstream_mesh_can_each_reduce_density():
    settings={'allowed_max_resolutions':[2048,1536,1024,768,640,512],'memory_fraction':.75,'min_resolution':320}
    stats={'fused_points':45240058,'depth_pixels':337833180,'mean_fusion_views':4.86576161794,'peak_rss_bytes':21*2**30}
    empirical=stereo_memory_policy(1974,1128,2430,stats,settings,60*2**30,54*2**30)
    assert empirical['chosen']['max_resolution']==512
    width640=next(c for c in empirical['candidates'] if c['max_resolution']==640)
    assert width640['dominant_dense_estimate']=='empirical_probe_RSS' and not width640['within_dense_budget']
    stats['peak_rss_bytes']=20*2**30
    coupled=stereo_memory_policy(1974,1128,2430,stats,settings,60*2**30,54*2**30,
        mesh_settings={'mesh_max_projected_separation_px':3.5})
    width640=next(c for c in coupled['candidates'] if c['max_resolution']==640)
    assert width640['within_dense_budget'] and not width640['mesh_plan']['within_budget']
    assert coupled['chosen']['max_resolution']==512
    del stats['peak_rss_bytes']
    with pytest.raises(ValueError,match='lacks measured native peak RSS'):
        stereo_memory_policy(1974,1128,2430,stats,settings,60*2**30,54*2**30)


def test_native_stereo_dimensions_account_for_level_and_minimum_clamp():
    assert depth_dimensions(1974,1128,2,640,640)==(640,366)
    assert depth_dimensions(1974,1128,2,2048,320)==(493,282)
    assert depth_dimensions(1974,1128,0,2048,320)==(1974,1128)
    assert depth_dimensions(1974,1128,0,512,320)==(512,293)
