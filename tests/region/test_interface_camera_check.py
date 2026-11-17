import json,struct
import numpy as np
import pytest
from scene_recon.region.interface_camera_check import check

def scene(tmp_path,version=7):
    def u64(n):return struct.pack('<Q',n)
    def text(s):b=s.encode();return u64(len(b))+b
    def doubles(a):return np.array(a,dtype='<f8').tobytes()
    I=np.eye(3);R=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    K=np.array([[500,0,499.5],[0,500,499.5],[0,0,1.]])
    data=b'MVSI'+struct.pack('<II',version,0)+u64(1)+text('platform')+u64(1)+text('cam')+text('RGB')+struct.pack('<II',1000,1000)+doubles(K)+doubles(I)+doubles([1,2,3])+u64(1)+doubles(R)+doubles([10,20,30])+u64(1)+text('shot.png.tif')+text('')+(struct.pack('<4I3fQ',0,0,0,0,1,100,1000,0) if version==7 else struct.pack('<4I',0,0,0,0))
    interface=tmp_path/'scene.mvs';interface.write_bytes(data)
    rec=[dict(cameras={'camera':dict(projection_type='perspective',width=1000,height=1000,focal=.5)},shots={'shot.png.tif':dict(camera='camera',rotation=[0,0,np.pi/2],translation=[19,-12,-33])})]
    rectified=tmp_path/'rectified.json';rectified.write_text(json.dumps(rec));return interface,rectified

def test_mounted_camera_pose_and_normalized_intrinsics(tmp_path):
    interface,rectified=scene(tmp_path);result=check(interface,rectified,tmp_path/'check.json')
    assert result['passed'] and result['images']==1
    assert result['maximum_center_error_m']<1e-10

def test_intrinsic_change_is_rejected(tmp_path):
    interface,rectified=scene(tmp_path);rec=json.loads(rectified.read_text());rec[0]['cameras']['camera']['focal']=.51;rectified.write_text(json.dumps(rec))
    with pytest.raises(ValueError,match='camera mismatch'):check(interface,rectified,tmp_path/'check.json')


def test_sparse_interface_v6_camera_order_without_exporting_dense_points(tmp_path):
    interface,rectified=scene(tmp_path,6);result=check(interface,rectified,tmp_path/'check.json')
    assert result['passed'] and result['interface_version']==6
    assert result['rows'][0]['native_id']==result['rows'][0]['index']==0
