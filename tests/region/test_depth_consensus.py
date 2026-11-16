"""Independent flight counts and native PLY layout are substantive contracts."""
import numpy as np
from scene_recon.region.depth_consensus import cloud,decision,surface_heights,header,sample_depth
import struct
import pytest
from scene_recon.region import depth_consensus as module

def test_correlated_maps_cannot_replace_three_flights():
 count=np.array([[100,0,0,0],[4,4,4,4],[4,4,4,4],[4,4,4,4]])
 agree=np.array([[100,0,0,0],[4,4,4,0],[4,4,4,0],[4,4,4,0]])
 base=np.array([[0,0,0,0],[0,0,0,0],[4,4,4,0],[0,0,0,0]])
 free=np.array([[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,4]])
 spans=np.full((4,4),2.)
 passed,*_=decision(count,agree,base,free,spans,spans)
 assert passed.tolist()==[False,True,False,False]

def test_lack_of_view_diversity_rejects_agreeing_flights():
 count=np.full((1,3),5);zero=np.zeros((1,3));span=np.full((1,3),.2)
 passed,*_=decision(count,count,zero,zero,span,span)
 assert not passed[0]

def test_raw_and_native_cloud_channels_are_preserved(tmp_path):
 formats=[['x','y','z','red','green','blue','nx','ny','nz','views'],['x','y','z','nx','ny','nz','red','blue','green','views']]
 loaded=[]
 for i,names in enumerate(formats):
  dtype=np.dtype([(n,'<f4' if n in ['x','y','z','nx','ny','nz'] else 'u1') for n in names]);a=np.zeros(1,dtype=dtype)
  for n,v in dict(x=1,y=2,z=3,nx=.1,ny=.2,nz=.3,red=17,green=29,blue=43,views=5).items():a[n]=v
  p=tmp_path/str(i);p.write_bytes(('ply\nformat binary_little_endian 1.0\nelement vertex 1\n'+''.join('property '+('float ' if dtype[n].itemsize==4 else 'uchar ')+n+'\n' for n in names)+'end_header\n').encode()+a.tobytes())
  loaded.append(cloud(p)[0])
 converted=loaded[0].astype(loaded[1].dtype)
 assert converted.tobytes()==loaded[1].tobytes()
 np.testing.assert_allclose(converted['xyz'],[[1,2,3]])
 assert converted['green'][0]==29 and converted['blue'][0]==43

def test_existing_triangles_interpolate_height_without_filling_holes():
 tri=np.array([[[0,0,1],[2,0,3],[0,2,5]]],float)
 z=surface_heights(tri,np.array([[.5,.5,100],[2,2,100]],float))
 assert z[0]==2.5 and np.isnan(z[1])

def test_native_camera_z_and_invalid_depth_neighborhood(tmp_path):
 name=b'../../images/flight__frame.png';p=tmp_path/'depth.dmap';depth=np.full((4,4),10,dtype='<f4');depth[0,0]=0
 payload=struct.pack('<2sBBIIIIff',b'DR',1,0,4,4,4,4,1.,20.)+struct.pack('<H',len(name))+name+struct.pack('<II',1,0)+np.eye(3,dtype='<f8').tobytes()*2+np.zeros(3,dtype='<f8').tobytes()+depth.tobytes()
 p.write_bytes(payload);h=header(p)
 assert h['name']=='flight__frame.png'
 r,valid=sample_depth(h,np.array([[15,15,10],[5,5,10],[100,100,10],[-1,-1,-1]],float))
 assert valid.tolist()==[True,False,False,False]
 assert r[0]==0 and np.isnan(r[1:]).all()

def test_completed_pipeline_reuses_output_and_rejects_tampering(tmp_path,monkeypatch):
 names=['x','y','z','nx','ny','nz','red','green','blue','views'];dtype=np.dtype([(n,'<f4' if n in names[:6] else 'u1') for n in names])
 def ply(path,z,n):
  a=np.zeros(n,dtype);a['x']=np.linspace(.1,.3,n);a['y']=.2;a['z']=z;a['nz']=1;a['views']=2
  h='ply\nformat binary_little_endian 1.0\nelement vertex '+str(n)+'\n'+''.join('property '+('float ' if k in names[:6] else 'uchar ')+k+'\n' for k in names)+'end_header\n'
  path.write_bytes(h.encode()+a.tobytes())
 raw=tmp_path/'raw.ply';native=tmp_path/'native.ply';ply(raw,10,5);ply(native,0,1)
 mesh=tmp_path/'mesh.ply';h=b'ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float32 x\nproperty float32 y\nproperty float32 z\nelement face 1\nproperty list uint8 uint32 vertex_indices\nend_header\n'
 mesh.write_bytes(h+np.array([[0,0,0],[3,0,0],[0,3,0]],'<f4').tobytes()+struct.pack('<BIII',3,0,1,2))
 depths=tmp_path/'depths';depths.mkdir();p=depths/'depth.dmap';name=b'one_flight__frame.png'
 p.write_bytes(struct.pack('<2sBBIIIIff',b'DR',1,0,4,4,4,4,1.,20.)+struct.pack('<H',len(name))+name+struct.pack('<II',1,0)+np.eye(3,dtype='<f8').tobytes()*2+np.zeros(3,dtype='<f8').tobytes()+np.full((4,4),10,'<f4').tobytes())
 out=tmp_path/'output';argv=['depth_consensus']
 for flag,path in [('raw',raw),('native',native),('mesh',mesh),('depths',depths),('output',out)]:argv+=['--'+flag,str(path)]
 monkeypatch.setattr('sys.argv',argv);module.main()
 assert (out/'rescue.ply').read_bytes()==native.read_bytes()
 def recompute(_):raise AssertionError('Completed prepare must be reused')
 monkeypatch.setattr(module,'prepare',recompute);module.main()
 (out/'rescue.ply').write_bytes(b'corrupt')
 with pytest.raises(ValueError,match='outputs changed'):module.main()
 p.write_bytes(p.read_bytes()+b'corrupt')
 with pytest.raises(ValueError,match='inputs, rules or source changed'):module.main()
