import numpy as np
from scene_recon.region.mesh_layers import crossings

def test_separated_planes_and_shared_triangle_edges():
    plane=np.array([[0,0,0],[10,0,0],[10,10,0],[0,10,0]],dtype=float)
    vertices=np.r_[plane,plane+[0,0,6]];faces=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
    hits,starts,ends,gaps=crossings(vertices,faces,[0,0,0],5)
    assert len(starts)==9
    assert np.all(ends-starts==2) # shared diagonal must not count twice
    assert np.allclose(gaps,6)
    assert np.allclose(hits['z'].reshape(-1,2),[0,6])

def test_global_grid_is_independent_of_local_mesh_origin():
    v=np.array([[0,0,0],[10,0,0],[0,10,0]],dtype=float);f=np.array([[0,1,2]])
    a=crossings(v,f,[100,200,0],5)[0]
    b=crossings(v-[1.25,2.75,3],f,[101.25,202.75,3],5)[0]
    assert np.array_equal(a['x'],b['x']) and np.array_equal(a['y'],b['y'])
    assert np.allclose(a['z'],b['z'])
