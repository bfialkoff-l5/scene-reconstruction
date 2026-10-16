"""Opt-in finite native capability proof; synthetic texture, real depth/mesh tools.

Not a cold mission input, cache or baseline. Run inside pinned native runtime.
"""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from opensfm import pymap
from scene_recon.region.products import finalize, dump


def main(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    images=root/'raw';images.mkdir(exist_ok=True)
    camera={'projection_type':'brown','width':640,'height':480,'focal_x':.8,'focal_y':.8,
            'c_x':0.,'c_y':0.,'k1':0.,'k2':0.,'p1':0.,'p2':0.,'k3':0.}
    rng=np.random.default_rng(50)
    texture=rng.integers(0,256,(2000,2000,3),dtype=np.uint8)
    texture=cv2.GaussianBlur(texture,(3,3),.5)
    R=np.diag([1.,-1.,-1.]);rotation=cv2.Rodrigues(R)[0][:,0]
    x,y=np.meshgrid(np.linspace(-3,3,25),np.linspace(-2,2,17))
    xyz=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    rec={'cameras':{'shared':camera},'shots':{},'points':{str(i):{'coordinates':p.tolist(),'color':[100,150,80]} for i,p in enumerate(xyz)}}
    tm=pymap.TracksManager();rows=[]
    for i,(cx,cy) in enumerate([(-1.5,-.5),(-.5,.5),(.5,-.5),(1.5,.5)]):
        name=f'synthetic_{i}.png';C=np.array([cx,cy,10.]);t=-R@C
        yy,xx=np.mgrid[:480,:640]
        worldx=cx+(xx-319.5)*10/512;worldy=cy-(yy-239.5)*10/512
        image=cv2.remap(texture,((worldx+10)*100).astype('float32'),((worldy+10)*100).astype('float32'),cv2.INTER_LINEAR)
        cv2.imwrite(str(images/name),image)
        rec['shots'][name]={'camera':'shared','rotation':rotation.tolist(),'translation':t.tolist()}
        rows.append({'name':name,'image_path':str(images/name),'flight':f'flight{i%2}'})
        q=(xyz-C)@R.T;uv=q[:,:2]/q[:,2,None]*512+[319.5,239.5]
        for j,p in enumerate(uv):
            if 0<=p[0]<640 and 0<=p[1]<480:
                normalized=(p-[319.5,239.5])/640
                tm.add_observation(name,str(j),pymap.Observation(*normalized,.01,100,150,80,j))
    cp=root/'checkpoint';cp.mkdir(exist_ok=True)
    dump(cp/'reconstruction.json',[rec]);tm.write_to_file(str(cp/'tracks.csv'))
    frame={'origin_utm':[500000.,3000000.,20.],'crs':'EPSG:32636','height_convention':'synthetic numeric height for capability only'}
    dump(root/'aoi.json',{'bounds_utm':[499997.,2999998.,500003.,3000002.]})
    mission={'execution':{'threads':2,'smoke':True},'final_depth':{'resolution_level':1,'max_resolution':640,'min_resolution':160,'neighbor_views':3},
             'final_products':{'ortho_target_cm_per_pixel':25},'validation':{},'budgets':{}}
    checkpoint={'checkpoint_dir':str(cp),'reconstruction_path':str(cp/'reconstruction.json'),
                'tracks_path':str(cp/'tracks.csv'),'world_frame':frame}
    result=finalize(root,checkpoint,rows,mission)
    dump(root/'capability-result.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main(sys.argv[1])
