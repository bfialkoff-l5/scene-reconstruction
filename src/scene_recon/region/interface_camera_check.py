"""Check native MVSI-v6/v7 scene cameras against frozen rectified SfM cameras."""
import argparse,json,struct
from pathlib import Path
import numpy as np
from .schema import atomic_json
from .surface_reconstruction import identity

def check(interface,rectified,output):
    with Path(interface).open('rb') as stream:
        def read(n):
            b=stream.read(n)
            if len(b)!=n:raise ValueError('Truncated interface prefix')
            return b
        def number(kind):return struct.unpack('<'+kind,read(struct.calcsize('<'+kind)))[0]
        def count(cap):
            n=number('Q')
            if n>cap:raise ValueError('Interface prefix array budget')
            return n
        def text():return read(count(1<<20)).decode()
        def array(n):return np.frombuffer(read(n*8),dtype='<f8').copy()
        if read(4)!=b'MVSI':raise ValueError('Requires an MVSI scene')
        version=number('I')
        if version not in (6,7) or number('I')!=0:raise ValueError('Requires native MVSI-v6/v7')
        platforms=[]
        for _ in range(count(10000)):
            text();cameras=[]
            for _ in range(count(10000)):
                text();text();w,h=number('I'),number('I');K=array(9).reshape(3,3);R=array(9).reshape(3,3);C=array(3);cameras.append((w,h,K,R,C))
            poses=[(array(9).reshape(3,3),array(3)) for _ in range(count(1000000))];platforms.append((cameras,poses))
        rec=json.loads(Path(rectified).read_text())[0];rows=[];names=set()
        for _ in range(count(1000000)):
            name=Path(text()).name;text();pi,ca,po=number('I'),number('I'),number('I');native_id=number('I')
            if version==7:read(12);read(count(1000000)*24)
            if name in names or name not in rec['shots']:raise ValueError('Exported image identity mismatch')
            names.add(name);(cameras,poses)=platforms[pi];w,h,K,cr,cc=cameras[ca];pr,pc=poses[po];R=cr@pr;C=pr.T@cc+pc
            shot=rec['shots'][name];camera=rec['cameras'][shot['camera']]
            if camera['projection_type']!='perspective':raise ValueError('Expected rectified perspective camera')
            r=np.array(shot['rotation']);theta=np.linalg.norm(r)
            if theta<1e-14:expected_R=np.eye(3)
            else:
                x,y,z=r/theta;S=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]);expected_R=np.eye(3)+np.sin(theta)*S+(1-np.cos(theta))*(S@S)
            expected_C=-expected_R.T@np.array(shot['translation']);scale=max(w,h) if w and h else 1.
            expected_K=np.array([[camera['focal']*scale,0,(w-1)/2 if w else 0],[0,camera['focal']*scale,(h-1)/2 if h else 0],[0,0,1.]])
            rows.append(dict(name=name,native_id=native_id,index=len(rows),center_error_m=float(np.linalg.norm(C-expected_C)),rotation_max_abs=float(abs(R-expected_R).max()),normalized_intrinsic_error=float(abs(K-expected_K).max()/scale)))
        if names!=set(rec['shots']):raise ValueError('Exported camera population differs')
    summary=dict(interface_version=version,images=len(rows),maximum_center_error_m=max(r['center_error_m'] for r in rows),maximum_rotation_error=max(r['rotation_max_abs'] for r in rows),maximum_normalized_intrinsic_error=max(r['normalized_intrinsic_error'] for r in rows),interface=identity(interface),rectified=identity(rectified),rows=rows)
    summary['passed']=summary['maximum_center_error_m']<.01 and summary['maximum_rotation_error']<2e-5 and summary['maximum_normalized_intrinsic_error']<1e-5
    atomic_json(output,summary)
    if not summary['passed']:raise ValueError('Exported camera mismatch: '+str({k:v for k,v in summary.items() if k!='rows'}))
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--interface',type=Path,required=True);p.add_argument('--rectified',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();check(a.interface,a.rectified,a.output)
if __name__=='__main__':main()
