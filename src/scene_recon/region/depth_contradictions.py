"""Whole-scene free-space evidence, with unknown observations retained.

A deterministic 5m mesh lattice proposes surfaces; reliable source depth maps
can contradict their range. Views are grouped by ray direction rather than
counted independently. This audits every lattice crossing, not handpicked areas.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .depth_consensus import header,sample_depth,cloud
from .schema import atomic_json
from .surface_reconstruction import identity

RULE=dict(direction_group_deg=3.,maximum_direction_groups=24,minimum_maps_per_group=2,minimum_free_groups=3,minimum_free_fraction=.8,relative_range_tolerance=.02,vertical_mask_band_m=3.)

def veto(free,agree,overflow,rule=RULE):
    freegroups=((free>=rule['minimum_maps_per_group'])&(agree==0)).sum(1)
    agreegroups=(agree>=rule['minimum_maps_per_group']).sum(1)
    return (~overflow)&(freegroups>=rule['minimum_free_groups'])&(freegroups/np.maximum(1,freegroups+agreegroups)>=rule['minimum_free_fraction'])


def run(cfg,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);rule=dict(RULE,**cfg.get('rule',{}));start=time.time();data=np.load(cfg['lattice']);cells=data['cell'];starts=np.r_[True,np.diff(cells)!=0];unique=np.flatnonzero(starts);xy=np.repeat(data['xy'],np.diff(np.r_[unique,len(cells)]),axis=0);points=np.c_[xy-data['origin'][:2],data['z']-data['origin'][2]];n=len(points);g=rule['maximum_direction_groups'];anchors=np.zeros((n,g,3),np.float32);ng=np.zeros(n,np.uint8);free=np.zeros((n,g),np.uint16);agree=free.copy();overflow=np.zeros(n,bool);cos=np.cos(np.radians(rule['direction_group_deg']));paths=sorted(Path(cfg['depths']).glob('depth*.dmap'));sourceids={}
    for k,p in enumerate(paths):
        h=header(p);sourceids[str(p)]=identity(p);residual,valid=sample_depth(h,points);ids=np.flatnonzero(valid&np.isfinite(residual));informative=(residual[ids]>rule['relative_range_tolerance'])|(abs(residual[ids])<=rule['relative_range_tolerance']);ids=ids[informative]
        if len(ids):
            dirs=points[ids]-h['C'];dirs/=np.linalg.norm(dirs,axis=1)[:,None];dots=np.einsum('ij,ikj->ik',dirs,anchors[ids]);dots[np.arange(g)[None,:]>=ng[ids,None]]=-2.;group=dots.argmax(1);novel=dots[np.arange(len(ids)),group]<cos;group[novel]=ng[ids[novel]];bad=group>=g;overflow[ids[bad]]=True;ids,dirs,group,novel=ids[~bad],dirs[~bad],group[~bad],novel[~bad];anchors[ids[novel],group[novel]]=dirs[novel];ng[ids[novel]]+=1;isfree=residual[ids]>rule['relative_range_tolerance'];free[ids[isfree],group[isfree]]+=1;agree[ids[~isfree],group[~isfree]]+=1
        if k%100==0:atomic_json(output/'progress.json',dict(maps_done=k+1,maps=len(paths),surfaces=n,elapsed_seconds=time.time()-start))
    rejected=veto(free,agree,overflow,rule);np.savez_compressed(output/'evidence.npz',points=points,rejected=rejected,free=free,agree=agree,overflow=overflow,xy=xy,global_z=data['z']);report=dict(config=cfg,rule=rule,inputs=dict(lattice=identity(cfg['lattice']),depths=sourceids,algorithm=identity(__file__)),surfaces=n,rejected=int(rejected.sum()),maps=len(paths),overflow_unknown=int(overflow.sum()),elapsed_seconds=time.time()-start,limits='Engineering evidence rule, not calibrated confidence. Occluded/missing/rough depth is unknown. Direction grouping reduces correlated support but shared calibration and depth neighbors remain correlated. No geometry changed by audit; all lattice surfaces evaluated equally.');atomic_json(output/'audit.json',report);return report


def mask(cfg,output):
    output=Path(output);audit=np.load(cfg['evidence']);points=audit['points'][audit['rejected']];raw,_=cloud(cfg['cloud']);origin=np.asarray(cfg['origin']);step=5.;bands={}
    for p in points:bands.setdefault(tuple(np.rint((p[:2]+origin[:2])/step).astype(int)),[]).append(p[2])
    dtype=np.dtype([('x','<i8'),('y','<i8')]);keys=np.array(list(bands),dtype='i8').view(dtype).ravel() if bands else np.empty(0,dtype=dtype);order=np.argsort(keys);keys=keys[order];bkeys=list(bands);zs=[bands[bkeys[i]] for i in order];out=output/'keep-mask.u8';removed=0
    with out.open('wb') as stream:
        for begin in range(0,len(raw),1000000):
            xyz=np.array(raw['xyz'][begin:begin+1000000],dtype=float);xy=np.rint((xyz[:,:2]+origin[:2])/step).astype('<i8').view(dtype).ravel();keep=np.ones(len(xyz),np.uint8)
            if len(keys):
                pos=np.searchsorted(keys,xy);valid=pos<len(keys);ids=np.flatnonzero(valid);ids=ids[keys[pos[ids]]==xy[ids]]
                for cell in np.unique(pos[ids]):
                    selected=ids[pos[ids]==cell];bad=np.min(abs(xyz[selected,2,None]-np.array(zs[cell])[None,:]),axis=1)<=RULE['vertical_mask_band_m'];keep[selected[bad]]=0
            removed+=int((keep==0).sum());stream.write(keep.tobytes())
    atomic_json(output/'mask.json',dict(inputs=dict(cloud=identity(cfg['cloud']),evidence=identity(cfg['evidence']),algorithm=identity(__file__)),mask=identity(out),points=len(raw),removed_points=removed,retained_points=len(raw)-removed,policy='Only3m vertical band around independently contradicted lattice surfaces, nearest5m XY cell. Retained point coordinates unchanged. Native view provenance must be preserved by interface subset adapter.'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','mask']);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();globals()['run' if a.stage=='audit' else 'mask'](json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()
