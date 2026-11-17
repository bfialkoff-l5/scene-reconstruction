"""Optional soft point-view confidence weighting; no point/pose/depth edits.

Input is a native MVSI-v7 export of the complete dense scene. The standalone
adapter preserves every non-confidence byte and verifies that invariant by a
second read of the output. Nothing is accepted based on a reviewed site/window.
"""
import argparse,json,math,os,subprocess,time
from pathlib import Path
from .schema import atomic_json
from .surface_reconstruction import identity

POLICY=dict(reference_angle_deg=12.,cluster_angle_deg=3.,quality_floor=.05)

def run(cfg,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    source=Path(cfg['input_interface']);dest=Path(cfg['output_interface']);helper=Path(cfg['helper'])
    if source.resolve()==dest.resolve():raise ValueError('Confidence output must be separate from input')
    if source.resolve().parent!=dest.resolve().parent:raise ValueError('Keep output beside input so unchanged relative image paths remain valid')
    policy={k:float(cfg.get(k,v)) for k,v in POLICY.items()}
    if not all(math.isfinite(x) for x in policy.values()):raise ValueError('Nonfinite policy')
    if not 0<policy['cluster_angle_deg']<policy['reference_angle_deg']<90 or not 0<policy['quality_floor']<=1:raise ValueError('Invalid confidence policy')
    signature=dict(config=cfg,source=identity(source),helper=identity(helper),algorithm=identity(__file__),policy=policy)
    if cfg.get('rectified'):signature['rectified']=identity(cfg['rectified'])
    marker=root/'confidence-complete.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        if old['inputs']!=signature or identity(dest)!=old['output']:raise ValueError('Completed confidence inputs/output changed')
        return old
    def invoke(path,out,normalizer,name):
        cmd=[str(helper),str(path),str(out),str(normalizer),str(policy['reference_angle_deg']),str(policy['cluster_angle_deg']),str(policy['quality_floor'])]
        atomic_json(root/(name+'-command.json'),cmd)
        result=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
        (root/(name+'.stderr')).write_text(result.stderr)
        result=json.loads(result.stdout);atomic_json(root/(name+'.json'),result);return result
    started=time.time()
    if cfg.get('rectified'):
        from .interface_camera_check import check
        check(source,cfg['rectified'],root/'interface-camera-check.json')
    before=invoke(source,'-',1.,'inspect-source')
    if before['zero_weights'] or before['minimum']<=0 or not before['maximum']>before['minimum']:raise ValueError('Requires available positive nonuniform native weights')
    normalizer=before['sample_median']
    if not math.isfinite(normalizer) or normalizer<=0:raise ValueError('Invalid native confidence median')
    dest.parent.mkdir(parents=True,exist_ok=True);partial=dest.with_suffix(dest.suffix+'.partial')
    transformed=invoke(source,partial,normalizer,'reweight')
    after=invoke(partial,'-',1.,'inspect-output')
    for value in [transformed,after]:
        if value['structural_sha256']!=before['structural_sha256'] or value['points']!=before['points'] or value['images']!=before['images'] or value['weights']!=before['weights']:raise ValueError('Scene geometry/provenance changed')
    if after['zero_weights'] or after['minimum']<=0:raise ValueError('Soft weighting must retain positive weights')
    if identity(source)!=signature['source']:raise ValueError('Source changed')
    os.replace(partial,dest)
    receipt=dict(inputs=signature,output=identity(dest),source_statistics=before,output_statistics=after,normalizer=normalizer,elapsed_seconds=time.time()-started,
        method='Native confidence / deterministic source sample median, multiplied by squared-sine convergence quality (12deg reference, positive floor) and per-direction-cluster maximum/sum. Source view IDs ordered; greedy3deg clusters. All pointXYZ/viewIDs/cameras/normals/colors preserved; no flight-count requirement or terrain-height cutoff.',
        accepted_as_recipe=False,limits='Source depth confidence is not calibrated probability; shared neighbors correlate views. Soft weights can change coverage after graph-cut. Requires paired geometry/appearance validation; not an established ghost-removal guarantee.')
    atomic_json(marker,receipt);return receipt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()
