"""Score actual bounded source-versus-textured renders without image alignment."""
import argparse,json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from .schema import atomic_json

def run(folder,output,control,candidate):
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text());rows=[];counts={control:0,candidate:0};attempts=0
    def gray(path):return cv2.cvtColor(np.array(Image.open(path).convert('RGB')),cv2.COLOR_RGB2GRAY).astype(float)
    def zncc(a,b):
        a=a-a.mean();b=b-b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
        return float(a@b/den) if den>1e-8 else 0.
    for name in manifest['plan']['shots']:
        original=gray(folder/(name+'-source.png'));renders={key:gray(folder/(name+'-'+key+'.png')) for key in [control,candidate]};masks={key:np.array(Image.open(folder/(name+'-'+key+'-mask.png')))>0 for key in [control,candidate]};valid=cv2.erode((original>8).astype(np.uint8),np.ones((5,5),np.uint8))>0
        for y in range(0,original.shape[0]-31,32):
            for x in range(0,original.shape[1]-31,32):
                p=np.s_[y:y+32,x:x+32];source=original[p];source_mask=valid[p]
                if source_mask.mean()<.9 or source[source_mask].std()<3:continue
                attempts+=1;covered={key:float((masks[key][p]&source_mask).mean())>=.9 for key in [control,candidate]}
                for key in covered:counts[key]+=int(covered[key])
                row=dict(shot=name,x=x,y=y,covered=covered,scores={},single_scores={})
                # Score each covered product independently as well. Otherwise
                # the newly recovered part of a coverage fix is never assessed.
                for key in [control,candidate]:
                    if covered[key]:
                        own=source_mask&masks[key][p]
                        row['single_scores'][key]=zncc(source[own],renders[key][p][own])
                if all(covered.values()):
                    common=source_mask&masks[control][p]&masks[candidate][p];row['scores']={key:zncc(source[common],renders[key][p][common]) for key in [control,candidate]};row['gain']=row['scores'][candidate]-row['scores'][control]
                rows.append(row)
    def summarize(values):
        gains=[r['gain'] for r in values if 'gain' in r]
        return dict(common_patches=len(gains),median_gain=float(np.median(gains)) if gains else None,mean_gain=float(np.mean(gains)) if gains else None,improve_over_point02=sum(v>.02 for v in gains),worsen_over_point02=sum(v<-.02 for v in gains))
    def coverage_quality(values,key):
        scores=[r['single_scores'][key] for r in values if key in r['single_scores']]
        return dict(patches=len(scores),median_zncc=float(np.median(scores)) if scores else None,
                    mean_zncc=float(np.mean(scores)) if scores else None,
                    nonpositive=sum(v<=0 for v in scores))
    gained=[r for r in rows if r['covered'][candidate] and not r['covered'][control]]
    lost=[r for r in rows if r['covered'][control] and not r['covered'][candidate]]
    result=dict(control=control,candidate=candidate,source_eligible_patches=attempts,covered_patches=counts,paired=summarize(rows),by_frame={name:summarize([r for r in rows if r['shot']==name]) for name in manifest['plan']['shots']},newly_covered=coverage_quality(gained,candidate),lost_coverage=coverage_quality(lost,control),all_covered_quality={k:coverage_quality(rows,k) for k in [control,candidate]},rows=rows,method='Fixed32x32pixel grid on the saved bounded render (overview or native-detail crop as recorded in its manifest); only source texture/black-border eligibility, all missing rendered coverage counted. Paired correlation uses common visible pixels; constant rendered patches score0. Newly covered patches are additionally scored against source on candidate-visible pixels. No fitted image alignment or candidate-dependent source-patch reselection.',limitations=manifest['method'])
    atomic_json(output,result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--frames',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--control',default='control');p.add_argument('--candidate',default='candidate');a=p.parse_args();run(a.frames,a.output,a.control,a.candidate)
if __name__=='__main__':main()
