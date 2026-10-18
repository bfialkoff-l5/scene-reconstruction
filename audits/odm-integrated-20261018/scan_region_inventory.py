"""Read-only server-side XY support inventory; never fits/applies a correction."""
from pathlib import Path
import argparse,csv,gzip,json,math,statistics
ROOT=Path('/home/ubuntu/geo_loc/artifacts/v7/corpus_20261014/flights')
BOXES=[(664687.663,3492564.917,664707.662,3492584.917),
       (664722.661,3492544.917,664742.660,3492564.917),
       (664755.160,3492519.918,664775.159,3492539.918),
       (664553.870,3492816.715,664573.869,3492836.715),
       (664578.019,3492804.015,664598.018,3492824.015)]
parser=argparse.ArgumentParser()
parser.add_argument('--registered-frames',type=json.loads)
args=parser.parse_args()
OUTPUT=[]
for flight in sorted(ROOT.glob('*_eitan_*')):
    results=json.loads((flight/'results.json').read_text())
    seen=set();hits={(i,p):[] for i in range(len(BOXES)) for p in (0,25)}
    for poses in sorted((flight/'evidence').glob('*/reference/poses.jsonl.gz')):
        local={}
        for i,line in enumerate(gzip.open(poses,'rt')):
            pose=json.loads(line);n=pose['frame_number'];r=results.get(str(n),{})
            if n in seen or r.get('status')!='verified_candidate' or r.get('selected_provider')!='reference':
                continue
            a,b=pose.get('solved_pose'),r.get('solved_pose')
            if a is None or b is None or max(abs(a[j][k]-b[j][k]) for j in range(4) for k in range(4))>1e-7:
                continue
            seen.add(n);local[i]=n
        matches=poses.parent/'by_cfg/CSV_SEED/scan_debug/scan_matches.csv.gz'
        if not local or not matches.exists():continue
        for m in csv.DictReader(gzip.open(matches,'rt')):
            n=local.get(int(m['sourceFrameIndex']))
            if n is None or m.get('lifted_ok')!='true' or m.get('final_inlier')!='true':continue
            if args.registered_frames is not None and n not in args.registered_frames.get(flight.name,[]):continue
            x,y=float(m['world_x']),float(m['world_y'])
            try:u=float(m['world_pos_uncertainty_m'])
            except ValueError:u=float('nan')
            for i,(x0,y0,x1,y1) in enumerate(BOXES):
                for pad in (0,25):
                    if x0-pad<=x<=x1+pad and y0-pad<=y<=y1+pad:hits[i,pad].append((n,u))
    regions=[]
    for (i,pad),rows in hits.items():
        uncertainty=[u for _,u in rows if math.isfinite(u)]
        regions.append(dict(region=i+1,padding_m=pad,matches=len(rows),frames=sorted({n for n,_ in rows}),median_reported_uncertainty_m=statistics.median(uncertainty) if uncertainty else None))
    OUTPUT.append(dict(flight=flight.name,canonical_reference_pose_count=len(seen),regions=regions))
print(json.dumps(dict(read_only=True,fit_or_correction_applied=False,registered_frames_only=args.registered_frames is not None,source='canonical reference-provider CSV_SEED matches',caveat='XY hit counts only; correlated map observations and reported uncertainties are not independently validated controls',flights=OUTPUT),indent=2))
