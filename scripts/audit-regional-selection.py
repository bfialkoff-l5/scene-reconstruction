#!/usr/bin/env python3
"""Metadata-only audit of consolidation against a saved candidate selection.

Reads no image pixels, starts no reconstruction, and never writes to the source
run. Prints the report to stdout for a caller-selected audit destination.
"""
import argparse
import json
from pathlib import Path
import sys
import time

from scene_recon.region.consolidation import consolidate

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--selection',type=Path,required=True)
p.add_argument('--mission',type=Path,required=True)
p.add_argument('--flight',action='append')
p.add_argument('--check-fixed-point',action='store_true')
p.add_argument('--trace-after',type=float,default=0,help='Optional diagnostic stack-dump interval in seconds')
a=p.parse_args()
selection=json.loads(a.selection.read_text())
mission=json.loads(a.mission.read_text());mission=mission.get('mission',mission)
rows=selection['rows']
if a.flight:rows=[r for r in rows if r['flight'] in a.flight]
print(f'Auditing {len(rows)} cached backbone candidates; no pixels or reconstruction',file=sys.stderr,flush=True)
start=time.monotonic()
if a.trace_after:
    import faulthandler
    faulthandler.dump_traceback_later(a.trace_after,repeat=True)
def progress(stage,**values):
    print(json.dumps(dict(stage=stage,elapsed_s=round(time.monotonic()-start,1),**values)),file=sys.stderr,flush=True)
selected,report=consolidate(rows,selection['aoi'],selection['ground_retrieval_heights'],mission['selection'],progress=progress)
report['elapsed_s']=time.monotonic()-start
report['selected_names']=[r['name'] for r in selected]
if a.check_fixed_point:
    print(f'Checking fixed point on {len(selected)} survivors',file=sys.stderr,flush=True)
    again,_=consolidate(selected,selection['aoi'],selection['ground_retrieval_heights'],mission['selection'],progress=progress)
    assert [r['name'] for r in again]==report['selected_names'],'Non-idempotent selection'
    report['fixed_point_verified']=True
print(json.dumps(report,indent=2,allow_nan=False))
