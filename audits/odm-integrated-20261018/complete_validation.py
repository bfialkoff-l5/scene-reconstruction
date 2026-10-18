"""Certification supervisor, not a reconstruction stage.

Waits for the already running single-flight job, then resumes the five-flight
selection checkpoint through the supported public launcher. Never runs two full
reconstructions concurrently. Historical outputs are read for evaluation only.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from scene_recon.region.runtime import launch, source_digest

BASE=Path('/opt/dlami/nvme/eitan_recon/region-runs')
SINGLE=BASE/'eitan-integrated-single-20261018-v1'
FIVE=BASE/'eitan-integrated-five-20261018-v1'
OUTPUT=BASE/'eitan-integrated-certification-20261018-v1'
OUTPUT.mkdir(exist_ok=True)
REPORT=OUTPUT/'validation.json'
report={'started_unix':time.time(),'source_digest':source_digest(ROOT),'status':'running','steps':[]}


def write():
    pending=REPORT.with_suffix('.pending.json')
    pending.write_text(json.dumps(report,indent=2)+'\n');pending.replace(REPORT)


def name(run):
    return 'region-'+hashlib.sha256(str(run).encode()).hexdigest()[:16]


def wait(run, expected):
    deadline=time.monotonic()+4*3600
    while time.monotonic()<deadline:
        result=subprocess.run(['docker','inspect',name(run)],capture_output=True,text=True,check=True)
        container=json.loads(result.stdout)[0]
        if not container['State']['Running']:
            status=json.loads((run/'status.json').read_text())
            with (OUTPUT/(run.name+'-'+str(len(report['steps']))+'.log')).open('w') as out:
                subprocess.run(['docker','logs',name(run)],stdout=out,stderr=subprocess.STDOUT,check=True)
            evidence=dict(run=str(run),state=container['State'],status=status,
                          memory_limit=container['HostConfig']['Memory'],memory_swap=container['HostConfig']['MemorySwap'])
            report['steps'].append(evidence);write()
            if container['State']['ExitCode']!=0 or container['State']['OOMKilled'] or status['status']!=expected:
                raise RuntimeError(f'Validation job failed: {run}; {status}')
            return
        time.sleep(15)
    raise TimeoutError(f'Job did not complete in four hours: {run}')


def selection_comparison(run, previous):
    rows=json.loads((run/'rows.json').read_text());old=json.loads((previous/'rows.json').read_text())
    key=lambda r:(r['flight'],r['stream'],r['frame'])
    current={key(r):r['image_sha256'] for r in rows};prior={key(r):r['image_sha256'] for r in old}
    result=dict(images=len(rows),same_frame_identities=set(current)==set(prior),same_png_hashes=current==prior)
    if not all(result[k] for k in ('same_frame_identities','same_png_hashes')):
        raise RuntimeError(f'Selection regression: {run}: {result}')
    return result


def main():
    write()
    report['phase']='waiting_for_single_flight';write()
    wait(SINGLE,'complete')
    report['single_selection']=selection_comparison(SINGLE,BASE/'eitan-consolidated-single-20261018')
    report['phase']='single_completed_resume';write()
    launch(ROOT,ROOT/'docs/profiles/eitan-odm-single-v1.json',SINGLE,resume=True,detach=True)
    wait(SINGLE,'complete')
    wait(FIVE,'checkpoint')
    report['five_selection']=selection_comparison(FIVE,BASE/'eitan-consolidated-five-selection-20261018')
    report['phase']='five_flight_reconstruction';write()
    launch(ROOT,ROOT/'docs/profiles/eitan-odm-v1.json',FIVE,resume=True,detach=True)
    wait(FIVE,'complete')
    report['phase']='five_completed_resume';write()
    launch(ROOT,ROOT/'docs/profiles/eitan-odm-v1.json',FIVE,resume=True,detach=True)
    wait(FIVE,'complete')
    report['completed_metrics']={run.name:json.loads((run/'stages/sparse.json').read_text())['result']['metrics'] for run in (SINGLE,FIVE)}
    report.update(status='complete',phase='numeric_geometry_and_bounded_visual_review_pending',completed_unix=time.time())
    write()


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        report.update(status='failed',error=str(exc),failed_unix=time.time());write();raise
