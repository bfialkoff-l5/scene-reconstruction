#!/usr/bin/env python3
"""Read-only run health check. Writes reports only; never changes reconstruction."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time


def command(args):
    return subprocess.run(args,capture_output=True,text=True,timeout=30)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def check(run,container):
    now=time.time();issues=[];warnings=[]
    result=dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checked_unix=now,
                run=str(run),container=container,issues=issues,warnings=warnings,terminal=False)
    if not run.is_dir():
        issues.append('Run directory is missing; check the bulk volume')
        result['terminal']=True
        result['health']='issue'
        return result
    try:status=json.loads((run/'status.json').read_text())
    except (OSError,ValueError) as exc:
        issues.append('Cannot read run status: '+str(exc));status={}
    result['status']=status
    for path in sorted((run/'stages').glob('*.json')):
        stage=json.loads(path.read_text())
        if stage.get('status')=='failed':issues.append(path.stem+': '+stage.get('error','failed'))
    inspected=command(['docker','inspect',container])
    info=json.loads(inspected.stdout)[0] if inspected.returncode==0 else None
    if info is None:issues.append('Cannot inspect worker: '+inspected.stderr.strip())
    else:
        state=info['State'];result['worker_state']=state
        if state.get('OOMKilled'):issues.append('Worker was killed by memory exhaustion')
        if not state.get('Running') and status.get('status')!='complete':issues.append('Worker stopped before run completion')
        if state.get('Running'):
            stats=command(['docker','stats','--no-stream','--format','{{json .}}',container])
            if stats.returncode==0:result['resources']=json.loads(stats.stdout)
            try:
                rows=Path(f'/proc/{state["Pid"]}/cgroup').read_text().splitlines()
                rel=next(row.split(':',2)[2] for row in rows if row.startswith('0::'))
                cg=Path('/sys/fs/cgroup')/rel.lstrip('/')
                current=int((cg/'memory.current').read_text());limit=(cg/'memory.max').read_text().strip()
                result['memory_bytes']=current
                if limit!='max':
                    result['memory_limit_bytes']=int(limit)
                    if current>=.9*int(limit):warnings.append('Current RAM use is above 90% of the worker cap')
                events=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
                result['memory_events']=events
                if int(events.get('oom_kill',0)):issues.append('Cgroup recorded an OOM kill')
            except (OSError,ValueError,StopIteration) as exc:result['memory_metric_note']=str(exc)
    usage=shutil.disk_usage(run);result['disk_free_bytes']=usage.free
    mission=json.loads((run/'mission.json').read_text())['mission']
    reserve=mission['execution']['min_free_gb']*2**30;result['disk_reserve_bytes']=reserve
    if usage.free<reserve:issues.append('Bulk disk free space is below the recipe reserve')
    logs={'sparse':'sparse/sparse.log','fast-ortho':'fast/fast.log','depth':'dense/depth.log','dense-products':'dense/dense-products.log'}
    paths=[run/'status.json',run/'stages'/f'{status.get("stage", "unknown")}.json']
    if status.get('stage') in logs:paths.append(run/logs[status['stage']])
    latest=max((p.stat().st_mtime for p in paths if p.exists()),default=now)
    result['last_progress_age_seconds']=now-latest
    cpu=float(result.get('resources',{}).get('CPUPerc','0%').rstrip('%'))
    if status.get('status')=='running' and now-latest>1800 and cpu<1:
        warnings.append('Possible stall: no stage/log update for 30 minutes and worker CPU below 1%')
    if status.get('status')=='failed':issues.append('Run failed: '+status.get('error','see stage manifest'))
    if status.get('status')=='complete':
        manifest=run/'deliverables/manifest.json'
        if not manifest.is_file():issues.append('Complete run is missing its delivery manifest')
        else:
            delivered=json.loads(manifest.read_text());verified=[]
            for name,record in delivered['assets'].items():
                p=run/'deliverables'/name
                if Path(name).name!=name or not p.is_file() or p.stat().st_size!=record['bytes'] or sha(p)!=record['sha256']:
                    issues.append('Invalid delivered file: '+name)
                else:verified.append(name)
            result['verified_deliverables']=verified
        result['terminal']=True
    elif info is not None and not info['State'].get('Running'):result['terminal']=True
    result['health']='issue' if issues else 'warning' if warnings else 'ok'
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--container',required=True)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--stop-timer',help='Stop this user timer when the run is terminal')
    a=parser.parse_args()
    if a.stop_timer and not re.fullmatch(r'[A-Za-z0-9_.@-]+\.timer',a.stop_timer):parser.error('Invalid timer name')
    a.output.mkdir(parents=True,exist_ok=True)
    previous=a.output/'latest.json'
    old=json.loads(previous.read_text()) if previous.exists() else {}
    try:report=check(a.run,a.container)
    except Exception as exc:
        report=dict(checked_unix=time.time(),health='issue',issues=['Health check failed: '+repr(exc)],warnings=[],terminal=False)
    pending=a.output/'latest.pending.json';pending.write_text(json.dumps(report,indent=2)+'\n');pending.replace(previous)
    with (a.output/'history.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
    changed=any(report.get(k)!=old.get(k) for k in ('issues','warnings','terminal')) or report.get('status',{}).get('stage')!=old.get('status',{}).get('stage')
    if changed:
        with (a.output/'events.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
        print(json.dumps(report),flush=True)
    if report.get('terminal') and a.stop_timer:
        subprocess.run(['systemctl','--user','disable','--now',a.stop_timer],check=True,timeout=20)
    raise SystemExit(1 if report.get('issues') else 0)


if __name__=='__main__':main()
