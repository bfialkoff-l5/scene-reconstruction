"""Strict optional reuse of raw descriptors/matches, never reconstructed geometry.

A donor created before cache manifests existed receives an explicit retrospective
artifact inventory. Its producer identity remains attached to every copied byte.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
from .schema import atomic_json, fingerprint
from .selection import digest_file


def _read(path):
    return json.loads(Path(path).read_text())


def _effective_config(path):
    from opensfm.dataset import DataSet
    return DataSet(str(path)).config


def _graph(pairs):
    if isinstance(pairs,dict):pairs=pairs['pairs']
    normalized=[tuple(sorted(p)) for p in pairs]
    if any(len(p)!=2 or p[0]==p[1] for p in normalized):raise ValueError('Invalid cache pair graph')
    return sorted(set(normalized))


def _runtime(provenance):
    # Source revisions may fix downstream BA. Descriptor/matcher execution still
    # requires the identical native image, exact-mask binary and package builds.
    native=provenance.get('native_manifest',{})
    value={k:provenance.get(k) for k in ('image_digest','python','packages')}
    value['native_module_sha256']=native.get('module_sha256')
    if any(v is None for v in value.values()):raise ValueError('Cache runtime provenance is incomplete')
    return value


def reuse_raw_matches(run: Path, data, rows: list[dict], pairs, *, donor_run=None) -> dict:
    """Copy validated initial descriptors/matches from an explicit same-mission donor.

    The caller MUST invoke this only after preparing a new initial dataset and
    before feature matching/tracks. Any mismatch raises; no partial import is
    accepted. Source files remain untouched. Tracks and geometry are regenerated.
    """
    if donor_run is None:return {'enabled':False,'required_outputs':[]}
    run=Path(run).resolve();donor=Path(donor_run).resolve();target=Path(data.data_path).resolve()
    if donor==run or donor in target.parents:raise ValueError('Cache donor must be a different run')
    producer=_read(donor/'mission.json');consumer=_read(run/'mission.json')
    for record in (producer,consumer):
        if not record.get('identity') or not record.get('provenance'):raise ValueError('Missing cache run identity/provenance')
    if _runtime(producer['provenance'])!=_runtime(consumer['provenance']):raise ValueError('Cache producer runtime is incompatible')
    for key in ('raw_inventory',):
        if producer['provenance'].get(key)!=consumer['provenance'].get(key):raise ValueError(f'Cache raw mission mismatch: {key}')
    source=donor/'sparse'/'initial'/'dataset'
    stage=_read(donor/'stages'/'sparse-initial.json')
    if stage.get('status')!='complete':raise ValueError('Cache donor initial sparse stage is not complete')
    if Path(stage['result']['dataset_path']).resolve()!=source:raise ValueError('Unexpected donor dataset identity')
    oldrows=_read(donor/'selection'/'selection.json')['rows'];old={r['name']:r for r in oldrows};new={r['name']:r for r in rows}
    if len(old)!=len(oldrows) or len(new)!=len(rows) or set(old)!=set(new):raise ValueError('Cache selected image names differ')
    if _graph(pairs)!=_graph(_read(donor/'pairs.json')):raise ValueError('Cache explicit pair graph differs')
    if _effective_config(source)!=data.config:raise ValueError('Cache effective feature/matcher configuration differs')
    if _read(source/'extractor.json')!=_read(target/'extractor.json'):raise ValueError('Cache extractor fingerprint differs')
    if _read(source/'camera_models.json')!=_read(target/'camera_models.json'):raise ValueError('Cache raw Brown camera seed differs')
    selection_stage=_read(donor/'stages'/'selection.json')
    if selection_stage.get('status')!='complete':raise ValueError('Cache donor selection is incomplete')
    recorded=selection_stage.get('output_sha256',{});image_hashes={}
    for name in sorted(new):
        if old[name]['camera']!=new[name]['camera']:raise ValueError(f'Cache raw camera differs: {name}')
        oldpath=Path(old[name]['image_path']);newpath=Path(new[name]['image_path'])
        before=digest_file(oldpath);after=digest_file(newpath)
        if before!=after or before!=old[name].get('image_sha256') or after!=new[name].get('image_sha256'):raise ValueError(f'Cache raw PNG differs: {name}')
        if recorded.get(str(oldpath))!=before:raise ValueError(f'Cache donor PNG provenance mismatch: {name}')
        image_hashes[name]=after
    # Strict filename allow-list: none of the old track, report, calibration,
    # reference or reconstruction files can enter the consumer dataset.
    artifacts=[]
    for directory,suffix in [('features','.features.npz'),('matches','_matches.pkl.gz')]:
        expected={name+suffix for name in new};actual={p.name for p in (source/directory).iterdir() if p.is_file()}
        if actual!=expected:raise ValueError(f'Cache {directory} population differs from selected images')
        for filename in sorted(expected):
            src=source/directory/filename
            if src.is_symlink():raise ValueError(f'Cache artifact symlink is unsupported: {src}')
            artifacts.append({'relative_path':str(Path(directory)/filename),'bytes':src.stat().st_size,'sha256':digest_file(src)})
    legacy_manifest=source/'matching-cache-import.json'
    if legacy_manifest.exists():
        previous=_read(legacy_manifest);indexed={a['relative_path']:a for a in previous['artifacts']}
        if any(indexed.get(a['relative_path'])!=a for a in artifacts):raise ValueError('Previously imported cache artifact hash changed')
    manifest=target/'matching-cache-import.json'
    record={'schema':'region-raw-matching-cache-v1','donor_run':str(donor),'producer':producer,'consumer_identity':consumer['identity'],'consumer_provenance':consumer['provenance'],'donor_sparse_stage_identity':stage.get('identity'),'donor_stage_sha256':digest_file(donor/'stages/sparse-initial.json'),'inventory_mode':'verified_prior_cache_manifest' if legacy_manifest.exists() else 'retrospective_artifact_hash_inventory_of_completed_producer','previous_import_manifest':_read(legacy_manifest) if legacy_manifest.exists() else None,'image_sha256':image_hashes,'pairs_sha256':fingerprint(_graph(pairs)),'pair_count':len(_graph(pairs)),'effective_config':data.config,'extractor':_read(target/'extractor.json'),'raw_camera':_read(target/'camera_models.json'),'artifacts':artifacts,'geometry_imported':False,'claim':'Descriptors and verified matches reused with original producer provenance; all tracks, poses, geometry and calibration rebuilt in this run.'}
    record['required_outputs']=[str(manifest)]+[str(target/a['relative_path']) for a in artifacts]
    if manifest.exists() and _read(manifest)!=record:
        raise ValueError('Cache import manifest differs from validated donor/current inputs')
    indexed={a['relative_path']:a for a in artifacts}
    # Validate the entire partial import before changing anything. Only the exact
    # helper-owned temporary filename is eligible for interrupted-copy recovery.
    stale=[]
    for directory in ('features','matches'):
        folder=target/directory
        if folder.is_symlink():raise ValueError('Cache target directory must not be a symlink')
        if not folder.exists():continue
        for path in folder.iterdir():
            relative=str(path.relative_to(target))
            if path.is_symlink() or not path.is_file():raise ValueError(f'Unsupported cache target artifact: {path}')
            if relative in indexed:
                if digest_file(path)!=indexed[relative]['sha256']:raise ValueError(f'Cache target artifact hash changed: {path}')
            elif relative.endswith('.region-cache.tmp') and relative[:-len('.region-cache.tmp')] in indexed:
                stale.append(path)
            else:raise ValueError(f'Unknown cache target artifact: {path}')
    for path in stale:path.unlink()
    outputs=[]
    for a in artifacts:
        src=source/a['relative_path'];dst=target/a['relative_path'];dst.parent.mkdir(exist_ok=True)
        if not dst.exists():
            temporary=dst.with_name(dst.name+'.region-cache.tmp')
            shutil.copyfile(src,temporary)
            if digest_file(temporary)!=a['sha256']:raise ValueError('Cache artifact changed while copying')
            temporary.replace(dst)
        outputs.append(str(dst))
    atomic_json(manifest,record)
    return {'enabled':True,'manifest_path':str(manifest),'manifest_sha256':digest_file(manifest),'producer_identity':producer['identity'],'required_outputs':[str(manifest)]+outputs,'artifacts':len(artifacts)}
