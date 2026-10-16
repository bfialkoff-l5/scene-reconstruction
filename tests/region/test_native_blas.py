import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scene_recon.region import native_blas, runtime


def test_provider_rejects_incompatible_integer_abi():
    assert native_blas.check_lp64('OpenBLAS 0.3.28 DYNAMIC_ARCH')
    for config in ['OpenBLAS USE64BITINT', 'OpenBLAS INTERFACE64', 'unknown']:
        with pytest.raises(ValueError, match='LP64'):
            native_blas.check_lp64(config)
    with pytest.raises(ValueError, match='NumPy ILP64'):
        native_blas.provider_identity('/numpy.libs/libopenblas64.so')


def test_provenance_requires_source_preload_and_actual_threads(tmp_path, monkeypatch):
    shim=tmp_path/'bridge.so';shim.write_bytes(b'pinned shim')
    manifest=tmp_path/'manifest.json'
    provider={'sha256':'pinned'}
    record=dict(proof_passed=True,image_digest=native_blas.IMAGE,source_key='source',
                shim_path=str(shim),shim_sha256=native_blas.sha(shim),provider=provider)
    manifest.write_text(json.dumps(record))
    monkeypatch.setattr(native_blas,'source_key',lambda:'source')
    monkeypatch.setattr(native_blas,'provider_identity',lambda:provider)
    class Getter:
        restype=None
        def __call__(self):return threads[0]
    threads=[1]
    monkeypatch.setattr(native_blas.ctypes,'CDLL',lambda _:SimpleNamespace(scipy_openblas_get_num_threads=Getter()))
    monkeypatch.setenv('REGION_BLAS_MANIFEST',str(manifest))
    monkeypatch.setenv('OPENBLAS_NUM_THREADS','1')
    monkeypatch.setenv('LD_PRELOAD',str(shim))
    assert native_blas.provenance()['actual_provider_threads']==1
    threads[0]=2
    with pytest.raises(RuntimeError,match='Actual native BLAS'):native_blas.provenance()
    threads[0]=1
    monkeypatch.setenv('LD_PRELOAD','other.so')
    with pytest.raises(RuntimeError,match='preload'):native_blas.provenance()
    monkeypatch.setenv('LD_PRELOAD',str(shim))
    monkeypatch.setattr(native_blas,'source_key',lambda:'changed')
    with pytest.raises(RuntimeError,match='executed source'):native_blas.provenance()
    monkeypatch.delenv('REGION_BLAS_MANIFEST')
    with pytest.raises(RuntimeError,match='manifest/preload'):native_blas.provenance()


def test_launcher_declares_preload_and_read_only_external_cache(tmp_path,monkeypatch):
    root=tmp_path/'source'
    for prefix in ['src','scripts','docs/profiles']:(root/prefix).mkdir(parents=True)
    (root/'src/module.py').write_text('SOURCE=True')
    bulk=tmp_path/'bulk';bulk.mkdir()
    donor=tmp_path/'external-donor';donor.mkdir()
    raw=tmp_path/'raw';raw.mkdir()
    config=tmp_path/'config';config.mkdir()
    mission=config/'mission.json'
    mission.write_text(json.dumps({'runtime_reference':{'bulk_output_root':str(bulk/'region-runs')},'raw_root':str(raw)}))
    manifest=bulk/'blas.json';manifest.write_text(json.dumps({'shim_path':str(bulk/'bridge.so')}))
    monkeypatch.setattr(runtime,'ensure_runtime',lambda *_:manifest)
    commands=[]
    monkeypatch.setattr(runtime.subprocess,'run',lambda args,**kwargs:commands.append(args))
    runtime.launch(root,mission,bulk/'region-runs/new',match_cache_run=donor)
    command=commands[0]
    assert f'LD_PRELOAD={bulk / "bridge.so"}' in command
    assert f'REGION_BLAS_MANIFEST={manifest}' in command
    assert 'OPENBLAS_NUM_THREADS=1' in command
    assert f'type=bind,source={donor},target={donor},readonly' in command
    assert command[-2:]==['--match-cache-run',str(donor)]
