"""Prevent preview frame-identity and stale-output reuse mistakes."""
import json
from types import SimpleNamespace
import pytest
from scene_recon.region.render_cli import arguments,selected_row,worker


def test_preview_rejects_invalid_time_and_frozen_run_output(tmp_path):
    base=['--run',str(tmp_path/'run'),'--output',str(tmp_path/'preview'),'--flight','f','--frame','42','--start','1']
    assert arguments(base).frame==42
    for extra in (['--duration','nan'],['--duration','0.001'],['--start','inf'],['--fps','0'],['--output',str(tmp_path/'run/previews')]):
        with pytest.raises(SystemExit):arguments(base+extra)


def test_frame_identity_never_silently_chooses_another_stream(tmp_path):
    (tmp_path/'rows.json').write_text(json.dumps([dict(flight='f',stream=s,frame=42,name=s) for s in ('a','b')]))
    a=SimpleNamespace(run=tmp_path,flight='f',frame=42,stream=None)
    with pytest.raises(ValueError,match='exactly one'):selected_row(a)
    a.stream='b'
    assert selected_row(a)['name']=='b'


def test_existing_preview_checks_input_identity_and_product_hash(tmp_path,monkeypatch):
    from scene_recon.region import render_cli
    run=tmp_path/'run';run.mkdir();(run/'status.json').write_text('{"status":"complete"}')
    out=tmp_path/'preview';out.mkdir();product=out/'clip.mp4';product.write_text('original')
    signature={'inputs':'original'}
    (out/'preview.json').write_text(json.dumps(dict(inputs=signature,outputs={'clip.mp4':{'sha256':render_cli.sha256(product)}})))
    monkeypatch.setattr(render_cli,'identity',lambda a:signature)
    a=SimpleNamespace(run=run,output=out)
    worker(a)
    product.write_text('modified')
    with pytest.raises(ValueError,match='output changed'):worker(a)
    signature['inputs']='new'
    with pytest.raises(ValueError,match='inputs changed'):worker(a)
