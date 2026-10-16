"""Crash-safe stage checkpoints with exact-input resume validation."""
from __future__ import annotations
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import time
import traceback
from .schema import atomic_json, fingerprint


class RunState:
    def __init__(self, run, mission, provenance, *, resume=False):
        self.run = Path(run)
        self.run.mkdir(parents=True, exist_ok=True)
        self.identity = fingerprint({'mission': mission, 'provenance': provenance})
        manifest = self.run / 'mission.json'
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if not resume:
                raise ValueError(f'Run already exists; use --resume: {self.run}')
            if previous['identity'] != self.identity:
                raise ValueError('Resume refused: mission, source or runtime differs. Start a new cold run.')
        else:
            if resume:
                raise ValueError('Cannot resume a directory without a mission manifest')
            if any(self.run.iterdir()):
                raise ValueError('A cold run must use an empty output directory')
            atomic_json(manifest, {'identity': self.identity, 'mission': mission,
                                  'provenance': provenance, 'created_unix': time.time()})
        (self.run / 'stages').mkdir(exist_ok=True)

    @contextmanager
    def locked(self):
        with (self.run / '.lock').open('a') as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('This run is already active in another process') from exc
            yield

    def stage(self, name, inputs, action):
        path = self.run / 'stages' / f'{name}.json'
        stage_identity = fingerprint({'run': self.identity, 'inputs': inputs})
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['identity'] != stage_identity:
                raise ValueError(f'Stage inputs changed: {name}; start a new run')
            if saved['status'] == 'complete':
                # Explicit output assertions are part of each module's returned contract.
                missing = [p for p in saved.get('required_outputs', []) if not Path(p).exists()]
                if missing:
                    raise ValueError(f'Completed stage {name} is missing outputs: {missing}')
                changed = [p for p, expected in saved.get('output_sha256', {}).items() if _sha256(p) != expected]
                if changed:
                    raise ValueError(f'Completed stage {name} has changed outputs: {changed}')
                print(f'[resume] {name}', flush=True)
                return saved['result']
        record = {'identity': stage_identity, 'status': 'running', 'started_unix': time.time()}
        atomic_json(path, record)
        atomic_json(self.run / 'status.json', {'stage': name, 'status': 'running', 'updated_unix': time.time()})
        print(f'[start] {name}', flush=True)
        try:
            result = action()
            # Validate JSON serializability, finite metrics and returned paths before commit.
            fingerprint(result)
            record.update(status='complete', result=result, completed_unix=time.time(),
                          required_outputs=result.get('required_outputs', []) if isinstance(result, dict) else [])
            for output in record['required_outputs']:
                if not Path(output).is_file():
                    raise ValueError(f'Stage {name} did not produce required file: {output}')
            record['output_sha256'] = {p: _sha256(p) for p in record['required_outputs']}
            atomic_json(path, record)
            print(f'[complete] {name}', flush=True)
            return result
        except BaseException as exc:
            record.update(status='failed', error=str(exc), traceback=traceback.format_exc(), failed_unix=time.time())
            atomic_json(path, record)
            atomic_json(self.run / 'status.json', {'stage': name, 'status': 'failed', 'error': str(exc), 'updated_unix': time.time()})
            raise


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()
