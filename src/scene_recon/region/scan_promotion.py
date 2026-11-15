"""Resource-independent gates before producing full SCAN dense derivatives."""
import json
from pathlib import Path
from .solver_report import solver_status


def require_converged_pair(previous):
    statuses={}
    for mode in ('image-only','scan-xy'):
        directory=Path(previous)/mode
        parsed=solver_status((directory/'ceres-report.txt').read_text())
        result=json.loads((directory/'result.json').read_text())
        if not parsed['converged']:
            raise ValueError(f'Dense continuation requires converged {mode}: {parsed["termination"]}')
        if 'solver' in result and result['solver']!=parsed:
            raise ValueError(f'Solver receipt disagrees with native report for {mode}')
        statuses[mode]=parsed
    return statuses
