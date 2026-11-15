"""Fail-closed interpretation of the pinned native Ceres termination report."""
import re


def solver_status(report):
    termination = re.search(r'^Termination:\s+(\w+)(?:\s+\((.*)\))?\s*$', report, re.M)
    iterations = re.search(r'^Minimizer iterations\s+(\d+)\s*$', report, re.M)
    token = termination.group(1) if termination else 'UNKNOWN'
    return dict(termination=token, converged=token == 'CONVERGENCE',
                reason=termination.group(2) if termination else 'Missing native termination record',
                iterations=int(iterations.group(1)) if iterations else None)
