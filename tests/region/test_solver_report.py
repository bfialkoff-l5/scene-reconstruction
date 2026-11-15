from scene_recon.region.solver_report import solver_status


def test_iteration_cap_does_not_pass_even_with_lower_cost():
    report = '''Final 0.001
Minimizer iterations                        41
Termination: NO_CONVERGENCE (Maximum number of iterations reached. Number of iterations: 40.)
'''
    result = solver_status(report)
    assert not result['converged']
    assert result['iterations'] == 41
    assert result['termination'] == 'NO_CONVERGENCE'


def test_native_convergence_and_unknown_fail_closed():
    assert solver_status('Termination: CONVERGENCE (Function tolerance reached.)')['converged']
    for report in ['', 'Termination: FAILURE (Linear solver failed.)', 'Termination: USER_SUCCESS']:
        assert not solver_status(report)['converged']
