# SPDX-License-Identifier: GPL-3.0-only
"""Independent numerical checks for the November 2026 REM audit."""
from unittest.mock import patch

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize._numdiff import approx_derivative

from diting_q.rem import BayesianMitigation, CompleteMatrixMitigation, CTMPMitigation


def calibrated(cls, matrix=None):
    model = cls(None)
    model.n_qubits = 1
    model.dim = 2
    model.calibration_matrix = np.eye(2) if matrix is None else matrix
    model._is_calibrated = True
    model.calibrated = True
    return model


@pytest.mark.parametrize("cls", [CompleteMatrixMitigation, BayesianMitigation])
def test_class_count_aliases_preserve_mass(cls):
    model = calibrated(cls)
    model.n_qubits, model.dim, model.calibration_matrix = 2, 4, np.eye(4)
    result = model.mitigate({'01': 2, '0 1': 3, '10': 5})
    assert result.mitigated_counts == pytest.approx({'00': 0, '01': .5, '10': .5, '11': 0}, abs=1e-7)


@pytest.mark.parametrize("cls", [CompleteMatrixMitigation, BayesianMitigation])
@pytest.mark.parametrize("counts", [{}, {'0': -1, '1': 2}, {'10': 1}, {'0': float('nan')}])
def test_class_rejects_invalid_counts(cls, counts):
    with pytest.raises(ValueError):
        calibrated(cls).mitigate(counts)


@pytest.mark.parametrize("cls", [CompleteMatrixMitigation, BayesianMitigation])
def test_failed_recalibration_invalidates_old_model(cls):
    model = calibrated(cls)
    with pytest.raises(ValueError):
        model.calibrate([0], calibration_matrix=np.zeros((2, 2)))
    assert not model.is_calibrated
    with pytest.raises(RuntimeError):
        model.mitigate({'0': 10})


@pytest.mark.parametrize('prior', ['dirichlet', 'log_normal', 'entropy'])
def test_bayesian_gradient_matches_posterior(prior):
    model = calibrated(BayesianMitigation, np.array([[.83, .12], [.17, .88]]))
    model.prior_type = prior
    model.prior_alpha = 2.3
    theta = np.array([.7, -.2])
    observed = np.array([7., 3.])
    numerical = approx_derivative(lambda x: model._negative_log_posterior(x, observed, 10), theta).ravel()
    _, analytical = model._nlp_with_gradient(theta, observed, 10)
    np.testing.assert_allclose(analytical, numerical, atol=1e-7)


def test_ctmp_recovers_correlated_two_bit_generator():
    # Assemble G independently of the implementation's tensor/LinearOperator code.
    g = np.zeros((4, 4))
    for source in range(4):
        for mask, rate in [(1, .07 if source & 1 else .12),
                           (2, .11 if source & 2 else .04),
                           (3, [.03, .08, .06, .02][source])]:
            g[source ^ mask, source] += rate
            g[source, source] -= rate
    a = expm(g)
    calibration = {format(j, '02b'): {format(i, '02b'): a[i, j] * 10000
                                    for i in range(4)} for j in range(4)}
    model = CTMPMitigation(None)
    model.calibrate([5, 2], calibration_counts=calibration)
    operator, _ = model.generator_operator()
    np.testing.assert_allclose(operator @ np.eye(4), g, atol=1e-12)
    ideal = np.array([.08, .19, .31, .42])
    observed = {format(i, '02b'): value for i, value in enumerate(a @ ideal)}
    np.testing.assert_allclose(list(model.mitigate(observed).mitigated_counts.values()), ideal, atol=1e-12)


def test_bayesian_mcmc_matches_known_beta_posterior():
    from scipy.stats import beta
    model = calibrated(BayesianMitigation)
    # Identity response, uniform Dirichlet prior, observed (0,2): p0~Beta(1,3).
    # Missing Jacobian instead gives an improper target at p0=0 in log odds.
    draws = model._mcmc_sample(np.array([0., 2.]), 2, num_samples=12000,
                               burn_in=2000, n_chains=2, random_state=42,
                               return_samples=True)
    assert draws[:, 0].mean() == pytest.approx(.25, abs=.015)
    np.testing.assert_allclose(np.quantile(draws[:, 0], [.025, .975]),
                               beta.ppf([.025, .975], 1, 3), atol=.025)


def test_bayesian_interval_uses_draws_not_chain_means():
    model = calibrated(BayesianMitigation)
    draws = np.array([[.1, .9], [.2, .8], [.7, .3], [.9, .1]])
    with patch.object(model, '_mcmc_sample', return_value=draws) as sample:
        mean, low, high = model.get_confidence_interval({'0': 1, '1': 2}, '0', confidence=.8)
    assert sample.call_count == 1
    assert sample.call_args.kwargs['return_samples'] is True
    assert (mean, low, high) == pytest.approx((.475, *np.quantile(draws[:, 0], [.1, .9])))


def test_ctmp_offline_wrapper_equivalence_and_qasm_roundtrip():
    from qiskit import QuantumCircuit, qasm2
    from qiskit.quantum_info import Statevector
    from diting_q.rem import (generate_ctmp_calibration_circuits, ctmp_from_calibration,
                                ctmp_mitigate, execute_with_ctmp)
    circuit = QuantumCircuit(2, 2)
    circuit.ry(.7, 0)
    circuit.x(1)
    circuit.measure(range(2), range(2))
    original = circuit.copy()
    a = np.kron(expm([[-.04, .13], [.04, -.13]]),
                expm([[-.17, .06], [.17, -.06]]))

    def executor(qc):
        p = Statevector(qc.remove_final_measurements(inplace=False)).probabilities()
        return {format(i, '02b'): v * 10000 for i, v in enumerate(a @ p)}

    circuits, labels = generate_ctmp_calibration_circuits(2)
    restored = [qasm2.loads(qasm2.dumps(c)) for c in circuits]
    assert restored == circuits
    model = ctmp_from_calibration([7, 2], [executor(c) for c in restored], labels, 2)
    offline = ctmp_mitigate(executor(circuit), model)
    wrapped = execute_with_ctmp(circuit, executor, qubits=[7, 2])
    assert wrapped == pytest.approx(offline, abs=1e-12)
    assert circuit == original


@pytest.mark.parametrize('wrapper_name', ['execute_with_complete_matrix', 'execute_with_bayesian',
                                         'execute_with_mthree', 'execute_with_tensored',
                                         'execute_with_ctmp'])
def test_wrappers_reject_swapped_measurement_before_execution(wrapper_name):
    import diting_q.rem as rem
    from qiskit import QuantumCircuit
    circuit = QuantumCircuit(2, 2)
    circuit.measure(0, 1)
    circuit.measure(1, 0)
    executor = lambda _: pytest.fail('invalid mapping must fail before any execution')
    with pytest.raises(ValueError, match=r'q\[i\]'):
        getattr(rem, wrapper_name)(circuit, executor)


def test_ctmp_size_guard_precedes_dense_allocation():
    model = CTMPMitigation(None, max_qubits=2)
    model.calibrate([0, 1, 2], generator_terms=[])
    with patch('diting_q.rem.ctmp_mitigation.probability_vector',
               side_effect=AssertionError('allocated before guard')):
        with pytest.raises(MemoryError, match='full-distribution'):
            model.mitigate({'000': 1})


def test_ctmp_unknown_calibration_option_does_not_execute_backend():
    model = CTMPMitigation(None)
    with pytest.raises(TypeError, match='unknown CTMP'):
        model.calibrate([0], calibration_count={'0': {'0': 1}})


def test_mthree_mapping_uses_classical_keys_not_insertion_order():
    from diting_q.rem import MThreeMitigation
    model = MThreeMitigation(None, method='independent')
    info = model.calibrate({1: 5, 0: 2}, assignment_matrices=[np.eye(2), np.eye(2)])
    assert model.qubit_list == [2, 5]
    assert info.calibration_circuits == 0
    assert model.estimate_cost(2)['calibration_circuits'] == 4
    with pytest.raises(ValueError):
        model.calibrate([2, 5], assignment_matrices=[np.zeros((2, 2)), np.eye(2)])
    assert not model.calibrated and not model.is_calibrated


def test_tensored_failed_cached_load_invalidates_old_model():
    from diting_q.rem import get_qiskit_experiments_tensored
    model = get_qiskit_experiments_tensored()(None)
    model.load_assignment_matrices([2], [np.eye(2)])
    with pytest.raises(ValueError):
        model.load_assignment_matrices([2], [np.zeros((2, 2))])
    assert not model.calibrated and not model.is_calibrated


def test_tensored_cost_does_not_inherit_full_calibration_count():
    from diting_q.rem import get_qiskit_experiments_tensored
    model = get_qiskit_experiments_tensored()(None)
    assert model.estimate_cost(5)['calibration_circuits'] == 2
    assert model.estimate_cost(5)['estimate_kind'] == 'calibration_storage_only'


def test_mthree_missing_error_api_does_not_invent_standard_error():
    from types import SimpleNamespace
    from diting_q.rem import MThreeMitigation
    model = MThreeMitigation.__new__(MThreeMitigation)
    model.calibrated, model.qubit_list = True, [0]
    # A quasi expectation can lie outside the physical interval; projecting it
    # in a fallback changes the estimator and its bias.
    model.mit = SimpleNamespace(apply_correction=lambda *a, **k: {'0': 1.1, '1': -.1})
    mean, error = model.mitigate_expectation_value({'0': 10}, {'0': 1, '1': -1})
    assert mean == pytest.approx(1.2)
    assert error is None
