# SPDX-License-Identifier: GPL-3.0-only
"""Regression tests for evidence-aware offline interfaces; no hardware jobs."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import RXGate, RYGate, XGate
from qiskit.transpiler import Target, InstructionProperties

from diting_q import cdr, dd, ml, pec, qse, rem, tem
from diting_q.dd.dd import _dd_durations
from diting_q.rem.ctmp_mitigation import conditioned_assignment


def test_vncdr_reports_design_and_keeps_scalar_compatibility():
    x = np.array([[.1, .2], [.3, .1], [.6, .7], [.8, .4]])
    y = x @ [1.2, -.5] + .1
    noisy = np.r_[[.4, .5], x.ravel()]
    result = cdr.combine_results(noisy, y, scale_factors=[1, 3], return_details=True)
    assert result['method'] == 'vnCDR'
    assert result['design_rank'] == 3
    assert result['num_training_circuits'] == 4
    assert result['expectation'] == pytest.approx(.33)
    assert not result['accuracy_certified']
    assert cdr.combine_results(noisy, y, scale_factors=[1, 3]) == result['expectation']


def test_cdr_rejects_ill_conditioned_full_rank_design():
    noisy = [.5, .4, .40000001, .40000002]
    ideal = [.4, .5, .6]
    with pytest.raises(ValueError, match='condition'):
        cdr.combine_results(noisy, ideal, max_condition=1e6)
    details = cdr.combine_results(noisy, ideal, max_condition=None, return_details=True)
    assert details['design_rank'] == 2
    assert details['design_condition'] > 1e6


class RawML:
    def predict(self, features):
        return features[:, -3]


def test_ml_guard_precedes_model_prediction_and_reports_support():
    circuit = QuantumCircuit(24)
    circuit.measure_all()
    with pytest.raises(MemoryError, match='max_states'):
        ml.combine_results({'0'*24: 10}, circuit=circuit, model=RawML(), noise_profile=ml.NoiseProfile({}))
    result, details = ml.combine_results({'0'*24: 10}, circuit=circuit, model=RawML(),
                                         noise_profile=ml.NoiseProfile({}),
                                         include_all_states=False, return_details=True)
    assert result == {'0'*24: 1.0}
    assert details['feature_rows'] == 1
    assert details['omitted_target_mass_upper_bound'] is None
    small = QuantumCircuit(1)
    _, full = ml.combine_results({'0': 10}, circuit=small, model=RawML(),
                                 noise_profile=ml.NoiseProfile({}), return_details=True)
    assert full['omitted_target_mass_upper_bound'] == 0
    assert not full['accuracy_certified']


def test_rem_unprojected_expectation_differs_from_projected_output():
    model = rem.InverseConfusionMatrixMitigation()
    model.calibrate([4], assignment_matrices=[[[.9, .1], [.1, .9]]])
    projected = model.mitigate({'0': 100}, include_quasi=True)
    value, detail = model.mitigate_expectation({'0': 100}, {'0': 1, '1': -1}, return_details=True)
    assert value == pytest.approx(1.25)
    assert projected.mitigated_counts == pytest.approx({'0': 1, '1': 0})
    assert projected.metadata['quasi_distribution']['1'] < 0
    assert detail['projection'] is None
    assert detail['score_bound'] == pytest.approx(1.25)
    assert not projected.metadata['accuracy_certified']
    assert projected.metadata['calibration_uncertainty_bound'] is None


def test_m3_exposes_native_scope_and_quasi_without_optional_dependency():
    from diting_q.rem.mthree_mitigation import MThreeMitigation

    model = MThreeMitigation()
    model.calibrate([4], assignment_matrices=[[[.9, .1], [.1, .9]]])
    result = model.mitigate({'0': 10, '1': 0}, include_quasi=True)
    assert result.metadata['response_model'] == 'independent_local_readout'
    assert result.metadata['quasi_distribution']['1'] == pytest.approx(-.125)
    assert result.metadata['projection'] == 'diting_probability_simplex'
    assert result.metadata['implementation'] == 'diting_native'


def test_ctmp_reports_spectator_retention_and_can_reject_small_effective_mass():
    data = {x: {x: 1, x ^ 4: 99} for x in range(8)}
    matrix, details = conditioned_assignment(data, 3, (0, 1), return_details=True)
    np.testing.assert_allclose(matrix, np.eye(4))
    assert details['conditioned_column_mass'] == [2.0]*4
    assert details['total_column_mass'] == [200.0]*4
    assert details['retention_fraction'] == [.01]*4
    with pytest.raises(ValueError, match='Insufficient'):
        conditioned_assignment(data, 3, (0, 1), min_conditioned_mass=3)
    model = rem.CTMPMitigation(min_conditioned_mass=20)
    model.calibrate([0], calibration_counts={'0': {'0': 90, '1': 10}, '1': {'0': 10, '1': 90}})
    assert model.fit_diagnostics['conditioned_subsets'][0]['conditioned_column_mass'] == [100., 100.]
    assert model.fit_diagnostics['response_model_error_bound'] is None


def test_ibu_nonconvergence_is_explicit_in_functions_and_class():
    counts = {'0': 90, '1': 10}
    matrix = np.array([[[.8, .1], [.2, .9]]])
    response = rem.ibu.build_response(counts, matrix)
    with pytest.warns(RuntimeWarning, match='without convergence'):
        result, details = rem.ibu.combine_results(counts, response, max_iter=1, tol=1e-15,
                                                  return_details=True)
    assert sum(result.values()) == pytest.approx(1)
    assert details['termination_reason'] == 'max_iter'
    assert not details['forward_tvd_is_accuracy_certificate']
    with pytest.raises(RuntimeError, match='without convergence'):
        rem.ibu.combine_results(counts, response, max_iter=1, tol=1e-15, on_nonconvergence='raise')
    model = rem.IBUMitigation()
    model.calibrate([0], assignment_matrices=matrix)
    retained = model.mitigate(counts, max_iter=1, tol=1e-15, on_nonconvergence='return')
    assert not retained.metadata['converged']


def duration_target(*, missing_second_ry=False):
    target = Target(num_qubits=2, dt=1e-9)
    both = {(q,): InstructionProperties(duration=20e-9) for q in range(2)}
    target.add_instruction(XGate(), deepcopy(both))
    target.add_instruction(RXGate(Parameter('theta')), deepcopy(both))
    target.add_instruction(RYGate(Parameter('phi')), {(0,): both[(0,)]} if missing_second_ry else deepcopy(both))
    return target


def test_dd_checks_every_physical_qubit_and_never_mutates_durations():
    target = duration_target(missing_second_ry=True)
    original = target.durations()
    with pytest.raises(ValueError, match='qubit 1'):
        _dd_durations(target, original, dd.xy4_sequence(), qubits=[0, 1])
    with pytest.raises(Exception):
        original.get('ry', 1, unit='s')
    durations, records = _dd_durations(target, original, dd.xy4_sequence(), qubits=[0, 1],
                                      allow_duration_estimates=True)
    borrowed = next(r for r in records if r['gate'] == 'ry' and r['qubit'] == 1)
    assert borrowed['source'] == 'estimated_from_x'
    assert not borrowed['target_supported']
    assert durations.get('ry', 1, unit='s') == pytest.approx(20e-9)
    with pytest.raises(Exception):
        original.get('ry', 1, unit='s')
    with pytest.raises(ValueError, match='explicit target'):
        dd.pad_dynamical_decoupling(QuantumCircuit(1))


def test_dd_real_native_schedule_preserves_input_and_reports_provenance():
    from qiskit.circuit import Measure
    target = duration_target()
    target.add_instruction(Measure(), {(q,): InstructionProperties(duration=100e-9) for q in range(2)})
    circuit = QuantumCircuit(2, 2)
    circuit.x([0, 1])
    circuit.barrier()
    for _ in range(10):
        circuit.x(0)
    circuit.barrier()
    circuit.measure([0, 1], [0, 1])
    before = circuit.copy()
    output, details = dd.pad_dynamical_decoupling(circuit, target=target, return_details=True)
    assert circuit == before
    assert not details['uses_estimated_or_unsupported_pulses']
    assert not details['hardware_executability_certified']
    assert details['pulse_gate_count_delta'] > 0
    assert output.metadata['diting_q_dd'] == details
    from qiskit.quantum_info import Operator
    unitary = QuantumCircuit(2)
    unitary.global_phase = output.global_phase
    for item in output.data:
        if item.operation.name not in {'delay', 'barrier', 'measure'}:
            unitary.append(item.operation, [output.find_bit(q).index for q in item.qubits])
    assert Operator(unitary).equiv(Operator(circuit.remove_final_measurements(inplace=False)))


def test_qse_frozen_filter_uses_new_denominator_without_refitting(monkeypatch):
    fitted = qse.fit_filter({'Z': .4}, ['I', 'Z'], {'Z': -1})
    coefficients = fitted['coefficients'].copy()
    with pytest.raises(ValueError):
        fitted['coefficients'][0] = 0

    def forbidden(*args, **kwargs):
        pytest.fail('confirmation must not refit an eigenvector')

    monkeypatch.setattr(np.linalg, 'eigh', forbidden)
    confirmed = qse.evaluate_filter({'Z': -.2}, fitted, {'Z': 1}, return_details=True)
    assert confirmed['expectation'] == pytest.approx(1)
    assert confirmed['denominator'] != pytest.approx(1)
    assert confirmed['independent_confirmation_required']
    assert not confirmed['accuracy_certified']
    np.testing.assert_array_equal(fitted['coefficients'], coefficients)
    with pytest.raises(qse.QSEStabilityError, match='denominator'):
        qse.evaluate_filter({'Z': -1}, fitted, {'Z': 1})


def test_complex_frozen_qse_confirmation_matches_independent_dense_filter():
    from qiskit.quantum_info import Pauli
    rng = np.random.default_rng(19)
    states = []
    for _ in range(2):
        a = rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
        rho = a @ a.conj().T + np.eye(4)
        states.append(rho / np.trace(rho))
    checks = ['II', 'IX', 'YI', 'ZX']
    hamiltonian = {'IX': -.7, 'YZ': .4, 'ZY': -.6, 'XX': .2}
    observable = {'ZI': .8, 'XY': -.3, 'IY': .5}
    fit_data = {p: float(np.trace(states[0] @ Pauli(p).to_matrix()).real)
                for p in qse.measurement_paulis(checks, hamiltonian)}
    confirm_data = {p: float(np.trace(states[1] @ Pauli(p).to_matrix()).real)
                    for p in qse.measurement_paulis(checks, observable)}
    frozen = qse.fit_filter(fit_data, checks, hamiltonian)
    operator = sum(c * Pauli(p).to_matrix() for c, p in zip(frozen['coefficients'], checks))
    o = sum(c * Pauli(p).to_matrix() for p, c in observable.items())
    filtered = operator @ states[1] @ operator.conj().T
    expected = float((np.trace(o @ filtered) / np.trace(filtered)).real)
    result = qse.evaluate_filter(confirm_data, frozen, observable, return_details=True)
    assert result['expectation'] == pytest.approx(expected, abs=1e-12)
    assert result['denominator'] == pytest.approx(np.trace(filtered).real)


def test_tem_standard_error_counts_settings_only_when_design_declared():
    circuit = QuantumCircuit(1)
    mapping = tem.build_mitigation_map(circuit, {})
    labels = ['Z', 'X', 'Z', 'Y']
    data = [{'0': 10000}]*4
    unspecified = tem.combine_results(data, labels, mapping, {'Z': 1}, return_details=True)
    random = tem.combine_results(data, labels, mapping, {'Z': 1}, return_details=True,
                                 measurement_design='random_uniform')
    assert unspecified['standard_error'] is None
    assert random['standard_error'] == pytest.approx(np.std([3., 0., 3., 0.], ddof=1) / 2)
    assert random['independent_statistical_units'] == 4
    assert not random['accuracy_certified']
    with pytest.raises(ValueError, match='every XYZ'):
        tem.combine_results(data, labels, mapping, {'Z': 1}, measurement_design='balanced')


def test_pec_model_provenance_survives_high_level_output():
    circuit = QuantumCircuit(1)
    circuit.x(0)
    rep = pec.represent_operation_with_global_depolarizing_noise(circuit, .05)
    assert rep.source_kind == 'depolarizing_model'
    _, details = pec.execute_with_pec(circuit, lambda c: .5, representations=[rep],
                                     num_samples=2, random_state=7, full_output=True)
    assert details['technique_label'] == 'PEC-model'
    assert details['representation_sources'] == ['depolarizing_model']
    assert not details['accuracy_certified']
