# SPDX-License-Identifier: GPL-3.0-only
"""Independent dense references, physical measurement tests and QSE failure cases."""
import ast
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import Parameter
from qiskit.quantum_info import DensityMatrix, Pauli, Statevector
from scipy.linalg import eigh

import diting_q
from diting_q import qse
from diting_q.techniques import technique_label


def dense_operator(terms):
    return sum(c * Pauli(p).to_matrix() for p, c in terms.items())


def exact_moments(rho, checks, hamiltonian, observable=None):
    return {p: float(np.trace(rho @ Pauli(p).to_matrix()).real)
            for p in qse.measurement_paulis(checks, hamiltonian, observable)}


def test_public_exports_and_legacy_labels():
    assert 'qse' in diting_q.__all__
    assert technique_label('qse') == 'QSE'
    assert 'QSE' not in technique_label('ALL-7')
    for name in qse.__all__:
        assert callable(getattr(qse, name))


@pytest.mark.parametrize('seed', [12, 67, 409])
def test_complex_qse_matches_independent_dense_generalized_eigensystem(seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T + np.eye(4)
    rho /= np.trace(rho)
    checks = ['II', 'IX', 'YI', 'ZX']
    hamiltonian = {'IX': -.7, 'YZ': .4, 'ZY': -.6, 'XX': .2, 'II': .1}
    observable = {'ZI': .8, 'XY': -.3, 'IY': .5}
    moments = exact_moments(rho, checks, hamiltonian, observable)
    before = deepcopy((checks, hamiltonian, observable, moments))
    actual = qse.combine_results(moments, checks, hamiltonian, observable, return_details=True)
    operators = [Pauli(p).to_matrix() for p in checks]
    h, o = dense_operator(hamiltonian), dense_operator(observable)
    s_ref = np.array([[np.trace(rho @ left.conj().T @ right)
                       for right in operators] for left in operators])
    h_ref = np.array([[np.trace(rho @ left.conj().T @ h @ right)
                       for right in operators] for left in operators])
    o_ref = np.array([[np.trace(rho @ left.conj().T @ o @ right)
                       for right in operators] for left in operators])
    values, vectors = eigh(h_ref, s_ref)
    c = vectors[:, 0]
    expected = np.vdot(c, o_ref @ c) / np.vdot(c, s_ref @ c)
    for key, reference in [('overlap_matrix', s_ref), ('hamiltonian_matrix', h_ref),
                           ('observable_matrix', o_ref)]:
        np.testing.assert_allclose(actual[key], reference, atol=2e-14)
    assert np.max(np.abs(s_ref.imag)) > .01  # real-only matrices would lose information
    assert actual['expectation'] == pytest.approx(expected.real, abs=2e-13)
    assert actual['energy'] == pytest.approx(values[0], abs=2e-13)
    assert actual['denominator'] == pytest.approx(1)
    assert actual['energy_gap'] > 0
    # Also check the physical state produced by the returned complex filter.
    f = sum(c * p for c, p in zip(actual['coefficients'], operators))
    filtered = f @ rho @ f.conj().T
    assert actual['expectation'] == pytest.approx((np.trace(o @ filtered) / np.trace(filtered)).real)
    assert actual['retained_rank'] == 4
    assert (checks, hamiltonian, observable, moments) == before


def test_basis_rotations_bit_order_counts_aliases_and_qasm_roundtrip():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.s(0)
    circuit.ry(.61, 1)
    circuit.cx(1, 0)
    circuit.metadata = {'nested': {'original': True}}
    before = circuit.copy()
    checks, h, o = ['II', 'IX', 'IZ'], {'XY': .2, 'ZY': -.8}, {'YX': .4, 'IZ': .5}
    paulis = qse.measurement_paulis(checks, h, o)
    circuits = qse.construct_circuits(circuit, checks, h, o)
    rho = DensityMatrix.from_instruction(circuit)
    results = []
    for p, item in zip(paulis, circuits):
        assert item.metadata['diting_q_qse_pauli'] == p
        assert item.num_qubits == item.num_clbits == 2
        probabilities = Statevector.from_instruction(
            item.remove_final_measurements(inplace=False)).probabilities_dict()
        # Register aliases and hexadecimal keys must preserve Qiskit bit order.
        alias_counts = {hex(int(key, 2)): mass * 1000 for key, mass in probabilities.items()}
        results.append(alias_counts)
        roundtrip = qasm2.loads(qasm2.dumps(item))
        np.testing.assert_allclose(Statevector.from_instruction(
            roundtrip.remove_final_measurements(inplace=False)).probabilities(),
            Statevector.from_instruction(item.remove_final_measurements(inplace=False)).probabilities(), atol=1e-14)
    expected = qse.combine_results(exact_moments(rho.data, checks, h, o), checks, h, o)
    assert qse.combine_results(results, checks, h, o) == pytest.approx(expected, abs=2e-12)
    assert qse.execute_with_qse(circuit, lambda item: Statevector.from_instruction(
        item.remove_final_measurements(inplace=False)).probabilities_dict(), checks, h, o) == pytest.approx(expected)
    circuits[0].metadata['nested']['original'] = False
    assert circuit == before and circuit.metadata == before.metadata


@pytest.mark.parametrize('measured', [False, True])
def test_bit_flip_mixture_can_be_filtered_without_ideal_target_input(measured):
    circuit = QuantumCircuit(1)
    if measured:
        circuit.measure_all()
    originals = circuit.copy()
    checks, h, o = ['I', 'Z'], {'Z': -1}, {'Z': 1}
    circuits = qse.construct_circuits(circuit, checks, h, o)
    assert len(circuits) == 1
    result = qse.combine_results([{'0': 90, '1': 10}], checks, h, o, return_details=True)
    assert result['expectation'] == pytest.approx(1)
    assert result['energy'] == pytest.approx(-1)
    assert result['input_mass'] == [100]
    assert result['retained_rank'] == 2
    assert circuit == originals


def test_identity_only_subspace_is_unmitigated_and_default_observable_is_h():
    assert qse.combine_results({'Z': .8}, ['I'], {'Z': -1}) == pytest.approx(-.8)


def test_wrong_target_sector_can_make_the_original_target_error_worse():
    # The same data with the opposite objective select |1>, demonstrating
    # that an energy optimization is not generic recovery of a circuit output.
    assert qse.combine_results({'Z': .8}, ['I', 'Z'], {'Z': 1}, {'Z': 1}) == pytest.approx(-1)


def test_metric_singularity_and_explicit_rank_truncation():
    pure = qse.combine_results({'Z': 1}, ['I', 'Z'], {'Z': -1}, return_details=True)
    near = qse.combine_results({'Z': 1 - 2e-7}, ['I', 'Z'], {'Z': -1},
                               rcond=1e-5, return_details=True)
    assert pure['retained_rank'] == near['retained_rank'] == 1
    assert pure['discarded_rank'] == near['discarded_rank'] == 1
    assert pure['retained_condition'] == pytest.approx(1)
    assert pure['expectation'] == pytest.approx(-1)
    assert near['metric_eigenvalues'][0] > 0


def test_small_negative_metric_eigenvalue_reported_and_estimate_not_clipped():
    result = qse.combine_results({'Z': 1 + 1e-10}, ['I', 'Z'], {'Z': 1},
                                 return_details=True)
    assert result['discarded_negative_eigenvalues'] == 1
    unfiltered = qse.combine_results({'Z': 1 + 1e-10}, ['I'], {'Z': 1})
    assert unfiltered > 1


def test_indefinite_metric_rejected():
    with pytest.raises(qse.QSEStabilityError, match='indefinite'):
        qse.combine_results({'Z': 1.2}, ['I', 'Z'], {'Z': -1})


def test_analytic_identity_no_measurement_and_degenerate_energy_diagnostics():
    assert qse.measurement_paulis(['I'], {'I': 2}) == []
    assert qse.construct_circuits(QuantumCircuit(1), ['I'], {'I': 2}) == []
    assert qse.combine_results([], ['I'], {'I': 2}) == 2
    assert qse.execute_with_qse(QuantumCircuit(1), lambda _: pytest.fail('No jobs needed'),
                                ['I'], {'I': 2}) == 2
    result = qse.combine_results({'Z': .2}, ['I', 'Z'], {'I': 0}, return_details=True)
    assert result['energy_gap'] == 0


def test_seeded_finite_shot_offline_flow_and_expectation_input_parity():
    rho = np.diag([.7, .3])
    circuits = qse.construct_circuits(QuantumCircuit(1), ['I', 'Z'], {'Z': -1})
    probabilities = DensityMatrix(rho).evolve(
        circuits[0].remove_final_measurements(inplace=False)).probabilities()
    rng = np.random.default_rng(17)
    counts = rng.multinomial(4096, probabilities)
    data = {'0': int(counts[0]), '1': int(counts[1])}
    actual = qse.combine_results([data], ['I', 'Z'], {'Z': -1})
    assert actual == pytest.approx(qse.combine_results(
        {'Z': (counts[0] - counts[1]) / 4096}, ['I', 'Z'], {'Z': -1}))
    assert actual == pytest.approx(-1)


@pytest.mark.parametrize('checks,h,o,error', [
    ([], {'Z': 1}, None, ValueError),
    ('Z', {'Z': 1}, None, TypeError),
    ({'I', 'Z'}, {'Z': 1}, None, TypeError),
    (['I', 'I'], {'Z': 1}, None, ValueError),
    (['I', '-Z'], {'Z': 1}, None, ValueError),
    (['I', 'XX'], {'Z': 1}, None, ValueError),
    ([1], {'Z': 1}, None, TypeError),
    (['I'], {}, None, ValueError),
    (['I'], 'Z', None, TypeError),
    (['I'], {'Z': 1j}, None, TypeError),
    (['I'], {'Z': np.nan}, None, ValueError),
    (['I'], {'Z': True}, None, TypeError),
    (['I'], {'Z': 1}, {'XX': 1}, ValueError),
])
def test_invalid_problem_arguments(checks, h, o, error):
    with pytest.raises(error):
        qse.measurement_paulis(checks, h, o)


@pytest.mark.parametrize('results,error', [
    ([], ValueError), ([{'0': 1}, {'0': 1}], ValueError),
    ({}, ValueError), ({'Z': .8, 'I': 1}, ValueError),
    ({'Z': np.inf}, ValueError), ({'Z': .2j}, TypeError),
    ([{'0': -1}], ValueError), ([{'0': 0}], ValueError),
    ([{'10': 1}], ValueError),
])
def test_invalid_results(results, error):
    with pytest.raises(error):
        qse.combine_results(results, ['I'], {'Z': 1})


@pytest.mark.parametrize('options,error', [
    ({'rcond': 0}, ValueError), ({'rcond': 1}, ValueError),
    ({'rcond': np.nan}, ValueError), ({'rcond': True}, TypeError),
    ({'psd_tolerance': -1}, ValueError), ({'psd_tolerance': 'x'}, TypeError),
])
def test_invalid_solver_options_fail_before_executor(options, error):
    with pytest.raises(error):
        qse.execute_with_qse(QuantumCircuit(1), lambda _: pytest.fail('Called executor'),
                            ['I'], {'Z': 1}, **options)


def test_invalid_executor_and_circuits():
    with pytest.raises(TypeError):
        qse.execute_with_qse(QuantumCircuit(1), None, ['I'], {'Z': 1})
    with pytest.raises(TypeError):
        qse.construct_circuits('circuit', ['I'], {'Z': 1})
    with pytest.raises(ValueError, match='width'):
        qse.construct_circuits(QuantumCircuit(2), ['I'], {'Z': 1})
    circuits = []
    parameterized = QuantumCircuit(1)
    parameterized.ry(Parameter('theta'), 0)
    circuits.append(parameterized)
    reset = QuantumCircuit(1)
    reset.reset(0)
    circuits.append(reset)
    mid = QuantumCircuit(1, 1)
    mid.measure(0, 0)
    mid.x(0)
    circuits.append(mid)
    swapped = QuantumCircuit(2, 2)
    swapped.measure([0, 1], [1, 0])
    circuits.append(swapped)
    for circuit in circuits:
        with pytest.raises(ValueError):
            qse.construct_circuits(circuit, ['I' * circuit.num_qubits],
                                    {'Z' * circuit.num_qubits: 1})


def test_qse_core_has_no_provider_or_execution_imports():
    root = Path(qse.__file__).parent
    forbidden = {'qiskit_aer', 'qiskit_ibm_runtime', 'mitiq', 'cirq', 'requests'}
    for source in root.glob('*.py'):
        tree = ast.parse(source.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not forbidden.intersection(alias.name.split('.')[0] for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                assert (node.module or '').split('.')[0] not in forbidden
                assert not (node.module or '').startswith('diting_q.interfaces')
            if isinstance(node, ast.Attribute):
                assert node.attr not in {'run', 'result', 'submit', 'job_id'}
