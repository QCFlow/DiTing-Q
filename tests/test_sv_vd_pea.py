# SPDX-License-Identifier: GPL-3.0-only
"""Independent matrix references, acquisition contracts and failure cases."""
from __future__ import annotations

import ast
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import Parameter
from qiskit.quantum_info import DensityMatrix, Operator, Pauli, Statevector
from scipy.linalg import expm

from diting_q import pea, sv, vd
from diting_q.metrics import hellinger_fidelity
from diting_q.techniques import technique_label


def probabilities(circuit):
    return Statevector(circuit.remove_final_measurements(inplace=False)).probabilities_dict()


def vd_measurements(rho):
    n = int(np.log2(len(rho)))
    measurement = vd.construct_circuits(QuantumCircuit(n))[0]
    return DensityMatrix(np.kron(rho, rho)).evolve(
        measurement.remove_final_measurements(inplace=False)).probabilities_dict()


def test_public_imports_and_labels_preserve_legacy_membership():
    assert technique_label('sv+vd+pea') == 'SV+VD+PEA'
    assert technique_label('ALL-7') == 'REM+ZNE+PT+DD+PEC-model+CDR+ML'


def test_new_core_has_no_optional_platform_or_job_lifecycle():
    import diting_q
    package = Path(diting_q.__file__).parent
    for folder in ('sv', 'vd', 'pea'):
        for path in (package / folder).glob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(n.name.split('.')[0] not in {'mitiq', 'cirq', 'pytket', 'qiskit_aer', 'qiskit_ibm_runtime'}
                               for n in node.names)
                if isinstance(node, ast.ImportFrom):
                    assert (node.module or '').split('.')[0] not in {'mitiq', 'cirq', 'pytket', 'qiskit_aer', 'qiskit_ibm_runtime'}
                    assert not (node.module or '').startswith('diting_q.interfaces')
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in {'run', 'result', 'submit_job', 'block_for_results'}


def test_sv_detectable_noise_improves_known_sector_distribution():
    raw = {'00': .1, '01': .36, '10': .54}
    reference = {'01': .4, '10': .6}
    details = sv.combine_results([raw], symmetries=['ZZ'], sectors=[-1], return_details=True)
    assert details['probabilities'] == pytest.approx(reference)
    assert details['acceptance_rate'] == pytest.approx(.9)
    assert hellinger_fidelity(reference, details['probabilities']) > hellinger_fidelity(reference, raw)
    assert sv.combine_results([raw], hamming_weight=1) == pytest.approx(reference)


def test_sv_preserves_float_mass_aliases_and_classical_bit_order():
    details = sv.combine_results([{'0 1': .2, '0x1': .3, '11': .5}],
                                 symmetries=['IZ'], sectors=[-1], num_qubits=2,
                                 return_details=True)
    assert details['acceptance_rate'] == 1
    assert details['probabilities'] == {'01': .5, '11': .5}
    assert sv.combine_results([{'01': .5, '11': .5}], symmetries=['ZI']) == {'01': 1.0}


@pytest.mark.parametrize('options', [
    {}, {'symmetries': ['XX', 'ZI']}, {'symmetries': ['Z']},
    {'symmetries': 'ZZ'}, {'symmetries': ['ZZ'], 'sectors': []},
    {'symmetries': ['ZZ'], 'sectors': [True]},
    {'symmetries': ['II'], 'sectors': [-1]},
    {'symmetries': ['ZZ', 'ZZ'], 'sectors': [1, -1]},
    {'hamming_weight': 3}, {'hamming_weight': True},
])
def test_sv_bad_conditions_fail_without_execution(options):
    calls = []
    with pytest.raises((ValueError, TypeError)):
        sv.execute_with_sv(QuantumCircuit(2), lambda c: calls.append(c), **options)
    assert not calls


def test_sv_zero_acceptance_and_result_shape_are_errors():
    with pytest.raises(sv.NoAcceptedResultsError):
        sv.combine_results([{'00': 100}], hamming_weight=1)
    for results in ([], [{'0': 1}, {'0': 1}]):
        with pytest.raises(ValueError):
            sv.combine_results(results, hamming_weight=0)
    with pytest.raises(TypeError):
        sv.combine_results({'0': 1}, hamming_weight=0)
    with pytest.raises(ValueError):
        sv.combine_results([{'0': -1, '1': 2}], hamming_weight=0)


def test_sv_construct_execute_qasm_and_input_immutability():
    circuit = QuantumCircuit(2)
    circuit.x(0)
    circuit.ry(.4, 1)
    circuit.global_phase = .3
    circuit.measure_all()
    original = circuit.copy()
    circuits = sv.construct_circuits(circuit)
    assert circuit == original
    restored = qasm2.loads(qasm2.dumps(circuits[0]))
    assert probabilities(restored) == pytest.approx(probabilities(circuits[0]))
    offline = sv.combine_results([probabilities(circuits[0])], hamming_weight=1)
    assert sv.execute_with_sv(circuit, probabilities, hamming_weight=1) == offline


@pytest.mark.parametrize('n', [1, 2, 3])
def test_vd_matches_density_matrix_square_for_complex_entangled_mixed_states(n):
    rng = np.random.default_rng(83 + n)
    amplitude = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    rho = amplitude @ amplitude.conj().T
    rho /= np.trace(rho)
    squared = rho @ rho
    purity = np.trace(squared).real
    details = vd.combine_results([vd_measurements(rho)], num_qubits=n, return_details=True)
    assert details['denominator'] == pytest.approx(purity, abs=2e-14)
    for i in range(n):
        observable = Pauli('I' * (n - 1 - i) + 'Z' + 'I' * i).to_matrix()
        expected = np.trace(observable @ squared).real / purity
        assert details['expectations'][f'Z{i}'] == pytest.approx(expected, abs=2e-14)


def test_vd_reduces_stochastic_error_but_not_pure_coherent_error():
    rho = np.diag([.9, .1]).astype(complex)
    corrected = vd.combine_results([vd_measurements(rho)], num_qubits=1)['Z0']
    assert corrected == pytest.approx((.9**2 - .1**2) / (.9**2 + .1**2))
    assert abs(1 - corrected) < abs(1 - .8)
    pure = np.array([np.cos(.3), np.sin(.3)])
    coherent_rho = np.outer(pure, pure)
    assert vd.combine_results([vd_measurements(coherent_rho)])['Z0'] == pytest.approx(np.cos(.6))


def test_vd_native_diagonalizer_matches_upstream_matrix_with_explicit_axis_order():
    a, b = 0, 1
    gate = QuantumCircuit(2)
    gate.cx(a, b)
    gate.ch(b, a)
    gate.cx(a, b)
    # In Qiskit matrix order |b a>, the off-diagonal block differs from
    # Mitiq's |a b> matrix. Explicit bit swap is required for comparison.
    swap_indices = [0, 2, 1, 3]
    actual = Operator(gate).data[np.ix_(swap_indices, swap_indices)]
    root = 1 / np.sqrt(2)
    expected = np.array([[1, 0, 0, 0], [0, root, root, 0],
                         [0, root, -root, 0], [0, 0, 0, 1]])
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_vd_qasm_global_phase_pure_limit_and_executor_equivalence():
    circuit = QuantumCircuit(2)
    circuit.ry(.7, 0)
    circuit.rx(.4, 1)
    circuit.cx(0, 1)
    circuit.global_phase = .35
    original = circuit.copy()
    measurement = vd.construct_circuits(circuit)[0]
    restored = qasm2.loads(qasm2.dumps(measurement))
    assert circuit == original
    assert probabilities(restored) == pytest.approx(probabilities(measurement))
    offline = vd.combine_results([probabilities(measurement)], num_qubits=2)
    assert vd.execute_with_vd(circuit, probabilities) == offline
    state = Statevector(circuit)
    assert offline['Z0'] == pytest.approx(state.expectation_value(Pauli('IZ')).real)
    assert offline['Z1'] == pytest.approx(state.expectation_value(Pauli('ZI')).real)


def test_vd_denominator_guard_and_unclipped_output():
    # For a single pair, q0=1,q1=0 has negative swap eigenvalue.
    for counts in ({'00': 1, '01': 1}, {'01': 1}):
        with pytest.raises(vd.UnstableNormalizationError):
            vd.combine_results([counts], num_qubits=1)
    assert vd.combine_results([{'00': 6, '01': 4}], num_qubits=1)['Z0'] == pytest.approx(3)
    with pytest.raises(vd.UnstableNormalizationError):
        vd.combine_results([{'00': .51, '01': .49}], min_denominator=.03)
    for threshold in (0, -1, 1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError):
            vd.execute_with_vd(QuantumCircuit(1), lambda c: pytest.fail('must not run'),
                               min_denominator=threshold)
    with pytest.raises(ValueError):
        vd.combine_results([{'0': 1}])
    with pytest.raises(ValueError):
        vd.combine_results([{'000': 1}], num_qubits=1)
    with pytest.raises(ValueError):
        vd.combine_results([])


def bad_preparations():
    reset = QuantumCircuit(1)
    reset.reset(0)
    delay = QuantumCircuit(1)
    delay.delay(10, 0)
    middle = QuantumCircuit(1, 1)
    middle.measure(0, 0)
    middle.x(0)
    swapped = QuantumCircuit(2, 2)
    swapped.measure(0, 1)
    swapped.measure(1, 0)
    partial = QuantumCircuit(2, 1)
    partial.measure(0, 0)
    parameter = QuantumCircuit(1)
    parameter.rx(Parameter('a'), 0)
    return [reset, delay, middle, swapped, partial, parameter, QuantumCircuit()]


@pytest.mark.parametrize('circuit', bad_preparations())
def test_unsupported_preparations_rejected_before_acquisition(circuit):
    for construct in (sv.construct_circuits, vd.construct_circuits):
        with pytest.raises(ValueError):
            construct(circuit)
    with pytest.raises(ValueError):
        pea.construct_circuits(circuit, {0: pea.PauliLindbladNoise(('X',), (.1,))})


@pytest.mark.parametrize('labels,rates', [
    ((), ()), (('I',), (.1,)), (('A',), (.1,)),
    (('X', 'X'), (.1, .2)), (('X', 'ZZ'), (.1, .2)),
    (('X',), ()), (('X',), (-.1,)), (('X',), (float('nan'),)),
    (('X',), (float('inf'),)), (('X',), (True,)),
])
def test_pea_model_validation(labels, rates):
    with pytest.raises(ValueError):
        pea.PauliLindbladNoise(labels, rates)


@pytest.mark.parametrize('labels,rates', [
    (('X', 'Y', 'Z'), (.13, .05, .19)),
    (('XI', 'ZZ', 'YX'), (.11, .08, .03)),
])
@pytest.mark.parametrize('scale', [1, 1.7, 3])
def test_pea_exact_random_pauli_ensemble_equals_dense_lindblad_semigroup(labels, rates, scale):
    model = pea.PauliLindbladNoise(labels, rates)
    matrices = [Pauli(p).to_matrix() for p in labels]
    dimension = len(matrices[0])
    identity = np.eye(dimension**2)
    generator = sum(rate * (np.kron(p.conj(), p) - identity)
                    for rate, p in zip(rates, matrices))
    extra = np.zeros_like(generator)
    probabilities_ = model.insertion_probabilities(scale)
    for mask in product((0, 1), repeat=len(labels)):
        probability = np.prod([p if flag else 1-p for flag, p in zip(mask, probabilities_)])
        unitary = np.eye(dimension, dtype=complex)
        for flag, matrix in zip(mask, matrices):
            if flag:
                unitary = matrix @ unitary
        extra += probability * np.kron(unitary.conj(), unitary)
    np.testing.assert_allclose(extra @ expm(generator), expm(scale * generator), atol=2e-14)


def test_pea_sampling_bit_order_and_qasm_are_reproducible():
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    circuit.metadata = {'user': {'value': 7}}
    original = circuit.copy()
    model = pea.PauliLindbladNoise(('XI',), (100.,))
    first = pea.construct_circuits(circuit, {0: model}, scale_factors=[1, 2],
                                   num_samples=64, random_state=13)
    second = pea.construct_circuits(circuit, {0: model}, scale_factors=[1, 2],
                                    num_samples=64, random_state=np.random.default_rng(13))
    assert first == second
    assert circuit == original
    assert len(first) == 128
    assert all(len(c.data) == 1 for c in first[:64])
    amplified = [c for c in first[64:] if len(c.data) == 2]
    assert amplified
    assert all(c.find_bit(c.data[-1].qubits[0]).index == 1 for c in amplified)
    for variant in (first[0], amplified[0]):
        assert Operator(qasm2.loads(qasm2.dumps(variant))).equiv(Operator(variant))
    assert first[64].metadata['diting_q_pea']['scale_factor'] == 2
    first[0].metadata['user']['value'] = 9
    assert circuit.metadata['user']['value'] == 7
    assert first[1].metadata['user']['value'] == 7


def test_pea_injected_gate_frequencies_follow_model():
    circuit = QuantumCircuit(1)
    circuit.id(0)
    model = pea.PauliLindbladNoise(('X',), (.3,))
    variants = pea.construct_circuits(circuit, {0: model}, scale_factors=[2],
                                     num_samples=4096, random_state=19)
    observed = sum(len(c.data) == 2 for c in variants) / len(variants)
    expected = (1 - np.exp(-.6)) / 2
    assert abs(observed - expected) < .025


def test_pea_offline_and_executor_equivalence_and_matching_model_gain():
    circuit = QuantumCircuit(1)
    circuit.x(0)
    circuit.measure_all()
    model = pea.PauliLindbladNoise(('X',), (.1,))
    # Exact local native X-error channel after the original X gate. Sampled
    # extra X gates are ideal. This tests the actual generated circuits.
    def executor(variant):
        ideal_z = Statevector(variant.remove_final_measurements(inplace=False)).expectation_value(Pauli('Z')).real
        return float(np.exp(-.2) * ideal_z)
    options = dict(scale_factors=[1, 2, 3], num_samples=4096, random_state=3407)
    circuits = pea.construct_circuits(circuit, {0: model}, **options)
    values = [executor(c) for c in circuits]
    offline = pea.combine_results(options['scale_factors'], values, num_samples=options['num_samples'])
    # Avoid repeating expensive statevector executions for wrapper equivalence:
    # require that every wrapper circuit equals the corresponding offline one.
    iterator = iter(zip(circuits, values))
    def recorded_executor(c):
        expected, value = next(iterator)
        assert c == expected
        return value
    wrapped = pea.execute_with_pea(circuit, recorded_executor, {0: model}, **options)
    assert wrapped == offline
    assert abs(wrapped - (-1)) < abs(-np.exp(-.2) - (-1))


def test_pea_preflight_and_result_validation():
    circuit = QuantumCircuit(1)
    circuit.x(0)
    model = pea.PauliLindbladNoise(('X',), (.1,))
    for models in ({}, {1: model}, {True: model}, {0: 'bad'},
                   {0: pea.PauliLindbladNoise(('XX',), (.1,))}):
        with pytest.raises((ValueError, TypeError)):
            pea.execute_with_pea(circuit, lambda c: pytest.fail('must not execute'), models)
    for scales_ in ([1], [1, 1], [0, 2], [1, float('inf')]):
        with pytest.raises(ValueError):
            pea.execute_with_pea(circuit, lambda c: pytest.fail('must not execute'),
                                 {0: model}, scale_factors=scales_)
    with pytest.raises(ValueError):
        pea.combine_results([1, 2], [1], num_samples=2)
    with pytest.raises(ValueError):
        pea.combine_results([1, 2], [float('nan'), 1], num_samples=1)
    assert pea.combine_results([1, 2], [1.2, 1.1], num_samples=1) == pytest.approx(1.3)
