# SPDX-License-Identifier: GPL-3.0-only
"""TEM checked against independent Hilbert-space channels and exact IC sums."""
import ast
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import Parameter
from qiskit.quantum_info import DensityMatrix, Operator, Pauli, Statevector

from diting_q import tem
from diting_q.techniques import technique_label


def all_bases(n):
    return [''.join(p) for p in product('XYZ', repeat=n)]


def readout(rho, basis):
    rotation = QuantumCircuit(rho.num_qubits)
    for i, axis in enumerate(reversed(basis)):
        if axis == 'X':
            rotation.h(i)
        elif axis == 'Y':
            rotation.sdg(i)
            rotation.h(i)
    return rho.evolve(rotation).probabilities_dict()


def noisy_density(circuit, models):
    rho = DensityMatrix.from_label('0' * circuit.num_qubits)
    for index, item in enumerate(circuit.data):
        if item.operation.name in ('barrier', 'measure'):
            continue
        qargs = [circuit.find_bit(q).index for q in item.qubits]
        rho = rho.evolve(item.operation, qargs=qargs)
        if index in models:
            for p, rate in zip(models[index].paulis, models[index].rates):
                probability = (1 - np.exp(-2*rate)) / 2
                changed = rho.evolve(Pauli(p), qargs=qargs)
                rho = DensityMatrix((1-probability)*rho.data + probability*changed.data)
    return rho


def dense_mpo(model):
    # Global contraction appears only in this small-system test reference.
    cores = model['cores']
    combined = cores[0][0]
    for core in cores[1:]:
        combined = np.tensordot(combined, core, axes=(-1, 0))
    combined = combined[..., 0]
    n = model['num_qubits']
    return combined.transpose(*range(0, 2*n, 2), *range(1, 2*n, 2)).reshape(4**n, 4**n)


def dense_channel_map(circuit, models):
    # Independent Hilbert-space evolution of basis operators, then a full
    # noisy-channel inverse; no TEM Pauli-transfer or MPO helper is reused.
    n = circuit.num_qubits
    basis = [Pauli(''.join(reversed(p))).to_matrix() for p in product('IXYZ', repeat=n)]
    noisy_columns, ideal_columns = [], []
    for initial in basis:
        noisy, ideal = initial.copy(), initial.copy()
        for index, item in enumerate(circuit.data):
            if item.operation.name in ('barrier', 'measure'):
                continue
            qargs = [circuit.find_bit(q).index for q in item.qubits]
            gate = QuantumCircuit(n)
            gate.append(item.operation, qargs)
            u = Operator(gate).data
            noisy, ideal = u @ noisy @ u.conj().T, u @ ideal @ u.conj().T
            if index in models:
                for p, rate in zip(models[index].paulis, models[index].rates):
                    pauli = QuantumCircuit(n)
                    for axis, q in zip(reversed(p), qargs):
                        if axis != 'I':
                            getattr(pauli, axis.lower())(q)
                    v = Operator(pauli).data
                    prob = (1-np.exp(-2*rate)) / 2
                    noisy = (1-prob)*noisy + prob*v @ noisy @ v.conj().T
        noisy_columns.append([np.trace(p @ noisy).real / 2**n for p in basis])
        ideal_columns.append([np.trace(p @ ideal).real / 2**n for p in basis])
    channel = np.array(noisy_columns).T
    target = np.array(ideal_columns).T
    return np.linalg.solve(channel.T, target.T).T


def problem(n=2):
    circuit = QuantumCircuit(n)
    circuit.ry(.57, 0)
    circuit.h(n-1)
    circuit.cx(n-1, 0)
    circuit.rz(.33, 0)  # later ideal gates must still propagate earlier errors
    circuit.cx(0, n-1)
    circuit.rx(-.48, n-1)
    models = {0: tem.PauliLindbladNoise(('X', 'Z'), (.03, .02)),
              2: tem.PauliLindbladNoise(('XY', 'IZ'), (.045, .017)),
              4: tem.PauliLindbladNoise(('ZX',), (.04,))}
    return circuit, models


def test_public_api_and_labels():
    assert technique_label('tem') == 'TEM'
    assert 'TEM' not in technique_label('ALL-7')
    for name in tem.__all__:
        assert callable(getattr(tem, name))


@pytest.mark.parametrize('n', [2, 3])
def test_mpo_equals_exact_full_channel_inverse_with_reversed_and_nonadjacent_gates(n):
    circuit, models = problem(n)
    before = circuit.copy()
    model = tem.build_mitigation_map(circuit, models, max_bond_dimension=64, svd_cutoff=1e-13)
    np.testing.assert_allclose(dense_mpo(model), dense_channel_map(circuit, models), atol=3e-12)
    assert circuit == before
    assert model['diagnostics']['modeled_instruction_indices'] == [0, 2, 4]
    assert max(model['diagnostics']['bond_dimensions']) <= 64
    assert not model['cores'][0].flags.writeable


@pytest.mark.parametrize('n', [2, 3])
def test_full_ic_average_recovers_several_observables_from_matching_noisy_state(n):
    circuit, models = problem(n)
    noisy = noisy_density(circuit, models)
    ideal = Statevector.from_instruction(circuit)
    model = tem.build_mitigation_map(circuit, models, max_bond_dimension=64, svd_cutoff=1e-13)
    bases = all_bases(n)
    results = [readout(noisy, label) for label in bases]
    for p in ('Z' * n, 'Y' + 'I'*(n-1), 'I'*(n-1) + 'X', 'I' * n):
        details = tem.combine_results(results, bases, model, {p: 1}, return_details=True)
        assert details['expectation'] == pytest.approx(ideal.expectation_value(Pauli(p)).real, abs=3e-12)
        assert details['unmitigated_expectation'] == pytest.approx(noisy.expectation_value(Pauli(p)).real, abs=2e-13)
        assert details['standard_error'] is None


def test_diagonal_tem_groups_terms_and_matches_balanced_ic_without_target_leakage():
    circuit = QuantumCircuit(3)
    circuit.h(2)
    circuit.cx(2, 0)
    circuit.s(2)
    models = {1: tem.PauliLindbladNoise(('IZ', 'IX', 'ZI'), (.07, .13, .02))}
    observable = {'YIX': 1., 'ZIZ': .3, 'IZI': .5, 'III': .1}
    model = tem.build_mitigation_map(circuit, models)
    bases = tem.pauli_measurement_bases(model, observable)
    assert bases == ['YZX', 'ZZZ']
    rho = noisy_density(circuit, models)
    full = all_bases(3)
    reference = tem.combine_results([readout(rho, b) for b in full], full, model, observable,
                                    measurement_design='balanced', return_details=True)
    actual = tem.execute_with_tem(circuit, lambda c: readout(rho, c.metadata['diting_q_tem']['basis']),
                                  models, observable, measurement_design='pauli_diagonal',
                                  return_details=True)
    assert actual['expectation'] == pytest.approx(reference['expectation'], abs=1e-12)
    assert actual['unmitigated_expectation'] == pytest.approx(reference['unmitigated_expectation'], abs=1e-12)
    assert actual['unmitigated_expectation'] != pytest.approx(actual['expectation'])
    assert actual['num_measurement_circuits'] == 2
    with pytest.raises(ValueError, match='cover'):
        tem.execute_with_tem(circuit, lambda c: pytest.fail('Called executor'), models, observable,
                             measurement_design='pauli_diagonal', measurement_bases=['ZZZ'])


def test_diagonal_tem_refuses_offdiagonal_transfer_before_acquisition():
    circuit = QuantumCircuit(1)
    circuit.id(0)
    circuit.ry(.3, 0)
    with pytest.raises(ValueError, match='omit significant transfer'):
        tem.execute_with_tem(circuit, lambda c: pytest.fail('Called executor'),
                             {0: tem.PauliLindbladNoise(('Z',), (.2,))}, {'Z': 1.},
                             measurement_design='pauli_diagonal')


def test_single_qubit_bit_flip_and_model_mismatch_counterexample():
    circuit = QuantumCircuit(1)
    circuit.id(0)
    rate = .15
    rho = noisy_density(circuit, {0: tem.PauliLindbladNoise(('X',), (rate,))})
    bases = all_bases(1)
    data = [readout(rho, p) for p in bases]
    correct = tem.build_mitigation_map(circuit, {0: tem.PauliLindbladNoise(('X',), (rate,))})
    wrong = tem.build_mitigation_map(circuit, {0: tem.PauliLindbladNoise(('X',), (.5,))})
    actual = tem.combine_results(data, bases, correct, {'Z': 1}, return_details=True)
    assert actual['expectation'] == pytest.approx(1)
    assert actual['unmitigated_expectation'] == pytest.approx(np.exp(-2*rate))
    bad = tem.combine_results(data, bases, wrong, {'Z': 1})
    assert bad > 1
    assert abs(bad-1) > abs(actual['unmitigated_expectation']-1)


def test_noiseless_identity_and_zero_rate_remain_identity_at_bond_one():
    circuit, _ = problem(3)
    for models in ({}, {2: tem.PauliLindbladNoise(('XY',), (0,))}):
        model = tem.build_mitigation_map(circuit, models, max_bond_dimension=1)
        np.testing.assert_allclose(dense_mpo(model), np.eye(64), atol=1e-13)


def test_bond_cutoff_exposes_real_approximation_error():
    circuit, models = problem(2)
    approximate = tem.build_mitigation_map(circuit, models, max_bond_dimension=1)
    exact = dense_channel_map(circuit, models)
    assert np.linalg.norm(dense_mpo(approximate) - exact) > .01
    assert approximate['diagnostics']['bond_dimensions'] == [1]
    assert any(r['discarded_frobenius'] > .001
               for r in approximate['diagnostics']['compression_records'])


@pytest.mark.parametrize('n,bond', [(2, 1), (3, 1), (3, 2)])
def test_propagated_compression_bound_covers_independent_dense_error(n, bond):
    circuit, models = problem(n)
    approximate = tem.build_mitigation_map(circuit, models, max_bond_dimension=bond)
    actual_error = np.linalg.norm(dense_mpo(approximate) - dense_channel_map(circuit, models))
    diagnostics = approximate['diagnostics']
    bound = diagnostics['compression_frobenius_error_bound_exact_arithmetic']
    assert actual_error <= bound + 1e-11
    assert diagnostics['channel_model_error_bound'] is None
    assert diagnostics['floating_point_error_bound'] is None
    assert not diagnostics['accuracy_certified']


def test_construct_execute_combine_qasm_and_input_immutability():
    circuit, models = problem(2)
    circuit.metadata = {'nested': {'value': True}}
    circuit.measure_all()
    before = circuit.copy()
    bases = all_bases(2)
    circuits = tem.construct_circuits(circuit, measurement_bases=bases)
    noisy = noisy_density(circuit, models)

    def executor(item):
        basis = item.metadata['diting_q_tem']['basis']
        return readout(noisy, basis)

    for label, item in zip(bases, circuits):
        assert item.num_qubits == item.num_clbits == 2
        assert item.metadata['diting_q_tem']['basis'] == label
        after = qasm2.loads(qasm2.dumps(item))
        np.testing.assert_allclose(Statevector.from_instruction(
            after.remove_final_measurements(inplace=False)).probabilities(),
            Statevector.from_instruction(item.remove_final_measurements(inplace=False)).probabilities(), atol=1e-13)
    model = tem.build_mitigation_map(circuit, models)
    data = [executor(item) for item in circuits]
    data = [{hex(int(key, 2)): value * (i+1)*1000 for key, value in row.items()}
            for i, row in enumerate(data)]
    snapshot = deepcopy(data)
    expected = tem.combine_results(data, bases, model, {'XY': .4, 'ZZ': -.6})
    actual = tem.execute_with_tem(circuit, executor, models, {'XY': .4, 'ZZ': -.6}, measurement_bases=bases)
    assert actual == pytest.approx(expected, abs=2e-13)
    assert data == snapshot and circuit == before
    circuits[0].metadata['nested']['value'] = False
    assert circuit.metadata['nested']['value'] is True


def test_constructed_rotation_probabilities_match_independent_measurement():
    circuit, _ = problem(2)
    rho = DensityMatrix.from_instruction(circuit)
    for item in tem.construct_circuits(circuit, measurement_bases=all_bases(2)):
        actual = Statevector.from_instruction(item.remove_final_measurements(inplace=False)).probabilities_dict()
        expected = readout(rho, item.metadata['diting_q_tem']['basis'])
        for key in set(actual) | set(expected):
            assert actual.get(key, 0) == pytest.approx(expected.get(key, 0), abs=2e-14)


def test_seeded_random_measurements_and_finite_shot_flow():
    circuit = QuantumCircuit(1)
    circuit.ry(.4, 0)
    first = tem.construct_circuits(circuit, num_samples=400, random_state=901)
    second = tem.construct_circuits(circuit, num_samples=400, random_state=901)
    assert first == second
    bases = [item.metadata['diting_q_tem']['basis'] for item in first]
    assert set(bases) == set('XYZ')
    rng = np.random.default_rng(64)
    rho = DensityMatrix.from_instruction(circuit)
    counts = []
    for basis in bases:
        probs = readout(rho, basis)
        keys = list(probs)
        values = rng.multinomial(64, list(probs.values()))
        counts.append(dict(zip(keys, map(int, values))))
    result = tem.combine_results(counts, bases, tem.build_mitigation_map(circuit, {}), {'Z': 1},
                                 return_details=True)
    assert result['expectation'] == pytest.approx(np.cos(.4), abs=.2)
    assert result['num_measurement_circuits'] == 400
    assert result['input_mass'] == [64] * 400


@pytest.mark.parametrize('options,error', [
    ({'max_bond_dimension': 0}, ValueError), ({'svd_cutoff': -1}, ValueError),
    ({'svd_cutoff': 1}, ValueError), ({'svd_cutoff': True}, TypeError),
    ({'max_inverse_gain': .9}, ValueError), ({'max_inverse_gain': np.inf}, ValueError),
    ({'max_intermediate_elements': 1}, tem.TEMResourceError),
])
def test_invalid_map_options(options, error):
    circuit, models = problem(2)
    with pytest.raises(error):
        tem.build_mitigation_map(circuit, models, **options)


def test_two_site_budget_and_inverse_gain_fail_early():
    circuit, models = problem(2)
    with pytest.raises(tem.TEMResourceError):
        tem.build_mitigation_map(circuit, models, max_intermediate_elements=64)
    with pytest.raises(tem.TEMStabilityError, match='gain'):
        tem.build_mitigation_map(circuit, {0: tem.PauliLindbladNoise(('X',), (1000,))})


@pytest.mark.parametrize('models,error', [
    (None, TypeError), ({99: tem.PauliLindbladNoise(('X',), (.1,))}, ValueError),
    ({True: tem.PauliLindbladNoise(('X',), (.1,))}, ValueError),
    ({0: 'model'}, TypeError), ({0: tem.PauliLindbladNoise(('XX',), (.1,))}, ValueError),
])
def test_invalid_models(models, error):
    circuit = QuantumCircuit(1)
    circuit.id(0)
    with pytest.raises(error):
        tem.build_mitigation_map(circuit, models)


def test_barrier_original_indices_and_rejected_gate_models():
    circuit = QuantumCircuit(1)
    circuit.h(0)
    circuit.barrier()
    circuit.x(0)
    noise = tem.PauliLindbladNoise(('Z',), (.1,))
    valid = tem.build_mitigation_map(circuit, {2: noise})
    assert valid['diagnostics']['modeled_instruction_indices'] == [2]
    with pytest.raises(ValueError):
        tem.build_mitigation_map(circuit, {1: noise})
    circuit.measure_all()
    with pytest.raises(ValueError):
        tem.build_mitigation_map(circuit, {len(circuit.data)-1: noise})


@pytest.mark.parametrize('options', [
    {'num_samples': 0}, {'measurement_bases': []}, {'measurement_bases': ['I']},
    {'measurement_bases': ['XX']}, {'measurement_bases': ['Z'], 'random_state': 1},
    {'measurement_bases': ['Z'], 'num_samples': 3},
])
def test_invalid_measurement_plans(options):
    with pytest.raises(ValueError):
        tem.construct_circuits(QuantumCircuit(1), **options)


def test_bad_results_maps_observables_and_executor_are_rejected():
    circuit = QuantumCircuit(1)
    model = tem.build_mitigation_map(circuit, {})
    for data in ([], [{'0': -1}], [{'0': 0}], [{'10': 1}]):
        with pytest.raises(ValueError):
            tem.combine_results(data, ['Z'], model, {'Z': 1})
    with pytest.raises(TypeError):
        tem.combine_results({'0': 1}, ['Z'], model, {'Z': 1})
    for observable, error in (({}, ValueError), ({'XX': 1}, ValueError),
                               ({'Z': 1j}, TypeError), ({'Z': np.nan}, ValueError)):
        with pytest.raises(error):
            tem.execute_with_tem(circuit, lambda _: pytest.fail('Called executor'), {}, observable)
    with pytest.raises(TypeError):
        tem.execute_with_tem(circuit, None, {}, {'Z': 1})
    broken = {'num_qubits': 1, 'cores': [np.zeros((1, 4, 4, 2))]}
    with pytest.raises(ValueError):
        tem.combine_results([{'0': 1}], ['Z'], broken, {'Z': 1})


def test_dynamic_unbound_and_larger_gates_rejected_without_mutation():
    circuits = []
    unbound = QuantumCircuit(1)
    unbound.ry(Parameter('theta'), 0)
    circuits.append(unbound)
    reset = QuantumCircuit(1)
    reset.reset(0)
    circuits.append(reset)
    toffoli = QuantumCircuit(3)
    toffoli.ccx(0, 1, 2)
    circuits.append(toffoli)
    mid = QuantumCircuit(1, 1)
    mid.measure(0, 0)
    mid.x(0)
    circuits.append(mid)
    for circuit in circuits:
        before = circuit.copy()
        with pytest.raises(ValueError):
            tem.build_mitigation_map(circuit, {})
        assert circuit == before


def test_core_has_no_provider_or_dense_global_inverse():
    for source in Path(tem.__file__).parent.glob('*.py'):
        tree = ast.parse(source.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith(('qiskit_aer', 'diting_q.interfaces', 'qiskit_ibm'))
            if isinstance(node, ast.Attribute):
                assert node.attr not in {'run', 'result', 'submit', 'inv', 'pinv'}
