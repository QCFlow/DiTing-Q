# SPDX-License-Identifier: GPL-3.0-only
"""Measurement circuits checked against independent mixed-state algebra."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Pauli

from diting_q import sv, vd
from diting_q.workflow import prepare


def mixed_state(n):
    rng = np.random.default_rng(67+n)
    a = rng.normal(size=(2**n, 2**n)) + 1j*rng.normal(size=(2**n, 2**n))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def exact_mixed_counts(circuit, rho, copies=1):
    n = int(np.log2(len(rho)))
    data = rho if copies == 1 else np.kron(rho, rho)
    ancillas = circuit.num_qubits - copies*n
    zeros = np.zeros((2**ancillas, 2**ancillas), complex)
    zeros[0, 0] = 1
    # Test preparations are empty: inject independent rho copies before the
    # generated verification/VD gates, including the actual Y and SWAP gates.
    bare = circuit.remove_final_measurements(inplace=False)
    return DensityMatrix(np.kron(zeros, data)).evolve(bare).probabilities_dict()


@pytest.mark.parametrize('label', ['I', 'X', 'Y', 'Z', 'II', 'XX', 'XY', 'YZ', 'ZX', 'IZ', 'ZZ'])
def test_vd_pauli_measurements_match_mixed_density_square(label):
    n = len(label)
    rho = mixed_state(n)
    jobs = vd.construct_circuits(QuantumCircuit(n), observable=label)
    records = [exact_mixed_counts(c, rho, copies=2) for c in jobs]
    expected = np.trace(Pauli(label).to_matrix() @ rho @ rho).real / np.trace(rho @ rho).real
    details = vd.combine_results(records, observable=label, return_details=True)
    assert details['expectation'] == pytest.approx(expected, abs=1e-12)
    assert details['denominator'] == pytest.approx(np.trace(rho @ rho).real)
    plan = prepare(QuantumCircuit(n), 'VD', observable=label)
    assert plan.run(lambda c: exact_mixed_counts(c, rho, copies=2)).value == pytest.approx(expected)
    assert plan.resources['peak_qubits'] == (2*n if set(label) <= set('IZ') and label.count('Z') == 1 else 2*n+1)


@pytest.mark.parametrize('symmetries,sectors', [(['XX'], [1]), (['YY'], [-1]),
    (['XX', 'ZZ'], [1, 1]), (['YY', 'ZZ'], [-1, 1]), (['XI', 'IX'], [-1, 1])])
@pytest.mark.parametrize('observable', ['II', 'IX', 'IY', 'IZ', 'XX', 'XY', 'YX', 'YY', 'ZZ'])
def test_sv_syndromes_match_projected_mixed_state(symmetries, sectors, observable):
    rho = mixed_state(2)
    projector = np.eye(4, dtype=complex)
    for s, sector in zip(symmetries, sectors):
        projector = projector @ (np.eye(4)+sector*Pauli(s).to_matrix()) / 2
    accepted = projector @ rho @ projector
    probability = np.trace(accepted).real
    expected = np.trace(Pauli(observable).to_matrix() @ accepted).real / probability
    jobs = sv.construct_circuits(QuantumCircuit(2), symmetries=symmetries,
                                  sectors=sectors, observable=observable)
    records = [exact_mixed_counts(jobs[0], rho)]
    details = sv.combine_results(records, symmetries=symmetries, sectors=sectors,
                                observable=observable, return_details=True)
    assert details['expectation'] == pytest.approx(expected, abs=1e-12)
    assert details['acceptance_rate'] == pytest.approx(probability)
    plan = prepare(QuantumCircuit(2), 'SV', observable=observable,
        artifacts={'selection': {'symmetries': symmetries, 'sectors': sectors}})
    assert plan.run(lambda c: exact_mixed_counts(c, rho)).value == pytest.approx(expected, abs=1e-12)


def test_sv_diagonal_symmetry_with_y_readout_and_distribution():
    rho = mixed_state(2)
    # Ancillas are required even for Z symmetry when data is read in Y.
    plan = prepare(QuantumCircuit(2), 'SV', observable='IY',
        artifacts={'selection': {'symmetries': ['ZI']}})
    assert plan.resources['peak_qubits'] == 3
    projected = np.diag([1., 1., 0., 0.]) @ rho @ np.diag([1., 1., 0., 0.])
    expected = np.trace(Pauli('IY').to_matrix() @ projected).real / np.trace(projected).real
    assert plan.run(lambda c: exact_mixed_counts(c, rho)).value == pytest.approx(expected)
    plan = prepare(QuantumCircuit(2), 'SV', output_kind='distribution',
        artifacts={'selection': {'symmetries': ['XX']}})
    p = (np.eye(4)+Pauli('XX').to_matrix())/2
    expected = np.diag(p @ rho @ p).real / np.trace(p @ rho).real
    result = plan.run(lambda c: exact_mixed_counts(c, rho)).value
    assert [result.get(format(i, '02b'), 0) for i in range(4)] == pytest.approx(expected)


def test_pauli_validation_precedes_execution_and_vd_guards():
    def must_not_run(c):
        pytest.fail('Invalid experiment must fail before execution')
    for labels in (['X', 'Z'], ['XX'], ['A'], 'X'):
        with pytest.raises((ValueError, TypeError)):
            sv.execute_with_sv(QuantumCircuit(1), must_not_run, symmetries=labels, observable='Y')
    with pytest.raises(ValueError, match='Hamming'):
        sv.execute_with_sv(QuantumCircuit(1), must_not_run, hamming_weight=0, observable='X')
    with pytest.raises(vd.UnstableNormalizationError):
        vd.combine_results([{'100': 1}, {'000': 1}], observable='X')
    with pytest.raises(ValueError):
        vd.combine_results([{'000': 1}], observable='X')
    with pytest.raises(ValueError):
        vd.execute_with_vd(QuantumCircuit(1), must_not_run, observable='XX')
    with pytest.raises(ValueError, match='Contradictory'):
        sv.execute_with_sv(QuantumCircuit(2), must_not_run,
                           symmetries=['XX', 'YY', 'ZZ'], sectors=[1, 1, 1])
    with pytest.raises(ValueError, match='before acquisition'):
        prepare(QuantumCircuit(1), 'SV', artifacts={'selection': {}})
    with pytest.raises(ValueError):
        sv.construct_circuits(QuantumCircuit(1), sectors=[1])


@pytest.mark.parametrize('method', ['SV', 'VD'])
def test_pauli_wrappers_mapping_and_native_gate_export(method):
    from qiskit import qasm2, transpile
    from qiskit.quantum_info import Statevector
    c = QuantumCircuit(2)
    c.h(0)
    c.cx(0, 1)
    def executor(job):
        # Exercise the platform gate set, not only high-level controlled gates.
        compiled = transpile(job, basis_gates=['rx', 'ry', 'rz', 'h', 'cz'],
                             optimization_level=0, seed_transpiler=7)
        restored = qasm2.loads(qasm2.dumps(compiled))
        return Statevector(restored.remove_final_measurements(inplace=False)).probabilities_dict()
    if method == 'SV':
        value = sv.execute_with_sv(c, executor, symmetries=['YY', 'ZZ'],
                                    sectors=[-1, 1], observable='YY')
    else:
        value = vd.execute_with_vd(c, executor, observable='YY')
    assert value == pytest.approx(-1., abs=1e-12)
