# SPDX-License-Identifier: GPL-3.0-only
"""Native kernels checked against independently assembled dense small systems."""
import ast
from pathlib import Path

import numpy as np
import pytest

from diting_q import rem
from diting_q.rem._native_readout import NativeM3


def locals_for(n):
    return [np.array([[.94-.01*q, .07+.01*q], [.06+.01*q, .93-.01*q]])
            for q in range(n)]


def dense_response(matrices):
    response = np.ones((1, 1))
    for matrix in reversed(matrices):
        response = np.kron(response, matrix)
    return response


@pytest.mark.parametrize('n', [1, 2, 4])
@pytest.mark.parametrize('distance', [-1, 1, 0])
def test_matrix_free_matches_dense_reduced_response(n, distance):
    matrices = locals_for(n)
    support = sorted({0, 1, (1 << n)-1, (1 << n)//2})
    reduced = dense_response(matrices)[np.ix_(support, support)]
    if distance >= 0:
        for i, x in enumerate(support):
            for j, y in enumerate(support):
                if (x ^ y).bit_count() > distance:
                    reduced[i, j] = 0
    reduced /= reduced.sum(axis=0)
    observed = np.arange(1, len(support)+1, dtype=float)
    observed /= observed.sum()
    expected = np.linalg.solve(reduced, observed)
    physical = list(reversed(range(n)))
    model = NativeM3(block_size=1, tol=1e-12)
    model.single_qubit_cals = dict(zip(physical, matrices))
    counts = {format(s, f'0{n}b'): v for s, v in zip(support, observed)}
    quasi, details = model.apply_correction(counts, physical, distance, details=True)
    np.testing.assert_allclose(list(quasi.values()), expected, atol=1e-11)
    assert details['block_rows'] == 1
    assert details['converged']
    assert details['omitted_target_mass_upper_bound'] is None


@pytest.mark.parametrize('n', [1, 2, 3, 4])
def test_tensor_inverse_recovers_known_nonuniform_distribution(n):
    matrices = locals_for(n)
    ideal = np.arange(1, (1 << n)+1, dtype=float)
    ideal /= ideal.sum()
    noisy = dense_response(matrices) @ ideal
    model = rem.TensoredMitigation()
    model.calibrate(list(range(10, 10+n)), assignment_matrices=matrices)
    result = model.mitigate({format(i, f'0{n}b'): v for i, v in enumerate(noisy)})
    np.testing.assert_allclose(list(result.mitigated_counts.values()), ideal, atol=1e-12)
    assert result.metadata['implementation'] == 'diting_native'


def test_tensor_classical_remapping_marginalizes_unrelated_bit():
    ideal = np.array([.1, .2, .3, .4])
    matrices = locals_for(2)
    noisy = dense_response(matrices) @ ideal
    counts = {format(((i & 1) << 2) | 2 | ((i >> 1) & 1), '03b'): v
              for i, v in enumerate(noisy)}
    model = rem.TensoredMitigation()
    model.calibrate([5, 2], assignment_matrices=matrices)
    result = model.mitigate(counts, clbits=[2, 0])
    np.testing.assert_allclose(list(result.mitigated_counts.values()), ideal, atol=1e-12)


@pytest.mark.parametrize('n', [1, 2, 3, 5, 7])
def test_balanced_calibration_labels_match_preparation_and_balance(n):
    circuits, labels = rem.generate_mthree_calibration_circuits(n)
    assert len(circuits) == 1 << n.bit_length()
    assert len(set(labels)) == len(labels)
    for q in range(n):
        assert sum(label[n-1-q] == '1' for label in labels) * 2 == len(labels)
    for circuit, label in zip(circuits, labels):
        prepared = sum(1 << circuit.find_bit(item.qubits[0]).index
                       for item in circuit.data if item.operation.name == 'x')
        assert prepared == int(label, 2)


def test_gmres_failure_is_not_returned_as_success(monkeypatch):
    import diting_q.rem._native_readout as module
    monkeypatch.setattr(module, 'gmres', lambda operator, observed, **kw: (observed*0, 1))
    model = NativeM3()
    model.single_qubit_cals = {0: locals_for(1)[0]}
    with pytest.raises(RuntimeError, match='failed to converge'):
        model.apply_correction({'0': 4, '1': 6}, [0])


def test_bounded_memory_and_invalid_distance():
    model = NativeM3(max_block_elements=1)
    model.single_qubit_cals = {0: locals_for(1)[0]}
    with pytest.raises(MemoryError):
        model.apply_correction({'0': 4, '1': 6}, [0])
    with pytest.raises(ValueError, match='distance'):
        NativeM3().apply_correction({'0': 10}, [0], distance=True)
    tensor = rem.TensoredMitigation(max_qubits=1)
    tensor.calibrate([0, 1], assignment_matrices=locals_for(2))
    with pytest.raises(MemoryError, match='max_qubits'):
        tensor.mitigate({'00': 1})
    tensor = rem.TensoredMitigation()
    tensor.calibrate([0], assignment_matrices=[np.full((2, 2), .5)])
    with pytest.raises(ValueError, match='Singular'):
        tensor.mitigate({'0': 4, '1': 6})


def test_core_never_imports_external_mitigation_implementations():
    root = Path(rem.__file__).parent.parent
    packages = {'mthree', 'mitiq', 'cirq', 'qiskit_experiments', 'qermit', 'pytket'}
    imported_names = {'LocalReadoutMitigator', 'CorrelatedReadoutMitigator',
                      'PadDynamicalDecoupling'}
    violations = []
    for source in root.rglob('*.py'):
        if 'examples' in source.parts:
            continue
        tree = ast.parse(source.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or '']
                if any(item.name in imported_names for item in node.names):
                    violations.append(str(source))
            else:
                continue
            if any(name.split('.')[0] in packages for name in names):
                violations.append(str(source))
    assert not violations, violations
