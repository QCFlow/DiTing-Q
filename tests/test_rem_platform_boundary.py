# SPDX-License-Identifier: GPL-3.0-only
"""REM fits supplied data; job acquisition belongs to explicit interfaces."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit

import diting_q.rem as rem
from diting_q.interfaces.qiskit import QiskitExecutor
from diting_q.interfaces.rem import calibrate_with_backend, calibrate_with_executor


def method_class(name):
    if name == 'QiskitExperimentsTensored':
        return rem.get_qiskit_experiments_tensored()
    return getattr(rem, name)


METHODS = ['CompleteMatrixMitigation', 'BayesianMitigation', 'MThreeMitigation',
           'QiskitExperimentsTensored', 'CTMPMitigation', 'IBUMitigation',
           'InverseConfusionMatrixMitigation']
CALIBRATION = [{'0': 90, '1': 10}, {'0': 15, '1': 85}]


def test_rem_core_contains_no_job_submission_or_interface_imports():
    root = Path(rem.__file__).parent
    forbidden_calls = {'run', 'result', 'block_for_results', 'cals_from_system',
                       'submit_job', 'query_experiment'}
    forbidden_imports = ('diting_q.interfaces', 'qiskit_ibm_runtime', 'qiskit_aer')
    violations = []
    for path in root.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in forbidden_calls):
                violations.append(f'{path.name}:{node.lineno}: {node.func.attr}()')
            imports = []
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imports = [node.module or '']
            for module in imports:
                if module.startswith(forbidden_imports):
                    violations.append(f'{path.name}:{node.lineno}: import {module}')
    assert not violations, '\n'.join(violations)


@pytest.mark.parametrize('name', METHODS)
def test_core_rejects_backend_and_requires_explicit_data(name):
    cls = method_class(name)

    class Backend:
        def run(self, *args, **kwargs):
            pytest.fail('core must never run a backend')

    with pytest.raises(TypeError, match='interfaces.rem.calibrate_with_backend'):
        cls(Backend())
    model = cls()
    with pytest.raises(ValueError):
        model.calibrate([5])
    assert not model.is_calibrated


@pytest.mark.parametrize('name', METHODS)
def test_all_classes_fit_counts_offline_and_recover_known_distribution(name):
    model = method_class(name)(None)
    if name == 'CTMPMitigation':
        options = {'calibration_counts': dict(zip(['0', '1'], CALIBRATION))}
    else:
        options = {'counts_list': CALIBRATION, 'labels': ['0', '1']}
    result = model.calibrate([5], **options)
    assert result.success and result.calibration_circuits == 2
    # Independently computed A @ (0.4, 0.6) = (0.45, 0.55).
    options = {'tol': 1e-12} if name == 'IBUMitigation' else {}
    corrected = model.mitigate({'0': 4500, '1': 5500}, **options).mitigated_counts
    assert corrected == pytest.approx({'0': .4, '1': .6}, abs=1e-6)


@pytest.mark.parametrize('mode', ['balanced', 'marginal', 'independent'])
def test_m3_explicit_acquisition_preserves_independent_design_and_physical_order(mode):
    cls = method_class('MThreeMitigation')
    physical = [5, 2]
    matrices = [np.array([[.9, .15], [.1, .85]]),
                np.array([[.98, .07], [.02, .93]])]
    calls = []

    def executor(circuit):
        calls.append(circuit)
        prepared = [0, 0]
        for instruction in circuit.data:
            if instruction.operation.name == 'x':
                prepared[circuit.find_bit(instruction.qubits[0]).index] ^= 1
        measurements = [(circuit.find_bit(i.qubits[0]).index,
                         circuit.find_bit(i.clbits[0]).index)
                        for i in circuit.data if i.operation.name == 'measure']
        if mode == 'independent':
            assert len(measurements) == circuit.num_clbits == 1
        counts = {}
        for value in range(1 << circuit.num_clbits):
            probability = 1.
            for q, c in measurements:
                probability *= matrices[q][(value >> c) & 1, prepared[q]]
            counts[format(value, f'0{circuit.num_clbits}b')] = probability * 10000
        return counts

    model = cls(method=mode)
    result = calibrate_with_executor(model, {1: 2, 0: 5}, executor)
    assert model.qubit_list == physical
    assert result.calibration_circuits == len(calls) == (2 if mode == 'marginal' else 4)
    for q, expected in zip(physical, matrices):
        np.testing.assert_allclose(model.mit.single_qubit_cals[q], expected, atol=1e-14)


def test_failed_acquisition_invalidates_previously_fitted_model():
    model = rem.CompleteMatrixMitigation()
    model.calibrate([0], calibration_matrix=np.eye(2))

    def failed_executor(circuit):
        raise RuntimeError('acquisition failed')

    with pytest.raises(RuntimeError, match='acquisition failed'):
        calibrate_with_executor(model, [0], failed_executor)
    assert not model.is_calibrated
    with pytest.raises(RuntimeError):
        model.mitigate({'0': 10})


def test_invalid_acquisition_configuration_fails_before_any_execution():
    model = rem.CompleteMatrixMitigation(max_qubits=1)

    def unused_executor(circuit):
        pytest.fail('invalid request must fail before acquiring data')

    with pytest.raises(MemoryError):
        calibrate_with_executor(model, [0, 1], unused_executor)
    with pytest.raises(ValueError, match='cal_method'):
        calibrate_with_executor(model, [0], unused_executor, cal_method='marginal')
    with pytest.raises(ValueError, match='qubits'):
        calibrate_with_executor(model, [0, 0], unused_executor)
    with pytest.raises(ValueError, match='initial_layout'):
        calibrate_with_backend(model, object(), [0], transpile_options={'initial_layout': [0]})


def test_adapter_rejects_failed_backend_result_before_reading_counts():
    class FailedResult:
        success = False
        status = 'test failure'

        def get_counts(self):
            pytest.fail('failed job counts must not be used for fitting')

    backend = SimpleNamespace(run=lambda *args, **kwargs:
                              SimpleNamespace(result=lambda: FailedResult()))
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with pytest.raises(RuntimeError, match='test failure'):
        QiskitExecutor(backend)(circuit)


@pytest.mark.parametrize('name', ['IBUMitigation', 'InverseConfusionMatrixMitigation'])
def test_new_class_matrix_injection_and_failed_recalibration(name):
    model = method_class(name)()
    info = model.calibrate([5], assignment_matrices=[np.eye(2)])
    assert info.calibration_circuits == 0
    assert model.mitigate({'0': 4, '1': 6}).mitigated_counts == pytest.approx({'0': .4, '1': .6})
    with pytest.raises(ValueError):
        model.calibrate([5], counts_list=[{'0': 10}], labels=['0'])
    assert not model.is_calibrated
    with pytest.raises(RuntimeError):
        model.mitigate({'0': 4, '1': 6})


@pytest.mark.parametrize('design', ['01', 'balanced', ['01', '10']])
def test_native_matrix_adapter_preserves_preparation_and_classical_order(design):
    assignment = np.kron([[.98, .07], [.02, .93]], [[.9, .15], [.1, .85]])
    calls = []

    def executor(circuit):
        calls.append(circuit)
        prepared = sum(1 << circuit.find_bit(i.qubits[0]).index
                       for i in circuit.data if i.operation.name == 'x')
        return {format(i, '02b'): value * 10000
                for i, value in enumerate(assignment[:, prepared])}

    model = rem.InverseConfusionMatrixMitigation()
    result = calibrate_with_executor(model, [5, 2], executor, prep_states=design)
    assert result.calibration_circuits == len(calls) == (4 if design == 'balanced' else 2)
    np.testing.assert_allclose(model.inverse_confusion_matrix, np.linalg.inv(assignment), atol=1e-13)
