# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DiTing-Q developers
"""Explicit readout calibration acquisition, outside the offline REM core.

No account is opened and no backend policy is selected. Import and invoke this
adapter explicitly. The caller owns authentication, shot budgets, compilation,
layout, run options and any platform-specific memory settings.
"""
from __future__ import annotations

import time

from diting_q.rem import (
    BaseMitigationMethod, BayesianMitigation, CompleteMatrixMitigation,
    CTMPMitigation, MThreeMitigation, IBUMitigation, InverseConfusionMatrixMitigation,
    generate_calibration_circuits, generate_complete_matrix_calibration_circuits,
    generate_ctmp_calibration_circuits, generate_mthree_calibration_circuits,
    generate_tensored_calibration_circuits,
)
from diting_q.rem.readout_utils import validate_qubits, positive_integer
from diting_q.rem.calibration import _resolve_prep_states
from .qiskit import QiskitExecutor

__all__ = ['calibrate_with_executor', 'calibrate_with_backend']


def _physical_order(qubits):
    if isinstance(qubits, dict):
        if set(qubits) != set(range(len(qubits))):
            raise ValueError('qubit mapping keys must be consecutive classical indices')
        qubits = [qubits[i] for i in range(len(qubits))]
    return validate_qubits(qubits)


def calibrate_with_executor(method, qubits, executor, *, cal_method=None, prep_states=None):
    """Acquire logical calibration circuits through circuit->counts, then fit.

    qubits[i] denotes the physical qubit associated with logical q[i]/c[i].
    This function does not compile or map circuits; the supplied executor must
    preserve this layout, including M3 independent one-clbit calibrations.
    Counts are in stable circuit order. Returned time includes acquisition and
    fitting; core calibrate() alone reports only fitting time. Save raw data in
    the executor when they are needed for a reproducible experiment.
    """
    if not isinstance(method, BaseMitigationMethod):
        raise TypeError('method must be a REM BaseMitigationMethod instance')
    method._invalidate_calibration()
    if not callable(executor):
        raise TypeError('executor must be callable: QuantumCircuit -> counts')
    physical = _physical_order(qubits)
    n = len(physical)
    if cal_method is not None and not isinstance(method, MThreeMitigation):
        raise ValueError('cal_method applies only to M3')
    if prep_states is not None and not isinstance(method, InverseConfusionMatrixMitigation):
        raise ValueError('prep_states applies only to the native inverse matrix class')
    started = time.perf_counter()
    if isinstance(method, (CompleteMatrixMitigation, BayesianMitigation)):
        if isinstance(method, CompleteMatrixMitigation) and n > method._max_qubits:
            raise MemoryError('Full matrix calibration exceeds max_qubits')
        circuits, labels = generate_complete_matrix_calibration_circuits(n)
        fit_options = {}
    elif isinstance(method, CTMPMitigation):
        circuits, labels = generate_ctmp_calibration_circuits(n)
        fit_options = {}
    elif isinstance(method, MThreeMitigation):
        selected = method.cal_method if cal_method is None else cal_method
        circuits, labels = generate_mthree_calibration_circuits(n, method=selected)
        fit_options = {'method': selected}
    elif isinstance(method, InverseConfusionMatrixMitigation):
        design = '01' if prep_states is None else prep_states
        patterns = _resolve_prep_states(n, design)
        circuits = generate_calibration_circuits(n, prep_states=patterns)
        labels, fit_options = [s[::-1] for s in patterns], {}
    elif isinstance(method, IBUMitigation):
        circuits, labels = generate_mthree_calibration_circuits(n, method='marginal')
        fit_options = {}
    elif method.name in ('Tensored', 'QiskitExperimentsTensored'):
        circuits = generate_tensored_calibration_circuits(physical)
        labels, fit_options = ['0' * n, '1' * n], {}
    else:
        raise TypeError(f'Unsupported REM method: {method.name}')
    counts_list = [executor(circuit) for circuit in circuits]
    if isinstance(method, CTMPMitigation):
        result = method.calibrate(physical, calibration_counts=dict(zip(labels, counts_list)))
    else:
        result = method.calibrate(physical, counts_list=counts_list, labels=labels, **fit_options)
    result.time_seconds = time.perf_counter() - started
    return result


def calibrate_with_backend(method, backend, qubits, *, shots=8192,
                           transpile_options=None, run_options=None, cal_method=None,
                           prep_states=None):
    """Opt-in adapter for caller-supplied backends exposing run().

    Uses QiskitExecutor.prepare() followed by execution of that prepared circuit.
    Calibration and target must use the same initial_layout and classical order.
    Override simulation strategy through run_options; no backend names or noise
    assumptions are encoded here. Runtime-only backends should use a caller-owned
    primitive executor via calibrate_with_executor instead.
    """
    if not isinstance(method, BaseMitigationMethod):
        raise TypeError('method must be a REM BaseMitigationMethod instance')
    method._invalidate_calibration()
    physical = _physical_order(qubits)
    shots = positive_integer(shots, 'shots')
    options = dict(transpile_options or {})
    if 'initial_layout' in options:
        raise ValueError('Set the calibration physical layout through qubits, not initial_layout')
    adapter = QiskitExecutor(backend, shots=shots,
                             transpile_options={**options, 'initial_layout': physical},
                             run_options=run_options)

    def execute(circuit):
        return adapter(adapter.prepare(circuit))

    return calibrate_with_executor(method, physical, execute, cal_method=cal_method,
                                   prep_states=prep_states)
