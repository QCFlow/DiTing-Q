# SPDX-License-Identifier: GPL-3.0-only
"""Qiskit backend.run adapter for ML training and independent testing."""

from __future__ import annotations

from qiskit import transpile

from diting_q.ml.circuits import validate_circuit
from diting_q.ml.features import normalize_distribution


def measured_copy(circuit):
    validate_circuit(circuit)
    prepared = circuit.copy()
    if not any(item.operation.name == "measure" for item in prepared.data):
        if prepared.num_clbits:
            raise ValueError("Circuit has classical bits but no explicit measurement mapping.")
        prepared.measure_all()
    return prepared


class QiskitExecutor:
    """Prepare once with backend/target constraints, then execute without transpiling.

    This accepts Aer and Qiskit backends exposing run(). Backend and simulator
    choices are supplied by the caller. No cloud account is opened implicitly.
    ``run_options`` can contain seed_simulator for local reproducibility.
    """

    def __init__(self, backend, *, shots=4096, transpile_options=None, run_options=None):
        if not callable(getattr(backend, "run", None)):
            raise TypeError("backend must expose run().")
        if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
            raise ValueError("shots must be a positive integer.")
        self.backend, self.shots = backend, shots
        self.transpile_options = {"optimization_level": 0, "seed_transpiler": 3407,
                                  **(transpile_options or {})}
        self.run_options = dict(run_options or {})
        if "shots" in self.run_options:
            raise ValueError("Set shots through the shots argument.")

    def prepare(self, circuit):
        """Return the measured, compiled physical circuit to save and encode."""
        return transpile(measured_copy(circuit), backend=self.backend, **self.transpile_options)

    def __call__(self, circuit):
        validate_circuit(circuit)
        if not any(item.operation.name == "measure" for item in circuit.data):
            raise ValueError("Call prepare() or provide explicit terminal measurements.")
        result = self.backend.run(circuit.copy(), shots=self.shots, **self.run_options).result()
        if not getattr(result, 'success', True):
            raise RuntimeError(f'Backend execution failed: {getattr(result, "status", "unknown status")}')
        counts = result.get_counts()
        # Keep observed counts; normalization also validates register-separated
        # keys and classical width. The core accepts counts or probabilities.
        normalize_distribution(counts, num_bits=circuit.num_clbits)
        return counts
