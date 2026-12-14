# SPDX-License-Identifier: GPL-3.0-only
"""Guards shared by static state-preparation mitigation workflows."""
from __future__ import annotations

from copy import deepcopy

from qiskit import QuantumCircuit
from qiskit.circuit import Gate


def state_preparation(circuit: QuantumCircuit) -> QuantumCircuit:
    """Copy a bound unitary preparation, optionally stripping full identity readout.

    Partial/swapped/duplicate measurements, mid-circuit measurements, reset,
    initialize, delay, classical operations and dynamic control are rejected.
    Unused classical registers are dropped. Barriers and global phase survive.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError('circuit must be a qiskit.QuantumCircuit.')
    if circuit.num_qubits < 1 or circuit.parameters:
        raise ValueError('Provide at least one qubit and bind all parameters.')

    def validate_gate(operation, active):
        if not isinstance(operation, Gate) or getattr(operation, 'condition', None) is not None:
            raise ValueError(f'Only static unitary gates are supported: {operation.name}.')
        if id(operation) in active:
            raise ValueError('Recursive gate definitions are not supported.')
        definition = operation.definition
        if definition is not None:
            for item in definition.data:
                if item.operation.name != 'barrier':
                    validate_gate(item.operation, active | {id(operation)})

    prepared = QuantumCircuit(circuit.num_qubits, name=circuit.name)
    prepared.global_phase = circuit.global_phase
    prepared.metadata = deepcopy(circuit.metadata)
    measurements = []
    for item in circuit.data:
        operation = item.operation
        qubits = [circuit.find_bit(q).index for q in item.qubits]
        if operation.name == 'measure':
            measurements.append((qubits[0], circuit.find_bit(item.clbits[0]).index))
            continue
        if operation.name == 'barrier':
            if not measurements:
                prepared.barrier(*qubits)
            continue
        if measurements:
            raise ValueError('Only terminal measurements are supported.')
        if item.clbits:
            raise ValueError('Classical operations are not supported.')
        validate_gate(operation, set())
        prepared.append(operation.copy(), qubits)
    if measurements and (circuit.num_clbits != circuit.num_qubits or
                         sorted(measurements) != [(i, i) for i in range(circuit.num_qubits)]):
        raise ValueError('Readout must measure every qubit once with q[i] -> c[i].')
    return prepared
