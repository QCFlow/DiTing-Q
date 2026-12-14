# SPDX-License-Identifier: GPL-3.0-only
"""Local DD preserves timing and exact ideal unitary including global phase."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, Reset
from qiskit.circuit.library import XGate, YGate, RXGate, RYGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target, InstructionDurations, InstructionProperties

from diting_q import dd
from diting_q.dd._padding import NativePadDD


def target_with_durations(x_dt=20):
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=4)
    for gate, duration in ((XGate(), x_dt), (RXGate(Parameter('a')), 20),
                           (RYGate(Parameter('b')), 20), (Reset(), 20)):
        target.add_instruction(gate, {(q,): InstructionProperties(duration=duration*1e-9)
                                       for q in range(2)})
    return target


@pytest.mark.parametrize('x_dt', [20, 21])
def test_symmetric_padding_preserves_duration_alignment_and_exact_unitary(x_dt):
    target = target_with_durations(x_dt)
    circuit = QuantumCircuit(2)
    circuit.x([0, 1])
    circuit.barrier()
    for _ in range(14):
        circuit.x(0)
    circuit.barrier()
    output, details = dd.pad_dynamical_decoupling(
        circuit, target=target, qubits=[1], return_details=True)
    assert details['implementation'] == 'diting_native'
    assert details['inserted_sequences'] == 1
    elapsed = [0, 0]
    unitary = QuantumCircuit(2)
    unitary.global_phase = output.global_phase
    for item in output.data:
        gate = item.operation
        if gate.name == 'barrier':
            continue
        q = output.find_bit(item.qubits[0]).index
        if gate.name == 'delay':
            assert gate.unit == 'dt'
            elapsed[q] += gate.duration
            continue
        if gate.name in {'rx', 'ry'}:
            assert q == 1
            assert elapsed[q] % 4 == 0
            elapsed[q] += 20
        else:
            elapsed[q] += x_dt
        unitary.append(gate, [q])
    assert elapsed == [15*x_dt, 15*x_dt]
    np.testing.assert_allclose(Operator(unitary).data, Operator(circuit).data, atol=1e-12)


@pytest.mark.parametrize('reset_first,repeats', [(True, 14), (False, 2)])
def test_reset_and_short_windows_are_left_idle(reset_first, repeats):
    circuit = QuantumCircuit(2)
    circuit.x(0)
    if reset_first:
        circuit.reset(1)
    else:
        circuit.x(1)
    circuit.barrier()
    for _ in range(repeats):
        circuit.x(0)
    circuit.barrier()
    output, details = dd.pad_dynamical_decoupling(
        circuit, target=target_with_durations(), qubits=[1], return_details=True)
    assert details['inserted_sequences'] == 0
    assert output.count_ops().get('rx', 0) == 0


@pytest.mark.parametrize('sequence', [[XGate()], [XGate(), YGate()],
                                      [XGate(), XGate(), XGate()]])
def test_nonidentity_or_unsupported_sequences_fail(sequence):
    with pytest.raises(ValueError, match='sequence'):
        NativePadDD(InstructionDurations(), sequence, [0])
