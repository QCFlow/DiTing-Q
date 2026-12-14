# SPDX-License-Identifier: GPL-3.0-only
"""Bounded training-circuit generation and exact classical-output references.

Training generation follows mitigation_2666/module/train.py. No cloud calls or
unbounded retry loops are used. References simulate only active physical wires.
"""

from __future__ import annotations

import numbers
import warnings

from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

from diting_q._rng import as_rng


def validate_circuit(circuit: QuantumCircuit) -> None:
    """Accept bound unitary circuits with optional terminal measurements.

    Reject reset, classical conditions, control flow, and mid-circuit measurement.
    Barriers/delays are allowed; ideal references ignore their duration.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a QuantumCircuit.")
    if circuit.num_qubits < 1 or circuit.parameters:
        raise ValueError("Use a nonempty circuit with all parameters bound.")
    measured = False
    written = set()
    for item in circuit.data:
        op = item.operation
        # Qiskit 1.x stores conditions on instructions; 2.x uses control flow.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            condition = getattr(op, "condition", None)
        if condition is not None:
            raise ValueError("Classically conditioned operations are unsupported.")
        if op.name in {"barrier", "delay"}:
            continue
        if op.name == "measure":
            measured = True
            bit = circuit.find_bit(item.clbits[0]).index
            if bit in written:
                raise ValueError("A classical bit cannot be measured twice.")
            written.add(bit)
        elif measured or not isinstance(op, Gate):
            raise ValueError("Only unitary gates followed by terminal measurements are supported.")


def generate_training_circuits(
    num_qubits=(2, 3), *, num_circuits: int = 20,
    min_depth: int = 1, max_depth: int = 5, random_state=None,
) -> list[QuantumCircuit]:
    """Generate ``num_circuits`` per width, in width/replicate order.

    Depths are drawn uniformly, as in mitigation_2666. Returned circuits include
    terminal measurements. Call a platform adapter's prepare() before execution
    and encode that exact prepared circuit, rather than this logical template.
    """
    widths = (num_qubits,) if isinstance(num_qubits, numbers.Integral) else tuple(num_qubits)
    if not widths or any(isinstance(w, bool) or not isinstance(w, numbers.Integral) or w < 1 for w in widths):
        raise ValueError("num_qubits must contain positive integers.")
    if len(set(widths)) != len(widths):
        raise ValueError("num_qubits contains duplicate widths.")
    for name, value in (("num_circuits", num_circuits), ("min_depth", min_depth), ("max_depth", max_depth)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if min_depth > max_depth:
        raise ValueError("min_depth must not exceed max_depth.")
    rng = as_rng(random_state)
    return [
        random_circuit(int(width), int(rng.integers(min_depth, max_depth + 1)),
                       max_operands=min(2, int(width)), measure=True,
                       seed=int(rng.integers(0, 2**31 - 1)))
        for width in widths for _ in range(num_circuits)
    ]


def ideal_probabilities(circuit: QuantumCircuit, *, max_active_qubits: int = 20) -> dict[str, float]:
    """Exact probabilities in *classical-bit order*, including partial measurement.

    Unused physical wires are removed before simulation, so a small circuit laid
    out on a large chip need not allocate the chip's full statevector. The active
    width remains exponential and is capped explicitly.
    """
    validate_circuit(circuit)
    active = sorted({circuit.find_bit(q).index for item in circuit.data
                     if item.operation.name not in {"barrier", "delay"} for q in item.qubits})
    measurements = [(circuit.find_bit(item.qubits[0]).index, circuit.find_bit(item.clbits[0]).index)
                    for item in circuit.data if item.operation.name == "measure"]
    if not measurements:
        if circuit.num_clbits:
            raise ValueError("Classical bits exist but have no measurements.")
        measurements = [(q, q) for q in range(circuit.num_qubits)]
        active = sorted(set(active) | set(range(circuit.num_qubits)))
    if max_active_qubits < 1 or len(active) > max_active_qubits:
        raise ValueError(f"Ideal reference needs {len(active)} active qubits; limit is {max_active_qubits}.")
    mapping = {q: i for i, q in enumerate(active)}
    compact = QuantumCircuit(len(active))
    compact.global_phase = circuit.global_phase
    for item in circuit.data:
        if item.operation.name not in {"measure", "barrier", "delay"}:
            compact.append(item.operation, [mapping[circuit.find_bit(q).index] for q in item.qubits])
    width = circuit.num_clbits or circuit.num_qubits
    distribution = {}
    for state, probability in enumerate(Statevector.from_instruction(compact).probabilities()):
        if probability == 0:
            continue
        output = 0
        for qubit, bit in measurements:
            output |= ((state >> mapping[qubit]) & 1) << bit
        key = format(output, f"0{width}b")
        distribution[key] = distribution.get(key, 0.0) + float(probability)
    return distribution
