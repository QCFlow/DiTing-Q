# SPDX-License-Identifier: GPL-3.0-only
"""Deterministic benchmark and noise-probe circuits for phase 1 and phase 2."""

from __future__ import annotations

from itertools import product

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Pauli, Statevector
from qiskit.synthesis import synth_qft_full

from .schema import RunSpec

NATIVE_BASIS = ("rz", "sx", "x", "cx")
_DEPTH_REPS = {"low": 1, "medium": 2, "high": 3, "sentinel": 1}


def _depth_repetitions(depth_level: str) -> int:
    try:
        return _DEPTH_REPS[depth_level]
    except KeyError as exc:
        raise ValueError(f"unsupported depth level: {depth_level!r}") from exc


def default_pauli(num_qubits: int) -> str:
    """Return Z0 Z1 in Qiskit's highest-to-lowest Pauli-label order."""

    if num_qubits < 2:
        raise ValueError("the default observable requires at least two qubits")
    return "I" * (num_qubits - 2) + "ZZ"


def validate_pauli_observable(pauli: str, num_qubits: int) -> str:
    """Validate a tensor-product Pauli label in Qiskit's display order.

    The rightmost character acts on logical qubit 0.  Keeping this convention
    explicit avoids silently measuring a different endpoint after compilation.
    """
    label = str(pauli).upper()
    if len(label) != num_qubits or set(label) - {"I", "X", "Y", "Z"}:
        raise ValueError(f"observable must be an I/X/Y/Z string of length {num_qubits}: {pauli!r}")
    if set(label) == {"I"}:
        raise ValueError("identity-only observable is not an informative endpoint")
    return label


def validate_observable(observable: str, num_qubits: int) -> str:
    """Validate either a Pauli label or an `event:` diagonal projector."""
    value = str(observable).upper()
    if value.startswith("EVENT:"):
        pattern = value.split(":", 1)[1]
        if len(pattern) != num_qubits or set(pattern) - {"0", "1", "*"} or set(pattern) == {"*"}:
            raise ValueError(f"event observable must be a nontrivial 0/1/* pattern of length {num_qubits}")
        return f"event:{pattern}"
    return validate_pauli_observable(value, num_qubits)


def apply_pauli_measurement_basis(circuit: QuantumCircuit, pauli: str) -> QuantumCircuit:
    """Return an unmeasured copy rotated into the requested Pauli basis."""
    label = validate_pauli_observable(pauli, circuit.num_qubits)
    measured = circuit.copy()
    if measured.num_clbits:
        measured.remove_final_measurements(inplace=True)
    for qubit in range(measured.num_qubits):
        operator = label[-1 - qubit]
        if operator == "X":
            measured.h(qubit)
        elif operator == "Y":
            measured.sdg(qubit); measured.h(qubit)
    return measured


def apply_observable_measurement_basis(circuit: QuantumCircuit, observable: str) -> QuantumCircuit:
    """Rotate only Pauli observables; diagonal event projectors use Z readout."""
    value = validate_observable(observable, circuit.num_qubits)
    return (circuit.remove_final_measurements(inplace=False) if value.startswith("event:")
            else apply_pauli_measurement_basis(circuit, value))


def rank_informative_paulis(
    circuit: QuantumCircuit,
    *,
    min_absolute_expectation: float = 0.10,
    max_absolute_expectation: float = 0.95,
    limit: int = 3,
) -> list[str]:
    """Pre-register non-degenerate Pauli endpoints from an ideal reference.

    Candidates are local and adjacent-pair X/Y/Z strings.  They are ranked by
    distance from saturated expectation values, so a trivially deterministic
    endpoint is not preferred merely because its ideal signal is large.
    """
    if not 0 <= min_absolute_expectation < max_absolute_expectation <= 1:
        raise ValueError("require 0 <= min_absolute_expectation < max_absolute_expectation <= 1")
    width = circuit.num_qubits
    candidates: set[str] = set()
    for qubit in range(width):
        for operator in "XYZ":
            label = ["I"] * width; label[-1 - qubit] = operator; candidates.add("".join(label))
    for qubit in range(width - 1):
        for left, right in (("X", "X"), ("Y", "Y"), ("Z", "Z"), ("X", "Z"), ("Z", "X")):
            label = ["I"] * width
            label[-1 - qubit], label[-1 - (qubit + 1)] = left, right
            candidates.add("".join(label))
    state = Statevector.from_instruction(circuit)
    scored = []
    for label in candidates:
        value = float(np.real_if_close(state.expectation_value(Pauli(label))))
        magnitude = abs(value)
        if min_absolute_expectation <= magnitude <= max_absolute_expectation:
            scored.append((abs(magnitude - 0.5), label))
    return [label for _, label in sorted(scored)[:limit]]


def rank_informative_observables(circuit: QuantumCircuit, *, limit: int = 3) -> list[str]:
    """Rank Pauli and diagonal-event endpoints with non-degenerate ideal signal."""
    labels = rank_informative_paulis(circuit, limit=limit)
    state = Statevector.from_instruction(circuit)
    probabilities = state.probabilities_dict()
    width = circuit.num_qubits
    events: list[tuple[float, str]] = []
    # One- and two-bit population events stay interpretable and can be
    # estimated from the same computational-basis counts used by all QEM arms.
    for fixed in range(1, min(2, width) + 1):
        for bits in product("01", repeat=fixed):
            pattern = "".join(bits) + "*" * (width - fixed)
            mass = sum(value for key, value in probabilities.items() if key.startswith("".join(bits)))
            if 0.10 <= mass <= 0.90:
                events.append((abs(float(mass) - 0.5), f"event:{pattern}"))
    ranked = [(0.0, label) for label in labels] + events
    unique = []
    for _, label in sorted(ranked):
        if label not in unique:
            unique.append(label)
        if len(unique) == limit:
            break
    return unique


def build_benchmark_circuit(
    family: str,
    num_qubits: int,
    depth_level: str,
    *,
    seed: int = 3407,
) -> QuantumCircuit:
    """Build an unmeasured, native-basis benchmark circuit."""

    if num_qubits < 2:
        raise ValueError("benchmark circuits require at least two qubits")
    reps = _depth_repetitions(depth_level)
    circuit = QuantumCircuit(num_qubits, name=f"{family}-q{num_qubits}-{depth_level}")

    if family == "ghz":
        circuit.h(0)
        for qubit in range(num_qubits - 1):
            circuit.cx(qubit, qubit + 1)
        # Keep a non-Clifford phase so CDR has a meaningful training target.
        circuit.rz(0.37, num_qubits - 1)
        for _ in range(reps - 1):
            for qubit in range(num_qubits - 1):
                circuit.cx(qubit, qubit + 1)
                circuit.cx(qubit, qubit + 1)
    elif family == "qft":
        for qubit in range(num_qubits):
            circuit.ry(0.41 * (qubit + 1), qubit)
        qft = synth_qft_full(num_qubits, do_swaps=True)
        for _ in range(reps - 1):
            circuit.compose(qft, inplace=True)
            circuit.compose(qft.inverse(), inplace=True)
        circuit.compose(qft, inplace=True)
    elif family == "qaoa":
        circuit.h(range(num_qubits))
        for layer in range(reps):
            gamma = 0.31 + 0.07 * layer
            beta = 0.23 + 0.05 * layer
            for qubit in range(num_qubits):
                neighbour = (qubit + 1) % num_qubits
                if qubit < neighbour or num_qubits == 2 and qubit == 0:
                    circuit.cx(qubit, neighbour)
                    circuit.rz(2 * gamma, neighbour)
                    circuit.cx(qubit, neighbour)
            for qubit in range(num_qubits):
                circuit.rx(2 * beta, qubit)
    elif family == "mirror":
        rng = np.random.default_rng(seed + num_qubits + reps)
        forward = QuantumCircuit(num_qubits)
        for _ in range(reps):
            for qubit in range(num_qubits):
                forward.ry(float(rng.uniform(-np.pi, np.pi)), qubit)
                forward.rz(float(rng.uniform(-np.pi, np.pi)), qubit)
            for qubit in range(num_qubits - 1):
                forward.cx(qubit, qubit + 1)
        circuit.compose(forward, inplace=True)
        circuit.compose(forward.inverse(), inplace=True)
    else:
        raise ValueError(f"unsupported benchmark family: {family!r}")

    compiled = transpile(
        circuit,
        basis_gates=list(NATIVE_BASIS),
        optimization_level=0,
        seed_transpiler=seed,
    )
    compiled.name = circuit.name
    compiled.metadata = {
        "family": family,
        "depth_level": depth_level,
        "construction_seed": seed,
    }
    return compiled


def build_calibration_circuit(num_qubits: int, prep_state: str) -> QuantumCircuit:
    if len(prep_state) != num_qubits or set(prep_state) - {"0", "1"}:
        raise ValueError("prep_state must be a binary string matching num_qubits")
    circuit = QuantumCircuit(num_qubits, name=f"readout-{prep_state}")
    # diting_q calibration patterns are indexed by logical qubit (pattern[i] -> q_i),
    # while Qiskit only reverses the *displayed* measurement key.
    for qubit, bit in enumerate(prep_state):
        if bit == "1":
            circuit.x(qubit)
    return circuit


def build_noise_probe(probe_kind: str, num_qubits: int) -> QuantumCircuit:
    """Build a bounded structural probe; true timing is supplied by the backend adapter."""

    circuit = QuantumCircuit(num_qubits, name=probe_kind)
    if probe_kind == "ramsey":
        circuit.h(0)
        circuit.rz(np.pi / 3, 0)
        circuit.h(0)
    elif probe_kind == "echo":
        circuit.h(0)
        circuit.x(0)
        circuit.h(0)
    elif probe_kind == "cz_isolated":
        circuit.h([0, 1])
        circuit.cz(0, 1)
        circuit.h([0, 1])
    elif probe_kind == "cz_parallel":
        circuit.h(range(num_qubits))
        for qubit in range(0, num_qubits - 1, 2):
            circuit.cz(qubit, qubit + 1)
        circuit.h(range(num_qubits))
    else:
        raise ValueError(f"unsupported noise probe: {probe_kind!r}")
    return transpile(circuit, basis_gates=list(NATIVE_BASIS), optimization_level=0)


def base_circuit_for_run(run: RunSpec) -> QuantumCircuit:
    qasm_path = run.parameters.get("qasm_path")
    if qasm_path:
        circuit = QuantumCircuit.from_qasm_file(str(qasm_path))
        if circuit.num_clbits:
            circuit.remove_final_measurements(inplace=True)
        circuit.metadata = {**(circuit.metadata or {}), "source_qasm": str(qasm_path)}
        return transpile(
            circuit,
            basis_gates=list(NATIVE_BASIS),
            optimization_level=0,
            seed_transpiler=run.seed or 0,
        )
    if run.strategy_component == "rem_calibration":
        return build_calibration_circuit(run.num_qubits or 0, str(run.parameters["prep_state"]))
    if run.strategy_component == "noise_probe":
        return build_noise_probe(str(run.parameters["probe_kind"]), run.num_qubits or 0)
    if run.strategy_component == "sentinel":
        return build_benchmark_circuit("ghz", run.num_qubits or 0, "sentinel", seed=run.seed or 0)
    if run.circuit_family and run.depth_level and run.num_qubits:
        return build_benchmark_circuit(
            run.circuit_family,
            run.num_qubits,
            run.depth_level,
            seed=run.seed or 0,
        )
    raise ValueError(f"run {run.run_id} does not describe a circuit")
