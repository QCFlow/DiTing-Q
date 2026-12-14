# SPDX-License-Identifier: GPL-3.0-only
"""Versioned QEMOS features, including an opt-in CZ-aware schema.

The 2666 schema follows ``mitigation_2666/module/machine_learning.py``.
Its five error channels have an explicit order, never dictionary iteration order.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from qiskit import QuantumCircuit
from diting_q.distributions import measurement_key as _bitstring, normalize_distribution

from .types import NoiseProfile

__all__ = [
    "FEATURE_NAMES",
    "FEATURE_NAMES_CZ",
    "accumulated_error",
    "encode_features",
    "normalize_distribution",
    "calibration_coverage",
]

GATE_NAMES = ("cx", "rz", "sx", "x")
DEFAULT_FEATURE_SET = 'qemos18'
ANGLE_EDGES = np.arange(-2 * np.pi, 2 * np.pi + 0.5 * np.pi, 0.5 * np.pi)
FEATURE_NAMES = (
    "accumulated_error",
    *(f"gate_count_{name}" for name in GATE_NAMES),
    *(f"rotation_bin_{index}" for index in range(len(ANGLE_EDGES) - 1)),
    "circuit_depth",
    "circuit_width",
    "noisy_probability",
    "state_decimal",
    "num_bits",
)
# Preserve the existing 18/22-column schemas for saved models. The observed
# probability must remain at -3 for residual training in ml.py.
FEATURE_NAMES_CZ = (
    *FEATURE_NAMES[:-3],
    "gate_count_cz",
    "gate_error_cz",
    *FEATURE_NAMES[-3:],
)
ERROR_GATES_2666 = ("rx", "ry", "rz", "h", "cx")


def feature_names(feature_set="qemos18", error_gates=ERROR_GATES_2666) -> tuple[str, ...]:
    """Return the stable feature schema; 2666 replaces one error by five."""
    if feature_set == 'logicalqubit_native_v1':
        from .logicalqubit import FEATURE_NAMES as logical_names
        return logical_names
    if feature_set == "wukong_native_v1":
        from .provider import NATIVE_FEATURE_NAMES
        if tuple(error_gates) != ("r", "cz"):
            raise ValueError("wukong_native_v1 requires ordered native gates ('r', 'cz').")
        return NATIVE_FEATURE_NAMES
    if feature_set == "qemos18":
        return FEATURE_NAMES
    if feature_set == "qemos_cz_v1":
        return FEATURE_NAMES_CZ
    if feature_set != "mitigation2666":
        raise ValueError("Unknown feature_set; use qemos18, qemos_cz_v1, mitigation2666, wukong_native_v1 or logicalqubit_native_v1.")
    gates = tuple(error_gates)
    if len(gates) != 5 or len(set(gates)) != 5 or any(not isinstance(g, str) or not g for g in gates):
        raise ValueError("mitigation2666 requires five distinct ordered error gate names.")
    return (*(f"gate_error_{g}" for g in gates), *FEATURE_NAMES[1:])


FEATURE_NAMES_2666 = feature_names("mitigation2666")


def calibration_coverage(circuit, noise_profile, *, error_gates=ERROR_GATES_2666) -> dict:
    """Audit actual physical gate occurrences before choosing error channels.

    Missing calibration and a gate omitted from the selected channels are
    separate conditions. Zero-valued calibrated virtual gates count as covered.
    """
    from .circuits import validate_circuit
    validate_circuit(circuit)
    missing, omitted = {}, {}
    total = covered = 0
    for item in circuit.data:
        name = item.operation.name
        if name in {"measure", "barrier", "delay"}:
            continue
        total += 1
        qubits = tuple(circuit.find_bit(q).index for q in item.qubits)
        if (name, qubits) not in noise_profile.gate_errors:
            key = f"{name}:{','.join(map(str, qubits))}"
            missing[key] = missing.get(key, 0) + 1
        else:
            covered += 1
        if name not in error_gates:
            omitted[name] = omitted.get(name, 0) + 1
    return {"gate_occurrences": total, "calibrated_occurrences": covered,
            "missing_calibration": missing, "omitted_error_channels": omitted}


def accumulated_error(circuit: QuantumCircuit, profile: NoiseProfile) -> float:
    """按门次数累加校准错误率，并加入被测比特读出错误率。"""
    if profile.provider_data is not None:
        raise ValueError("Provider metrics are not calibrated error probabilities; use native provider features.")
    active = set()
    measured = set()
    total = 0.0
    for item in circuit.data:
        name = item.operation.name
        qubits = tuple(circuit.find_bit(q).index for q in item.qubits)
        if name == "measure":
            measured.update(qubits)
            continue
        if name in {"barrier", "delay"}:
            continue
        active.update(qubits)
        # 保持原 QEMOS 特征语义：虚拟 RZ 以及 id/reset 不计入累计门错误。
        if name in {"rz", "id", "reset"}:
            continue
        total += float(profile.gate_errors.get((name, qubits), 0.0))
    readout_qubits = measured or active
    total += sum(float(profile.readout_errors.get(q, 0.0)) for q in readout_qubits)
    return float(total)


def _cz_error(circuit: QuantumCircuit, profile: NoiseProfile) -> float:
    """Sum CZ errors per physical occurrence, requiring a matching snapshot.

    NoiseProfile keys preserve qubit order. Platform adapters may populate both
    orders for symmetric CZ calibrations; this encoder never substitutes CX or
    the calibration of a different physical edge. An explicitly calibrated
    zero is valid, whereas an absent key must not silently mean zero error.
    """
    total = 0.0
    for item in circuit.data:
        if item.operation.name != "cz":
            continue
        qubits = tuple(circuit.find_bit(q).index for q in item.qubits)
        key = ("cz", qubits)
        if key not in profile.gate_errors:
            raise ValueError(
                f"Missing CZ calibration for physical qubits {qubits}; "
                "qemos_cz_v1 requires the executed CZ edge's error probability."
            )
        total += float(profile.gate_errors[key])
    return total


def encode_features(
    circuit: QuantumCircuit,
    noisy_counts: Mapping[str, float],
    noise_profile: NoiseProfile,
    *,
    include_all_states: bool = True,
    max_states: int | None = 1_000_000,
    feature_set: str = "qemos18",
    error_gates=ERROR_GATES_2666,
) -> tuple[np.ndarray, list[str]]:
    """Encode only executed circuit, noise snapshot and noisy results.

    No ideal distribution is consulted, including when selecting output states.
    The 2666 error channels sum calibrated errors per gate, including RZ when
    supplied; unlike qemos18 they do not contain a readout-error channel.
    qemos_cz_v1 adds a scaled CZ count and a separate CZ error sum to qemos18.
    It requires calibration for every executed CZ edge. Other missing entries
    retain the legacy zero contribution; audit them with calibration_coverage.
    No fabricated fallback errors are used.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(f"`circuit` must be QuantumCircuit, got {type(circuit)}.")
    if not isinstance(noise_profile, NoiseProfile):
        raise TypeError("`noise_profile` must be NoiseProfile.")
    from .circuits import validate_circuit

    validate_circuit(circuit)
    if not isinstance(include_all_states, bool):
        raise TypeError('include_all_states must be a bool.')
    if max_states is not None:
        from diting_q._validation import positive_int
        positive_int(max_states, 'max_states')
    # Guard every feature schema before it can enumerate an exponential table.
    from diting_q.distributions import infer_num_bits
    width = circuit.num_clbits or infer_num_bits(noisy_counts)
    state_count = 2**width if include_all_states else len(noisy_counts)
    if max_states is not None and state_count > max_states:
        raise MemoryError(f'ML feature table needs {state_count} states; exceeds max_states={max_states}. '
                          'Observed-support mode changes the output task and may omit ideal mass.')
    names = feature_names(feature_set, error_gates)
    if feature_set == 'logicalqubit_native_v1':
        from .logicalqubit import encode
        return encode(circuit, noisy_counts, noise_profile, include_all_states=include_all_states)
    if noise_profile.provider_data is not None and feature_set != "wukong_native_v1":
        raise ValueError("Provider metrics require their native provider feature schema; they are not gate error rates.")
    if feature_set == "wukong_native_v1":
        from .provider import encode_provider_features
        return encode_provider_features(circuit, noisy_counts, noise_profile,
                                        include_all_states=include_all_states)
    if not isinstance(noisy_counts, Mapping):
        raise TypeError("`noisy_counts` must be a mapping.")

    cleaned_keys = [str(key).replace(" ", "") for key in noisy_counts]
    inferred = max((len(key) for key in cleaned_keys), default=0)
    num_bits = circuit.num_clbits or inferred
    if num_bits < 1:
        raise ValueError("Cannot infer output width; add measurements or provide counts keys.")
    probabilities = normalize_distribution(noisy_counts, num_bits=num_bits)
    if include_all_states:
        states = [format(index, f"0{num_bits}b") for index in range(2**num_bits)]
    else:
        states = sorted(probabilities, key=lambda value: int(value, 2))

    counts = circuit.count_ops()
    gate_counts = [float(counts.get(name, 0)) * 0.01 for name in GATE_NAMES]
    angles = [
        float(item.operation.params[0])
        for item in circuit.data
        if item.operation.name in {"rx", "ry", "rz"}
        and len(item.operation.params) > 0
    ]
    angle_counts = np.histogram(angles, bins=ANGLE_EDGES)[0].astype(float) * 0.01
    errors = [accumulated_error(circuit, noise_profile)]
    if feature_set == "mitigation2666":
        by_gate = dict.fromkeys(error_gates, 0.0)
        for item in circuit.data:
            name = item.operation.name
            if name in by_gate:
                qargs = tuple(circuit.find_bit(q).index for q in item.qubits)
                by_gate[name] += float(noise_profile.gate_errors.get((name, qargs), 0.0))
        errors = [by_gate[g] for g in error_gates]
    common = [
        *errors,
        *gate_counts,
        *angle_counts.tolist(),
        float(circuit.depth() or 0) * 0.01,
        float(circuit.width()) * 0.01,
    ]
    if feature_set == "qemos_cz_v1":
        common.extend([float(counts.get("cz", 0)) * 0.01, _cz_error(circuit, noise_profile)])
    common = np.asarray(common, dtype=float)

    rows = []
    for state in states:
        rows.append(
            np.concatenate(
                [
                    common,
                    np.asarray(
                        [
                            probabilities.get(state, 0.0),
                            int(state, 2) * 0.01,
                            num_bits * 0.01,
                        ]
                    ),
                ]
            )
        )
    matrix = np.asarray(rows, dtype=float)
    if matrix.shape[1] != len(names):
        raise RuntimeError("Internal ML feature schema mismatch.")
    return matrix, states
