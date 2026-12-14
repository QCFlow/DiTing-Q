# SPDX-License-Identifier: GPL-3.0-only
"""Native RPhi/CZ covariates from provider metadata, without 1-F conversion.

Qiskit's RGate(theta, phi) represents OriginIR RPhi(theta, phi), in radians.
Raw T1/T2 numbers retain the provider's unspecified units. Matrix entries keep
their raw indices; this encoder does not assume a readout-matrix orientation.
"""
from __future__ import annotations

import math
import numpy as np
from qiskit.circuit.library import RGate

NATIVE_FEATURE_NAMES = (
    "gate_count_r", "gate_count_cz", "circuit_depth", "active_width", "measured_width",
    *(f"r_theta_bin_{i}" for i in range(8)),
    *(f"r_phi_bin_{i}" for i in range(8)),
    *(f"reported_single_gate_fidelity_{s}" for s in ("mean", "min", "max", "zero_count")),
    *(f"reported_cz_edge_weight_{s}" for s in ("mean", "min", "max")),
    *(f"reported_readout_fidelity_{s}" for s in ("mean", "min", "max")),
    *(f"reported_{field}_{s}" for field in ("T1", "T2") for s in ("mean", "min", "max")),
    *(f"reported_fidelity_matrix_{i}{j}_mean" for i in range(2) for j in range(2)),
    # Keep observed probability at -3, as required by residual training.
    "noisy_probability", "state_decimal", "num_bits",
)


def _statistics(values):
    # Zero here encodes an empty gate class. Its gate count is also an input;
    # it is never interpreted as a missing calibration or zero physical error.
    return [float(np.mean(values)), float(min(values)), float(max(values))] if values else [0., 0., 0.]


def check_provider_circuit(circuit, snapshot):
    """Reject unavailable wires, absent CZ edges and nonnative gates."""
    if not isinstance(snapshot, dict) or snapshot.get("schema") != "wkqem-provider-snapshot/1":
        raise ValueError("Native features require a wkqem-provider-snapshot/1 snapshot.")
    if snapshot.get("source") != "provider_api_response":
        raise ValueError("Native features require provider-reported metadata.")
    available = set(snapshot["available_qubits"])
    qubits = snapshot["qubit_params"]
    edges = {(int(a), int(b)): float(w) for a, b, w in snapshot["directed_edges"]}
    measured = set()
    for item in circuit.data:
        name = item.operation.name
        if name == "barrier":
            continue
        wires = tuple(circuit.find_bit(q).index for q in item.qubits)
        if name not in {"r", "cz", "measure"}:
            raise ValueError(f"Nonnative instruction in provider features: {name}.")
        if any(q not in available or str(q) not in qubits for q in wires):
            raise ValueError(f"Unavailable or uncharacterized physical wire: {wires}.")
        if name == "cz" and wires not in edges:
            raise ValueError(f"CZ edge absent from provider topology: {wires}.")
        if name == "r" and (not isinstance(item.operation, RGate) or len(item.operation.params) != 2 or
                             any(not math.isfinite(float(p)) for p in item.operation.params)):
            raise ValueError("RPhi requires two finite radian parameters.")
        if name == "measure":
            measured.update(wires)
    if not measured:
        raise ValueError("Native provider features require terminal measurements.")
    return qubits, edges, measured


def encode_provider_features(circuit, noisy_counts, profile, *, include_all_states=True):
    from .features import normalize_distribution

    qubits, edges, measured = check_provider_circuit(circuit, profile.provider_data)
    probabilities = normalize_distribution(noisy_counts, num_bits=circuit.num_clbits)
    states = ([format(i, f"0{circuit.num_clbits}b") for i in range(2**circuit.num_clbits)]
              if include_all_states else sorted(probabilities, key=lambda s: int(s, 2)))
    singles, doubles, thetas, phis, active = [], [], [], [], set()
    for item in circuit.data:
        name = item.operation.name
        if name == "barrier":
            continue
        wires = tuple(circuit.find_bit(q).index for q in item.qubits)
        active.update(wires)
        if name == "r":
            singles.append(float(qubits[str(wires[0])]["SingleGateFidelity"]))
            theta, phi = map(float, item.operation.params)
            thetas.append((theta + np.pi) % (2 * np.pi) - np.pi)
            phis.append((phi + np.pi) % (2 * np.pi) - np.pi)
        elif name == "cz":
            doubles.append(edges[wires])
    readouts = [qubits[str(q)] for q in sorted(measured)]
    common = [float(len(singles)), float(len(doubles)), float(circuit.depth() or 0),
              float(len(active)), float(len(measured))]
    for angles in (thetas, phis):
        common.extend(np.histogram(angles, bins=np.linspace(-np.pi, np.pi, 9))[0].astype(float))
    common.extend(_statistics(singles))
    common.append(float(sum(v == 0 for v in singles)))
    common.extend(_statistics(doubles))
    common.extend(_statistics([float(q["ReadoutFidelity"]) for q in readouts]))
    for field in ("T1", "T2"):
        common.extend(_statistics([float(qubits[str(q)][field]) for q in sorted(active)]))
    common.extend(float(np.mean([q["FidelityMat"][i][j] for q in readouts]))
                  for i in range(2) for j in range(2))
    matrix = np.asarray([common + [probabilities.get(s, 0.), float(int(s, 2)), float(circuit.num_clbits)]
                         for s in states], dtype=float)
    if matrix.shape != (len(states), len(NATIVE_FEATURE_NAMES)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid or nonfinite native provider feature matrix.")
    return matrix, states
