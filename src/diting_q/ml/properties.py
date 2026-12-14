# SPDX-License-Identifier: GPL-3.0-only
"""把 Qiskit BackendV2 或 QEM_ml 旧属性字典转换为 ``NoiseProfile``。"""

from __future__ import annotations

import ast
import re

from .types import NoiseProfile

__all__ = ["noise_profile_from_backend", "noise_profile_from_legacy_properties", "noise_profile_from_tianyan"]


def _backend_name(backend) -> str:
    name = getattr(backend, "name", "unknown")
    return str(name() if callable(name) else name)


def noise_profile_from_backend(backend) -> NoiseProfile:
    """从 Qiskit BackendV2 的 ``target`` 提取当前校准错误率。"""
    target = getattr(backend, "target", None)
    if target is None:
        raise TypeError("`backend` must expose a Qiskit BackendV2 `target`.")

    gate_errors = {}
    readout_errors = {}
    for name in target.operation_names:
        try:
            entries = target[name]
        except KeyError:
            continue
        for qargs, props in entries.items():
            if qargs is None or props is None:
                continue
            error = getattr(props, "error", None)
            if error is None:
                continue
            qubits = tuple(int(q) for q in qargs)
            if name == "measure" and len(qubits) == 1:
                readout_errors[qubits[0]] = float(error)
            elif name not in {"delay", "barrier"}:
                gate_errors[(str(name), qubits)] = float(error)
    return NoiseProfile(gate_errors, readout_errors, _backend_name(backend))


def noise_profile_from_legacy_properties(properties: dict) -> NoiseProfile:
    """读取原 ``QEM_ml/data/properties.json`` 风格的 BackendV1 属性字典。"""
    if not isinstance(properties, dict):
        raise TypeError("`properties` must be a dict.")
    gate_errors = {}
    for key, value in properties.get("gate_props", {}).items():
        if not isinstance(value, dict) or value.get("gate_error") is None:
            continue
        parts = str(key).split("_")
        try:
            qargs = tuple(int(item) for item in parts[1:])
        except ValueError:
            continue
        if qargs:
            gate_errors[(parts[0], qargs)] = float(value["gate_error"])

    readout_errors = {}
    for key, value in properties.get("qubits_props", {}).items():
        if isinstance(value, dict) and value.get("readout_error") is not None:
            readout_errors[int(key)] = float(value["readout_error"])
    return NoiseProfile(
        gate_errors=gate_errors,
        readout_errors=readout_errors,
        name=str(properties.get("name", "legacy")),
    )


def noise_profile_from_tianyan(properties: dict, *, units: str, name: str = "tianyan") -> NoiseProfile:
    """Convert the source project's exported Tianyan calibration dictionary.

    Required keys: singleQubit_error, CZ_error, singleQubit_readoutError. Units
    must be declared as 'percent' or 'probability'; physical indices are kept.
    Generic single-qubit errors apply to rx/ry/sx, X uses twice that error, and
    virtual RZ is zero. This is an explicit approximate noise-feature model,
    not a substitute for gate-specific calibration. CZ edges are undirected;
    CX errors are not inferred (compile execution circuits to CZ first).
    """
    if not isinstance(properties, dict):
        raise TypeError("properties must be a dictionary.")
    if units not in {"percent", "probability"}:
        raise ValueError("Declare units='percent' or units='probability'.")
    required = ("singleQubit_error", "CZ_error", "singleQubit_readoutError")
    if any(key not in properties for key in required):
        raise ValueError(f"Tianyan snapshot needs fields {required}.")
    scale = 0.01 if units == "percent" else 1.0

    def qubit(key):
        text = str(key)
        if not re.fullmatch(r"Q?\d+", text):
            raise ValueError(f"Invalid physical qubit key: {key!r}")
        return int(text.removeprefix("Q"))

    gates = {}
    for key, error in properties[required[0]].items():
        q, value = qubit(key), float(error) * scale
        for gate in ("rx", "ry", "sx"):
            gates[(gate, (q,))] = value
        gates[("x", (q,))] = 2 * value
        gates[("rz", (q,))] = 0.0
    for key, error in properties[required[1]].items():
        if isinstance(key, tuple):
            pair = key
        else:
            text = str(key)
            if text.startswith(("(", "[")):
                pair = ast.literal_eval(text)
            else:
                pair = text.split("_")
        if len(pair) != 2:
            raise ValueError(f"Invalid CZ edge {key!r}.")
        a, b = (qubit(k) for k in pair)
        if a == b:
            raise ValueError("CZ calibration requires two different qubits.")
        gates[("cz", (a, b))] = gates[("cz", (b, a))] = float(error) * scale
    readout = {qubit(q): float(e) * scale for q, e in properties[required[2]].items()}
    return NoiseProfile(gates, readout, name)
