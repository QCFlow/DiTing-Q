# SPDX-License-Identifier: GPL-3.0-only
"""Circuit-level datasets shared by Qiskit, Tianyan, and offline ML-QEM.

Legacy plain-data records follow mitigation_2666/module/train.py. New datasets
use versioned JSON/QASM, not pickle. No old package is imported or executed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
import pickle

from qiskit import QuantumCircuit, qasm2

from diting_q.io import loads_qasm

from .circuits import ideal_probabilities, validate_circuit
from .features import normalize_distribution
from .types import NoiseProfile, TrainingSample

DATASET_FORMAT = "diting-q-ml-dataset/1.0"
_LEGACY_DATASET_FORMAT = "myqem-ml-dataset/1.0"
_DATASET_FORMATS = {DATASET_FORMAT, _LEGACY_DATASET_FORMAT,
                    DATASET_FORMAT.replace("-q-", "-qem-")}


def circuit_fingerprint(circuit: QuantumCircuit) -> str:
    """Hash executable QASM, ignoring circuit name/metadata but keeping bit order."""
    validate_circuit(circuit)
    # QASM omits name, metadata and transpiler layout; physical wire indices and
    # classical measurement mapping remain encoded in the circuit itself.
    return hashlib.sha256(qasm2.dumps(circuit).encode("utf-8")).hexdigest()


def collect_training_samples(
    circuits: Sequence[QuantumCircuit], counts_executor, *,
    noise_profile: NoiseProfile | Sequence[NoiseProfile], reference_executor=None,
    group_ids: Sequence[str | None] | None = None,
) -> list[TrainingSample]:
    """Run already prepared circuits; retain the exact circuit used for features.

    ``counts_executor`` must not recompile/map the circuit. A supplied reference
    executor returns ideal counts/probabilities in the same classical-bit order.
    Otherwise use an exact local reference on the active wires. Exceptions
    propagate immediately; completed records can be saved by the caller.
    """
    if not circuits:
        raise ValueError("circuits must not be empty.")
    if not callable(counts_executor) or (reference_executor is not None and not callable(reference_executor)):
        raise TypeError("Executors must be callable.")
    profiles = [noise_profile] * len(circuits) if isinstance(noise_profile, NoiseProfile) else list(noise_profile)
    if len(profiles) != len(circuits) or any(not isinstance(p, NoiseProfile) for p in profiles):
        raise ValueError("Provide one NoiseProfile per circuit.")
    groups = [None] * len(circuits) if group_ids is None else list(group_ids)
    if len(groups) != len(circuits) or any(g is not None and (not isinstance(g, str) or not g) for g in groups):
        raise ValueError("Provide one nonempty group string (or None) per circuit.")
    # Validate all inputs before starting potentially costly platform execution.
    for circuit in circuits:
        validate_circuit(circuit)
    samples = []
    for circuit, profile, group in zip(circuits, profiles, groups):
        snapshot = circuit.copy()
        ideal = (ideal_probabilities(snapshot) if reference_executor is None
                 else reference_executor(snapshot.copy()))
        noisy = counts_executor(snapshot.copy())
        width = snapshot.num_clbits or snapshot.num_qubits
        samples.append(TrainingSample(snapshot, normalize_distribution(noisy, num_bits=width),
                                      normalize_distribution(ideal, num_bits=width), profile, group))
    return samples


def _profile_record(profile: NoiseProfile) -> dict:
    return {"name": profile.name,
            "gate_errors": [[gate, list(qubits), float(error)]
                            for (gate, qubits), error in sorted(profile.gate_errors.items())],
            "readout_errors": {str(q): float(error) for q, error in profile.readout_errors.items()},
            "provider_data": profile.provider_data}


def _profile_from_record(record) -> NoiseProfile:
    return NoiseProfile({(gate, tuple(qubits)): float(error) for gate, qubits, error in record["gate_errors"]},
                        {int(q): float(e) for q, e in record["readout_errors"].items()}, str(record["name"]),
                        provider_data=record.get("provider_data"))


def save_samples(samples: Sequence[TrainingSample], path: str | Path, *, metadata=None) -> Path:
    """Save self-contained UTF-8 JSON with QASM2 and each sample's calibration."""
    if not samples or any(not isinstance(s, TrainingSample) for s in samples):
        raise ValueError("Provide nonempty TrainingSample records.")
    records = []
    for sample in samples:
        width = sample.circuit.num_clbits or sample.circuit.num_qubits
        records.append({"circuit": qasm2.dumps(sample.circuit),
                        "noisy_counts": normalize_distribution(sample.noisy_counts, num_bits=width),
                        "ideal_counts": normalize_distribution(sample.ideal_counts, num_bits=width),
                        "noise_profile": _profile_record(sample.noise_profile),
                        "group_id": sample.group_id})
    path = Path(path)
    payload = json.dumps({"format": DATASET_FORMAT, "metadata": metadata or {}, "samples": records},
                         ensure_ascii=False, allow_nan=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return path


def load_samples(path: str | Path) -> list[TrainingSample]:
    """Read only versioned DiTing-Q JSON. Use load_legacy_samples for old records."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("format") not in _DATASET_FORMATS or not document.get("samples"):
        raise ValueError("Unsupported or empty ML dataset.")
    samples = []
    for entry in document["samples"]:
        circuit = loads_qasm(entry["circuit"])
        validate_circuit(circuit)
        width = circuit.num_clbits or circuit.num_qubits
        samples.append(TrainingSample(circuit,
                                      normalize_distribution(entry["noisy_counts"], num_bits=width),
                                      normalize_distribution(entry["ideal_counts"], num_bits=width),
                                      _profile_from_record(entry["noise_profile"]), entry.get("group_id")))
    return samples


class _DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Legacy dataset must contain only plain dictionaries/lists/numbers/QASM strings; convert other records to JSON first.")


def load_legacy_samples(path: str | Path, *, noise_profile: NoiseProfile) -> list[TrainingSample]:
    """Import 2666 records: circuit / ideal_exp_value / noisy_exp_values_1.

    .json and data-only .pk/.pkl are supported. Global/class loading is disabled;
    saved estimator pickles are intentionally not accepted as dataset records.
    A real calibration snapshot must be supplied explicitly; filenames are not
    used to infer a backend and synthetic source properties are not substituted.
    """
    if not isinstance(noise_profile, NoiseProfile):
        raise TypeError("noise_profile must be NoiseProfile.")
    path = Path(path)
    if path.suffix.lower() == ".json":
        entries = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() in {".pk", ".pkl"}:
        with path.open("rb") as handle:
            entries = _DataOnlyUnpickler(handle).load()
    else:
        raise ValueError("Legacy datasets must be .json, .pk or .pkl.")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty legacy record list.")
    samples = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise TypeError("Legacy records must be mappings.")
        try:
            circuit = loads_qasm(entry["circuit"])
            validate_circuit(circuit)
            width = circuit.num_clbits or circuit.num_qubits
            samples.append(TrainingSample(circuit,
                                          normalize_distribution(entry["noisy_exp_values_1"], num_bits=width),
                                          normalize_distribution(entry["ideal_exp_value"], num_bits=width), noise_profile))
        except ValueError as exc:
            raise ValueError(f"Legacy dataset {path}, record {index}: {exc}") from exc
    return samples
