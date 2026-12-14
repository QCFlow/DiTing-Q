# SPDX-License-Identifier: GPL-3.0-only
"""Bounded Aer execution and post-processing for phase-1/phase-2 dry runs."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.transpiler import CouplingMap
from qiskit.quantum_info import Statevector

if TYPE_CHECKING:
    from qiskit_aer import AerSimulator

from diting_q.cdr import combine_results as combine_cdr
from diting_q.pec import combine_results as combine_pec
from diting_q.pt import combine_results as combine_pt
from diting_q.rem import (
    expectation_from_counts,
    inverse_confusion_matrix_from_calibration_set,
    mitigate_measurements,
)
from diting_q.zne import combine_results as combine_zne
from diting_q.distributions import canonical_counts, normalize_distribution
from diting_q.metrics import hellinger_distance, hellinger_fidelity

from .circuits import (
    apply_observable_measurement_basis,
    base_circuit_for_run,
    build_benchmark_circuit,
    default_pauli,
    validate_observable,
)
from .materialize import materialize_pec_bundle, materialize_run
from .schema import AnalysisResultRecord, ResultRecord, RunSpec
from .storage import ExperimentStore

LOCAL_NOISE = {
    "good": {"p1q": 0.001, "p2q": 0.015, "p0": 0.020, "p1": 0.030},
    "medium": {"p1q": 0.003, "p2q": 0.035, "p0": 0.040, "p1": 0.060},
    "poor": {"p1q": 0.006, "p2q": 0.070, "p0": 0.070, "p1": 0.100},
}


def _simulator_seed(run_id: str, base_seed: int) -> int:
    digest = hashlib.sha256(run_id.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") + base_seed) % (2**31 - 1)


def _noise_backend(mapping_quality: str | None, noise_scale: float = 1.0) -> AerSimulator:
    """Create a synthetic backend for one pre-registered noise-time block."""
    if noise_scale <= 0:
        raise ValueError("noise_scale must be positive")
    try:
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
    except ImportError as error:
        raise ImportError(
            "Local simulation requires qiskit-aer; install 'DiTing-Q[simulation]'."
        ) from error
    profile = LOCAL_NOISE.get(mapping_quality or "good", LOCAL_NOISE["good"])
    profile = {key: min(0.999, value * noise_scale) for key, value in profile.items()}
    model = NoiseModel()
    error_1q = depolarizing_error(profile["p1q"], 1)
    error_2q = depolarizing_error(profile["p2q"], 2)
    model.add_all_qubit_quantum_error(error_1q, ["sx", "x", "rx", "ry", "h"])
    model.add_all_qubit_quantum_error(error_2q, ["cx", "cz"])
    model.add_all_qubit_readout_error(
        ReadoutError(
            [
                [1.0 - profile["p0"], profile["p0"]],
                [profile["p1"], 1.0 - profile["p1"]],
            ]
        )
    )
    return AerSimulator(noise_model=model)


def _dd_target(num_qubits: int):
    # Kept in examples because it is a synthetic target, never a Tianyan claim.
    from diting_q.examples._common import build_dd_target

    coupling = [[index, index + 1] for index in range(num_qubits - 1)]
    return build_dd_target(coupling, num_qubits=num_qubits)


def _coupling_map(num_qubits: int, topology: str | None) -> CouplingMap | None:
    """Build a small hardware-like coupling graph for local policy studies."""
    if topology in (None, "backend_default", "all_to_all"):
        return None
    if num_qubits < 2:
        return None
    if topology == "line":
        edges = [(index, index + 1) for index in range(num_qubits - 1)]
    elif topology == "ring":
        edges = [(index, (index + 1) % num_qubits) for index in range(num_qubits)]
    elif topology == "star":
        edges = [(0, index) for index in range(1, num_qubits)]
    else:
        raise ValueError(f"unsupported compiler topology: {topology!r}")
    directed = [edge for left, right in edges for edge in ((left, right), (right, left))]
    return CouplingMap(directed)


def _compiler_options(run: RunSpec, num_qubits: int) -> dict:
    """Extract reproducible Qiskit compilation policy from a run specification."""
    policy = run.parameters.get("compiler_policy", {})
    if not isinstance(policy, dict):
        raise ValueError("compiler_policy must be a dictionary")
    topology = str(policy.get("topology", "backend_default"))
    optimization_level = int(policy.get("optimization_level", 0))
    if optimization_level not in (0, 1, 2, 3):
        raise ValueError("optimization_level must be one of 0, 1, 2, 3")
    options = {
        "optimization_level": optimization_level,
        "seed_transpiler": run.seed,
        "coupling_map": _coupling_map(num_qubits, topology),
    }
    if options["coupling_map"] is not None:
        options["layout_method"] = str(policy.get("layout_method", "sabre"))
        options["routing_method"] = str(policy.get("routing_method", "sabre"))
    return options


def _pauli_for_run(run: RunSpec, num_qubits: int) -> str:
    """Read the pre-registered observable; retain the legacy default safely."""
    return validate_observable(str(run.parameters.get("observable", default_pauli(num_qubits))), num_qubits)


def _measure(circuit: QuantumCircuit, observable: str) -> QuantumCircuit:
    rotated = apply_observable_measurement_basis(circuit, observable)
    # Rebuild an unmeasured quantum-only circuit so an unused source creg does
    # not become an extra classical register when measure_all() is applied.
    measured = QuantumCircuit(rotated.num_qubits)
    measured.global_phase = rotated.global_phase
    for item in rotated.data:
        if item.clbits:
            raise ValueError('Only terminal readout is supported in local experiment circuits.')
        measured.append(item.operation, [rotated.find_bit(q).index for q in item.qubits])
    measured.measure_all()
    return measured


def _ideal_distribution(circuit: QuantumCircuit) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in Statevector.from_instruction(circuit).probabilities_dict().items()
    }


def _expectation_for_observable(counts: dict[str, float], observable: str, num_qubits: int) -> float:
    """Evaluate either a Pauli expectation or a diagonal event probability."""
    if not observable.startswith("event:"):
        # The circuit was rotated into the requested X/Y/Z basis before its
        # computational-basis measurement; all non-identity factors are now Z.
        diagonal = "".join("I" if item == "I" else "Z" for item in observable)
        return expectation_from_counts(counts, diagonal, num_qubits=num_qubits)
    pattern = observable.split(":", 1)[1]
    probabilities = _normalise(counts, num_qubits)
    return float(sum(value for bits, value in probabilities.items() if all(a == "*" or a == b for a, b in zip(pattern, bits))))


def _normalise(counts: dict[str, float], num_qubits: int) -> dict[str, float]:
    probabilities = normalize_distribution(counts, num_bits=num_qubits)
    return {
        format(index, f"0{num_qubits}b"): probabilities.get(format(index, f"0{num_qubits}b"), 0.0)
        for index in range(2**num_qubits)
    }


def _clean_counts(counts: dict[str, float], num_qubits: int) -> dict[str, float]:
    """Canonicalize Aer register-separated keys before expectation/QEM code."""
    return canonical_counts(counts, num_bits=num_qubits)


def _hellinger(left: dict[str, float], right: dict[str, float]) -> float:
    return hellinger_distance(left, right)


def _structure_vector(circuit: QuantumCircuit) -> np.ndarray:
    """Small parameter-sensitive summary for CDR coverage probes."""
    counts = circuit.count_ops(); size = max(1, circuit.size())
    two_qubit = sum(value for name, value in counts.items() if name in {"cx", "cz", "swap", "ecr", "cp", "rxx", "ryy", "rzz"})
    rotations = sum(value for name, value in counts.items() if name in {"rx", "ry", "rz", "p", "u", "u1", "u2", "u3"})
    angles = []
    for item in circuit.data:
        for parameter in item.operation.params:
            try:
                angles.append(float(parameter))
            except (TypeError, ValueError):
                continue
    mean_angle = float(np.mean(np.abs(angles))) if angles else 0.0
    std_angle = float(np.std(angles)) if angles else 0.0
    return np.asarray((float(circuit.depth() or 0), float(size), float(two_qubit), float(rotations) / size,
                       float(counts.get("h", 0)) / size, mean_angle, std_angle))


def _coverage_distance(target: QuantumCircuit, training: list[QuantumCircuit]) -> float:
    target_vector = _structure_vector(target)
    distances = [np.mean(np.abs(target_vector - _structure_vector(item)) / (1.0 + np.abs(target_vector))) for item in training]
    return float(np.mean(distances)) if distances else float("inf")


class LocalExperimentRunner:
    """Execute a manifest in Aer while preserving the production storage contract."""

    def __init__(self, store: ExperimentStore):
        self.store = store
        self.manifest = store.manifest
        self.run_by_id = {run.run_id: run for run in self.manifest.runs}
        self._config_start = {
            run.block_id: run.run_id
            for run in self.manifest.runs
            if "pre_block" in run.tags
        }

    def _next_attempt(self, run_id: str) -> int:
        previous = self.store.latest_results().get(run_id)
        return 1 if previous is None else previous.attempt + 1

    def _next_analysis_attempt(self, analysis_id: str) -> int:
        previous = self.store.latest_analysis_results().get(analysis_id)
        return 1 if previous is None else previous.attempt + 1

    def execute_run(self, run: RunSpec) -> ResultRecord:
        attempt = self._next_attempt(run.run_id)
        if run.job_kind == "config_snapshot":
            noise_scale = float(run.parameters.get("noise_scale", 1.0))
            snapshot = {
                "kind": "synthetic-local-noise-snapshot",
                "profiles": LOCAL_NOISE,
                "noise_scale": noise_scale,
                "provenance": {
                    "python": sys.version,
                    "platform": platform.platform(),
                    "qiskit": version("qiskit"),
                    "qiskit_aer": version("qiskit-aer"),
                    "experiment_seed": self.manifest.random_seed,
                },
            }
            artifact = self.store.write_artifact(
                run.run_id,
                "noise_snapshot.json",
                json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True),
            )
            return ResultRecord(
                run_id=run.run_id,
                status="succeeded",
                attempt=attempt,
                calibration_snapshot_id=run.run_id,
                artifacts={"noise_snapshot": artifact},
                metadata={"backend": "aer-synthetic", "result_kind": "configuration"},
            )

        target = _dd_target(run.num_qubits or 2) if run.strategy_component == "dd" else None
        circuit = materialize_run(run, dd_target=target)
        if circuit is None:
            raise RuntimeError("circuit materializer returned None for a circuit run")
        qasm_artifact = self.store.write_artifact(run.run_id, "circuit.qasm", qasm2.dumps(circuit))

        if run.executor_kind == "local":
            pauli = _pauli_for_run(run, circuit.num_qubits)
            probabilities = _ideal_distribution(apply_observable_measurement_basis(circuit, pauli))
            expectation = _expectation_for_observable(probabilities, pauli, circuit.num_qubits)
            return ResultRecord(
                run_id=run.run_id,
                status="succeeded",
                attempt=attempt,
                shots_completed=0,
                counts=probabilities,
                expectation=expectation,
                physical_qubits=tuple(range(circuit.num_qubits)),
                calibration_snapshot_id=self._config_start[run.block_id],
                artifacts={"qasm": qasm_artifact},
                metadata={"backend": "statevector", "result_kind": "probabilities"},
            )

        noise_scale = float(run.parameters.get("noise_scale", 1.0))
        backend = _noise_backend(run.mapping_quality, noise_scale)
        pauli = _pauli_for_run(run, circuit.num_qubits)
        measured = _measure(circuit, pauli)
        compiler_options = _compiler_options(run, circuit.num_qubits)
        compiled = transpile(measured, backend=backend, **compiler_options)
        simulation_seed = _simulator_seed(run.run_id, self.manifest.random_seed)
        counts = backend.run(
            compiled,
            shots=run.shots,
            seed_simulator=simulation_seed,
        ).result().get_counts()
        counts = _clean_counts(counts, circuit.num_qubits)
        expectation = _expectation_for_observable(counts, pauli, circuit.num_qubits)
        standard_error = math.sqrt(max(0.0, 1.0 - expectation**2) / run.shots)
        return ResultRecord(
            run_id=run.run_id,
            status="succeeded",
            attempt=attempt,
            backend_job_id=f"aer-{run.run_id}",
            shots_completed=int(sum(counts.values())),
            counts=counts,
            expectation=expectation,
            standard_error=standard_error,
            physical_qubits=tuple(range(circuit.num_qubits)),
            calibration_snapshot_id=self._config_start[run.block_id],
            artifacts={"qasm": qasm_artifact},
            metadata={
                "backend": "aer-synthetic",
                "mapping_quality_profile": run.mapping_quality,
                "noise_scale": noise_scale,
                "seed_simulator": simulation_seed,
                "compiler_policy": run.parameters.get("compiler_policy", {"topology": "backend_default", "optimization_level": 0}),
                "compiled_depth": compiled.depth(),
                "compiled_size": compiled.size(),
                "compiled_two_qubit_count": int(sum(count for name, count in compiled.count_ops().items() if name in {"cx", "cz", "swap", "ecr"})),
            },
        )

    def run_pending(self, *, max_runs: int | None = None) -> tuple[int, int]:
        succeeded = failed = 0
        pending = self.store.pending_runs()
        if max_runs is not None:
            pending = pending[:max_runs]
        for run in pending:
            try:
                record = self.execute_run(run)
                succeeded += 1
            except Exception as exc:  # noqa: BLE001 - persist per-run failure and continue.
                record = ResultRecord(
                    run_id=run.run_id,
                    status="failed",
                    attempt=self._next_attempt(run.run_id),
                    error=f"{type(exc).__name__}: {exc}",
                    metadata={"backend": "aer-synthetic"},
                )
                failed += 1
            self.store.append_result(record)
        return succeeded, failed

    def _counts(self, run_id: str) -> dict[str, float]:
        record = self.store.latest_results()[run_id]
        if record.status != "succeeded" or record.counts is None:
            raise ValueError(f"run {run_id} has no successful counts result")
        return dict(record.counts)

    def execute_analysis(self, analysis) -> AnalysisResultRecord:
        attempt = self._next_analysis_attempt(analysis.analysis_id)
        input_runs = [self.run_by_id[run_id] for run_id in analysis.input_run_ids]
        width = input_runs[0].num_qubits or 0
        pauli = _pauli_for_run(input_runs[0], width)
        if any(_pauli_for_run(run, width) != pauli for run in input_runs):
            raise ValueError("one mitigation analysis cannot combine runs measured in different Pauli bases")
        raw_counts = self._counts(analysis.input_run_ids[0])
        raw_expectation = _expectation_for_observable(raw_counts, pauli, width)

        calibration_inverse = None
        if analysis.calibration_run_ids:
            calibration_counts = [self._counts(run_id) for run_id in analysis.calibration_run_ids]
            prep_states = [
                str(self.run_by_id[run_id].parameters["prep_state"])
                for run_id in analysis.calibration_run_ids
            ]
            calibration_inverse = inverse_confusion_matrix_from_calibration_set(
                calibration_counts, prep_states, width
            )

        def expectation(run_id: str, *, rem: bool = False) -> float:
            counts = self._counts(run_id)
            if rem:
                if calibration_inverse is None:
                    raise ValueError("REM analysis lacks calibration data")
                counts = mitigate_measurements(counts, calibration_inverse, num_qubits=width)
            return _expectation_for_observable(counts, pauli, width)

        distribution = None
        cdr_diagnostics: dict[str, float] = {}
        pt_diagnostics: dict[str, float] = {}
        strategy = analysis.strategy
        if strategy == "raw":
            value = raw_expectation
            distribution = _normalise(raw_counts, width)
        elif strategy == "rem":
            corrected = mitigate_measurements(raw_counts, calibration_inverse, num_qubits=width)
            value = _expectation_for_observable(corrected, pauli, width)
            distribution = _normalise(corrected, width)
        elif strategy in {"zne", "zne_rem"}:
            values = [expectation(run_id, rem=strategy.endswith("rem")) for run_id in analysis.input_run_ids]
            value = combine_zne(list(analysis.parameters["scale_factors"]), values)
        elif strategy in {"pt", "pt_rem"}:
            values = [expectation(run_id, rem=strategy.endswith("rem")) for run_id in analysis.input_run_ids]
            value = combine_pt(values)
            pt_diagnostics = {"pt_variant_count": float(len(values)), "pt_variant_variance": float(np.var(values, ddof=1)) if len(values) > 1 else 0.0,
                              "pt_variant_range": float(max(values) - min(values)) if values else 0.0}
            distributions = [
                _normalise(
                    mitigate_measurements(self._counts(run_id), calibration_inverse, num_qubits=width)
                    if strategy.endswith("rem")
                    else self._counts(run_id),
                    width,
                )
                for run_id in analysis.input_run_ids
            ]
            distribution = {
                key: float(np.mean([item[key] for item in distributions]))
                for key in distributions[0]
            }
        elif strategy in {"dd", "dd_rem"}:
            value = expectation(analysis.input_run_ids[0], rem=strategy.endswith("rem"))
            counts = self._counts(analysis.input_run_ids[0])
            if strategy.endswith("rem"):
                counts = mitigate_measurements(counts, calibration_inverse, num_qubits=width)
            distribution = _normalise(counts, width)
        elif strategy == "pec":
            _, signs, norm = materialize_pec_bundle(input_runs[0])
            values = [expectation(run_id) for run_id in analysis.input_run_ids]
            value = combine_pec(values, norm, signs)
        elif strategy == "cdr":
            noisy_ids = [
                run_id
                for run_id in analysis.input_run_ids
                if self.run_by_id[run_id].strategy_component in {"raw", "cdr_training_noisy"}
            ]
            ideal_ids = [
                run_id
                for run_id in analysis.input_run_ids
                if self.run_by_id[run_id].strategy_component == "cdr_training_ideal"
            ]
            noisy_values = [expectation(run_id) for run_id in noisy_ids]
            ideal_values = [float(self.store.latest_results()[run_id].expectation) for run_id in ideal_ids]
            # CDR uses a single-scale affine map.  With only two training
            # circuits the fit interpolates exactly, so its residual supplies
            # no evidence of transfer.  Persist diagnostics for the router.
            design = np.column_stack((np.asarray(noisy_values[1:], dtype=float), np.ones(len(ideal_values))))
            coefficients, _, _, _ = np.linalg.lstsq(design, np.asarray(ideal_values, dtype=float), rcond=None)
            residual = np.asarray(ideal_values, dtype=float) - design @ coefficients
            cdr_diagnostics = {
                "cdr_training_count": float(len(ideal_values)),
                "cdr_residual_dof": float(max(0, len(ideal_values) - 2)),
                "cdr_training_rmse": float(np.sqrt(np.mean(residual**2))),
                "cdr_design_condition": float(np.linalg.cond(design)),
                "cdr_response_slope": float(coefficients[0]),
                "cdr_response_intercept": float(coefficients[1]),
                "cdr_structure_coverage_distance": _coverage_distance(
                    materialize_run(input_runs[0]),
                    [materialize_run(self.run_by_id[run_id]) for run_id in noisy_ids[1:]],
                ),
            }
            value = combine_cdr(noisy_values, ideal_values)
        else:
            raise ValueError(f"unsupported analysis strategy: {strategy}")

        first = input_runs[0]
        # QASM-backed extensions (e.g. MQTBench) carry their source path in
        # RunSpec.parameters; use the exact source circuit for the ideal target.
        ideal_circuit = apply_observable_measurement_basis(base_circuit_for_run(first), pauli)
        ideal_distribution = _normalise(_ideal_distribution(ideal_circuit), width)
        ideal_expectation = _expectation_for_observable(ideal_distribution, pauli, width)
        metrics = {
            "observable": pauli,
            "ideal_expectation": ideal_expectation,
            "absolute_error": abs(value - ideal_expectation),
            "raw_absolute_error": abs(raw_expectation - ideal_expectation),
            "total_input_shots": float(
                sum((self.store.latest_results()[run_id].shots_completed or 0) for run_id in analysis.input_run_ids)
            ),
            **cdr_diagnostics,
            **pt_diagnostics,
        }
        if distribution is not None:
            metrics["hellinger_distance"] = _hellinger(ideal_distribution, distribution)
            metrics["hellinger_fidelity"] = hellinger_fidelity(ideal_distribution, distribution)
        latest = self.store.latest_results()
        input_ids = set(analysis.input_run_ids)
        calibration_ids = set(analysis.calibration_run_ids)
        metrics['total_input_shots'] = sum(latest[key].shots_completed or 0 for key in input_ids)
        metrics['calibration_shots'] = sum(latest[key].shots_completed or 0 for key in calibration_ids)
        metrics['total_shots_including_calibration'] = sum(
            latest[key].shots_completed or 0 for key in input_ids | calibration_ids)
        return AnalysisResultRecord(
            analysis_id=analysis.analysis_id,
            status="succeeded",
            attempt=attempt,
            expectation=value,
            distribution=distribution,
            metrics=metrics,
            metadata={"backend": "aer-synthetic", "strategy": strategy,
                      "shot_accounting": "unique consumed runs; shared calibration is not additive across analyses"},
        )

    def analyse_ready(self) -> tuple[int, int]:
        succeeded = failed = 0
        for analysis in self.store.pending_analyses(ready_only=True):
            try:
                record = self.execute_analysis(analysis)
                succeeded += 1
            except Exception as exc:  # noqa: BLE001 - persist analysis failure.
                record = AnalysisResultRecord(
                    analysis_id=analysis.analysis_id,
                    status="failed",
                    attempt=self._next_analysis_attempt(analysis.analysis_id),
                    error=f"{type(exc).__name__}: {exc}",
                    metadata={"backend": "aer-synthetic", "strategy": analysis.strategy},
                )
                failed += 1
            self.store.append_analysis_result(record)
        return succeeded, failed
