# SPDX-License-Identifier: GPL-3.0-only
"""Seeded randomized-block design for phase 1 and phase 2."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any, Iterable, Sequence

import numpy as np

from diting_q.rem import balanced_calibration_states

from .schema import AnalysisSpec, ExperimentManifest, RunSpec, utc_now


def _stable_id(prefix: str, payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def _nonempty(values: Iterable[Any], name: str) -> tuple[Any, ...]:
    result = tuple(values)
    if not result:
        raise ValueError(f"{name} must contain at least one value")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicate values")
    return result


def build_phase12_manifest(
    *,
    experiment_id: str = "tianyan-diting-q-phase12",
    machine: str = "tianyan287",
    blocks: Sequence[str] = ("block-001", "block-002", "block-003"),
    circuit_families: Sequence[str] = ("ghz", "qft", "qaoa", "mirror"),
    num_qubits: Sequence[int] = (3, 5),
    depth_levels: Sequence[str] = ("low", "medium", "high"),
    mapping_qualities: Sequence[str] = ("good", "medium", "poor"),
    shots: int = 4096,
    scale_factors: Sequence[float] = (1.0, 2.0, 3.0),
    pt_variants: int = 8,
    cdr_training_circuits: int = 10,
    pec_samples: int = 8,
    pec_noise_level: float = 0.02,
    seed: int = 3407,
) -> ExperimentManifest:
    """Return the default phase-1/phase-2 execution and analysis manifest.

    A calibration period is the statistical block. Each base circuit occurs once
    in every block. Mapping quality follows a cyclic crossover, giving each base
    circuit every mapping stratum across the default three-block experiment.
    Within each block, executable jobs are seeded and randomized; fixed start,
    middle, and end sentinel runs retain their drift-monitoring positions.
    """

    blocks = _nonempty(blocks, "blocks")
    families = _nonempty(circuit_families, "circuit_families")
    widths = tuple(int(value) for value in _nonempty(num_qubits, "num_qubits"))
    depths = _nonempty(depth_levels, "depth_levels")
    mappings = _nonempty(mapping_qualities, "mapping_qualities")
    scales = tuple(float(value) for value in _nonempty(scale_factors, "scale_factors"))
    if not experiment_id:
        raise ValueError("experiment_id must not be empty")
    if not machine:
        raise ValueError("machine must not be empty")
    if shots < 1 or any(width < 1 for width in widths):
        raise ValueError("shots and num_qubits values must be positive")
    if scales[0] != 1.0 or any(scale < 1.0 for scale in scales):
        raise ValueError("scale_factors must start at 1.0 and all be >= 1.0")
    # Mapping strata are crossed with calibration blocks.  A three-level mapping
    # factor can therefore be replicated over an arbitrary number of blocks;
    # when blocks are not a multiple of strata, the seeded cyclic assignment is
    # still valid but should be reported as an unbalanced final block.
    if pt_variants < 1 or cdr_training_circuits < 1 or pec_samples < 1:
        raise ValueError("pt_variants, cdr_training_circuits and pec_samples must be positive")
    if not 0.0 <= pec_noise_level < 0.75:
        raise ValueError("pec_noise_level must be in [0, 0.75)")

    base_cells = [
        (family, width, depth)
        for family in families
        for width in widths
        for depth in depths
    ]
    if len(base_cells) % len(mappings):
        raise ValueError("base circuit count must be divisible by the number of mapping strata")

    rng = np.random.default_rng(seed)
    all_runs: list[RunSpec] = []
    analyses: list[AnalysisSpec] = []

    for block_index, block_id in enumerate(blocks):
        block_runs: list[RunSpec] = []
        config_start = _stable_id("run", [experiment_id, block_id, "config", "start"])
        block_runs.append(
            RunSpec(
                run_id=config_start,
                stage="noise_characterization",
                block_id=block_id,
                executor_kind="tianyan",
                job_kind="config_snapshot",
                strategy_component="noise_snapshot",
                tags=("phase1", "pre_block"),
            )
        )

        calibration_by_cell: dict[tuple[int, str], tuple[str, ...]] = {}
        for width in widths:
            prep_states = balanced_calibration_states(width)
            for mapping in mappings:
                calibration_ids: list[str] = []
                for prep_index, prep_state in enumerate(prep_states):
                    run_id = _stable_id(
                        "run", [experiment_id, block_id, "rem", width, mapping, prep_state]
                    )
                    calibration_ids.append(run_id)
                    block_runs.append(
                        RunSpec(
                            run_id=run_id,
                            stage="noise_characterization",
                            block_id=block_id,
                            executor_kind="tianyan",
                            job_kind="circuit",
                            num_qubits=width,
                            mapping_quality=mapping,
                            strategy_component="rem_calibration",
                            shots=shots,
                            seed=seed + prep_index,
                            dependencies=(config_start,),
                            parameters={"prep_state": prep_state, "prep_set": "balanced"},
                            tags=("phase1", "readout"),
                        )
                    )
                calibration_by_cell[(width, mapping)] = tuple(calibration_ids)

        for mapping in mappings:
            for probe_kind in ("ramsey", "echo", "cz_isolated", "cz_parallel"):
                block_runs.append(
                    RunSpec(
                        run_id=_stable_id(
                            "run", [experiment_id, block_id, "probe", mapping, probe_kind]
                        ),
                        stage="noise_characterization",
                        block_id=block_id,
                        executor_kind="tianyan",
                        job_kind="circuit",
                        num_qubits=max(widths),
                        mapping_quality=mapping,
                        strategy_component="noise_probe",
                        shots=shots,
                        seed=seed,
                        dependencies=(config_start,),
                        parameters={"probe_kind": probe_kind},
                        tags=("phase1", "gate_or_coherence"),
                    )
                )

        for position in ("start", "middle", "end"):
            block_runs.append(
                RunSpec(
                    run_id=_stable_id("run", [experiment_id, block_id, "sentinel", position]),
                    stage="noise_characterization",
                    block_id=block_id,
                    executor_kind="tianyan",
                    job_kind="circuit",
                    circuit_instance_id="sentinel-ghz",
                    circuit_family="ghz",
                    num_qubits=min(widths),
                    depth_level="sentinel",
                    mapping_quality="good",
                    strategy_component="sentinel",
                    shots=shots,
                    seed=seed,
                    dependencies=(config_start,),
                    parameters={"position": position},
                    tags=("phase1", "drift_monitor"),
                )
            )

        randomized_cells = list(enumerate(base_cells))
        rng.shuffle(randomized_cells)
        for original_index, (family, width, depth) in randomized_cells:
            mapping = mappings[(original_index + block_index) % len(mappings)]
            circuit_id = f"{family}-q{width}-{depth}"
            key = [experiment_id, block_id, circuit_id, mapping]
            calibration_ids = calibration_by_cell[(width, mapping)]

            raw_id = _stable_id("run", [*key, "raw"])
            block_runs.append(
                RunSpec(
                    run_id=raw_id,
                    stage="strategy_screening",
                    block_id=block_id,
                    executor_kind="tianyan",
                    job_kind="circuit",
                    circuit_instance_id=circuit_id,
                    circuit_family=family,
                    num_qubits=width,
                    depth_level=depth,
                    mapping_quality=mapping,
                    strategy_component="raw",
                    shots=shots,
                    seed=seed,
                    dependencies=(config_start,),
                    tags=("phase2", "target"),
                )
            )

            zne_ids = [raw_id]
            for scale in scales[1:]:
                run_id = _stable_id("run", [*key, "zne", scale])
                zne_ids.append(run_id)
                block_runs.append(
                    RunSpec(
                        run_id=run_id,
                        stage="strategy_screening",
                        block_id=block_id,
                        executor_kind="tianyan",
                        job_kind="circuit",
                        circuit_instance_id=circuit_id,
                        circuit_family=family,
                        num_qubits=width,
                        depth_level=depth,
                        mapping_quality=mapping,
                        strategy_component="zne_scaled",
                        shots=shots,
                        seed=seed,
                        dependencies=(config_start,),
                        parameters={"scale_factor": scale, "scale_method": "random_local_folding"},
                        tags=("phase2", "target_variant"),
                    )
                )

            pt_ids: list[str] = []
            for variant in range(pt_variants):
                run_id = _stable_id("run", [*key, "pt", variant])
                pt_ids.append(run_id)
                block_runs.append(
                    RunSpec(
                        run_id=run_id,
                        stage="strategy_screening",
                        block_id=block_id,
                        executor_kind="tianyan",
                        job_kind="circuit",
                        circuit_instance_id=circuit_id,
                        circuit_family=family,
                        num_qubits=width,
                        depth_level=depth,
                        mapping_quality=mapping,
                        strategy_component="pt_variant",
                        shots=shots,
                        seed=seed + variant,
                        dependencies=(config_start,),
                        parameters={"variant_index": variant},
                        tags=("phase2", "target_variant"),
                    )
                )

            dd_id = _stable_id("run", [*key, "dd", "xy4"])
            block_runs.append(
                RunSpec(
                    run_id=dd_id,
                    stage="strategy_screening",
                    block_id=block_id,
                    executor_kind="tianyan",
                    job_kind="circuit",
                    circuit_instance_id=circuit_id,
                    circuit_family=family,
                    num_qubits=width,
                    depth_level=depth,
                    mapping_quality=mapping,
                    strategy_component="dd",
                    shots=shots,
                    seed=seed,
                    dependencies=(config_start,),
                    parameters={"sequence": "xy4", "scheduling": "alap"},
                    tags=("phase2", "target_variant"),
                )
            )

            pec_ids: list[str] = []
            for sample_index in range(pec_samples):
                run_id = _stable_id("run", [*key, "pec", sample_index])
                pec_ids.append(run_id)
                block_runs.append(
                    RunSpec(
                        run_id=run_id,
                        stage="strategy_screening",
                        block_id=block_id,
                        executor_kind="tianyan",
                        job_kind="circuit",
                        circuit_instance_id=circuit_id,
                        circuit_family=family,
                        num_qubits=width,
                        depth_level=depth,
                        mapping_quality=mapping,
                        strategy_component="pec_sample",
                        shots=shots,
                        seed=seed + sample_index,
                        dependencies=(config_start,),
                        parameters={
                            "sample_index": sample_index,
                            "num_samples": pec_samples,
                            "noise_level": pec_noise_level,
                            "representation": "local_depolarizing",
                        },
                        tags=("phase2", "target_variant", "pec"),
                    )
                )

            cdr_noisy_ids: list[str] = []
            cdr_reference_ids: list[str] = []
            for training_index in range(cdr_training_circuits):
                noisy_id = _stable_id("run", [*key, "cdr", training_index, "noisy"])
                reference_id = _stable_id("run", [*key, "cdr", training_index, "ideal"])
                cdr_noisy_ids.append(noisy_id)
                cdr_reference_ids.append(reference_id)
                parameters = {"training_index": training_index, "fraction_non_clifford": 0.1}
                block_runs.append(
                    RunSpec(
                        run_id=noisy_id,
                        stage="strategy_screening",
                        block_id=block_id,
                        executor_kind="tianyan",
                        job_kind="circuit",
                        circuit_instance_id=circuit_id,
                        circuit_family=family,
                        num_qubits=width,
                        depth_level=depth,
                        mapping_quality=mapping,
                        strategy_component="cdr_training_noisy",
                        shots=shots,
                        seed=seed + training_index,
                        dependencies=(config_start,),
                        parameters=parameters,
                        tags=("phase2", "training"),
                    )
                )
                block_runs.append(
                    RunSpec(
                        run_id=reference_id,
                        stage="strategy_screening",
                        block_id=block_id,
                        executor_kind="local",
                        job_kind="statevector_reference",
                        circuit_instance_id=circuit_id,
                        circuit_family=family,
                        num_qubits=width,
                        depth_level=depth,
                        mapping_quality=mapping,
                        strategy_component="cdr_training_ideal",
                        shots=0,
                        seed=seed + training_index,
                        dependencies=(config_start,),
                        parameters=parameters,
                        tags=("phase2", "training", "ideal_reference"),
                    )
                )

            def add_analysis(
                strategy: str,
                inputs: Sequence[str],
                calibration: Sequence[str] = (),
                parameters: dict[str, Any] | None = None,
            ) -> None:
                analyses.append(
                    AnalysisSpec(
                        analysis_id=_stable_id("analysis", [*key, strategy]),
                        block_id=block_id,
                        circuit_instance_id=circuit_id,
                        strategy=strategy,
                        input_run_ids=tuple(inputs),
                        calibration_run_ids=tuple(calibration),
                        parameters=parameters or {},
                    )
                )

            add_analysis("raw", [raw_id])
            add_analysis("rem", [raw_id], calibration_ids)
            add_analysis("zne", zne_ids, parameters={"scale_factors": list(scales)})
            add_analysis(
                "zne_rem",
                zne_ids,
                calibration_ids,
                {"scale_factors": list(scales)},
            )
            add_analysis("pt", pt_ids)
            add_analysis("pt_rem", pt_ids, calibration_ids)
            add_analysis("dd", [dd_id])
            add_analysis("dd_rem", [dd_id], calibration_ids)
            add_analysis(
                "pec",
                pec_ids,
                parameters={
                    "num_samples": pec_samples,
                    "noise_level": pec_noise_level,
                    "representation": "local_depolarizing",
                },
            )
            add_analysis(
                "cdr",
                [raw_id, *cdr_noisy_ids, *cdr_reference_ids],
                parameters={"num_training_circuits": cdr_training_circuits},
            )

        block_runs.append(
            RunSpec(
                run_id=_stable_id("run", [experiment_id, block_id, "config", "end"]),
                stage="noise_characterization",
                block_id=block_id,
                executor_kind="tianyan",
                job_kind="config_snapshot",
                strategy_component="noise_snapshot",
                dependencies=(config_start,),
                tags=("phase1", "post_block"),
            )
        )

        start_items = [run for run in block_runs if "pre_block" in run.tags]
        end_items = [run for run in block_runs if "post_block" in run.tags]
        sentinel_start = [run for run in block_runs if run.parameters.get("position") == "start"]
        sentinel_middle = [run for run in block_runs if run.parameters.get("position") == "middle"]
        sentinel_end = [run for run in block_runs if run.parameters.get("position") == "end"]
        fixed_ids = {
            run.run_id
            for run in [*start_items, *end_items, *sentinel_start, *sentinel_middle, *sentinel_end]
        }
        movable = [run for run in block_runs if run.run_id not in fixed_ids]
        rng.shuffle(movable)
        midpoint = len(movable) // 2
        ordered = [
            *start_items,
            *sentinel_start,
            *movable[:midpoint],
            *sentinel_middle,
            *movable[midpoint:],
            *sentinel_end,
            *end_items,
        ]
        all_runs.extend(replace(run, run_order=index + 1) for index, run in enumerate(ordered))

    metadata = {
        "title": "Tianyan + DiTing-Q phase 1/2 experiment",
        "machine": machine,
        "design": "randomized complete blocks with balanced cyclic mapping crossover",
        "experimental_unit": "circuit_instance x mapping_stratum x calibration_block",
        "technical_replicate": "shots within one run",
        "blocks": list(blocks),
        "mapping_qualities": list(mappings),
        "base_circuit_count": len(base_cells),
        "shots_per_hardware_circuit": shots,
        "strategy_scope": ["raw", "rem", "zne", "pec", "pt", "dd", "cdr", "ml"],
        "pec_samples_per_cell": pec_samples,
        "pec_noise_level": pec_noise_level,
        "deferred": ["ai_router_and_fusion"],
    }
    return ExperimentManifest(
        experiment_id=experiment_id,
        created_at=utc_now(),
        random_seed=seed,
        runs=tuple(all_runs),
        analyses=tuple(analyses),
        metadata=metadata,
    )
