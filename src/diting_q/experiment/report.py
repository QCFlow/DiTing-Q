# SPDX-License-Identifier: GPL-3.0-only
"""Tabular exports for completed experiment analyses."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .storage import ExperimentStore
from diting_q.techniques import technique_label


def analysis_rows(store: ExperimentStore) -> list[dict]:
    specs = {item.analysis_id: item for item in store.manifest.analyses}
    runs = {item.run_id: item for item in store.manifest.runs}
    results = store.latest_results()
    rows = []
    for analysis_id, result in store.latest_analysis_results().items():
        spec = specs[analysis_id]
        input_run = runs[spec.input_run_ids[0]] if spec.input_run_ids else None
        input_result = results.get(spec.input_run_ids[0]) if spec.input_run_ids else None
        execution_metadata = input_result.metadata if input_result else {}
        compiler_policy = execution_metadata.get("compiler_policy", input_run.parameters.get("compiler_policy", {}) if input_run else {})
        rows.append(
            {
                "block_id": spec.block_id,
                "circuit_instance_id": spec.circuit_instance_id,
                "strategy": spec.strategy,
                "techniques": technique_label('PEC-model' if spec.strategy == 'pec'
                    and 'depolarizing' in str(spec.parameters.get('representation', '')) else spec.strategy),
                "mapping_quality": input_run.mapping_quality if input_run else None,
                "num_qubits": input_run.num_qubits if input_run else None,
                "depth_level": input_run.depth_level if input_run else None,
                "circuit_family": input_run.circuit_family if input_run else None,
                "observable": result.metrics.get("observable"),
                "compiler_topology": compiler_policy.get("topology"),
                "compiler_optimization_level": compiler_policy.get("optimization_level"),
                "compiled_depth": execution_metadata.get("compiled_depth"),
                "compiled_size": execution_metadata.get("compiled_size"),
                "compiled_two_qubit_count": execution_metadata.get("compiled_two_qubit_count"),
                "status": result.status,
                "expectation": result.expectation,
                "ideal_expectation": result.metrics.get("ideal_expectation"),
                "absolute_error": result.metrics.get("absolute_error"),
                "raw_absolute_error": result.metrics.get("raw_absolute_error"),
                "hellinger_distance": result.metrics.get("hellinger_distance"),
                "hellinger_fidelity": result.metrics.get("hellinger_fidelity"),
                "total_input_shots": result.metrics.get("total_input_shots"),
                "calibration_shots": result.metrics.get("calibration_shots"),
                "total_shots_including_calibration": result.metrics.get("total_shots_including_calibration"),
                "cdr_training_count": result.metrics.get("cdr_training_count"),
                "cdr_residual_dof": result.metrics.get("cdr_residual_dof"),
                "cdr_training_rmse": result.metrics.get("cdr_training_rmse"),
                "cdr_design_condition": result.metrics.get("cdr_design_condition"),
                "cdr_response_slope": result.metrics.get("cdr_response_slope"),
                "cdr_response_intercept": result.metrics.get("cdr_response_intercept"),
                "cdr_structure_coverage_distance": result.metrics.get("cdr_structure_coverage_distance"),
                "pt_variant_count": result.metrics.get("pt_variant_count"),
                "pt_variant_variance": result.metrics.get("pt_variant_variance"),
                "pt_variant_range": result.metrics.get("pt_variant_range"),
                "error": result.error,
            }
        )
    return sorted(rows, key=lambda row: (row["block_id"], row["circuit_instance_id"], row["strategy"]))


def strategy_rows(store: ExperimentStore) -> list[dict]:
    grouped = defaultdict(list)
    for row in analysis_rows(store):
        if row["status"] == "succeeded" and row["absolute_error"] is not None:
            grouped[row["strategy"]].append(row)
    summary = []
    for strategy, rows in grouped.items():
        improved = sum(
            float(row["absolute_error"]) < float(row["raw_absolute_error"])
            for row in rows
            if row["raw_absolute_error"] is not None
        )
        hellinger = [
            float(row["hellinger_distance"])
            for row in rows
            if row["hellinger_distance"] is not None
        ]
        summary.append(
            {
                "strategy": strategy,
                "n": len(rows),
                "mean_absolute_error": mean(float(row["absolute_error"]) for row in rows),
                "mean_hellinger_distance": mean(hellinger) if hellinger else None,
                "mean_hellinger_fidelity": mean(float(row['hellinger_fidelity']) for row in rows
                    if row['hellinger_fidelity'] is not None) if any(row['hellinger_fidelity'] is not None for row in rows) else None,
                "improved_over_raw": improved,
                "improvement_rate": improved / len(rows),
            }
        )
    return sorted(summary, key=lambda row: row["mean_absolute_error"])


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def export_reports(store: ExperimentStore) -> tuple[Path, Path]:
    """Write detailed and strategy-level CSV files into the experiment directory."""

    detail_path = store.root / "analysis_summary.csv"
    strategy_path = store.root / "strategy_summary.csv"
    _write_csv(detail_path, analysis_rows(store))
    _write_csv(strategy_path, strategy_rows(store))
    return detail_path, strategy_path
