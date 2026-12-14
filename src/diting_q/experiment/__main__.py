# SPDX-License-Identifier: GPL-3.0-only
"""Create a default phase-1/phase-2 experiment directory."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .design import build_phase12_manifest
from .local import LocalExperimentRunner
from .report import export_reports, strategy_rows
from .storage import ExperimentStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="new experiment directory")
    parser.add_argument("--experiment-id", default="tianyan-diting-q-phase12")
    parser.add_argument("--machine", default="tianyan287")
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--local-pilot",
        action="store_true",
        help="run a bounded four-family, one-block Aer pilot and analyse it",
    )
    args = parser.parse_args()

    output = Path(args.output)
    if (output / ExperimentStore.MANIFEST_NAME).is_file():
        store = ExperimentStore.open(output)
        manifest = store.manifest
    else:
        options = {}
        if args.local_pilot:
            options = {
                "blocks": ("local-block-001",),
                "num_qubits": (3,),
                "depth_levels": ("low",),
                "mapping_qualities": ("good",),
                "pt_variants": 2,
                "cdr_training_circuits": 3,
            }
        manifest = build_phase12_manifest(
            experiment_id=args.experiment_id,
            machine=args.machine,
            shots=args.shots,
            seed=args.seed,
            **options,
        )
        store = ExperimentStore.create(output, manifest)
    hardware_runs = [run for run in manifest.runs if run.executor_kind == "tianyan"]
    stages = Counter(run.stage for run in manifest.runs)
    print(f"experiment: {manifest.experiment_id}")
    print(f"store: {store.root.resolve()}")
    print(f"runs: {len(manifest.runs)} ({dict(stages)})")
    print(f"analyses: {len(manifest.analyses)}")
    print(f"planned hardware shots: {sum(run.shots for run in hardware_runs):,}")
    if args.local_pilot:
        runner = LocalExperimentRunner(store)
        run_ok, run_failed = runner.run_pending()
        analysis_ok, analysis_failed = runner.analyse_ready()
        detail_path, strategy_path = export_reports(store)
        print(f"local executions: succeeded={run_ok}, failed={run_failed}")
        print(f"local analyses: succeeded={analysis_ok}, failed={analysis_failed}")
        print(f"reports: {detail_path.name}, {strategy_path.name}")
        print("strategy ranking (mean absolute error):")
        for row in strategy_rows(store):
            print(
                f"  {row['strategy']:<8} {row['mean_absolute_error']:.6f} "
                f"(improved {row['improved_over_raw']}/{row['n']})"
            )


if __name__ == "__main__":
    main()
