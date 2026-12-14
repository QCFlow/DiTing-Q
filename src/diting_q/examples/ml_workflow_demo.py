# SPDX-License-Identifier: GPL-3.0-only
"""Fused mitigation_2666 workflow: collect, save, train, reload, independent test.

Run ``python -m diting_q.examples.ml_workflow_demo --output-dir <directory>``.
The synthetic local noise is an interface demonstration, not Tianyan evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from diting_q.ml import (
    NoiseProfile, collect_training_samples, evaluate_model, generate_training_circuits,
    load_model, save_model, save_samples, split_samples, train_random_forest,
)
from diting_q.interfaces import QiskitExecutor


def create_demo_executor(*, shots=2048, seed=3407):
    """Return (executor, profile) for a bounded, explicitly synthetic Aer backend."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.008, 1), ["rx", "ry", "h"])
    noise.add_all_qubit_quantum_error(depolarizing_error(0.04, 2), ["cx"])
    noise.add_all_qubit_readout_error(ReadoutError([[0.94, 0.06], [0.12, 0.88]]))
    backend = AerSimulator(noise_model=noise)
    profile = NoiseProfile(
        {(g, (q,)): (0.0 if g == "rz" else 0.004)
         for q in range(8) for g in ("rx", "ry", "rz", "h")}
        | {("cx", (a, b)): 0.03 for a in range(8) for b in range(8) if a != b},
        {q: 0.09 for q in range(8)}, "synthetic-aer-demo",
    )
    executor = QiskitExecutor(backend, shots=shots,
                              transpile_options={"basis_gates": ["rx", "ry", "rz", "h", "cx"],
                                                 "seed_transpiler": seed},
                              run_options={"seed_simulator": seed})
    return executor, profile


def run_demo(output_dir, *, shots=2048, seed=3407, num_circuits=40):
    executor, profile = create_demo_executor(shots=shots, seed=seed)
    logical = generate_training_circuits((2, 3), num_circuits=num_circuits,
                                         min_depth=2, max_depth=5, random_state=seed)
    prepared = [executor.prepare(c) for c in logical]
    samples = collect_training_samples(prepared, executor, noise_profile=profile)
    training, testing = split_samples(samples, random_state=seed)
    root = Path(output_dir)
    save_samples(training, root / "train.json", metadata={"shots": shots, "seed": seed})
    save_samples(testing, root / "test.json", metadata={"shots": shots, "seed": seed})
    model = train_random_forest(training, feature_set="mitigation2666", n_estimators=100,
                                 random_state=seed, n_jobs=1)
    save_model(model, root / "model.pkl")
    restored = load_model(root / "model.pkl", trusted=True)
    report = evaluate_model(restored, testing)
    assert report == evaluate_model(model, testing)
    (root / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"training_circuits": len(training), "feature_set": model.diting_q_feature_set_,
                      "test": report["summary"]}, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num-circuits", type=int, default=40, help="circuits per width")
    args = parser.parse_args()
    run_demo(args.output_dir, shots=args.shots, seed=args.seed, num_circuits=args.num_circuits)


if __name__ == "__main__":
    main()
