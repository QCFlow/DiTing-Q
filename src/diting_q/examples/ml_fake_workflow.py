# SPDX-License-Identifier: GPL-3.0-only
"""Real Fake-backend calibration -> Aer -> train/validation/test ML-QEM.

Run from the repository root, for example:
python -m diting_q.examples.ml_fake_workflow --output-dir outputs/ml-fake-audit

Candidate configurations are fixed before any test evaluation. All results,
including degradation, are retained. No cloud backend or account is accessed.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import time

from diting_q.interfaces import QiskitExecutor
from diting_q.ml import (
    ERROR_GATES_2666, calibration_coverage, collect_training_samples, evaluate_model,
    generate_training_circuits, load_model, noise_profile_from_backend, save_model,
    save_samples, select_model, split_samples, train_random_forest,
)
from diting_q.ml.dataset import circuit_fingerprint

NATIVE_ERROR_GATES = ("id", "rz", "sx", "x", "cx")


def create_fake_executor(*, shots=4096, seed=3407, fake_backend="FakeJakartaV2"):
    """Return native compiled execution and calibration from the SAME fake chip."""
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import fake_provider

    if fake_backend not in {"FakeManilaV2", "FakeJakartaV2"}:
        raise ValueError("This bounded example supports FakeManilaV2 and FakeJakartaV2.")
    fake = getattr(fake_provider, fake_backend)()
    simulator = AerSimulator.from_backend(fake)
    simulator.set_options(method="density_matrix", max_parallel_threads=1, max_parallel_experiments=1)
    executor = QiskitExecutor(
        simulator, shots=shots,
        transpile_options={"target": fake.target, "seed_transpiler": seed},
        run_options={"seed_simulator": seed},
    )
    return executor, noise_profile_from_backend(fake)


def _write(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def run_workflow(output_dir, *, fake_backend="FakeJakartaV2", num_qubits=(2, 3, 4),
                 num_circuits=120, shots=4096, seed=3407, n_estimators=300,
                 min_depth=2, max_depth=8):
    """Run one predeclared random-circuit holdout; this is not family extrapolation."""
    started = time.perf_counter()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    executor, profile = create_fake_executor(shots=shots, seed=seed, fake_backend=fake_backend)
    if max(num_qubits) > executor.backend.num_qubits:
        raise ValueError("Requested circuit exceeds the selected fake backend.")
    logical = generate_training_circuits(num_qubits, num_circuits=num_circuits,
                                         min_depth=min_depth, max_depth=max_depth, random_state=seed)
    prepared = [executor.prepare(c) for c in logical]
    source_ids = ["source:" + circuit_fingerprint(c) for c in logical]
    audit = [calibration_coverage(c, profile, error_gates=NATIVE_ERROR_GATES) for c in prepared]
    if any(row["missing_calibration"] or row["omitted_error_channels"] for row in audit):
        raise ValueError("Prepared circuit/calibration/channel coverage mismatch; inspect the backend basis.")
    samples = collect_training_samples(prepared, executor, noise_profile=profile, group_ids=source_ids)
    development, testing = split_samples(samples, test_size=.2, random_state=seed)
    training, validation = split_samples(development, test_size=.25, random_state=seed + 1)
    metadata = {"backend": profile.name, "shots": shots, "seed": seed, "reference": "exact-statevector",
                "native_error_gates": list(NATIVE_ERROR_GATES)}
    for name, data in (("train", training), ("validation", validation), ("test", testing)):
        save_samples(data, root / f"{name}.json", metadata={**metadata, "role": name})

    # The original algorithm remains an explicit baseline. Native-channel and
    # residual variants are declared before looking at validation/test metrics.
    candidates = [
        {"feature_set": "qemos18", "error_gates": ERROR_GATES_2666},
        {"feature_set": "mitigation2666", "error_gates": ERROR_GATES_2666},
        *[{"feature_set": "mitigation2666", "error_gates": NATIVE_ERROR_GATES,
           "training_target": target, "probability_constraint": constraint}
          for target in ("ideal_probability", "residual") for constraint in ("normalize", "simplex")],
    ]
    common = {"n_estimators": n_estimators, "max_depth": 10, "n_jobs": 1}
    _write(root / "protocol.json", {**metadata, "num_qubits": list(num_qubits),
                                   "num_circuits_per_width": num_circuits,
                                   "min_depth": min_depth, "max_depth": max_depth,
                                   "candidates": candidates, "common_options": common,
                                   "selection_metric": "mean validation circuit Hellinger fidelity"})
    print(f"{fake_backend} seed={seed}: train={len(training)}, validation={len(validation)}, test={len(testing)}", flush=True)
    model, selection = select_model(training, validation, candidates=candidates,
                                    random_state=seed, **common)
    _write(root / "selection.json", selection)
    save_model(model, root / "model.pkl")
    restored = load_model(root / "model.pkl", trusted=True)
    # The test data is consulted only after configuration selection and refit.
    report = evaluate_model(restored, testing)
    if report != evaluate_model(model, testing):
        raise AssertionError("Persistence changed model inference.")
    _write(root / "evaluation.json", report)
    baselines = {}
    for label, candidate in (("original_qemos18", candidates[0]),
                             ("source_2666_gate_order", candidates[1]),
                             ("native_2666_direct_normalize", candidates[2])):
        baseline = train_random_forest(development, random_state=seed, **common, **candidate)
        result = evaluate_model(baseline, testing)
        baselines[label] = result["summary"]
        _write(root / f"baseline_{label}.json", result)
    summary = {**metadata, "num_samples": len(samples), "training": len(training),
               "validation": len(validation), "test": len(testing),
               "selected_configuration": selection["selected_configuration"],
               "selected": report["summary"], "baselines": baselines,
               "calibration_missing_occurrences": sum(sum(a["missing_calibration"].values()) for a in audit),
               "original_2666_omitted_occurrences": sum(sum(calibration_coverage(c, profile,
                   error_gates=ERROR_GATES_2666)["omitted_error_channels"].values()) for c in prepared),
               "versions": {"python": platform.python_version(), **{n: importlib.metadata.version(n)
                   for n in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy", "scipy", "scikit-learn")}},
               "seconds": time.perf_counter() - started}
    _write(root / "summary.json", summary)
    print(json.dumps({"backend": profile.name, "seed": seed, "selected": report["summary"],
                      "seconds": summary["seconds"]}, ensure_ascii=False), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fake-backend", choices=("FakeManilaV2", "FakeJakartaV2"), default="FakeJakartaV2")
    parser.add_argument("--num-qubits", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--num-circuits", type=int, default=120, help="per width")
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--seeds", nargs="+", type=int, default=[3407])
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--min-depth", type=int, default=2)
    parser.add_argument("--max-depth", type=int, default=8)
    args = parser.parse_args(argv)
    results = [run_workflow(Path(args.output_dir) / f"seed-{seed}", fake_backend=args.fake_backend,
                            num_qubits=args.num_qubits, num_circuits=args.num_circuits,
                            shots=args.shots, seed=seed, n_estimators=args.n_estimators,
                            min_depth=args.min_depth, max_depth=args.max_depth) for seed in args.seeds]
    _write(Path(args.output_dir) / "runs.json", results)


if __name__ == "__main__":
    main()
