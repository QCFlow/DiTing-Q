# SPDX-License-Identifier: GPL-3.0-only
"""CLI for circuit collection, model training, and independent holdout testing."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from .features import DEFAULT_FEATURE_SET

from . import (ERROR_GATES_2666, collect_training_samples, evaluate_model,
               generate_training_circuits, load_model, load_samples, save_model,
               save_samples, split_samples, train_random_forest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="generate/prepare circuits and collect noisy/ideal pairs")
    collect.add_argument("--platform", choices=("qiskit", "tianyan"), default="qiskit")
    collect.add_argument("--adapter", help="module:factory; called as factory(shots=..., seed=...) -> (executor, NoiseProfile)")
    collect.add_argument("--output", required=True)
    collect.add_argument("--num-qubits", nargs="+", type=int, default=[2, 3])
    collect.add_argument("--num-circuits", type=int, default=20, help="per width")
    collect.add_argument("--shots", type=int, default=2048)
    collect.add_argument("--min-depth", type=int, default=1)
    collect.add_argument("--max-depth", type=int, default=5)
    collect.add_argument("--seed", type=int, default=3407)
    train = commands.add_parser("train", help="train on a dataset, optionally splitting off a holdout")
    train.add_argument("--data", required=True)
    train.add_argument("--model", required=True)
    train.add_argument("--feature-set", choices=("qemos18", "qemos_cz_v1", "mitigation2666", "logicalqubit_native_v1"), default=DEFAULT_FEATURE_SET)
    train.add_argument("--error-gates", nargs=5, default=ERROR_GATES_2666)
    train.add_argument("--n-estimators", type=int, default=300)
    train.add_argument("--max-depth", type=int, default=10)
    train.add_argument("--training-target", choices=("ideal_probability", "residual"), default="ideal_probability")
    train.add_argument("--probability-constraint", choices=("normalize", "simplex"), default="normalize")
    train.add_argument("--seed", type=int, default=3407)
    train.add_argument("--test-output", help="save a circuit-level holdout separately before training")
    train.add_argument("--test-size", type=float, default=0.25)
    test = commands.add_parser("test", help="evaluate a saved model on independent test circuits")
    test.add_argument("--data", required=True)
    test.add_argument("--model", required=True)
    test.add_argument("--output", required=True)
    test.add_argument("--trusted-model", action="store_true", help="declare that the pickle model file is trusted")
    args = parser.parse_args(argv)
    if args.command == "collect":
        if args.platform == "tianyan" and not args.adapter:
            parser.error("Tianyan requires --adapter module:factory (configured platform, mapping, converter and decoder).")
        if args.adapter:
            module, sep, name = args.adapter.partition(":")
            if not sep:
                parser.error("--adapter must be module:factory")
            factory = getattr(importlib.import_module(module), name)
        else:
            from diting_q.examples.ml_workflow_demo import create_demo_executor
            factory = create_demo_executor
        executor, profile = factory(shots=args.shots, seed=args.seed)
        if args.adapter is None and max(args.num_qubits) > 8:
            parser.error("The synthetic demo profile covers at most eight qubits; supply a backend adapter.")
        circuits = generate_training_circuits(args.num_qubits, num_circuits=args.num_circuits,
                                               min_depth=args.min_depth, max_depth=args.max_depth, random_state=args.seed)
        prepared = [executor.prepare(c) for c in circuits]
        samples = collect_training_samples(prepared, executor, noise_profile=profile)
        save_samples(samples, args.output, metadata={"platform": args.platform, "seed": args.seed, "shots": args.shots})
        print(f"Saved {len(samples)} circuit records to {args.output}")
    elif args.command == "train":
        samples = load_samples(args.data)
        if args.test_output:
            samples, testing = split_samples(samples, test_size=args.test_size, random_state=args.seed)
            save_samples(testing, args.test_output, metadata={"role": "held-out"})
        model = train_random_forest(samples, feature_set=args.feature_set, error_gates=tuple(args.error_gates),
                                     n_estimators=args.n_estimators, max_depth=args.max_depth,
                                     training_target=args.training_target, probability_constraint=args.probability_constraint,
                                     random_state=args.seed, n_jobs=1)
        save_model(model, args.model)
        print(f"Trained on {len(samples)} circuits; schema={model.diting_q_feature_set_}; saved {args.model}")
    else:
        model = load_model(args.model, trusted=args.trusted_model)
        report = evaluate_model(model, load_samples(args.data))
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
