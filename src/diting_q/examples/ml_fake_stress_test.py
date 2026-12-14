# SPDX-License-Identifier: GPL-3.0-only
"""Evaluate frozen ML models on declared structured circuits, without refitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit

from diting_q.ml import collect_training_samples, evaluate_model, load_model, save_samples
from diting_q.ml.dataset import circuit_fingerprint
from .ml_fake_workflow import create_fake_executor


def structured_circuits():
    """Two instances per family/width, including deliberately uniform outputs."""
    circuits, labels = [], []
    for width in (2, 3, 4):
        for family in ('ghz', 'graph', 'qft', 'ansatz'):
            for variant in range(2):
                c = QuantumCircuit(width)
                if family == 'ghz':
                    c.h(0)
                    for q in range(width - 1): c.cx(q, q + 1)
                    if variant: c.x(width - 1)
                elif family == 'graph':
                    c.h(range(width))
                    for q in range(width - 1): c.cz(q, q + 1)
                    if variant: c.sx(0)
                elif family == 'qft':
                    if variant: c.x(0)
                    for q in reversed(range(width)):
                        c.h(q)
                        for other in range(q): c.cp(np.pi / 2**(q - other), other, q)
                else:
                    for layer in range(3 + variant):
                        for q in range(width):
                            c.ry(.31 * (q + 1) + .27 * layer, q)
                            c.rz(.43 * (layer + 1), q)
                        for q in range(width - 1): c.cx(q, q + 1)
                c.measure_all()
                circuits.append(c)
                labels.append(f'{family}/{width}q/{variant}')
    return circuits, labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--shots', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=20261020)
    args = parser.parse_args(argv)
    models = [load_model(path, trusted=True) for path in args.models]
    executor, profile = create_fake_executor(shots=args.shots, seed=args.seed)
    logical, labels = structured_circuits()
    prepared = [executor.prepare(c) for c in logical]
    # Remove exact training duplicates by input identity, before computing any
    # ideal/noisy answers. Apply the same exclusion to every compared model.
    known = set().union(*(set(m.diting_q_training_fingerprints_) for m in models))
    keep = [i for i, c in enumerate(prepared) if circuit_fingerprint(c) not in known]
    data = collect_training_samples([prepared[i] for i in keep], executor, noise_profile=profile,
                                    group_ids=[f'structured:{labels[i]}' for i in keep])
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    save_samples(data, root / 'structured.json', metadata={'seed': args.seed, 'shots': args.shots,
                 'backend': profile.name, 'role': 'structured stress; not used for selection',
                 'input_overlap_excluded': len(prepared) - len(keep)})
    reports = []
    for path, model in zip(args.models, models):
        report = evaluate_model(model, data)
        for label, row in zip((labels[i] for i in keep), report['circuits']): row['case'] = label
        report['model_path'] = str(path)
        reports.append(report)
    (root / 'evaluation.json').write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps([{'model': r['model_path'], 'summary': r['summary']} for r in reports], indent=2))


if __name__ == '__main__':
    main()
