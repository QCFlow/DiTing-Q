# SPDX-License-Identifier: GPL-3.0-only
"""Circuit-level holdout evaluation derived from mitigation_2666/module/test.py.

Rows belonging to the same circuit never become independent split units.
Metrics describe this held-out dataset, not guarantees on hardware performance.
"""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from diting_q._rng import as_rng
from .dataset import circuit_fingerprint
from .features import normalize_distribution
from .ml import combine_results, hellinger_distance, train_random_forest
from .types import TrainingSample
from diting_q.metrics import hellinger_fidelity, total_variation_distance


def split_samples(samples, *, test_size: float = 0.25, random_state=3407):
    """Split whole circuits and optional source lineages, before row expansion.

    Repeated QASM, shared group_id, and chains connecting the two are kept in
    one component. group_id can identify a source circuit, family, or session.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between zero and one.")
    samples = list(samples)
    parents = list(range(len(samples)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    fingerprints = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, TrainingSample):
            raise TypeError("samples must contain TrainingSample records.")
        fingerprint = circuit_fingerprint(sample.circuit)
        fingerprints.append(fingerprint)
        identities = [("circuit", fingerprint)]
        if sample.group_id is not None:
            identities.append(("group", sample.group_id))
        for identity in identities:
            if identity in seen:
                parents[root(index)] = root(seen[identity])
            else:
                seen[identity] = index
    components = defaultdict(list)
    for index in range(len(samples)):
        components[root(index)].append(index)
    groups = {min(fingerprints[i] for i in indices): [samples[i] for i in indices]
              for indices in components.values()}
    if len(groups) < 2:
        raise ValueError("At least two independent circuit/lineage groups are needed for a holdout.")
    keys = sorted(groups)
    order = as_rng(random_state).permutation(len(keys))
    count = min(len(keys) - 1, max(1, math.ceil(len(keys) * test_size)))
    held_out = set(order[:count].tolist())
    train, test = [], []
    for index, key in enumerate(keys):
        (test if index in held_out else train).extend(groups[key])
    return train, test


def _assert_disjoint(first, second):
    if {circuit_fingerprint(s.circuit) for s in first} & {circuit_fingerprint(s.circuit) for s in second}:
        raise ValueError("Training and evaluation circuits overlap.")
    a = {s.group_id for s in first if s.group_id is not None}
    b = {s.group_id for s in second if s.group_id is not None}
    if a & b:
        raise ValueError("Training and evaluation source groups overlap.")


def evaluate_model(model, samples, *, allow_training_overlap: bool = False, **options) -> dict:
    """Score per whole circuit against an ideal reference held out from predict.

    Records include source-compatible Hellinger/MSE/state improvement metrics
    plus TVD and aggregate counts. Known training circuits are rejected by
    default. Bare legacy estimators cannot supply training provenance; use an
    independently managed test dataset in that case.
    """
    if not samples:
        raise ValueError("Test samples must not be empty.")
    if any(not isinstance(s, TrainingSample) for s in samples):
        raise TypeError("Test samples must be TrainingSample records.")
    trained = set(getattr(model, "diting_q_training_fingerprints_", ()))
    if not allow_training_overlap and any(circuit_fingerprint(s.circuit) in trained for s in samples):
        raise ValueError("Test data contains a circuit used in model training.")
    trained_groups = set(getattr(model, "diting_q_training_groups_", ()))
    if not allow_training_overlap and any(s.group_id in trained_groups for s in samples if s.group_id is not None):
        raise ValueError("Test data contains a source group used in model training.")
    rows = []
    for sample in samples:
        if not isinstance(sample, TrainingSample):
            raise TypeError("Test samples must be TrainingSample records.")
        mitigated = combine_results(sample.noisy_counts, circuit=sample.circuit, model=model,
                                    noise_profile=sample.noise_profile, **options)
        width = sample.circuit.num_clbits or sample.circuit.num_qubits
        ideal = normalize_distribution(sample.ideal_counts, num_bits=width)
        noisy = normalize_distribution(sample.noisy_counts, num_bits=width)
        # Evaluation always uses the complete output support, including states
        # omitted by a sparse predictor. Ground truth never selects model rows.
        states = [format(i, f"0{width}b") for i in range(2**width)]
        p, q, r = [np.asarray([d.get(k, 0.0) for k in states]) for d in (ideal, noisy, mitigated)]
        rows.append({
            "circuit_id": circuit_fingerprint(sample.circuit),
            "profile_name": sample.noise_profile.name,
            "group_id": sample.group_id,
            "num_states": len(states),
            "hld_noisy": hellinger_distance(ideal, noisy),
            "hld_mitigated": hellinger_distance(ideal, mitigated),
            "hellinger_fidelity_noisy": hellinger_fidelity(ideal, noisy),
            "hellinger_fidelity_mitigated": hellinger_fidelity(ideal, mitigated),
            "gain_pp": 100 * (hellinger_fidelity(ideal, mitigated) - hellinger_fidelity(ideal, noisy)),
            "mse_noisy": float(np.mean((p - q)**2)),
            "mse_mitigated": float(np.mean((p - r)**2)),
            "tvd_noisy": total_variation_distance(ideal, noisy),
            "tvd_mitigated": total_variation_distance(ideal, mitigated),
            "improved_ratio": float(np.mean(np.abs(p - r) < np.abs(p - q))),
            "mitigated": mitigated,
        })
    summary = {key: float(np.mean([row[key] for row in rows]))
               for key in ("hld_noisy", "hld_mitigated", "hellinger_fidelity_noisy",
                           "hellinger_fidelity_mitigated", "gain_pp", "mse_noisy", "mse_mitigated",
                           "tvd_noisy", "tvd_mitigated", "improved_ratio")}
    summary.update(num_circuits=len(rows),
                   num_unique_circuits=len({row["circuit_id"] for row in rows}),
                   num_worsened=sum(row["hld_mitigated"] > row["hld_noisy"] for row in rows),
                   num_improved=sum(row["hld_mitigated"] < row["hld_noisy"] for row in rows))
    return {"format": "diting-q-ml-evaluation/1.0", "summary": summary, "circuits": rows,
            "metric_definitions": {"hellinger_fidelity": "(sum(sqrt(p*q)))**2; higher is better",
                                   "hld": "Hellinger distance; lower is better; legacy field names retained",
                                   "gain_pp": "100*(F_mitigated-F_raw); percentage points"}}


def train_and_evaluate(samples, *, test_samples=None, test_size=0.25, random_state=3407, **model_options):
    """Train once and score a separate test set; return (model, report).

    Split at circuit level before feature expansion. Hyperparameter tuning must
    use a separate validation set; test metrics do not select or refit the model.
    """
    if test_samples is None:
        train, test = split_samples(samples, test_size=test_size, random_state=random_state)
    else:
        train, test = list(samples), list(test_samples)
    if not train or not test:
        raise ValueError("Training and test sets must both be nonempty.")
    _assert_disjoint(train, test)
    model = train_random_forest(train, random_state=random_state, **model_options)
    report = evaluate_model(model, test)
    report["training"] = {"num_circuits": len(train), "num_feature_rows": model.diting_q_num_training_rows_,
        "feature_set": model.diting_q_feature_set_, "feature_names": list(model.diting_q_feature_names_)}
    return model, report


def select_model(training, validation, *, candidates, random_state=3407, refit=True,
                 selection_metric='hellinger_fidelity', **common_options):
    """Select on mean whole-circuit validation fidelity, never on test.

    Each candidate is a dict of train_random_forest options, including target and
    probability constraint. With refit=True, fit the frozen winning configuration
    on train+validation. The caller must keep a third, independent test set.
    A worse-than-raw winner is reported honestly; selection is no efficacy guarantee.
    """
    training, validation, candidates = list(training), list(validation), list(candidates)
    if selection_metric not in {'hellinger_fidelity', 'hellinger_distance'}:
        raise ValueError('selection_metric must be hellinger_fidelity or hellinger_distance.')
    if not training or not validation or not candidates:
        raise ValueError("Provide nonempty training, validation and candidate configurations.")
    _assert_disjoint(training, validation)
    fitted, rows, configurations = [], [], []
    for index, candidate in enumerate(candidates):
        options = {**common_options, **candidate}
        if "random_state" in options:
            raise ValueError("Set random_state once through select_model.")
        model = train_random_forest(training, random_state=random_state, **options)
        report = evaluate_model(model, validation)
        fitted.append(model)
        configurations.append(options)
        rows.append({"candidate": index, "configuration": options, "validation": report["summary"]})
    fidelity_metric = selection_metric == 'hellinger_fidelity'
    select = max if fidelity_metric else min
    key = 'hellinger_fidelity_mitigated' if fidelity_metric else 'hld_mitigated'
    best = select(range(len(rows)), key=lambda index: rows[index]['validation'][key])
    selected = (train_random_forest(training + validation, random_state=random_state, **configurations[best])
                if refit else fitted[best])
    report = {"format": "diting-q-ml-selection/1.0", "metric": 'mean_circuit_'+selection_metric,
              "num_training_circuits": len(training), "num_validation_circuits": len(validation),
              "selected_candidate": best, "selected_configuration": configurations[best],
              "refit_on_train_validation": bool(refit), "candidates": rows,
              "validation_improved_over_raw": (
                  rows[best]['validation']['hellinger_fidelity_mitigated'] > rows[best]['validation']['hellinger_fidelity_noisy']
                  if fidelity_metric else rows[best]['validation']['hld_mitigated'] < rows[best]['validation']['hld_noisy'])}
    return selected, report
