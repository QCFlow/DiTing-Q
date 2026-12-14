# SPDX-License-Identifier: GPL-3.0-only
"""Platform-independent fused QEMOS / mitigation_2666 ML mitigation.

Training/inference follows the user-provided same-origin mitigation_2666
workflow. Source mapping and licensing status are recorded in NOTICE and
the repository-root 使用手册.md (ML section). The original 18-feature public defaults are preserved.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from qiskit import QuantumCircuit

from diting_q._rng import as_rng
from .features import DEFAULT_FEATURE_SET, ERROR_GATES_2666, encode_features, feature_names, normalize_distribution
from diting_q.metrics import hellinger_distance, hellinger_fidelity
from .types import NoiseProfile, TrainingSample

__all__ = [
    "construct_circuits",
    "combine_results",
    "execute_with_ml",
    "build_training_data",
    "train_random_forest",
    "hellinger_distance",
    "hellinger_fidelity",
]


def construct_circuits(circuit: QuantumCircuit) -> list[QuantumCircuit]:
    """返回唯一待执行线路；ML-QEM 不需要额外真机线路。"""
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"construct_circuits expects a qiskit.QuantumCircuit, got {type(circuit)}."
        )
    return [circuit.copy()]


def _single_result(results) -> Mapping[str, float]:
    if isinstance(results, Mapping):
        return results
    if not isinstance(results, Sequence) or len(results) != 1:
        raise ValueError("ML-QEM expects one counts/probability result.")
    if not isinstance(results[0], Mapping):
        raise TypeError("The ML-QEM result must be a counts/probability mapping.")
    return results[0]


def combine_results(
    results,
    *,
    circuit: QuantumCircuit,
    model,
    noise_profile: NoiseProfile,
    include_all_states: bool = True,
    feature_set: str | None = None,
    error_gates=None,
    probability_constraint: str | None = None,
    max_states: int | None = 1_000_000,
    return_details=False,
):
    """用训练好的回归模型把带噪结果修正为归一化概率分布。

    max_states 默认 1,000,000，限制每条线路的特征行数（不是总 RAM 限制）；
    None 可显式关闭。return_details=True 返回 (distribution, details)，
    支持外理想质量未知时保留 None，不将观测覆盖率当成目标覆盖率。
    """
    if probability_constraint is None:
        probability_constraint = getattr(model, "diting_q_probability_constraint_", "normalize")
    if probability_constraint not in {"normalize", "simplex"}:
        raise ValueError("probability_constraint must be 'normalize' or 'simplex'.")
    noisy_counts = _single_result(results)
    if not hasattr(model, "predict") or not callable(model.predict):
        raise TypeError("`model` must expose a callable `predict(X)` method.")
    feature_set = getattr(model, "diting_q_feature_set_", "qemos18") if feature_set is None else feature_set
    error_gates = tuple(getattr(model, "diting_q_error_gates_", ERROR_GATES_2666) if error_gates is None else error_gates)
    trained_set = getattr(model, "diting_q_feature_set_", feature_set)
    trained_gates = tuple(getattr(model, "diting_q_error_gates_", error_gates))
    if feature_set != trained_set or (feature_set in {"mitigation2666", "wukong_native_v1"}
                                     and error_gates != trained_gates):
        raise ValueError("Feature schema/order differs from the model's training schema.")
    features, states = encode_features(
        circuit,
        noisy_counts,
        noise_profile,
        include_all_states=include_all_states,
        feature_set=feature_set,
        error_gates=error_gates,
        max_states=max_states,
    )
    if getattr(model, "n_features_in_", features.shape[1]) != features.shape[1]:
        raise ValueError("Model feature count does not match the selected feature schema.")
    predicted = np.asarray(model.predict(features), dtype=float).reshape(-1)
    if predicted.size != len(states):
        raise ValueError(
            f"Model returned {predicted.size} predictions for {len(states)} states."
        )
    if not np.all(np.isfinite(predicted)):
        raise ValueError("Model predictions contain NaN or infinity.")
    target = getattr(model, "diting_q_training_target_", "ideal_probability")
    if target == "residual":
        # Keep the observed distribution as the baseline. A zero correction is
        # exactly the raw distribution, before the chosen probability constraint.
        observed = normalize_distribution(noisy_counts, num_bits=len(states[0]))
        predicted = predicted + np.asarray([observed.get(state, 0.0) for state in states])
    elif target != "ideal_probability":
        raise ValueError("Unknown model training target.")
    if probability_constraint == "simplex":
        from diting_q.rem.inverse_confusion_matrix import closest_positive_distribution
        projected = closest_positive_distribution(predicted)
    else:
        projected = np.clip(predicted, 0.0, None)
        total = float(projected.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Model predictions have no positive probability mass.")
        projected /= total
    distribution = {state: float(value) for state, value in zip(states, projected)}
    if not return_details:
        return distribution
    return distribution, {'support_mode': 'all_states' if include_all_states else 'observed_states',
                          'output_support_size': len(states), 'feature_rows': len(states),
                          'max_states': max_states, 'probability_constraint': probability_constraint,
                          'projection_l2_distance': float(np.linalg.norm(projected - predicted)),
                          'omitted_target_mass_upper_bound': 0.0 if include_all_states else None,
                          'accuracy_certified': False, 'standard_error': None,
                          'evidence_missing': ['target_generalization_error', 'model_transfer_and_drift']
                          + ([] if include_all_states else ['omitted_target_support_mass'])}


def execute_with_ml(
    circuit: QuantumCircuit,
    counts_executor,
    *,
    model,
    noise_profile: NoiseProfile,
    include_all_states: bool = True,
    feature_set: str | None = None,
    error_gates=None,
    probability_constraint: str | None = None,
    max_states: int | None = 1_000_000,
    return_details=False,
) -> dict[str, float]:
    """便利封装：执行一次线路并调用 :func:`combine_results`。"""
    if not callable(counts_executor):
        raise TypeError("`counts_executor` must be callable.")
    execution_circuit = construct_circuits(circuit)[0]
    result = counts_executor(execution_circuit)
    return combine_results(
        result,
        circuit=execution_circuit,
        model=model,
        noise_profile=noise_profile,
        include_all_states=include_all_states,
        feature_set=feature_set,
        error_gates=error_gates,
        probability_constraint=probability_constraint,
        max_states=max_states,
        return_details=return_details,
    )


def build_training_data(
    samples: Sequence[TrainingSample],
    *,
    include_all_states: bool = True,
    max_states: int | None = 1_000_000,
    feature_set: str = DEFAULT_FEATURE_SET,
    error_gates=ERROR_GATES_2666,
    training_target: str = "ideal_probability",
) -> tuple[np.ndarray, np.ndarray]:
    """把监督样本编码为 ``(X, y)``；每个输出位串是一行。"""
    if len(samples) == 0:
        raise ValueError("`samples` must contain at least one TrainingSample.")
    if training_target not in {"ideal_probability", "residual"}:
        raise ValueError("training_target must be 'ideal_probability' or 'residual'.")
    matrices = []
    labels = []
    for sample in samples:
        if not isinstance(sample, TrainingSample):
            raise TypeError("All samples must be TrainingSample instances.")
        matrix, states = encode_features(
            sample.circuit,
            sample.noisy_counts,
            sample.noise_profile,
            include_all_states=include_all_states,
            max_states=max_states,
            feature_set=feature_set,
            error_gates=error_gates,
        )
        ideal = normalize_distribution(
            sample.ideal_counts,
            num_bits=len(states[0]),
        )
        matrices.append(matrix)
        target = np.asarray([ideal.get(state, 0.0) for state in states])
        if training_target == "residual":
            target -= matrix[:, -3]  # Observed probability, common to both schemas.
        labels.extend(target)
    return np.vstack(matrices), np.asarray(labels, dtype=float)


def train_random_forest(
    samples: Sequence[TrainingSample],
    *,
    n_estimators: int = 300,
    max_depth: int | None = 10,
    random_state=3407,
    include_all_states: bool = True,
    max_states: int | None = 1_000_000,
    feature_set: str = DEFAULT_FEATURE_SET,
    error_gates=ERROR_GATES_2666,
    training_target: str = "ideal_probability",
    probability_constraint: str = "normalize",
    **model_kwargs,
):
    """训练 QEM_ml 原方案使用的 ``RandomForestRegressor``。

    scikit-learn 是训练阶段的可选依赖；推理只要求传入对象实现 ``predict``。
    """
    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as exc:
        raise ImportError("ML-QEM training requires `scikit-learn`.") from exc
    names = feature_names(feature_set, error_gates)
    if probability_constraint not in {"normalize", "simplex"}:
        raise ValueError("probability_constraint must be 'normalize' or 'simplex'.")
    # scikit-learn accepts integer seeds, not numpy.random.Generator.
    rng = as_rng(random_state)
    seed = int(random_state) if isinstance(random_state, (int, np.integer)) else int(rng.integers(0, 2**31 - 1))
    X, y = build_training_data(samples, include_all_states=include_all_states, max_states=max_states,
                               feature_set=feature_set, error_gates=error_gates,
                               training_target=training_target)
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        **model_kwargs,
    )
    model.fit(X, y)
    from .dataset import circuit_fingerprint

    model.diting_q_feature_set_ = feature_set
    model.diting_q_error_gates_ = tuple(error_gates)
    model.diting_q_feature_names_ = tuple(names)
    model.diting_q_num_training_rows_ = int(X.shape[0])
    model.diting_q_training_fingerprints_ = tuple(sorted({circuit_fingerprint(s.circuit) for s in samples}))
    model.diting_q_training_groups_ = tuple(sorted({s.group_id for s in samples if s.group_id is not None}))
    model.diting_q_training_target_ = training_target
    model.diting_q_probability_constraint_ = probability_constraint
    return model
