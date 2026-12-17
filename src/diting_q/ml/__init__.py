# SPDX-License-Identifier: GPL-3.0-only
"""QEMOS 风格的机器学习量子误差缓解。

模型对每个输出位串预测理想概率。训练特征来自编译后 Qiskit 线路、带噪概率和
平台无关噪声快照；核心包不连接真机，也不加载不可信 pickle。
"""

from .features import (
    FEATURE_NAMES,
    FEATURE_NAMES_CZ,
    FEATURE_NAMES_2666,
    ERROR_GATES_2666,
    accumulated_error,
    encode_features,
    normalize_distribution,
    feature_names,
    calibration_coverage,
)
from .ml import (
    build_training_data,
    combine_results,
    construct_circuits,
    execute_with_ml,
    hellinger_distance,
    hellinger_fidelity,
    train_random_forest,
)
from .properties import (
    noise_profile_from_backend,
    noise_profile_from_legacy_properties,
    noise_profile_from_tianyan,
)
from .types import NoiseProfile, TrainingSample
from .observables import train_observable_regressor, mitigate_observables
from .circuits import generate_training_circuits, ideal_probabilities
from .dataset import collect_training_samples, save_samples, load_samples, load_legacy_samples
from .evaluation import split_samples, evaluate_model, train_and_evaluate, select_model
from .persistence import save_model, load_model, load_legacy_model

__all__ = [
    "NoiseProfile",
    "TrainingSample",
    "FEATURE_NAMES",
    "FEATURE_NAMES_CZ",
    "FEATURE_NAMES_2666",
    "ERROR_GATES_2666",
    "feature_names",
    "calibration_coverage",
    "noise_profile_from_backend",
    "noise_profile_from_legacy_properties",
    "noise_profile_from_tianyan",
    "normalize_distribution",
    "accumulated_error",
    "encode_features",
    "construct_circuits",
    "combine_results",
    "execute_with_ml",
    "build_training_data",
    "train_random_forest",
    "train_observable_regressor",
    "mitigate_observables",
    "hellinger_distance",
    "hellinger_fidelity",
    "generate_training_circuits",
    "ideal_probabilities",
    "collect_training_samples",
    "save_samples",
    "load_samples",
    "load_legacy_samples",
    "split_samples",
    "evaluate_model",
    "train_and_evaluate",
    "select_model",
    "save_model",
    "load_model",
    "load_legacy_model",
]
