# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm design follows Mitiq's `mitiq/pec/pec.py` (GPL-3.0,
# Unitary Foundation), simplified for a Qiskit-native executor that returns
# an expectation value (float) directly.

"""概率误差消除(PEC)高层 API。

典型用法::

    from diting_q.pec import (
        execute_with_pec,
        represent_operations_in_circuit_with_local_depolarizing_noise,
    )

    reps = represent_operations_in_circuit_with_local_depolarizing_noise(
        circuit, noise_level=0.02
    )
    mitigated = execute_with_pec(circuit, executor, representations=reps)

低层三步流程(与 Mitiq 对齐):
    1. ``sampled = construct_circuits(circuit, representations, precision=...)``
       -- 按表示抽若干条"可实现"电路(每条带符号 sign);
    2. ``results = [executor(c) for c in sampled]`` -- 逐条在噪声机器上跑;
    3. ``mitigated = combine_results(results, norm, signs)``
       -- 用 ``norm * mean(sign * value)`` 无偏合并。
"""

from __future__ import annotations

import warnings
import math

import numpy as np
from qiskit import QuantumCircuit

from .sampling import circuit_one_norm, sample_circuit
from diting_q._validation import finite_vector, positive_int

__all__ = [
    "LargeSampleWarning",
    "construct_circuits",
    "combine_results",
    "execute_with_pec",
]


class LargeSampleWarning(Warning):
    """当采样数过大、可能造成执行开销难以承受时发出。"""


_MAX_PRECISION = 1.0
_LARGE_SAMPLE_THRESHOLD = 10**5


def combine_results(
    results: list[float],
    norm: float,
    signs: list[int],
) -> float:
    """把每条采样电路的期望值按(无偏)公式合并为 PEC 估计。

    Args:
        results: 每条采样电路的期望值。
        norm: 表示的一范数 ``gamma``(逐门范数之积)。
        signs: 每条采样电路的符号(逐门符号之积)。

    Returns:
        ``norm * mean(sign_i * value_i)`` 的无偏零噪声估计。
    """
    results = finite_vector(results, 'results')
    signs = finite_vector(signs, 'signs')
    if len(results) != len(signs):
        raise ValueError(
            f"Expected one sign per result, got {len(results)} results and "
            f"{len(signs)} signs."
        )
    if not math.isfinite(norm) or norm < 1-1e-8 or not np.isin(signs, [-1, 1]).all():
        raise ValueError('Require finite norm >= 1 and signs in {-1, +1}.')
    value = float(norm * np.mean(signs * results))
    if not math.isfinite(value):
        raise ValueError('PEC combination returned a nonfinite estimate.')
    return value


def construct_circuits(
    circuit: QuantumCircuit,
    representations,
    precision: float = 0.03,
    num_samples: int | None = None,
    random_state=None,
):
    """从理想电路的准概率表示中构造出需要执行的采样电路。

    Args:
        circuit: 要缓解的理想电路。
        representations: 该电路中门的表示(列表,含局域/全局去极化表示等)。
        precision: 目标采样精度(采样数按 ``num_samples = (norm / precision)**2``
            估计)。越小越准、开销越大。
        num_samples: 直接指定采样数(覆盖按 precision 的估计)。
        random_state: 随机种子。

    Returns:
        ``(sampled_circuits, signs, norm)``。

    Raises:
        ValueError: ``precision`` 不在 (0, 1]; ``num_samples <= 0``。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"construct_circuits expects a qiskit.QuantumCircuit, got {type(circuit)}."
        )
    if representations is None:
        raise TypeError("Argument `representations` must be specified.")
    if not 0 < precision <= _MAX_PRECISION:
        raise ValueError(
            f"Arg `precision` must be in (0, {_MAX_PRECISION}] but was {precision}."
        )
    if num_samples is None:
        one_norm = circuit_one_norm(circuit, representations)
        num_samples = math.ceil((one_norm / precision) ** 2)
    positive_int(num_samples, 'num_samples')
    if num_samples > _LARGE_SAMPLE_THRESHOLD:
        warnings.warn(
            f"The number of samples is very large ({num_samples}). The PEC "
            "estimator may require a very long time to compute.",
            LargeSampleWarning,
        )

    sampled_circuits, signs, norm = sample_circuit(
        circuit,
        representations,
        num_samples=num_samples,
        random_state=random_state,
    )
    return sampled_circuits, signs, norm


def _validate_args(executor, representations, precision, num_samples) -> None:
    if not callable(executor):
        raise TypeError("Argument `executor` must be callable.")
    if representations is None:
        raise TypeError(
            "Argument `representations` must be specified: give the "
            "quasi-probability representations of the gates in `circuit`, e.g. "
            "built with represent_operations_in_circuit_with_local_depolarizing_noise."
        )
    if not 0 < precision <= _MAX_PRECISION:
        raise ValueError(
            f"Arg `precision` must be in (0, {_MAX_PRECISION}] but was {precision}."
        )
    if num_samples is not None:
        positive_int(num_samples, 'num_samples')


def execute_with_pec(
    circuit: QuantumCircuit,
    executor,
    *,
    representations,
    precision: float = 0.03,
    num_samples: int | None = None,
    force_run_all: bool = True,
    random_state=None,
    full_output: bool = False,
):
    """对输入电路执行 PEC,返回(估计的)零噪声期望值。

    Args:
        circuit: 要缓解的 Qiskit 电路(测量会被丢弃;executor 负责测量)。
        executor: ``circuit -> float`` 的调用对象,把(带噪)电路运行一次并返回
            期望值估计。
        representations: 电路的准概率表示(必须显式给出;见
            :mod:`diting_q.pec.depolarizing`)。
        precision: 目标采样精度。默认 0.03。
        num_samples: 直接指定采样数(覆盖 precision)。
        force_run_all: 若为 True(默认),所有采样电路都被执行;若为 False,
            结构相同的采样电路只执行一次再散布结果(可省时间但引入按指纹合并
            的假设)。
        random_state: 采样用的随机种子(可复现)。
        full_output: 若为 True,返回 ``(pec_value, dict)`` 而非单个 float。

    Returns:
        缓解后的期望值;或 ``(value, full_output_dict)``。

    Raises:
        TypeError: executor 不可调用 / representations 缺失。
        ValueError: precision 或 num_samples 非法。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"execute_with_pec expects a qiskit.QuantumCircuit, got {type(circuit)}."
        )
    _validate_args(executor, representations, precision, num_samples)
    representations = list(representations)

    sampled_circuits, signs, norm = construct_circuits(
        circuit,
        representations,
        precision=precision,
        num_samples=num_samples,
        random_state=random_state,
    )

    if force_run_all:
        results = [executor(c) for c in sampled_circuits]
    else:
        # 按电路指纹去重:相同采样电路只跑一次,再把结果散布回去。
        fingerprints: dict[tuple, list[int]] = {}
        for i, c in enumerate(sampled_circuits):
            fingerprints.setdefault(_circuit_fingerprint(c), []).append(i)
        results = [None] * len(sampled_circuits)
        for fp, idxs in fingerprints.items():
            val = executor(sampled_circuits[idxs[0]])
            for i in idxs:
                results[i] = val

    # 无偏估计逐条来自已跑结果(不重跑 executor,避免非确定 executor 二次开销)。
    unbiased_estimators = [norm * sign * val for val, sign in zip(results, signs)]
    pec_value = combine_results(results, norm, signs)
    # Sample SE needs >=2 independent executions. Reusing a measured circuit
    # across sampled occurrences creates correlations that this SE ignores.
    pec_error = (float(np.std(unbiased_estimators, ddof=1) / np.sqrt(len(unbiased_estimators)))
                 if force_run_all and len(unbiased_estimators) > 1 else None)

    if not full_output:
        return pec_value

    return pec_value, {
        'representation_sources': sorted({r.source_kind for r in representations}),
        'technique_label': ('PEC-model' if any(r.source_kind == 'depolarizing_model'
                                              for r in representations) else 'PEC'),
        'accuracy_certified': False,
        'channel_characterization_error_bound': None,
        "num_samples": len(sampled_circuits),
        "precision": precision,
        "pec_value": pec_value,
        "pec_error": pec_error,
        "pec_error_kind": "sample standard error of independent signed circuit estimates",
        "pec_error_unavailable_reason": (None if pec_error is not None else
            "fewer than two independent executions or force_run_all=False reuses correlated results"),
        "unbiased_estimators": [float(x) for x in unbiased_estimators],
        "measured_expectation_values": [float(x) for x in results],
    }


def _circuit_fingerprint(circuit: QuantumCircuit) -> tuple:
    """结构指纹:门名/参数/作用的比特-经典比特下标(供去重执行)。"""
    qmap = {q: i for i, q in enumerate(circuit.qubits)}
    cmap = {c: i for i, c in enumerate(circuit.clbits)}
    ops = []
    for ci in circuit.data:
        op = ci.operation
        params = tuple(
            round(float(p), 12) if isinstance(p, (int, float, np.floating)) else p
            for p in op.params
        )
        # 注意:qi/ci 保持操作数顺序(sorted 会把 cx(0,1) 与 cx(1,0) 判为同构,
        # 去重执行时把一次结果错贴到结构不同的电路上)。
        qi = tuple(qmap[q] for q in ci.qubits)
        ci_ = tuple(cmap[c] for c in ci.clbits)
        ops.append((op.name, len(qi), params, qi, ci_))
    return tuple(ops)
