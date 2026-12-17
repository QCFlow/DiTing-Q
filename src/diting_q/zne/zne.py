# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm design follows Mitiq's `mitiq/zne/zne.py` (GPL-3.0,
# Unitary Foundation), simplified for a Qiskit-native executor that returns
# an expectation value (float) directly.

"""零噪声外推(ZNE)高层 API。

典型用法::

    from diting_q.zne import execute_with_zne
    from qiskit import QuantumCircuit

    def executor(circuit: QuantumCircuit) -> float:
        # 在噪声后端上运行 circuit,返回 <O> 的估计值
        ...

    mitigated = execute_with_zne(circuit, executor)
    # 默认: 在 scale_factor = 1, 3, 5 上跑电路, 用 Richardson 外推到零噪声。

更底层的三步流程(与 Mitiq 对齐):
    1. ``scaled = construct_circuits(circuit, scale_factors, scale_method)``
    2. ``results = [executor(c) for c in scaled]``
    3. ``mitigated = combine_results(fold_weight_scales(scaled), results, extrapolate)``
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from .inference import richardson_extrapolate
from .scaling import fold_gates_at_random
from diting_q._validation import finite_vector, positive_int, scales
from diting_q._rng import as_rng

__all__ = [
    "construct_circuits",
    "fold_weight_scales",
    "combine_results",
    "execute_with_zne",
]


def construct_circuits(
    circuit: QuantumCircuit,
    scale_factors: list[float],
    scale_method=fold_gates_at_random,
    *,
    num_to_average: int = 1,
    random_state=None,
) -> list[QuantumCircuit]:
    """对输入电路按每个缩放因子用 ``scale_method`` 产生缩放后的电路列表。

    Args:
        circuit: 待缩放的电路。
        scale_factors: 噪声缩放因子列表。
        scale_method: 缩放函数 ``(circuit, scale_factor) -> circuit``。
            内置实现见 :mod:`diting_q.zne.scaling`。

    Returns:
        scale-major 顺序：每个因子连续 num_to_average 条线路。
        自定义 scale_method 的随机性由调用方管理，random_state 只适用于内置折叠。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"construct_circuits expects a qiskit.QuantumCircuit, got {type(circuit)}."
        )
    scale_factors = scales(scale_factors, min_size=2)
    if not callable(scale_method):
        raise TypeError("Argument `scale_method` must be callable.")
    positive_int(num_to_average, 'num_to_average')
    rng = as_rng(random_state)
    if random_state is not None and scale_method is not fold_gates_at_random:
        raise ValueError('Manage randomness inside custom scale_method; random_state applies to built-in folding.')
    return [(scale_method(circuit, sf, random_state=rng) if scale_method is fold_gates_at_random
             else scale_method(circuit, sf)) for sf in scale_factors for _ in range(num_to_average)]


def fold_weight_scales(circuits, *, num_to_average: int = 1) -> list[float]:
    """Read mean realized folding scales for the scale-major execution groups.

    Use on circuits returned by built-in folding, before compilation. This is
    the ratio of folded to original gate noise weights, a proxy for physical
    noise scaling. The hardware adapter must preserve the folded operations.
    """
    repeats = positive_int(num_to_average, 'num_to_average')
    records = [(c.metadata or {}).get('diting_q_zne_folding') for c in circuits]
    if len(records) < 2 * repeats or len(records) % repeats:
        raise ValueError('Expected at least two complete scale-major folding groups.')
    if any(record is None for record in records):
        raise ValueError('Circuits must carry built-in ZNE folding metadata.')
    requested = np.array([record['requested_scale'] for record in records]).reshape(-1, repeats)
    if np.any(requested != requested[:, :1]):
        raise ValueError('Expected each scale-major group to share one requested scale.')
    weights = np.array([record['fold_weight_scale'] for record in records])
    factors = weights.reshape(-1, repeats).mean(axis=1)
    if np.any(np.isclose(np.diff(np.sort(factors)), 0., atol=1e-12)):
        raise ValueError('Requested ZNE scales produced duplicate fold weights. '
                         'Choose more widely spaced scales, such as 1, 3, and 5 for foldable gates.')
    return scales(factors, min_size=2)


def combine_results(
    scale_factors: list[float],
    results: list[float],
    extrapolate=richardson_extrapolate,
    *,
    num_to_average: int = 1,
) -> float:
    """把各缩放因子下的期望值外推到零噪声极限。

    ``num_to_average`` matches construct_circuits: consume scale-major raw
    records, average each factor's repeats, then extrapolate. Default 1 keeps
    the original one-value-per-factor contract.

    Args:
        scale_factors: 实际使用的缩放因子。内置折叠可用 ``fold_weight_scales`` 获取。
        results: 对应的期望值序列。
        extrapolate: 外推函数 ``(scale_factors, exp_values) -> float``,
            见 :mod:`diting_q.zne.inference`。

    Returns:
        外推得到的(估计的)零噪声期望值。
    """
    scale_factors = scales(scale_factors, min_size=2)
    positive_int(num_to_average, 'num_to_average')
    results = finite_vector(results, 'results').tolist()
    expected = len(scale_factors) * num_to_average
    if len(results) != expected:
        raise ValueError(
            f"Expected {expected} results in scale-major order, got {len(results)}."
        )
    results = np.asarray(results).reshape(len(scale_factors), num_to_average).mean(axis=1).tolist()
    if not callable(extrapolate):
        raise TypeError("Argument `extrapolate` must be callable.")
    value = float(extrapolate(scale_factors, results))
    if not np.isfinite(value):
        raise ValueError('Extrapolation returned a nonfinite estimate.')
    return value


def _validate_args(
    scale_factors: list[float] | tuple[float, ...],
    scale_noise,
    extrapolate,
    num_to_average: int,
) -> None:
    if not callable(scale_noise):
        raise TypeError("Argument `scale_noise` must be callable.")
    if not callable(extrapolate):
        raise TypeError("Argument `extrapolate` must be callable.")
    scales(scale_factors, min_size=2)
    positive_int(num_to_average, 'num_to_average')


def execute_with_zne(
    circuit: QuantumCircuit,
    executor,
    *,
    scale_factors: list[float] | tuple[float, ...] = (1.0, 3.0, 5.0),
    scale_noise=fold_gates_at_random,
    extrapolate=richardson_extrapolate,
    num_to_average: int = 1,
    random_state=None,
) -> float:
    """对输入电路执行 ZNE,返回外推后的误差缓解期望值。

    Args:
        circuit: 要缓解的 Qiskit 电路。
        executor: ``circuit -> float`` 的调用对象,把(可能带噪声的)电路运行
            一次并返回某个可观测量期望值的估计。
        scale_factors: 使用的噪声缩放因子(默认 ``(1, 3, 5)``)。
        scale_noise: 噪声缩放函数 ``(circuit, scale_factor) -> circuit``,
            默认 :func:`diting_q.zne.scaling.fold_gates_at_random`。
        extrapolate: 外推函数,默认 Richardson(把数据点当作高阶多项式插值后
            外推到零噪声)。
        num_to_average: 每个缩放因子下执行并平均的次数(>1 时可用于平滑
            随机缩放或采样噪声)。默认 1。

    Returns:
        外推得到的零噪声期望值估计。

    Raises:
        TypeError: executor/scale_noise/extrapolate 不可调用。
        ValueError: 缩放因子不足 / 含有 < 1 的值,或 num_to_average < 1。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"execute_with_zne expects a qiskit.QuantumCircuit, got {type(circuit)}."
        )
    if not callable(executor):
        raise TypeError("Argument `executor` must be callable.")

    scale_factors = list(scale_factors)
    _validate_args(scale_factors, scale_noise, extrapolate, num_to_average)

    # 每个缩放因子对应 num_to_average 个缩放电路(scale-factor-major 排序)
    scaled_circuits = construct_circuits(circuit, scale_factors, scale_noise,
        num_to_average=num_to_average, random_state=random_state)
    if scale_noise is fold_gates_at_random:
        scale_factors = fold_weight_scales(scaled_circuits, num_to_average=num_to_average)

    results = [executor(circ) for circ in scaled_circuits]

    return combine_results(scale_factors, results, extrapolate,
                           num_to_average=num_to_average)
