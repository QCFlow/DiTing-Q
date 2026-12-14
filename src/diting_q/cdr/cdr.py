# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm follows Mitiq's `mitiq/cdr/cdr.py` (GPL-3.0, Unitary Foundation).
# Differences: there is no `Observable` mechanism -- the float-executor
# convention bakes the observable into the executor/simulator, so `simulator`
# is a required keyword. The noise-to-exact regression uses the closed-form
# linear fitter from `data_regression.py`.

"""Clifford 数据回归(CDR / vnCDR)高层 API。

思路:生成若干条"近 Clifford"训练电路(把非 Clifford 转角吸附到最近的
Clifford 转角),在这台噪声机器上跑它们得到带噪期望值,再用无噪
``simulator`` 得到精确值,学习一条"噪声→精确"的线性回归线;最后把目标
电路(在相应噪声标度下测得)的带噪值代入回归线,即得缓解值。

``scale_factors`` 只含 1.0 时即 CDR；多个标度时是 vnCDR，需相应增加实验线路。

典型用法::

    from diting_q.cdr import execute_with_cdr

    mitigated = execute_with_cdr(
        circuit, executor, simulator=exact_executor,
        num_training_circuits=10, fraction_non_clifford=0.1,
    )

离线平台使用 ``construct_circuits`` 取得待执行线路和无噪参考线路，分别运行后
将两个同序结果列表交给 ``combine_results``，无需提供平台 executor。
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from .clifford_utils import is_clifford
from .clifford_training_data import generate_training_circuits
from .data_regression import (
    _fit_linear_params,
    linear_fit_function,
    linear_fit_function_no_intercept,
)
from diting_q.zne.scaling import fold_gates_at_random
from diting_q._validation import finite_vector, positive_int, scales
from diting_q._rng import as_rng

__all__ = [
    "construct_circuits",
    "combine_results",
    "execute_with_cdr",
]


def construct_circuits(
    circuit: QuantumCircuit,
    *,
    num_training_circuits: int = 10,
    fraction_non_clifford: float = 0.1,
    scale_factors=(1.0,),
    scale_noise=fold_gates_at_random,
    random_state=None,
    training_circuits=None,
) -> tuple[list[QuantumCircuit], list[QuantumCircuit]]:
    """构造 CDR/vnCDR 所需的真机线路和理想参考线路。

    Returns:
        ``(execution_circuits, reference_circuits)``。第一个列表按
        ``[目标线路, 训练线路1, ...] × scale_factors`` 的行优先顺序展开，交给
        任意带噪平台执行；第二个列表是未缩放训练线路，交给用户选择的无噪
        模拟器取得参考值。

    Notes:
        Clifford 目标必须显式提供独立 ``training_circuits``；不能将目标理想
        模拟值冒充缓解值。外部训练线路也可用于非 Clifford 目标。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"construct_circuits expects a qiskit.QuantumCircuit, got {type(circuit)}."
        )
    positive_int(num_training_circuits, 'num_training_circuits')
    if not 0.0 <= fraction_non_clifford <= 1.0:
        raise ValueError("`fraction_non_clifford` must lie in [0, 1].")
    scale_factors = scales(scale_factors)
    if not callable(scale_noise):
        raise TypeError("Argument `scale_noise` must be callable.")
    rng = as_rng(random_state)

    if training_circuits is None:
        if is_clifford(circuit):
            raise ValueError('Clifford targets require independent training_circuits; the ideal target is evaluation-only.')
        training_circuits = generate_training_circuits(
            circuit, num_training_circuits, fraction_non_clifford, random_state=rng)
    else:
        training_circuits = list(training_circuits)
    if not training_circuits:
        raise ValueError('CDR needs independent training circuits.')
    target = circuit.remove_final_measurements(inplace=False)
    target.global_phase = 0
    for candidate in training_circuits:
        if not isinstance(candidate, QuantumCircuit):
            raise TypeError('training_circuits must contain QuantumCircuit objects.')
        if candidate.num_qubits != circuit.num_qubits:
            raise ValueError('Training and target circuits must have the same physical width.')
        reference = candidate.remove_final_measurements(inplace=False)
        reference.global_phase = 0
        if reference == target:
            raise ValueError('A target circuit cannot also supply its own ideal training label.')
    training_circuits = [candidate.copy() for candidate in training_circuits]
    execution_circuits = [
        (scale_noise(candidate, scale, random_state=rng) if scale_noise is fold_gates_at_random
         else scale_noise(candidate, scale))
        for candidate in [circuit] + training_circuits
        for scale in scale_factors
    ]
    return execution_circuits, training_circuits


def combine_results(
    noisy_results,
    ideal_results,
    *,
    scale_factors=(1.0,),
    fit_function=linear_fit_function,
    num_fit_parameters: int | None = None,
    max_condition=1e12,
    return_details=False,
):
    """用离线取得的真机结果和训练参考值完成 CDR/vnCDR 回归。

    ``noisy_results`` 的顺序必须与 :func:`construct_circuits` 返回的
    ``execution_circuits`` 一致；``ideal_results`` 与其
    ``reference_circuits`` 一一对应。
    ``max_condition`` 默认 1e12，超过时拒绝拟合；None 仅关闭条件数护栏，
    不关闭秩检查。``return_details=True`` 返回期望、参数和设计矩阵诊断；
    训练残差不能作为目标响应偏差或精度证书。
    """
    scale_factors = scales(scale_factors)
    if not callable(fit_function):
        raise TypeError("Argument `fit_function` must be callable.")
    if num_fit_parameters is None and fit_function not in (
        linear_fit_function,
        linear_fit_function_no_intercept,
    ):
        raise ValueError("Must provide `num_fit_parameters` for a custom fit_function.")

    noisy = finite_vector(noisy_results, 'noisy_results')
    ideal = finite_vector(ideal_results, 'ideal_results')
    if ideal.size == 0:
        raise ValueError(
            "CDR regression needs independent ideal training results."
        )
    expected = (ideal.size + 1) * len(scale_factors)
    if noisy.size != expected:
        raise ValueError(
            f"Expected {expected} noisy results for {ideal.size} training circuits "
            f"and {len(scale_factors)} scale factors, got {noisy.size}."
        )
    noisy = noisy.reshape((ideal.size + 1, len(scale_factors)))

    if num_fit_parameters is None:
        if fit_function is linear_fit_function:
            num_fit_parameters = 1 + len(scale_factors)
        else:
            num_fit_parameters = len(scale_factors)
    positive_int(num_fit_parameters, 'num_fit_parameters')
    if ideal.size < num_fit_parameters:
        raise ValueError('CDR needs at least as many independent training values as fit parameters.')
    if fit_function in (linear_fit_function, linear_fit_function_no_intercept):
        design = noisy[1:, :]
        if fit_function is linear_fit_function:
            design = np.column_stack((design, np.ones(ideal.size)))
        if np.linalg.matrix_rank(design) < num_fit_parameters:
            raise ValueError('CDR training design is rank deficient; provide varied independent circuits.')
    params, diagnostics = _fit_linear_params(
        noisy[1:, :], ideal, fit_function, num_fit_parameters,
        max_condition=max_condition, return_details=True,
    )
    value = float(fit_function(noisy[0, :], params))
    if not np.isfinite(value):
        raise ValueError('CDR fit returned a nonfinite estimate.')
    if return_details:
        return {'expectation': value, 'parameters': params.tolist(),
                'scale_factors': list(scale_factors),
                'method': 'vnCDR' if len(scale_factors) > 1 else 'CDR',
                **diagnostics, 'standard_error': None,
                'accuracy_certified': False,
                'evidence_missing': ['target_response_bias', 'training_and_target_sampling_uncertainty',
                                     'noise_model_transfer_and_drift']}
    return value


def _validate_args(
    executor,
    simulator,
    num_training_circuits: int,
    fraction_non_clifford: float,
    scale_factors,
    scale_noise,
    num_fit_parameters,
    fit_function,
) -> None:
    if not callable(executor):
        raise TypeError("Argument `executor` must be callable.")
    if not callable(simulator):
        raise TypeError(
            "Argument `simulator` must be callable: CDR needs exact "
            "(noise-free) expectation values for the training circuits, e.g. "
            "an ideal statevector/simulator executor. "
        )
    positive_int(num_training_circuits, 'num_training_circuits')
    if not 0.0 <= fraction_non_clifford <= 1.0:
        raise ValueError(
            "Arg `fraction_non_clifford` must lie in [0, 1], got "
            f"{fraction_non_clifford}."
        )
    scales(scale_factors)
    if not callable(fit_function):
        raise TypeError('fit_function must be callable.')
    if num_fit_parameters is not None:
        positive_int(num_fit_parameters, 'num_fit_parameters')
    if not callable(scale_noise):
        raise TypeError("Argument `scale_noise` must be callable.")
    if num_fit_parameters is None and fit_function not in (
        linear_fit_function,
        linear_fit_function_no_intercept,
    ):
        raise ValueError(
            "Must provide `num_fit_parameters` for a custom fit_function."
        )


def execute_with_cdr(
    circuit: QuantumCircuit,
    executor,
    *,
    simulator,
    num_training_circuits: int = 10,
    fraction_non_clifford: float = 0.1,
    fit_function=linear_fit_function,
    num_fit_parameters: int | None = None,
    scale_factors=(1.0,),
    scale_noise=fold_gates_at_random,
    random_state=None,
    training_circuits=None,
    max_condition=1e12,
    return_details=False,
):
    """对输入电路执行 CDR / vnCDR,返回缓解后的期望值。

    Args:
        circuit: 要缓解的电路。所有非 Clifford 内容应位于 RZ/RX/RY/P 转角。
        executor: ``circuit -> float``,在这台(带噪)机器上运行并返回期望值。
        simulator: (必填关键字)``circuit -> float``，只为训练线路计算理想标签。
            不对目标线路调用；目标理想结果只用于外部评价。
        num_training_circuits: 生成的训练电路条数。
        fraction_non_clifford: 每条训练电路里保留的非 Clifford 门比例。
        fit_function: 噪声→精确的回归函数(默认带截距线性;另有
            ``linear_fit_function_no_intercept``)。
        num_fit_parameters: 回归函数参数个数。内置线性函数可自动推断。
        scale_factors: 噪声标度列表。仅 (1.0,) 为 CDR;多于一个为 vnCDR。
        scale_noise: ``(circuit, scale_factor) -> circuit`` 的噪声放大函数。
        random_state: 训练电路生成的随机种子。
        training_circuits: 可选独立训练线路；Clifford 目标必须提供。

    Returns:
        缓解后的(估计的)零噪声期望值。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"execute_with_cdr expects a qiskit.QuantumCircuit, got {type(circuit)}."
        )
    scale_factors = tuple(scale_factors)
    _validate_args(
        executor,
        simulator,
        num_training_circuits,
        fraction_non_clifford,
        scale_factors,
        scale_noise,
        num_fit_parameters,
        fit_function,
    )

    # 离线优先核心:先构造全部线路，再执行，最后统一回归。
    execution_circuits, training_circuits = construct_circuits(
        circuit,
        num_training_circuits=num_training_circuits,
        fraction_non_clifford=fraction_non_clifford,
        scale_factors=scale_factors,
        scale_noise=scale_noise,
        random_state=random_state,
        training_circuits=training_circuits,
    )
    noisy_results = [executor(c) for c in execution_circuits]
    ideal_results = [simulator(c) for c in training_circuits]
    return combine_results(
        noisy_results,
        ideal_results,
        scale_factors=scale_factors,
        fit_function=fit_function,
        num_fit_parameters=num_fit_parameters,
        max_condition=max_condition,
        return_details=return_details,
    )
