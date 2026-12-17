# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm design follows Mitiq's `mitiq/zne` (GPL-3.0, Unitary Foundation).

"""零噪声外推(Zero-Noise Extrapolation, ZNE)误差缓解技术。

ZNE 的核心思路:在物理噪声强度被固定为某个最小值 ``lambda`` 的情况下,通过
"人为放大噪声"到若干更高的强度 ``lambda' = c * lambda``(c > 1),测得这些
噪声水平下的期望值,再把它们外推到零噪声极限(c = 0)。

模块结构(与 Mitiq 的 zne 子包对应):
  * :mod:`.scaling`   —— 噪声缩放方法(当前:随机局域折叠 fold_gates_at_random)
  * :mod:`.inference` —— 外推模型(Richardson/Linear/Poly/Exp/PolyExp)
  * :mod:`.zne`       —— 高层 API(execute_with_zne 等)

典型用法::

    from diting_q.zne import execute_with_zne

    mitigated_value = execute_with_zne(circuit, executor)
"""

from . import inference, scaling
from .inference import (
    ExtrapolationError,
    ExtrapolationWarning,
    exp_extrapolate,
    linear_extrapolate,
    poly_exp_extrapolate,
    poly_extrapolate,
    richardson_extrapolate,
)
from .scaling import UnfoldableCircuitError, fold_gates_at_random
from .zne import combine_results, construct_circuits, execute_with_zne, fold_weight_scales

__all__ = [
    # 噪声缩放
    "scaling",
    "fold_gates_at_random",
    "UnfoldableCircuitError",
    # 外推
    "inference",
    "ExtrapolationError",
    "ExtrapolationWarning",
    "richardson_extrapolate",
    "linear_extrapolate",
    "poly_extrapolate",
    "exp_extrapolate",
    "poly_exp_extrapolate",
    # 高层 API
    "construct_circuits",
    "fold_weight_scales",
    "combine_results",
    "execute_with_zne",
]
