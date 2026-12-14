# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# This module is part of diting_q, an independent Qiskit-native re-implementation
# of error mitigation whose algorithms follow Mitiq
# (https://github.com/unitaryfoundation/mitiq), licensed under GPL-3.0.

"""Clifford 数据回归(CDR)子包。

把电路的少量非 Clifford 转角吸附到最近 Clifford,生成若干条近 Clifford 训练
电路;用带噪 executor 得噪声期望、用无噪 ``simulator`` 得精确期望,线性回归
出"噪声→精确"映射,再作用到目标电路的噪声值上。用法见
:func:`diting_q.cdr.execute_with_cdr`。``scale_factors`` 多于一个时即 vnCDR。

模块结构(与 Mitiq 的 cdr 子包对应):
  * :mod:`.clifford_utils`         —— Clifford 判定 / 转角吸附
  * :mod:`.clifford_training_data` —— 生成近 Clifford 训练电路
  * :mod:`.data_regression`        —— 线性回归(闭式 lstsq)
  * :mod:`.cdr`                    —— 高层 API(execute_with_cdr 等)
"""

from . import cdr, clifford_training_data, clifford_utils, data_regression
from .cdr import combine_results, construct_circuits, execute_with_cdr
from .clifford_training_data import generate_training_circuits
from .data_regression import (
    linear_fit_function,
    linear_fit_function_no_intercept,
)

__all__ = [
    # 判定 / 生成(与 Mitiq 一致:is_clifford / count_non_cliffords 只在
    # :mod:`diting_q.cdr.clifford_utils` 内部/按模块引用,不作为子包公共 API)
    "clifford_utils",
    "clifford_training_data",
    "generate_training_circuits",
    # 回归
    "data_regression",
    "linear_fit_function",
    "linear_fit_function_no_intercept",
    # 高层 API
    "cdr",
    "construct_circuits",
    "combine_results",
    "execute_with_cdr",
]
