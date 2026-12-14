# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# This module is part of diting_q, an independent Qiskit-native re-implementation
# of error mitigation whose algorithms follow Mitiq
# (https://github.com/unitaryfoundation/mitiq), licensed under GPL-3.0.

"""Pauli 随机化(Pauli Twirling, PT)误差抑制子包。

随机两比特门帧把相干/确定性噪声随机化成 Pauli 噪声,对多个随机变体求平均
得到更接近理想的期望。**电路变换**与 mitiq ``mitiq/pt`` 完全对应(CX/CZ 各一张
16 行静态 Pauli 帧表,:func:`generate_pauli_twirl_variants`);平均是 PT 的标准
用法,mitiq 只负责生成、留给调用方,本包用 :func:`execute_with_pt` 把
"生成 + 逐条跑 + 平均"包成统一 executor 层。

模块结构:
  * :mod:`.twirling` —— 电路变换(mitiq 语义:静态帧表、批量生成)
  * :mod:`.pt`       —— 唯一估计入口(:func:`execute_with_pt`)

用法::

    from diting_q.pt import execute_with_pt

    mitigated = execute_with_pt(circuit, executor, num_circuits=10)
"""

from . import pt, twirling
from .pt import combine_results, construct_circuits, execute_with_pt
from .twirling import (
    TWIRLABLE_2Q_GATES,
    generate_pauli_twirl_variants,
)

__all__ = [
    "twirling",
    "TWIRLABLE_2Q_GATES",
    "generate_pauli_twirl_variants",
    "pt",
    "construct_circuits",
    "combine_results",
    "execute_with_pt",
]
