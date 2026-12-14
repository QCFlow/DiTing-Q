# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# This module is part of diting_q, an independent Qiskit-native re-implementation
# of error mitigation whose algorithms follow Mitiq
# (https://github.com/unitaryfoundation/mitiq), licensed under GPL-3.0.

"""动态解耦(Dynamical Decoupling, DD)误差抑制子包。

在空闲时间里插入自回波脉冲(默认 XY4),抑制空闲比特的退相干,而理想幺正不变。
工作流最初移植自 repository/DDPT.py 与 fullstackqem.py 的 ``get_dd_circuit``。
当前使用 Qiskit 通用 ALAP 调度及本地 ``_padding.NativePadDD``，不调用外部 DD 算法。
coupling/target 由调用方显式提供。

模块结构:
  * :mod:`.dd` —— :func:`dynamical_decoupling`(= 仓库 ``get_dd_circuit``)、
                   :func:`pad_dynamical_decoupling`、:func:`xy4_sequence`

用法::

    from diting_q.dd import dynamical_decoupling

    dd_circuit = dynamical_decoupling(circuit, target=backend.target)
"""

from . import dd
from .dd import (
    dynamical_decoupling,
    pad_dynamical_decoupling,
    xy4_sequence,
)

__all__ = [
    "dd",
    "xy4_sequence",
    "pad_dynamical_decoupling",
    "dynamical_decoupling",
]
