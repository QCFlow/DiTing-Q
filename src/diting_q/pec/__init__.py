# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# This module is part of diting_q, an independent Qiskit-native re-implementation
# of error mitigation whose algorithms follow Mitiq
# (https://github.com/unitaryfoundation/mitiq), licensed under GPL-3.0.

"""概率误差消除(PEC)子包。

把所有可缓解的门误差当作理想操作与"带噪可实现操作"之间的**准概率表示**
``U = sum_alpha c_alpha * O_alpha``。执行时按 ``|c_alpha|`` 分布随机抽一个
``O_alpha`` 去噪声机器上跑,并把结果乘上 ``sign(c_alpha)`` 与表示的一范数
``gamma`` 后无偏合并,从而在统计意义上抵消掉噪声。

模块结构(与 Mitiq 的 pec 子包对应):
  * :mod:`.types`        —— NoisyOperation / OperationRepresentation 数据结构
  * :mod:`.depolarizing` —— 去极化噪声下的解析准概率表示
  * :mod:`.sampling`     —— 按表示逐门采样"可实现电路"
  * :mod:`.pec`          —— 高层 API(execute_with_pec 等)

用法::

    from diting_q.pec import (
        execute_with_pec,
        represent_operations_in_circuit_with_local_depolarizing_noise,
    )

    reps = represent_operations_in_circuit_with_local_depolarizing_noise(
        circuit, noise_level=0.01
    )
    mitigated = execute_with_pec(circuit, executor, representations=reps)
"""

from . import depolarizing, pec, sampling, types
from .depolarizing import (
    depolarizing_probability_from_aer,
    depolarizing_probability_from_infidelity,
    aer_parameter_from_depolarizing_probability,
    represent_operation_with_global_depolarizing_noise,
    represent_operation_with_local_depolarizing_noise,
    represent_operations_in_circuit_with_global_depolarizing_noise,
    represent_operations_in_circuit_with_local_depolarizing_noise,
)
from .pec import (
    LargeSampleWarning,
    combine_results,
    construct_circuits,
    execute_with_pec,
)
from .sampling import sample_circuit, sample_sequence
from .types import NoisyOperation, OperationRepresentation
from .calibrated import fit_channel_representation, plan_sampling_budget

__all__ = [
    "fit_channel_representation",
    "plan_sampling_budget",
    # 数据结构
    "types",
    "NoisyOperation",
    "OperationRepresentation",
    # 表示
    "depolarizing",
    "depolarizing_probability_from_aer",
    "depolarizing_probability_from_infidelity",
    "aer_parameter_from_depolarizing_probability",
    "represent_operation_with_global_depolarizing_noise",
    "represent_operation_with_local_depolarizing_noise",
    "represent_operations_in_circuit_with_global_depolarizing_noise",
    "represent_operations_in_circuit_with_local_depolarizing_noise",
    # 采样
    "sampling",
    "sample_sequence",
    "sample_circuit",
    # 高层 API
    "pec",
    "construct_circuits",
    "combine_results",
    "LargeSampleWarning",
    "execute_with_pec",
]
