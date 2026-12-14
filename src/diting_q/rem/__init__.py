# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# This module is part of diting_q, an independent Qiskit-native re-implementation
# of error mitigation whose algorithms follow Mitiq
# (https://github.com/unitaryfoundation/mitiq), licensed under GPL-3.0.

"""读出误差缓解(REM)子包。

测量设备会把真实态 ``|b>`` 错测成别的位串。REM 用**逆混淆矩阵** ``A^{-1}``
把噪声 counts 拉回:``p_true ~= A^{-1} p_observed``。这里的 executor 约定为
``circuit -> counts``(与 ZNE/PEC/CDR 的 ``circuit -> float`` 不同)。

模块结构(2026-11-19 起为**扁平结构**,原 ``rem/methods/`` 子包并入本层):
  * :mod:`.inverse_confusion_matrix` —— 数学层:逆混淆矩阵与概率缓解(纯 numpy/scipy)
  * :mod:`.calibration`              —— 自建局域校准(全0/全1 电路估逆混淆矩阵;
                                        Mitiq 的 rem 无此部件)
  * :mod:`.rem`                      —— 高层 API(execute_with_rem、
                                        ``mitigate_executor`` 等;``mitigate_executor``
                                        支持 ``method=`` 统一接入方法库,输出 float
                                        executor 可与 ZNE 叠加)
  * :mod:`.ibu`                      —— 观测支撑上的稀疏迭代贝叶斯展开(EM)
  * :mod:`.ibu_mitigation`           —— IBU 的类式统一接口(``IBUMitigation``,
                                        2026-11-19 补,算法逻辑仍全部在 ibu.py)
  * :mod:`.inverse_confusion_matrix_mitigation`
                                        —— 原生逆混淆矩阵法的类式统一接口
                                        (``InverseConfusionMatrixMitigation``,
                                        2026-11-19 补)
  * :mod:`.base_mitigation`          —— 统一基类 ``BaseMitigationMethod`` +
                                        结果数据类(七种方法的公共契约)
  * :mod:`.complete_matrix_mitigation` / :mod:`.mthree_mitigation` /
    :mod:`.bayesian_mitigation` / :mod:`.ctmp_mitigation` / :mod:`.tensored_mitigation`
                                        —— 自 qrem_project / ctmp 迁移的五种类式方法
                                        (CompleteMatrix / M3 / Bayesian / CTMP /
                                        Tensored;M3 与 Tensored 均使用本地数值内核，
                                        :func:`get_qiskit_experiments_tensored`
                                        仅保留旧工厂名兼容，不导入外部缓解包)
  * :mod:`.offline`                  —— 方法库六条路径(五方法 + IBU)的离线
                                        函数层(与原生 rem 同化的
                                        construct/estimate/mitigate/execute 接口)
  * :mod:`.readout_utils` / :mod:`.synthetic_calibration` —— 自 ctmp 迁移的共享
                                        读出约定与合成校准工具

统一调用入口(全部可从 ``diting_q.rem`` 顶层导入):

  1. 原生矩阵法::

       from diting_q.rem import execute_with_rem, generate_inverse_confusion_matrix

       inv_cm = generate_inverse_confusion_matrix(num_qubits=2, p0=0.05, p1=0.05)
       value = execute_with_rem(circuit, counts_executor,
                                inverse_confusion_matrix=inv_cm, pauli="ZZ")

  2. 方法库离线层(与原生 rem 同风格)::

       from diting_q.rem import execute_with_mthree, execute_with_ctmp, execute_with_ibu
       dist = execute_with_mthree(circuit, counts_executor)
       dist = execute_with_ctmp(circuit, counts_executor)
       dist = execute_with_ibu(circuit, counts_executor)

  3. 类式统一接口(七种方法共用 ``BaseMitigationMethod``)::

       from diting_q.rem import CompleteMatrixMitigation, IBUMitigation
       inst = CompleteMatrixMitigation()
       inst.calibrate(qubits=[0, 1], counts_list=cal_counts, labels=prep_labels)
       result = inst.mitigate(counts).mitigated_counts

  4. 与 ZNE 叠加(``mitigate_executor`` 输出 ``circuit -> float``)::

       from diting_q.rem import mitigate_executor
       from diting_q.zne import execute_with_zne

       float_exec = mitigate_executor(counts_executor, pauli="Z",
                                      method="mthree")        # 或 method="ctmp" / "ibu"
                                                              # 或 inverse_confusion_matrix=...
       mitigated = execute_with_zne(circuit, float_exec)      # REM + ZNE 叠加
"""

from . import (
    calibration,
    inverse_confusion_matrix,
    rem,
    ibu,
    ibu_mitigation,
    inverse_confusion_matrix_mitigation,
    base_mitigation,
    complete_matrix_mitigation,
    mthree_mitigation,
    bayesian_mitigation,
    ctmp_mitigation,
    readout_utils,
    synthetic_calibration,
    offline,
)
from .calibration import (
    balanced_calibration_states,
    generate_calibration_circuits,
    inverse_confusion_matrix_from_calibration,
    inverse_confusion_matrix_from_calibration_set,
)
from .inverse_confusion_matrix import (
    closest_positive_distribution,
    counts_to_probability_vector,
    generate_inverse_confusion_matrix,
    generate_tensored_inverse_confusion_matrix,
    mitigate_measurements,
    mitigate_probabilities,
    mitigate_expectation,
)
from .rem import (
    execute_with_rem,
    expectation_from_counts,
    mitigate_executor,
)
from .base_mitigation import (
    BaseMitigationMethod,
    CalibrationResult,
    MitigationResult,
)
from .complete_matrix_mitigation import CompleteMatrixMitigation
from .mthree_mitigation import MThreeMitigation
from .bayesian_mitigation import BayesianMitigation
from .ctmp_mitigation import CTMPMitigation
from .ibu_mitigation import IBUMitigation
from .inverse_confusion_matrix_mitigation import InverseConfusionMatrixMitigation
from .tensored_mitigation import TensoredMitigation
from .ibu import execute_with_ibu
from .offline import (
    bayesian_mitigate,
    complete_matrix_from_calibration,
    complete_matrix_mitigate,
    ctmp_from_calibration,
    ctmp_mitigate,
    execute_with_bayesian,
    execute_with_complete_matrix,
    execute_with_ctmp,
    execute_with_mthree,
    execute_with_tensored,
    generate_complete_matrix_calibration_circuits,
    generate_ctmp_calibration_circuits,
    generate_mthree_calibration_circuits,
    generate_tensored_calibration_circuits,
    mthree_from_calibration,
    mthree_mitigate,
    tensored_mitigate,
    tensored_mitigator_from_calibration,
)


def get_qiskit_experiments_tensored():
    """兼容旧工厂名；返回本地 TensoredMitigation，不导入外部缓解器。"""
    return TensoredMitigation


__all__ = [
    "ibu",
    # 数学层
    "inverse_confusion_matrix",
    "counts_to_probability_vector",
    "closest_positive_distribution",
    "generate_inverse_confusion_matrix",
    "generate_tensored_inverse_confusion_matrix",
    "mitigate_measurements",
    "mitigate_probabilities",
    "mitigate_expectation",
    # 校准
    "calibration",
    "balanced_calibration_states",
    "generate_calibration_circuits",
    "inverse_confusion_matrix_from_calibration",
    "inverse_confusion_matrix_from_calibration_set",
    # 高层 API
    "rem",
    "execute_with_rem",
    "expectation_from_counts",
    "mitigate_executor",
    # 迁移方法库(qrem_project/src/methods, 2026-10-12; ctmp/ 的 CTMP, 2026-11-18;
    # 2026-11-19 起平铺到 rem/ 顶层)
    "base_mitigation",
    "complete_matrix_mitigation",
    "mthree_mitigation",
    "bayesian_mitigation",
    "ctmp_mitigation",
    "readout_utils",
    "synthetic_calibration",
    "offline",
    "BaseMitigationMethod",
    "MitigationResult",
    "CalibrationResult",
    "CompleteMatrixMitigation",
    "MThreeMitigation",
    "BayesianMitigation",
    "CTMPMitigation",
    "IBUMitigation",
    "InverseConfusionMatrixMitigation",
    "execute_with_ibu",
    "get_qiskit_experiments_tensored",
    "TensoredMitigation",
    # 迁移方法库的离线函数层(与原生 rem 同化, ADDING_A_TECHNIQUE.md 规范)
    "generate_complete_matrix_calibration_circuits",
    "complete_matrix_from_calibration",
    "complete_matrix_mitigate",
    "execute_with_complete_matrix",
    "bayesian_mitigate",
    "execute_with_bayesian",
    "generate_mthree_calibration_circuits",
    "mthree_from_calibration",
    "mthree_mitigate",
    "execute_with_mthree",
    "generate_tensored_calibration_circuits",
    "tensored_mitigator_from_calibration",
    "tensored_mitigate",
    "execute_with_tensored",
    # CTMP 离线函数层(2026-11-19 补齐,五种方法离线接口完全同构)
    "generate_ctmp_calibration_circuits",
    "ctmp_from_calibration",
    "ctmp_mitigate",
    "execute_with_ctmp",
]
