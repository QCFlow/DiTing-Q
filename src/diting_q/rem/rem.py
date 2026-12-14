# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm follows Mitiq's `mitiq/rem/rem.py` (GPL-3.0, Unitary Foundation),
# rewritten for a Qiskit-native "counts executor" (circuit -> dict[str, int]).
# Mitiq's Executor / Observable / _post_run monkey-patching are replaced by
# plain closures and an explicit (diagonal, Z-basis) `pauli` argument.

"""读出误差缓解(REM)高层 API。

这里的 executor 与 ZNE/PEC/CDR 不同:它运行电路并返回 **counts**
(``dict[str, int]``),而不是直接返回期望值。两条使用路径:

1. 直接求期望::

       from diting_q.rem import execute_with_rem
       value = execute_with_rem(circuit, counts_executor,
                                inverse_confusion_matrix=inv_cm, pauli="ZZ")

2. 把 counts executor 包装成"缓解后的 float executor",可进一步喂给 ZNE::

       from diting_q.rem import mitigate_executor
       float_exec = mitigate_executor(counts_executor,
                                      inverse_confusion_matrix=inv_cm, pauli="Z")
       from diting_q.zne import execute_with_zne
       mitigated = execute_with_zne(circuit, float_exec)   # REM + ZNE 叠加

   方法库(complete_matrix / mthree / bayesian / tensored / ctmp / ibu)同样可经
   ``mitigate_executor(..., method="mthree", pauli="Z")`` 接入同一组合缝
   (内部走 :mod:`diting_q.rem.offline` 的 ``execute_with_*`` 薄封装)。

``pauli`` 为对角(Z 基)可观测，须按经典输出位置对齐，最右字符对应经典位0。
测量为 q[i]->c[i] 时 ``pauli="IZ"`` 才表示对 qubit0 测 Z；非恒等映射需先重排。

数据电路须带测量(executor 才能返回 counts);本层不修改输入电路,中途测量 /
reset / 动态控制流等电路特性由 executor 决定(见 ADDING_A_TECHNIQUE.md 第 5 节)。
"""

from __future__ import annotations

from functools import wraps

import numpy as np
import numpy.typing as npt
from qiskit import QuantumCircuit
from diting_q.distributions import canonical_counts
from diting_q._validation import positive_int

from .inverse_confusion_matrix import (
    mitigate_measurements,
)

__all__ = [
    "execute_with_rem",
    "mitigate_executor",
    "expectation_from_counts",
]


def expectation_from_counts(
    counts: dict,
    pauli: str,
    *,
    num_qubits: int | None = None,
) -> float:
    """从(缓解后的)counts 计算对角 Pauli ``pauli`` 的期望值。

    ``pauli`` 长等于经典输出宽度，只含 I/Z，最右字符对应经典位0。
    例：``pauli="Z"`` 得 ``P(0)-P(1)``；调用方负责对齐量子可观测量的测量映射。

    Args:
        counts: 形如 ``{"00": 491, "11": 509}`` 的计数(值可为浮点缓解 counts)。
        pauli: 对角可观测标签。
        num_qubits: 缺省取 ``len(pauli)``。

    Returns:
        ``pauli`` 的期望值,落在 [-1, 1]。
    """
    n = len(pauli) if num_qubits is None else num_qubits
    positive_int(n, 'num_qubits')
    if len(pauli) != n:
        raise ValueError(
            f"Pauli label has length {len(pauli)} but `num_qubits` is {n}."
        )
    if not set(pauli) <= {"I", "Z"}:
        raise ValueError(
            f"Pauli label {pauli!r} contains characters other than I and Z; "
            "only diagonal (Z-basis) observables are supported."
        )

    normalized = canonical_counts(counts, num_bits=n)
    total = sum(normalized.values())
    if total == 0:
        raise ValueError("Counts are empty: cannot compute an expectation value.")

    # pauli[p] == 'Z' 作用在 qubit (n-1-p);counts 键小端,该 qubit 的测量结果在
    # 键的第 p 个字符。字符为 '1' 贡献 -1。
    sign = 0.0
    for key, val in normalized.items():
        s = 1.0
        for p in range(n):
            if pauli[p] == "Z" and key[p] == "1":
                s = -s
        sign += s * val
    return float(sign / total)


def execute_with_rem(
    circuit: QuantumCircuit,
    executor,
    inverse_confusion_matrix: npt.NDArray[np.float64],
    *,
    pauli: str,
    num_qubits: int | None = None,
) -> float:
    """对输入电路执行 REM,返回缓解后的期望值。

    Args:
        circuit: 要缓解的电路(需含测量,executor 才能返回 counts)。
        executor: ``circuit -> counts`` 的 counts executor。
        inverse_confusion_matrix: 逆混淆矩阵(见 :mod:`diting_q.rem` 的生成器)。
        pauli: 对角可观测标签(必填)。
        num_qubits: 缺省取 ``len(pauli)``。

    Returns:
        读出误差缓解后的期望值。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"execute_with_rem expects a qiskit.QuantumCircuit, got {type(circuit)}."
        )
    if not callable(executor):
        raise TypeError("Argument `executor` must be callable.")

    noisy_counts = executor(circuit)
    mitigated_counts = mitigate_measurements(
        noisy_counts,
        inverse_confusion_matrix,
        num_qubits=len(pauli) if num_qubits is None else num_qubits,
    )
    return expectation_from_counts(
        mitigated_counts, pauli, num_qubits=len(pauli) if num_qubits is None else num_qubits
    )


def mitigate_executor(
    executor,
    *,
    inverse_confusion_matrix: npt.NDArray[np.float64] | None = None,
    method: str | None = None,
    pauli: str,
    num_qubits: int | None = None,
    **method_options,
):
    """把 counts executor 包装成 REM 缓解后的 **float executor**。

    两种模式,**必须且只能选一种**:

      * 原生矩阵法:``inverse_confusion_matrix=...`` 直接左乘 ``A^{-1}``
        (委托 :func:`execute_with_rem`,行为与旧版一致);
      * 方法库:``method="complete_matrix" | "mthree" | "bayesian" |
        "tensored" | "ctmp" | "ibu"``,内部调用
        :mod:`diting_q.rem.offline` 的对应
        ``execute_with_*`` 薄封装再算期望,其余 ``**method_options`` 透传
        (如 mthree 的 ``qubits`` / ``cal_method``)。方法路径每次调用会经
        executor 重跑校准电路(与 :func:`diting_q.rem.ibu.execute_with_ibu`
        相同;离线分步接口可避免重复校准)。

    新 executor 接收电路,内部做 counts 缓解 + 期望值计算。这正好是 ZNE 等
    ``circuit -> float`` 工具的输入形态,从而支持 REM 与其它技术叠加。
    """
    if not callable(executor):
        raise TypeError("Argument `executor` must be callable.")
    if (inverse_confusion_matrix is None) == (method is None):
        raise ValueError(
            "Exactly one of `inverse_confusion_matrix` or `method` must be given."
        )

    if method is not None:
        from .offline import _EXECUTE_WITH  # 延迟导入以避免模块循环

        try:
            execute_with_method = _EXECUTE_WITH[method]
        except KeyError:
            raise ValueError(
                f"Unknown REM method {method!r}; choose from "
                f"{sorted(_EXECUTE_WITH)}."
            ) from None

    @wraps(executor)
    def new_executor(circuit: QuantumCircuit) -> float:
        if method is None:
            # 委托 execute_with_rem:同一段"counts -> 缓解 -> 期望"管线不再内联
            # 第二份,且顺带获得其 circuit 类型守卫。
            return execute_with_rem(
                circuit,
                executor,
                inverse_confusion_matrix,
                pauli=pauli,
                num_qubits=num_qubits,
            )
        distribution = execute_with_method(circuit, executor, **method_options)
        return expectation_from_counts(distribution, pauli, num_qubits=num_qubits)

    return new_executor
