# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm follows Mitiq's `mitiq/cdr/clifford_training_data.py` (GPL-3.0,
# Unitary Foundation). Key clarifications vs. Mitiq:
#   * `fraction_non_clifford` is the fraction of non-Clifford gates that
#     *survive* in each returned (near-)Clifford circuit (Mitiq's internal
#     variable `num_to_replace` is mis-named: it is actually the "keep" count).
#   * Mitiq mutates one shared `operations` list in place across all training
#     circuits; we rebuild a fresh circuit per sample to avoid cross-talk.
#   * Axis rotations (RZ/RX/RY/P) and native R(theta,phi) are snapped while
#     preserving gate type. Native R uses the nearest equatorial Clifford.

"""生成 (近) Clifford 训练电路。

做法:找出电路中的非 Clifford 旋转门,每条训练电路里"保留"
``round(fraction_non_clifford * n)`` 个不动,其余吸附到最近的 Clifford 转角
(见 :func:`diting_q.cdr.clifford_utils.closest_clifford`),再重建整条电路。
当 ``round(fraction * n)`` 恰好到 0 或 n 时,为避免全部训练电路坍缩成同一份
(回归设计矩阵退化),保留数会被收窄到 ``1..n-1``(见
:func:`generate_training_circuits` 的边界守卫)。电路本就 Clifford 时返回
``num_training_circuits`` 份原电路副本。
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from diting_q._rng import as_rng
from diting_q._validation import positive_int
from .clifford_utils import _classify_operation, snapped_rotation

__all__ = ["generate_training_circuits"]


def _rotation_non_clifford_indices(circuit: QuantumCircuit) -> list[int]:
    """返回(转角非 Clifford 的)旋转门下标列表(即"可替换"的门)。"""
    indices = []
    for i, ins in enumerate(circuit.data):
        if _classify_operation(ins.operation) == "nonclifford":
            indices.append(i)
    return indices


def _rebuild_with_snapped_rotations(
    circuit: QuantumCircuit,
    replace_indices: set[int],
    random_state=None,
) -> QuantumCircuit:
    """重建电路,把 ``replace_indices`` 处的旋转门吸附到最近 Clifford 转角。

    保留除吸附外的全部指令(含测量);用全局位下标映射到 ``copy_empty_like``
    的新位对象上(qiskit 位对象不跨电路复用)。
    """
    out = circuit.copy_empty_like()
    qmap = {q: i for i, q in enumerate(circuit.qubits)}
    cmap = {c: i for i, c in enumerate(circuit.clbits)}
    for i, ins in enumerate(circuit.data):
        qargs = tuple(out.qubits[qmap[q]] for q in ins.qubits)
        cargs = tuple(out.clbits[cmap[c]] for c in ins.clbits)
        op = ins.operation
        if i in replace_indices:
            op = snapped_rotation(op, random_state=random_state)
        out.append(op, qargs, cargs)
    return out


def generate_training_circuits(
    circuit: QuantumCircuit,
    num_training_circuits: int,
    fraction_non_clifford: float,
    random_state=None,
) -> list[QuantumCircuit]:
    """返回 ``num_training_circuits`` 条 (近) Clifford 训练电路。

    Args:
        circuit: 关心的电路(假定所有非 Clifford 内容都位于 RZ/RX/RY/P 转角)。
        num_training_circuits: 训练电路条数。
        fraction_non_clifford: 每条训练电路里**保留**的非 Clifford 门比例。
        random_state: 随机种子(选择哪些门保留 / 等距吸附平局)。

    Returns:
        训练电路列表。若 ``circuit`` 本就是 Clifford,返回其副本列表。

    Raises:
        ValueError: ``fraction_non_clifford`` 不在 [0, 1]。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            "generate_training_circuits expects a qiskit.QuantumCircuit, "
            f"got {type(circuit)}."
        )
    positive_int(num_training_circuits, 'num_training_circuits')
    if not 0.0 <= fraction_non_clifford <= 1.0:
        raise ValueError(
            "Arg `fraction_non_clifford` must lie in [0, 1], got "
            f"{fraction_non_clifford}."
        )

    replaceable = _rotation_non_clifford_indices(circuit)
    if not replaceable:
        # 电路本就是 Clifford:直接返回副本。
        return [circuit.copy() for _ in range(num_training_circuits)]

    rng = as_rng(random_state)
    n_replaceable = len(replaceable)
    num_survive = int(round(fraction_non_clifford * n_replaceable))
    num_replace = n_replaceable - num_survive
    if n_replaceable > 1:
        # 边界守卫:num_replace 为 0 时训练电路 = 目标电路副本;为 n(全部吸附,
        # closest 吸附下每份转角相同)时所有训练电路彼此相同。两种情况都会让
        # 回归的设计矩阵坍缩成一条重复行(秩亏)。收窄到 [1, n-1]:每条训练电路
        # 既保留 >=1 个非 Clifford 转角、又至少吸附 1 个,保证各条训练行有变化。
        # 仅当 round(fraction*n) 恰好到 0 或 n 时生效,常规情形不受影响。
        num_replace = min(max(num_replace, 1), n_replaceable - 1)

    training: list[QuantumCircuit] = []
    for _ in range(num_training_circuits):
        # 每条训练电路用独立子随机流(由主 seed 派生),避免"选哪些门替换"与
        # "等距吸附平局"共享同一流而互相耦合。
        child = np.random.default_rng(rng.integers(0, 2**31 - 1))
        chosen = set(
            child.choice(replaceable, size=num_replace, replace=False).tolist()
        )
        training.append(_rebuild_with_snapped_rotations(circuit, chosen, child))
    return training
