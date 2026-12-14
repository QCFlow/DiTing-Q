# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm follows Mitiq's `mitiq/pt` (GPL-3.0, Unitary Foundation). mitiq's
# `mitiq/pt` is *transform-only*: it exports `generate_pauli_twirl_variants`
# (+ the per-gate twirl helpers) and leaves averaging to the caller. This module
# adds an offline ``construct_circuits`` / ``combine_results`` pair and keeps
# ``execute_with_pt`` as a thin convenience wrapper.

"""Pauli 随机化(Pauli Twirling, PT)高层 API。

PT 把电路里的两比特门随机替换成"等价 + 随机 Pauli 帧"(见
:mod:`diting_q.pt.twirling`),把相干/确定性噪声随机化成 Pauli 噪声;统计上,对随机
变体求平均即可获得更接近理想期望的结果(仓库 ``DDPT.py``/``PT.ipynb`` 就取这一
平均。推荐用 ``construct_circuits`` 生成线路、在外部平台执行，再用
``combine_results`` 合并；``execute_with_pt`` 是这三步的便捷封装。

典型用法::

    from diting_q.pt import execute_with_pt
    from qiskit import QuantumCircuit

    def executor(circuit: QuantumCircuit) -> float:
        # 在噪声后端上运行 circuit,返回 <O> 的估计
        ...

    mitigated = execute_with_pt(circuit, executor, num_circuits=10)
"""

from __future__ import annotations

from qiskit import QuantumCircuit
from diting_q._validation import finite_vector, positive_int

from .twirling import _num_twirlable, generate_pauli_twirl_variants

__all__ = ["construct_circuits", "combine_results", "execute_with_pt"]


def construct_circuits(
    circuit: QuantumCircuit,
    *,
    num_circuits: int = 10,
    random_state=None,
    fusion_basis_gates=None,
) -> list[QuantumCircuit]:
    """生成需要执行的 Pauli-twirl 电路。

    若输入不含可 twirl 的 CX/CZ，只返回一个电路副本，避免在真机上重复执行
    完全相同的任务。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"construct_circuits expects a qiskit.QuantumCircuit, got {type(circuit)}."
        )
    positive_int(num_circuits, 'num_circuits')
    if _num_twirlable(circuit) == 0:
        variants = [circuit.copy()]
    else:
        variants = generate_pauli_twirl_variants(
            circuit, num_circuits=num_circuits, random_state=random_state
        )
    if fusion_basis_gates is not None:
        # Preserve randomized CX frames: absorb only adjacent 1q corrections.
        from qiskit import transpile
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.passes import Optimize1qGatesDecomposition
        basis = list(fusion_basis_gates)
        if not basis or any(not isinstance(g, str) for g in basis):
            raise ValueError("fusion_basis_gates must contain basis gate names.")
        manager = PassManager([Optimize1qGatesDecomposition(basis=basis)])
        variants = [manager.run(transpile(v, basis_gates=basis,
                         optimization_level=0, seed_transpiler=3407)) for v in variants]
    return variants


def combine_results(results: list[float]) -> float:
    """对各随机 twirl 变体的实验期望值求算术平均。"""
    values = finite_vector(results, 'results')
    return float(values.mean())


def execute_with_pt(
    circuit: QuantumCircuit,
    executor,
    *,
    num_circuits: int = 10,
    random_state=None,
    fusion_basis_gates=None,
) -> float:
    """对输入电路执行 Pauli twirling,返回随机变体期望的平均值。

    Args:
        circuit: 要抑制噪声的 Qiskit 电路。
        executor: ``circuit -> float`` 的调用对象,把电路运行一次并返回期望值。
        num_circuits: 生成并运行的随机 twirl 变体数(默认 10,同 mitiq 的
            ``generate_pauli_twirl_variants`` 默认)。
        random_state: ``None``/``int``/``numpy.random.Generator``(可复现)。

    Returns:
        平均后的误差缓解期望值。若电路不含可 twirl 的两比特门,等价于
        ``executor(circuit)``(只跑一次)。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"execute_with_pt expects a qiskit.QuantumCircuit, got {type(circuit)}."
        )
    if not callable(executor):
        raise TypeError("Argument `executor` must be callable.")
    positive_int(num_circuits, 'num_circuits')

    variants = construct_circuits(
        circuit,
        num_circuits=num_circuits,
        random_state=random_state,
        fusion_basis_gates=fusion_basis_gates,
    )
    values = [float(executor(c)) for c in variants]
    return combine_results(values)
