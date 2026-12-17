# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm design follows Mitiq's `mitiq/pec/sampling.py` (GPL-3.0,
# Unitary Foundation), rewritten to operate directly on Qiskit circuits.

"""从理想操作的准概率表示中采样"可实现的电路"。

对电路里每个理想门,按表示中系数绝对值的归一化分布抽一个基元(一段带噪可执行
电路),把整条电路替换成逐门采样结果的拼接。返回:
  * 若干条采样的电路(跑噪声机器),
  * 每条电路对应的符号(符号是逐门符号的乘积),
  * 整条电路表示的一范数(逐门一范数的乘积)。

约定:表示是"规范"的(作用在比特 0..k-1 上),采样时按位置回贴到宿主电路上;
电路中的测量指令被整体丢弃(PEC 只校正门噪声,测量由 executor 负责)。
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from qiskit import QuantumCircuit

from diting_q._rng import as_rng
from .types import NoisyOperation, OperationRepresentation

__all__ = ["sample_sequence", "sample_circuit"]


# ---------------------------------------------------------------------------
# 表示匹配(按 门名 + 比特数 + 参数 结构匹配,与具体比特位置无关)
# ---------------------------------------------------------------------------
def _round_param(param) -> Any:
    if isinstance(param, (int, float, np.floating)):
        return round(float(param), 12)
    return param


def _gate_key(name: str, num_qubits: int, params) -> tuple:
    return (name, num_qubits, tuple(_round_param(p) for p in params))


def _ideal_key(ideal: QuantumCircuit) -> tuple | None:
    """从表示的单门 ideal 电路抽取匹配键。"""
    for ins in ideal.data:
        if ins.operation.name in ("barrier", "measure"):
            continue
        op = ins.operation
        return _gate_key(op.name, len(ins.qubits), op.params)
    return None


def build_representation_map(
    representations: list[OperationRepresentation],
) -> dict[tuple, OperationRepresentation]:
    """把表示列表变成 O(1) 的结构键查找表(替换 Mitiq 的逐项线性扫描)。"""
    rep_map: dict[tuple, OperationRepresentation] = {}
    for rep in representations:
        key = _ideal_key(rep.ideal)
        if key is None:
            warnings.warn(
                "An OperationRepresentation has an empty/no-foldable ideal "
                "circuit and is ignored during sampling.",
                stacklevel=2,
            )
            continue
        rep_map.setdefault(key, rep)
    return rep_map


# ---------------------------------------------------------------------------
# 可折叠指令收集(忽略 barrier;测量只允许在末尾并整体丢弃;reset/中途测量报错)
# ---------------------------------------------------------------------------
def _foldable_instructions(
    circuit: QuantumCircuit,
) -> list[tuple[Any, tuple[int, ...]]]:
    """返回 ``[(operation, qidx), ...]``;qidx 为在原电路 qubits 中的全局下标。"""
    qmap = {q: i for i, q in enumerate(circuit.qubits)}
    instructions: list[tuple[Any, tuple[int, ...]]] = []
    seen_measure = False
    for ins in circuit.data:
        name = ins.operation.name
        if name == "barrier":
            continue
        if name == "measure":
            seen_measure = True
            continue
        if seen_measure:
            raise ValueError(
                "Circuit contains intermediate measurements, which PEC "
                "sampling does not support (measurements are delegated to "
                "the executor)."
            )
        if name == "reset":
            raise ValueError(
                "Circuit contains reset gates, which cannot be represented."
            )
        qi = tuple(qmap[q] for q in ins.qubits)
        instructions.append((ins.operation, qi))
    return instructions


def representation_coverage(circuit, representations):
    """Count exactly the instructions for which sample_circuit can draw a term."""
    available = build_representation_map(representations)
    gates = _foldable_instructions(circuit)
    matched = sum(_gate_key(op.name, len(qidx), op.params) in available for op, qidx in gates)
    return {'matched': matched, 'total': len(gates)}


def _append_fragment(
    output: QuantumCircuit,
    fragment: QuantumCircuit,
    actual_qubits: tuple,
) -> None:
    """把规范比特(0..k-1)上的 fragment 指令回贴到 output 的 actual_qubits 上。"""
    qmap = {fragment.qubits[i]: actual_qubits[i] for i in range(len(actual_qubits))}
    for ins in fragment.data:
        if ins.operation.name in ("barrier", "measure"):
            continue
        qargs = tuple(qmap[q] for q in ins.qubits)
        output.append(ins.operation, qargs)


def _append_operation(
    output: QuantumCircuit,
    op: Any,
    qidx: tuple[int, ...],
) -> None:
    output.append(op, [output.qubits[i] for i in qidx])


# ---------------------------------------------------------------------------
# 采样
# ---------------------------------------------------------------------------
def sample_sequence(
    ideal_operation: QuantumCircuit,
    representations: list[OperationRepresentation],
    random_state: int | np.random.Generator | None = None,
    num_samples: int = 1,
) -> tuple[list[QuantumCircuit], list[int], float]:
    """从一个理想操作中采样若干"可实现序列"。

    Args:
        ideal_operation: 待表示/采样的理想操作(单门电路)。
        representations: 理想操作的(候选)表示列表。若找不到表示,回退为
            透传(直接返回理想操作、符号 +1、局部一范数 1)。
        random_state: 随机种子。
        num_samples: 采样个数。

    Returns:
        ``(sequences, signs, norm)``。
    """
    rng = as_rng(random_state)
    key = _ideal_key(ideal_operation)
    rep = None
    if key is not None:
        rep = build_representation_map(representations).get(key)

    if rep is None:
        warnings.warn(
            f"No representation found for\n\n{ideal_operation}.", UserWarning
        )
        return (
            [ideal_operation.copy() for _ in range(num_samples)],
            [1] * num_samples,
            1.0,
        )

    norm = rep.norm
    sequences: list[QuantumCircuit] = []
    signs: list[int] = []
    for _ in range(num_samples):
        noisy_op: NoisyOperation
        noisy_op, sign, _ = rep.sample(rng)
        sequences.append(noisy_op.circuit)
        signs.append(sign)
    return sequences, signs, norm


def sample_circuit(
    circuit: QuantumCircuit,
    representations: list[OperationRepresentation],
    random_state: int | np.random.Generator | None = None,
    num_samples: int = 1,
) -> tuple[list[QuantumCircuit], list[int], float]:
    """从理想电路的准概率表示中采样若干条可实现的电路。

    Args:
        circuit: 待采样的理想电路。
        representations: 表示列表(未表示的电路部分逐字保留,符号 +1、范数 1)。
        random_state: 随机种子。
        num_samples: 采样电路条数。

    Returns:
        ``(sampled_circuits, signs, norm)``。
    """
    rng = as_rng(random_state)
    rep_map = build_representation_map(representations)

    instructions = _foldable_instructions(circuit)

    sampled_circuits = [
        circuit.copy_empty_like() for _ in range(num_samples)
    ]
    sampled_signs = [1] * num_samples
    norm = 1.0

    for op, qidx in instructions:
        key = _gate_key(op.name, len(qidx), op.params)
        rep = rep_map.get(key)
        if rep is None:
            # 未表示的电路部分:逐字保留。
            for out in sampled_circuits:
                _append_operation(out, op, qidx)
            continue

        norm *= rep.norm
        actual_qubits = tuple(sampled_circuits[0].qubits[i] for i in qidx)
        for s in range(num_samples):
            noisy_op, sign, _ = rep.sample(rng)
            sampled_signs[s] *= sign
            _append_fragment(sampled_circuits[s], noisy_op.circuit, actual_qubits)

    return sampled_circuits, sampled_signs, norm


def circuit_one_norm(
    circuit: QuantumCircuit,
    representations: list[OperationRepresentation],
) -> float:
    """只计算整条电路的表示一范数(逐门一范数之积,未表示门取 1)。

    供 :func:`diting_q.pec.construct_circuits` 估采样数用,避免为拿 norm 白采样。
    """
    rep_map = build_representation_map(representations)
    norm = 1.0
    for op, qidx in _foldable_instructions(circuit):
        key = _gate_key(op.name, len(qidx), op.params)
        rep = rep_map.get(key)
        if rep is not None:
            norm *= rep.norm
    return norm
