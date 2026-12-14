# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm design follows Mitiq's
# `mitiq/pec/representations/depolarizing.py` (GPL-3.0, Unitary Foundation).
# Coefficient formulas are ported verbatim; gate/circuit construction is done
# natively on Qiskit circuits.

"""去极化噪声下的 PEC 准概率表示。

假设噪声机器上"真实可执行"的操作集为
``O_alpha = D o P_alpha o U``(先执行理想门 ``U``、再追加一个 Pauli 门
``P_alpha``,最后由机器自带的去极化信道 ``D`` 作用)。本模块按 Temme et al.
2017 的解析公式,把任意 1/2 比特的理想门 ``U`` 展开成这些带噪操作的正负系数
线性组合。``noise_level`` 为非恒等 Pauli 的总概率 ``p``（Cirq 的约定）。
Qiskit Aer ``depolarizing_error`` 使用混合系数 ``lambda``，两者并不相同：
``p = (d**2 - 1) / d**2 * lambda``，其中 ``d = 2**num_qubits``。
若给出的是平均门失真率 ``r``，则 ``p = r * (d + 1) / d``。
"""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.circuit.library import XGate, YGate, ZGate
import math
from diting_q._validation import positive_int

from .sampling import _gate_key
from .types import NoisyOperation, OperationRepresentation

__all__ = [
    "represent_operation_with_global_depolarizing_noise",
    "represent_operation_with_local_depolarizing_noise",
    "represent_operations_in_circuit_with_global_depolarizing_noise",
    "represent_operations_in_circuit_with_local_depolarizing_noise",
    "depolarizing_probability_from_aer",
    "depolarizing_probability_from_infidelity",
    "aer_parameter_from_depolarizing_probability",
]

# 1Q / 2Q 表示系数出现奇点(1-epsilon -> 0)的 noise_level 上限。
_SINGULARITY_1Q = 3.0 / 4.0
_SINGULARITY_2Q = 15.0 / 16.0

_PAULI_GATES = (XGate(), YGate(), ZGate())


def _probability(value, upper, name):
    if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f'{name} must be finite and lie in [0, {upper}].')
    return float(value)


def depolarizing_probability_from_aer(parameter, num_qubits):
    """Convert Aer mixing lambda to total nonidentity Pauli probability p.

    D(rho)=(1-lambda)*rho+lambda*I/d; p=(d**2-1)/d**2*lambda.
    This conversion specifies a depolarizing model, not noise characterization.
    """
    d = 2**positive_int(num_qubits, 'num_qubits')
    return _probability(parameter, d*d/(d*d-1), 'Aer parameter') * (d*d-1)/(d*d)


def depolarizing_probability_from_infidelity(infidelity, num_qubits):
    """Under a global depolarizing approximation, p=r*(d+1)/d.

    r must be a known average gate infidelity, not an unspecified provider
    fidelity. For local noise on a 2q gate, per-qubit noise needs its own model.
    """
    d = 2**positive_int(num_qubits, 'num_qubits')
    return _probability(infidelity, d/(d+1), 'Average gate infidelity') * (d+1)/d


def aer_parameter_from_depolarizing_probability(probability, num_qubits):
    """Inverse conversion p -> Aer lambda for a global depolarizing channel."""
    d = 2**positive_int(num_qubits, 'num_qubits')
    return _probability(probability, 1, 'Nonidentity Pauli probability') * d*d/(d*d-1)


def _check_noise_level(noise_level: float, num_qubits: int, local: bool) -> None:
    """noise_level 是去极化信道概率 p,须在 [0,1) 且远离表示公式的奇点。"""
    singular = _SINGULARITY_1Q if (local or num_qubits == 1) else _SINGULARITY_2Q
    if not math.isfinite(noise_level) or noise_level < 0.0 or noise_level >= 1.0:
        raise ValueError(
            "noise_level (a depolarizing probability) must satisfy 0 <= "
            f"noise_level < 1, but got {noise_level}."
        )
    if noise_level >= singular:
        raise ValueError(
            "The quasi-probability representation diverges as the noise "
            f"level approaches {singular:.4f} "
            f"for a {'local' if local else 'global'} depolarizing channel on "
            f"{num_qubits} qubit(s). Got noise_level = {noise_level}."
        )


def _canonical_gate_circuit(ideal_operation: QuantumCircuit) -> tuple[QuantumCircuit, int]:
    """把 ideal_operation 归一成"作用在 0..k-1 规范比特上的副本"并返回 k。"""
    if not isinstance(ideal_operation, QuantumCircuit):
        raise TypeError(
            "ideal_operation must be a qiskit.QuantumCircuit, "
            f"got {type(ideal_operation)}."
        )
    num_qubits = len(ideal_operation.qubits)
    circuit = QuantumCircuit(num_qubits)
    circuit.global_phase = ideal_operation.global_phase
    # 重放所有非 barrier/measure 指令,保证副本布局为 0..k-1。
    for ins in ideal_operation.data:
        if ins.operation.name in ("barrier", "measure"):
            continue
        circuit.append(ins.operation, [ideal_operation.find_bit(q).index for q in ins.qubits])
    return circuit, num_qubits


def _append_paulis(
    circuit: QuantumCircuit,
    post_ops: list[tuple[int, int]],
) -> QuantumCircuit:
    """在 ``circuit``(作用在 0..k-1)末尾追加 Pauli 门。

    Args:
        post_ops: ``(pauli_index, qubit_position)`` 列表;pauli_index: 0=X,1=Y,2=Z。
    """
    out = circuit.copy()
    for pauli_index, position in post_ops:
        out.append(_PAULI_GATES[pauli_index], [out.qubits[position]])
    return out


def represent_operation_with_global_depolarizing_noise(
    ideal_operation: QuantumCircuit,
    noise_level: float,
    is_qubit_dependent: bool = True,
) -> OperationRepresentation:
    r"""给出在**全局**去极化噪声下理想操作的准概率表示。

    对 ``k`` 比特理想操作,其表示含 ``4**k`` 个基元:一个空 Pauli 项(系数为正)
    加其余 Pauli 项(系数为负)。``noise_level`` 为去极化信道概率。

    Args:
        ideal_operation: 待表示的理想操作(单门或短序列的 Qiskit 电路)。
        noise_level: 去极化信道概率 ``p``。
        is_qubit_dependent: 保留兼容参数(见 :class:`OperationRepresentation`)。
    """
    canonical, num_qubits = _canonical_gate_circuit(ideal_operation)

    if num_qubits == 1:
        _check_noise_level(noise_level, 1, local=False)
        epsilon = 4.0 / 3.0 * noise_level
        alpha_pos = 1.0 + (3.0 / 4.0) * epsilon / (1.0 - epsilon)
        alpha_neg = -(1.0 / 4.0) * epsilon / (1.0 - epsilon)
        alphas = [alpha_pos, alpha_neg, alpha_neg, alpha_neg]
        post_ops: list[list[tuple[int, int]]] = [[], [(0, 0)], [(1, 0)], [(2, 0)]]

    elif num_qubits == 2:
        _check_noise_level(noise_level, 2, local=False)
        epsilon = 16.0 / 15.0 * noise_level
        alpha_pos = 1.0 + (15.0 / 16.0) * epsilon / (1.0 - epsilon)
        alpha_neg = -(1.0 / 16.0) * epsilon / (1.0 - epsilon)
        alphas = [alpha_pos] + 15 * [alpha_neg]
        # 单比特 Pauli:q0 与 q1 各 X/Y/Z;再枚举双比特 Pauli 组合。
        post_ops = [[]]
        post_ops += [[(p, 0)] for p in range(3)]
        post_ops += [[(p, 1)] for p in range(3)]
        post_ops += [[(p0, 0), (p1, 1)] for p0 in range(3) for p1 in range(3)]

    else:
        raise ValueError(
            "Can only represent single- and two-qubit gates. "
            "Consider pre-compiling your circuit."
        )

    noisy_operations = [
        NoisyOperation(_append_paulis(canonical, ops)) for ops in post_ops
    ]
    return OperationRepresentation(
        canonical, noisy_operations, alphas, is_qubit_dependent,
        source_kind='depolarizing_model',
    )


def represent_operation_with_local_depolarizing_noise(
    ideal_operation: QuantumCircuit,
    noise_level: float,
    is_qubit_dependent: bool = True,
) -> OperationRepresentation:
    r"""给出在**局域**(每个比特各一个)去极化噪声下理想操作的准概率表示。

    Args:
        ideal_operation: 待表示的理想操作(单门或短序列的 Qiskit 电路)。
        noise_level: 每个比特上去极化信道概率 ``p``。
        is_qubit_dependent: 保留兼容参数。
    """
    canonical, num_qubits = _canonical_gate_circuit(ideal_operation)

    if num_qubits == 1:
        # 单比特局域 == 单比特全局。
        return represent_operation_with_global_depolarizing_noise(
            ideal_operation, noise_level, is_qubit_dependent
        )

    if num_qubits == 2:
        _check_noise_level(noise_level, 2, local=True)
        epsilon = noise_level * 4.0 / 3.0
        c_neg = -(1.0 / 4.0) * epsilon / (1.0 - epsilon)
        c_pos = 1.0 - 3.0 * c_neg

        alphas: list[float] = []
        post_ops: list[list[tuple[int, int]]] = []

        # 空 Pauli 项
        alphas.append(c_pos * c_pos)
        post_ops.append([])

        # 单比特 Pauli 项(每个比特上 X/Y/Z)
        for position in (0, 1):
            for p in range(3):
                alphas.append(c_neg * c_pos)
                post_ops.append([(p, position)])

        # 双比特 Pauli 项
        for p0 in range(3):
            for p1 in range(3):
                alphas.append(c_neg * c_neg)
                post_ops.append([(p0, 0), (p1, 1)])

        noisy_operations = [
            NoisyOperation(_append_paulis(canonical, ops)) for ops in post_ops
        ]
        return OperationRepresentation(
            canonical, noisy_operations, alphas, is_qubit_dependent,
            source_kind='depolarizing_model',
        )

    raise ValueError(
        "Can only represent single- and two-qubit gates. "
        "Consider pre-compiling your circuit."
    )


def _operations_of_circuit(
    circuit: QuantumCircuit,
) -> list[tuple[tuple, QuantumCircuit]]:
    """去重列出电路中的"可表示门",返回 ``(key, canonical_circuit)`` 列表。

    忽略 barrier 与 measure;遇 reset 报错。key 按 (门名, 比特数, 参数) 判定,
    使相同门(含相同参数)只生成一个表示。
    """
    seen: set[tuple] = set()
    ops: list[tuple[tuple, QuantumCircuit]] = []
    for ins in circuit.data:
        op = ins.operation
        if op.name in ("barrier", "measure"):
            continue
        if op.name == "reset":
            raise ValueError(
                "Circuit contains reset gates, which cannot be represented."
            )
        k = op.num_qubits
        if k not in (1, 2):
            raise ValueError(
                f"Gate {op.name} acts on {k} qubits; only single- and "
                "two-qubit gates can be represented. Consider pre-compiling."
            )
        # 键与采样侧(diting_q.pec.sampling._gate_key)共用同一实现,保证两侧
        # 结构匹配永不脱节。
        key = _gate_key(op.name, k, op.params)
        if key in seen:
            continue
        seen.add(key)
        single = QuantumCircuit(k)
        single.append(op, list(range(k)))
        ops.append((key, single))
    return ops


def represent_operations_in_circuit_with_global_depolarizing_noise(
    ideal_circuit: QuantumCircuit,
    noise_level: float,
) -> list[OperationRepresentation]:
    """对 ``ideal_circuit`` 中每个不同门生成全局去极化表示列表。

    Args:
        ideal_circuit: 理想电路(可含测量,测量门被忽略)。
        noise_level: (门无关的)去极化信道概率。
    """
    return [
        represent_operation_with_global_depolarizing_noise(circ, noise_level)
        for _, circ in _operations_of_circuit(ideal_circuit)
    ]


def represent_operations_in_circuit_with_local_depolarizing_noise(
    ideal_circuit: QuantumCircuit,
    noise_level: float,
) -> list[OperationRepresentation]:
    """对 ``ideal_circuit`` 中每个不同门生成局域去极化表示列表。"""
    return [
        represent_operation_with_local_depolarizing_noise(circ, noise_level)
        for _, circ in _operations_of_circuit(ideal_circuit)
    ]
