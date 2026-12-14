# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm follows Mitiq's `mitiq/pt/pt.py` (GPL-3.0, Unitary Foundation):
# the Pauli frames below are taken verbatim from the static tables in that file
# (which themselves cite arXiv:2301.02690, Saki et al.). Implemented natively on
# qiskit.QuantumCircuit: no mitiq / no cirq dependency.

"""原生 Pauli 随机化(Pauli Twirling)的电路变换层。

做法与 mitiq/pt 完全一致:对每个两比特门 ``G``(CX 或 CZ),从该门的 **16 行
静态 Pauli 帧表**中均匀抽一行 ``(P, Q, R, S)``(P/R 作用在 control,Q/S 作用在
target),在 ``G`` 前插 ``P,Q``、后插 ``R,S``。因为 ``(R⊗S)·G·(P⊗Q) = G``(差一个
全局相位),**理想幺正不变**;而挂在该门上的噪声信道被不同帧共轭成不同方向,取
平均就把相干/确定性噪声随机化成 Pauli 噪声(随机化编译)。该平均(期望)由
:func:`diting_q.pt.pt.execute_with_pt` 承担 —— mitiq 只负责生成变体、不提供平均层。

约定:只对 ``CX``/``CZ`` 做 twirl(仓库在 rz/rx/cz 基上跑,两比特门只剩 CZ);
测量必须只在电路末尾(测量之后不再插帧,与包内其它工具的假设一致)。
"""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.circuit.library import XGate, YGate, ZGate

from diting_q._rng import as_rng

__all__ = ["generate_pauli_twirl_variants", "TWIRLABLE_2Q_GATES"]

#: 可 twirl 的两比特门名
TWIRLABLE_2Q_GATES = ("cx", "cz")

# ---------------------------------------------------------------------------
# 静态 Pauli 帧表(照抄 mitiq/pt/pt.py 的两张 16 行表;每个元组
# (P, Q, R, S) = (control 前, target 前, control 后, target 后),满足
# ``(R⊗S)·G·(P⊗Q) ∝ G``。数据出处 arXiv:2301.02690(Saki et al. 2023)。
# ---------------------------------------------------------------------------
_CNOT_TWIRLING_GATES = (
    ("I", "I", "I", "I"),
    ("I", "X", "I", "X"),
    ("I", "Y", "Z", "Y"),
    ("I", "Z", "Z", "Z"),
    ("Y", "I", "Y", "X"),
    ("Y", "X", "Y", "I"),
    ("Y", "Y", "X", "Z"),
    ("Y", "Z", "X", "Y"),
    ("X", "I", "X", "X"),
    ("X", "X", "X", "I"),
    ("X", "Y", "Y", "Z"),
    ("X", "Z", "Y", "Y"),
    ("Z", "I", "Z", "I"),
    ("Z", "X", "Z", "X"),
    ("Z", "Y", "I", "Y"),
    ("Z", "Z", "I", "Z"),
)

_CZ_TWIRLING_GATES = (
    ("I", "I", "I", "I"),
    ("I", "X", "Z", "X"),
    ("I", "Y", "Z", "Y"),
    ("I", "Z", "I", "Z"),
    ("X", "I", "X", "Z"),
    ("X", "X", "Y", "Y"),
    ("X", "Y", "Y", "X"),
    ("X", "Z", "X", "I"),
    ("Y", "I", "Y", "Z"),
    ("Y", "X", "X", "Y"),
    ("Y", "Y", "X", "X"),
    ("Y", "Z", "Y", "I"),
    ("Z", "I", "Z", "I"),
    ("Z", "X", "I", "X"),
    ("Z", "Y", "I", "Y"),
    ("Z", "Z", "Z", "Z"),
)

_TWIRL_TABLES = {"cx": _CNOT_TWIRLING_GATES, "cz": _CZ_TWIRLING_GATES}

_PAULI_GATE = {"X": XGate, "Y": YGate, "Z": ZGate}


def _apply_pauli(circuit: QuantumCircuit, qubit, label: str) -> None:
    """在 ``qubit`` 上追加一个 Pauli 门;``"I"`` 表示不插门。"""
    gate = _PAULI_GATE.get(label)
    if gate is not None:
        circuit.append(gate(), [qubit])


def _num_twirlable(circuit: QuantumCircuit) -> int:
    """统计电路中可 twirl 的两比特门个数(CX/CZ;测量后不计)。"""
    n = 0
    for ins in circuit.data:
        name = ins.operation.name
        if name == "measure":
            break
        if name in TWIRLABLE_2Q_GATES and len(ins.qubits) == 2:
            n += 1
    return n


def _pauli_twirl_circuit(circuit: QuantumCircuit, rng) -> QuantumCircuit:
    """返回输入电路的一个随机 twirl 变体(理想幺正与原电路相同)。

    Args:
        circuit: 待 twirl 的电路。CX/CZ 之外的门、barrier、末尾测量原样保留。
        rng: ``numpy.random.Generator``(由 :func:`generate_pauli_twirl_variants`
            统一创建;每个可 twirl 门独立抽一行)。

    Returns:
        一个新的 ``QuantumCircuit``(与原电路共享寄存器,不修改入参)。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"generate_pauli_twirl_variants expects a qiskit.QuantumCircuit, "
            f"got {type(circuit)}."
        )
    twirled = QuantumCircuit(*circuit.qregs, *circuit.cregs)

    seen_measure = False
    for ins in circuit.data:
        name = ins.operation.name
        qargs = ins.qubits
        cargs = ins.clbits
        if not seen_measure and name in _TWIRL_TABLES and len(qargs) == 2:
            frame = _TWIRL_TABLES[name][int(rng.integers(0, len(_CNOT_TWIRLING_GATES)))]
            p, q, r, s = frame
            # P 与 R 作用在 control(qargs[0]),Q 与 S 作用在 target(qargs[1])。
            _apply_pauli(twirled, qargs[0], p)
            _apply_pauli(twirled, qargs[1], q)
            twirled.append(ins.operation, qargs, cargs)
            _apply_pauli(twirled, qargs[0], r)
            _apply_pauli(twirled, qargs[1], s)
        else:
            if name == "measure":
                seen_measure = True
            twirled.append(ins.operation, qargs, cargs)
    return twirled


def generate_pauli_twirl_variants(
    circuit: QuantumCircuit,
    num_circuits: int = 10,
    random_state=None,
) -> list[QuantumCircuit]:
    """生成 ``num_circuits`` 个互相独立的随机 twirl 变体。

    与 mitiq ``generate_pauli_twirl_variants`` 语义一致(mitiq 每变体逐门独立
    ``random.choice`` 抽帧);``random_state`` 是本实现的**可复现扩展**(mitiq
    用全局 ``random`` 无种子参数)。

    Args:
        circuit: 待 twirl 的电路。
        num_circuits: 生成的变体数(默认 10,同 mitiq)。
        random_state: ``None``/``int``/``numpy.random.Generator``。

    Returns:
        变体电路列表。若电路不含可 twirl 的两比特门,则返回
        ``num_circuits`` 个原电路的浅拷贝(twirl 无效果)。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"generate_pauli_twirl_variants expects a qiskit.QuantumCircuit, "
            f"got {type(circuit)}."
        )
    from diting_q._validation import positive_int
    positive_int(num_circuits, 'num_circuits')
    if _num_twirlable(circuit) == 0:
        return [circuit.copy() for _ in range(num_circuits)]
    rng = as_rng(random_state)
    return [_pauli_twirl_circuit(circuit, rng) for _ in range(num_circuits)]
