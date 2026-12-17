# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm design follows Mitiq's `mitiq/zne/scaling/folding.py`
# (GPL-3.0, Unitary Foundation). Circuit manipulations are implemented
# natively on Qiskit circuits (no cirq / no mitiq dependency).

"""随机局域幺正折叠(randomized local unitary folding)。

对应 Mitiq 的 ``fold_gates_at_random``:对电路中的(子集)门应用映射
``G -> G G^dag G``,使电路的"噪声总量"按比例因子 ``scale_factor``
放大,常用于零噪声外推(ZNE)的噪声缩放步骤。

折叠语义:
    对每个门 ``G``,按折叠掩码在其后追加 ``k`` 个 ``(G^dag, G)`` 对,
    使折叠后电路含有的门数(或按 fidelity 加权的"噪声权重")近似为
    原电路的 ``scale_factor`` 倍。门被选中的顺序是随机的(可用
    ``seed`` 复现)。
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit

__all__ = ["UnfoldableCircuitError", "fold_gates_at_random"]


class UnfoldableCircuitError(Exception):
    """电路不可折叠时抛出(存在中途测量 / 非幺正通道等)。"""


# ---------------------------------------------------------------------------
# fidelity 权重解析
# ---------------------------------------------------------------------------
# 同义门名映射: 用户传入的键(或门的 name)统一归一化到 qiskit 门名。
_GATE_NAME_SYNONYMS = {
    "h": "h",
    "x": "x",
    "y": "y",
    "z": "z",
    "i": "id",
    "id": "id",
    "s": "s",
    "sdg": "sdg",
    "t": "t",
    "tdg": "tdg",
    "sx": "sx",
    "sxdg": "sxdg",
    "rx": "rx",
    "ry": "ry",
    "rz": "rz",
    "cx": "cx",
    "cnot": "cx",
    "cy": "cy",
    "cz": "cz",
    "ch": "ch",
    "swap": "swap",
    "iswap": "iswap",
    "sqrt_swap": "sqrt_swap",
    "ccx": "ccx",
    "toffoli": "ccx",
    "cswap": "cswap",
    "fredkin": "cswap",
}
# 有资格出现在 ``fidelities`` 键里的门名(归一化后)。
_SUPPORTED_SPECIFIC_KEYS = set(_GATE_NAME_SYNONYMS.values())


def _normalize_name(op_name: str) -> str:
    """把 qiskit 门名(如 'cx')归一化为标准名;不认识的名字原样小写返回。"""
    return _GATE_NAME_SYNONYMS.get(op_name.lower(), op_name.lower())


def _default_weight(num_qubits: int) -> float:
    """默认"噪声权重"(infidelity 尺度):假定单门默认保真度 0.99,权重 = 1 - 0.99**n。

    与 :func:`_parse_fidelities` 产出的 ``1 - fidelity`` 保持同一量级,否则未
    指定保真度的门(权重 ~0.98)会比显式标为最噪的门(权重 ~0.02)重约 50 倍,
    折叠掩码会优先折最"轻"的门,与"按噪声权重折叠"的意图相反。
    """
    return 1.0 - 0.99 ** num_qubits


def _parse_fidelities(fidelities: dict) -> dict:
    """把用户传入的 ``{门名: 保真度}`` 解析为 ``{权重键: 权重}``。

    权重 = 1 - 保真度。键支持:
      * 门名(大小写不敏感, 接受别名, 见 _GATE_NAME_SYNONYMS);
      * "single" / "double" / "triple" —— 按门作用的量子比特数匹配。
    """
    if not fidelities:
        return {}
    if not all(0.0 < f <= 1.0 for f in fidelities.values()):
        raise ValueError("Fidelities must be in the interval (0, 1].")

    weights: dict = {}
    for key, fidelity in fidelities.items():
        if not isinstance(key, str):
            raise ValueError(f"Cannot parse fidelity key {key!r} of type {type(key)}.")
        k = key.lower()
        if k in ("single", "double", "triple"):
            weights[k] = 1.0 - fidelity
        else:
            canonical = _GATE_NAME_SYNONYMS.get(k, k)
            if canonical not in _SUPPORTED_SPECIFIC_KEYS:
                warnings.warn(
                    f"You passed a fidelity for gate {key!r}, which is not "
                    "in the supported set; it will be ignored.",
                    stacklevel=3,
                )
                continue
            weights[canonical] = 1.0 - fidelity
    return weights


def _get_weight(op, num_qubits: int, fidelities: dict) -> float:
    """计算单个门的折叠权重(对照 Mitiq folding._get_weight_for_gate)。"""
    weight = _default_weight(num_qubits)
    if not fidelities:
        return weight
    if "single" in fidelities and num_qubits == 1:
        weight = fidelities["single"]
    elif "double" in fidelities and num_qubits == 2:
        weight = fidelities["double"]
    elif "triple" in fidelities and num_qubits == 3:
        weight = fidelities["triple"]

    canonical = _normalize_name(op.name)
    if canonical in fidelities:
        weight = fidelities[canonical]
    return weight


# ---------------------------------------------------------------------------
# 电路指令收集 / 折叠前检查
# ---------------------------------------------------------------------------
def _collect_instructions(circuit: QuantumCircuit) -> list[tuple]:
    """把电路展开为无 barrier 的指令列表。

    返回 ``[(operation, qidx, cidx, name), ...]``;``qidx/cidx`` 是该指令作用
    的量子比特/经典比特在 ``circuit.qubits / circuit.clbits`` 中的全局下标
    (保证跨 ``copy_empty_like`` 重建时按寄存器下标对齐)。
    """
    qmap = {q: i for i, q in enumerate(circuit.qubits)}
    cmap = {c: i for i, c in enumerate(circuit.clbits)}
    ops: list[tuple] = []
    for ins in circuit.data:
        if ins.operation.name == "barrier":
            # barrier 不带噪声、不可逆;与 Mitiq 的 qiskit 路径(RemoveBarriers)
            # 一致,折叠时直接丢弃。
            continue
        qi = tuple(qmap[q] for q in ins.qubits)
        ci = tuple(cmap[c] for c in ins.clbits)
        ops.append((ins.operation, qi, ci, ins.operation.name))
    return ops


def _split_measurements(ops: list[tuple]) -> tuple[list[tuple], list[tuple]]:
    """把指令列表切成 (foldable_gates, measurements)。

    检查折叠前提(对照 Mitiq folding._check_foldable):
      * 不允许 reset 等非幺正、非测量通道;
      * 所有测量指令必须位于电路末尾(不允许中途测量)。
    """
    first_measure: int | None = None
    for i, (_, _, _, name) in enumerate(ops):
        if name == "measure":
            if first_measure is None:
                first_measure = i
        else:
            if name == "reset":
                raise UnfoldableCircuitError(
                    "Circuit contains reset gates (non-unitary, non-measurement) "
                    "and cannot be folded."
                )
            if first_measure is not None:
                raise UnfoldableCircuitError(
                    "Circuit contains intermediate measurements and cannot be folded."
                )
    if first_measure is None:
        return list(ops), []
    return list(ops[:first_measure]), list(ops[first_measure:])


def _inverse_operation(op):
    """求门的逆;不可逆则抛 UnfoldableCircuitError。"""
    try:
        return op.inverse()
    except Exception as exc:  # noqa: BLE001 -- 任何失败都说明该门不可折
        raise UnfoldableCircuitError(
            f"Circuit contains a gate ({op.name}) whose inverse is not "
            "implemented, so it cannot be folded."
        ) from exc


# ---------------------------------------------------------------------------
# 折叠掩码
# ---------------------------------------------------------------------------
def _create_fold_mask(
    weight_mask: Sequence[float], scale_factor: float, seed=None
) -> list[int]:
    """计算折叠掩码(对照 Mitiq folding._create_fold_mask)。

    返回列表 ``num_folds_mask``:第 j 个元素表示第 j 个门 ``G_j`` 之后应追加
    的 ``(G_j^dag, G_j)`` 对数。总噪声权重近似等于 ``scale_factor`` 乘以输入
    电路权重;权重约等于 0 的门视为理想门、不折叠。
    """
    if not np.isfinite(scale_factor) or scale_factor < 1.0:
        raise ValueError(
            f"Requires scale_factor >= 1 but scale_factor = {scale_factor}."
        )

    # 先均匀折叠到 <= scale_factor 的最大奇数整数
    num_uniform_folds = int((scale_factor - 1.0) / 2.0)
    odd_integer_scale_factor = 2 * num_uniform_folds + 1

    num_folds_mask = [
        0 if np.isclose(w, 0.0) else num_uniform_folds for w in weight_mask
    ]
    if np.isclose(odd_integer_scale_factor, scale_factor):
        return num_folds_mask

    # 随机挑门,贪婪地逐个追加折叠,直到最接近目标比例
    folding_order = list(range(len(weight_mask)))
    from diting_q._rng import as_rng
    rng = as_rng(seed)
    rng.shuffle(folding_order)

    input_weight = sum(weight_mask)
    output_weight = odd_integer_scale_factor * input_weight
    approx_error = np.abs(output_weight - scale_factor * input_weight)
    for j in folding_order:
        if np.isclose(weight_mask[j], 0.0):
            continue
        new_output_weight = output_weight + 2 * weight_mask[j]
        new_approx_error = np.abs(new_output_weight - scale_factor * input_weight)
        if new_approx_error >= approx_error:
            break
        approx_error = new_approx_error
        output_weight = new_output_weight
        num_folds_mask[j] += 1
    return num_folds_mask


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def fold_gates_at_random(
    circuit: QuantumCircuit,
    scale_factor: float,
    seed: int | None = None,
    fidelities: dict | None = None,
    *,
    random_state=None,
) -> QuantumCircuit:
    """对电路做"随机局域折叠"以近似把噪声放大 ``scale_factor`` 倍。

    对(随机挑选的)门子集应用 ``G -> G G^dag G``。折叠后电路的门数(或按
    fidelity 加权的噪声)约为原电路的 ``scale_factor`` 倍。

    Args:
        circuit: 待折叠的 Qiskit 电路。要求测量只在电路末尾。
        scale_factor: 噪声缩放因子(任意实数 >= 1)。折叠后的总权重近似等于
            ``scale_factor`` 乘以原权重。
        seed: 兼容旧调用名，与 random_state 不能同时指定。
        random_state: None / int / numpy.random.Generator，与其他技术一致。
        fidelities: 可选的 ``{门名/类别: 保真度}`` 字典。折叠某个门时按它的
            "infidelity"(1 - 保真度)贡献噪声权重,而非默认的等权假设。键可为:
              * 门名,如 ``"H"`` / ``"CNOT"`` / ``"cx"``(大小写不敏感,
                别名 cx↔cnot、ccx↔toffoli、cswap↔fredkin 等);
              * ``"single"`` / ``"double"`` / ``"triple"`` —— 匹配作用 1/2/3
                个量子比特的门。
            未指定的门按默认单门保真度 0.99 折算噪声权重(``1 - 0.99**n``,
            n 为该门作用的量子比特数),与显式保真度的 ``1 - fidelity`` 同尺度。
            保真度需在 (0, 1] 区间。

    Returns:
        折叠后的新 Qiskit 电路(输入不被修改)。barrier 被丢弃;测量指令保持
        在原位置的语义并重新置于末尾。

    Raises:
        UnfoldableCircuitError: 电路含有中途测量或不可逆(非幺正)通道。
        ValueError: ``scale_factor < 1`` 或保真度取值非法。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"fold_gates_at_random expects a qiskit.QuantumCircuit, "
            f"got {type(circuit)}."
        )
    if seed is not None and random_state is not None:
        raise ValueError('Specify random_state or legacy seed, not both.')
    from diting_q._rng import as_rng
    rng = as_rng(seed if random_state is None else random_state)
    if not np.isfinite(scale_factor) or scale_factor < 1.0:
        raise ValueError(
            f"Requires scale_factor >= 1 but scale_factor = {scale_factor}."
        )

    gates, measurements = _split_measurements(_collect_instructions(circuit))
    weight_dict = _parse_fidelities(fidelities or {})
    weights = [_get_weight(op, len(qi), weight_dict) for op, qi, _, _ in gates]
    num_folds_mask = _create_fold_mask(weights, scale_factor, rng)

    if len(num_folds_mask) != len(gates):
        raise UnfoldableCircuitError(
            "Circuit and folding mask have incompatible sizes."
        )

    # 重建电路: 用 copy_empty_like 保留寄存器布局,再按全局下标写入新位对象
    # (qiskit 的位对象不跨电路复用)。
    folded = circuit.copy_empty_like()
    for (op, qi, ci, _), num_folds in zip(gates, num_folds_mask):
        qargs = tuple(folded.qubits[i] for i in qi)
        cargs = tuple(folded.clbits[i] for i in ci)
        folded.append(op, qargs, cargs)
        if num_folds:
            inv = _inverse_operation(op)
            for _ in range(num_folds):
                folded.append(inv, qargs, cargs)
                folded.append(op, qargs, cargs)

    # 重新放回测量(保持原始 (qubit, clbit) 对应)
    for op, qi, ci, _ in measurements:
        qargs = tuple(folded.qubits[i] for i in qi)
        cargs = tuple(folded.clbits[i] for i in ci)
        folded.append(op, qargs, cargs)

    base_weight = sum(weights)
    added_weight = 2 * sum(weight * pairs for weight, pairs in zip(weights, num_folds_mask))
    folded.metadata = {
        **(folded.metadata or {}),
        'diting_q_zne_folding': {
            'requested_scale': float(scale_factor),
            'fold_weight_scale': 1.0 + added_weight / base_weight if base_weight else 1.0,
            'fold_pairs': sum(num_folds_mask),
        },
    }
    return folded
