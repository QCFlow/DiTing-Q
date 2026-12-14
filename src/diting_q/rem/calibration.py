# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# This module is a diting_q-native addition: Mitiq's `mitiq/rem` has no
# calibration-circuit builder (users must supply the inverse confusion matrix),
# so we build the standard two-circuit local readout calibration ourselves.
#
# Alignment note: the design here intentionally covers what the Tianyan
# `repository/rem.py` scheme (mthree M3Mitigation + balanced calibration)
# needs, while staying pure numpy/qiskit:
#   * 物理布局(layout):仓库用 `balanced_cal_circuits(num_logical, system_qubits,
#     layout)` 直接在物理比特上造校准电路并测 layout;我们用可选 `layout` 对齐。
#   * 平衡校准集(Hadamard):仓库用 mthree `HadamardGenerator` 生成"每比特 0/1
#     制备各占一半"的多个 prep 态;我们用 Sylvester-Hadamard 生成等价的平衡集
#     (:func:`balanced_calibration_states`),并允许任意自定义 prep 位串集。
# 默认行为(全0/全1、逻辑比特、Z 基)保持不变。
#
# 关于"测量基":本包不做"X 基校准电路"(不在校准里加 H)。理由:读出混淆 A 是
# Z 分析器的性质,与数据测量前是否做了基旋转(H)无关;对"测 X parity"这类数据,
# 数据自己带 H,校准仍用 Z 的 |0>/|1> 电路估同一个 A,再对**最终 bitstring** 施加
# A^{-1} 即可——纠正对加了基旋转的数据同样成立(basis-agnostic)。仓库 rem.py 也
# 只在 Z 基校准,repo 的 GHZ parity 就是 Z 测量,故无需同基变体。

"""局域读出校准:估每比特的混淆概率,进而张量出整体逆混淆矩阵。

方法(设备厂商通用的局域校准):跑校准电路,分别估
  * ``p0_i`` —— 真实为 0 却测得 1 的比例;
  * ``p1_i`` —— 真实为 1 却测得 0 的比例。

据此构造每比特的 2×2 混淆矩阵 ``[[1-p0_i, p1_i], [p0_i, 1-p1_i]]``(列=真实、
行=观测),逐块求伪逆后作 Kronecker 积,即得整体逆混淆矩阵。隐含假设是读出错误
在各比特间独立(与 :func:`generate_inverse_confusion_matrix` 相同的模型)。

校准电路由两个自由度描述:
  * **prep 位串集**:每个位串 ``p`` 代表"把哪些比特制备成 1"。默认 ``'01'``
    只用 ``0...0`` / ``1...1`` 两个极值态;``'balanced'`` 用平衡(Hadamard)集;
    也可直接传一组位串(长度 = 比特数)。
  * **layout**:将"逻辑比特 i → 物理比特 layout[i]"。缺省 ``None`` = 逻辑
    比特 0..n-1(与早期版本一致)。给 layout 时电路宽度 = ``max(layout)+1``,
    只测 layout 上的 n 个比特(镜像 repository/rem.py 的 ``balanced_cal_circuits``)。
"""

from __future__ import annotations

from functools import reduce

import numpy as np
import numpy.typing as npt
from qiskit import QuantumCircuit

from .inverse_confusion_matrix import _normalize_counts_key, _normalize_counts

__all__ = [
    "generate_calibration_circuits",
    "balanced_calibration_states",
    "inverse_confusion_matrix_from_calibration",
    "inverse_confusion_matrix_from_calibration_set",
]


# ---------------------------------------------------------------------------
# prep 位串集
# ---------------------------------------------------------------------------
def _default_prep_states(num_qubits: int) -> list[str]:
    """全0 / 全1 两个极值态(默认、也最省):每个比特恰好被制备 0 和 1 各一次。"""
    return ["0" * num_qubits, "1" * num_qubits]


def _sylvester_hadamard(order: int) -> np.ndarray:
    """Sylvester-Hadamard 矩阵:``H_1 = [1]``;``H_{2k} = [[H,H],[H,-H]]``。"""
    h = np.array([[1.0]])
    while h.shape[0] < order:
        h = np.block([[h, h], [h, -h]])
    return h


def balanced_calibration_states(num_qubits: int) -> list[str]:
    """返回一组**平衡**的 prep 位串(Hadamard 设计,mthree ``HadamardGenerator``
    的思路),每个比特在整个集合里约一半电路被制备 0、一半被制备 1。

    取 Sylvester-Hadamard 阵 ``H``(阶 ``M`` = 不小于 ``num_qubits+1`` 的 2 的
    幂),丢掉全 +1 的第一列后取前 ``num_qubits`` 列,把每行编码成位串(+1→0、
    -1→1)。由于除第一列外 Hadamard 每列正好 M/2 个 -1,因此每比特在 M 个电路
    中恰好 M/2 个被制备 1 —— 0/1 采样完全均衡,对单比特翻转率估计与极值态同
    等价但抗漂移更强(仓库/rem.py 用 mthree 平衡集校准的原因)。

    Args:
        num_qubits: 参与校准的比特数。

    Returns:
        ``list[str]``:位串长度 = ``num_qubits``,第 i 个字符是比特 i 的 prep。
    """
    if num_qubits < 1:
        raise ValueError(f"`num_qubits` must be >= 1, got {num_qubits}.")
    order = 1
    while order < num_qubits + 1:
        order *= 2
    h = _sylvester_hadamard(order)  # (M, M), 行=电路、列=比特
    cols = [i for i in range(1, num_qubits + 1)]  # 跳过全 1 的第一列
    states = []
    for row in range(order):
        chars = ["1" if h[row, c] < 0 else "0" for c in cols]
        states.append("".join(chars))
    return states


def _resolve_prep_states(num_qubits: int, prep_states) -> list[str]:
    """把 ``'01'`` / ``'balanced'`` / 显式位串集统一成 list[str]。"""
    if prep_states is None or prep_states == "01":
        return _default_prep_states(num_qubits)
    if prep_states == "balanced":
        return balanced_calibration_states(num_qubits)
    out = []
    for s in prep_states:
        if isinstance(s, int):  # 允许 int 态(如 0/1)
            s = format(s, f"0{num_qubits}b")
        s = str(s)
        if len(s) != num_qubits:
            raise ValueError(
                f"Prep state {s!r} has length {len(s)} but expected {num_qubits}."
            )
        if set(s) - {"0", "1"}:
            raise ValueError(f"Prep state {s!r} contains characters other than 0/1.")
        out.append(s)
    if not out:
        raise ValueError("`prep_states` must contain at least one pattern.")
    return out


def _calibration_circuit_for_pattern(
    pattern: str,
    num_qubits: int,
    layout,
) -> QuantumCircuit:
    """按单个 prep 位串构造一个校准电路(测量 layout 上的 n 个比特)。"""
    if layout is None:
        meas = list(range(num_qubits))
        qc = QuantumCircuit(num_qubits, num_qubits)
    else:
        layout = list(layout)
        if len(layout) != num_qubits:
            raise ValueError(
                f"`layout` must have {num_qubits} entries (one per logical qubit), "
                f"got {len(layout)}."
            )
        meas = list(layout)
        qc = QuantumCircuit(max(layout) + 1, num_qubits)
    for i, bit in enumerate(pattern):
        if bit == "1":
            qc.x(meas[i])
    qc.measure(meas, range(num_qubits))
    return qc


def generate_calibration_circuits(
    num_qubits: int,
    *,
    prep_states="01",
    layout=None,
) -> list[QuantumCircuit]:
    """返回校准用的电路(每个电路制备一个 prep 态后测量)。

    Args:
        num_qubits: 参与校准的比特数。
        prep_states: ``'01'``(默认,全0/全1 两个电路)、``'balanced'``(平衡
            Hadamard 集,:func:`balanced_calibration_states`),或一组位串/整数。
        layout: 物理比特映射,``layout[i]`` = 逻辑比特 i 所在的物理比特;
            ``None`` 表示用逻辑比特 0..n-1。给定时电路宽度 = ``max(layout)+1``,
            只测量 layout 上的 n 个比特(镜像 repository/rem.py)。

    Returns:
        校准电路列表,与 prep 位串集一一对应。
    """
    if num_qubits < 1:
        raise ValueError(f"`num_qubits` must be >= 1, got {num_qubits}.")
    patterns = _resolve_prep_states(num_qubits, prep_states)
    return [
        _calibration_circuit_for_pattern(p, num_qubits, layout)
        for p in patterns
    ]


# ---------------------------------------------------------------------------
# 从校准 counts 估翻转率 / 逆混淆矩阵
# ---------------------------------------------------------------------------
def _per_qubit_flip_probs(
    counts_list: list[dict],
    patterns: list[str],
    num_qubits: int,
) -> tuple[list[float], list[float]]:
    """从"每个 prep 态测得的一堆 counts"估逐比特翻转率 ``p0``/``p1``。

    对每个比特 i,只用那些把 i 制备成 0(或 1)的电路来估 ``p0_i``(或 ``p1_i``),
    并按各电路总 shot 加权,故任意 prep 设计(极值态、平衡集、全集)都适用。
    """
    if len(counts_list) != len(patterns):
        raise ValueError(
            f"Got {len(counts_list)} counts dicts but {len(patterns)} prep states; "
            "they must match one-to-one."
        )
    flipped0 = np.zeros(num_qubits)  # 真实0 测得1 的次数
    total0 = np.zeros(num_qubits)
    flipped1 = np.zeros(num_qubits)  # 真实1 测得0 的次数
    total1 = np.zeros(num_qubits)

    for counts, pat in zip(counts_list, patterns):
        shots = 0.0
        for key, val in _normalize_counts(counts, num_qubits).items():
            shots += val
            for i in range(num_qubits):
                # counts 键 little-endian:比特 i 的测量结果在 (n-1-i) 字符处
                bit = key[num_qubits - 1 - i]
                if pat[i] == "1":
                    if bit == "0":
                        flipped1[i] += val
                    total1[i] += val
                else:
                    if bit == "1":
                        flipped0[i] += val
                    total0[i] += val
        if shots == 0:
            raise ValueError("Calibration counts are empty.")

    if np.any(total0 == 0) or np.any(total1 == 0):
        raise ValueError(
            "Some qubit never appears prepared as 0 (or as 1) across the prep "
            "set; cannot estimate both flip rates. Use '01' or 'balanced'."
        )
    return (flipped0 / total0).tolist(), (flipped1 / total1).tolist()


def _inverse_from_flip_probs(
    p0: list[float],
    p1: list[float],
    num_qubits: int,
) -> npt.NDArray[np.float64]:
    """由逐比特翻转率张量出整体逆混淆矩阵(列=真实、行=观测)。"""
    inv = reduce(
        np.kron,
        [
            np.linalg.pinv(
                np.array([[1.0 - p0[i], p1[i]], [p0[i], 1.0 - p1[i]]])
            )
            for i in range(num_qubits - 1, -1, -1)
        ],
    )
    return np.asarray(inv, dtype=np.float64)


def _repo_diagfill_p01(
    counts_list: list[dict],
    patterns: list[str],
    num_qubits: int,
) -> tuple[list[float], list[float]]:
    """复刻 repository/rem.py ``cal_inv_conf_mat``(rem.py:22-51)的**对角填充**估计。

    只统计"测得 = 制备"(保对角),非对角取补,得到每比特翻转率 p0/p1。分母用
    "相关电路总 shot"(仓库写死 ``denom = shots / 2``,只在恰好两个相关电路时精确;
    这里按实际分母算,是对该常数分母 bug 的修正,见 :mod:`diting_q.rem` 头注释)。
    供 demo 对照 :func:`_per_qubit_flip_probs` 验证两套估计在独立读出模型下一致。

    Args:
        counts_list: 与 ``patterns`` 一一对应的 counts 列表。
        patterns: 已解析的 prep 位串(list[str],每串长 ``num_qubits``)。
        num_qubits: 比特数。

    Returns:
        ``(p0, p1)``,每项为每比特翻转率(真实0测得1 / 真实1测得0)。
    """
    cal00 = np.zeros(num_qubits)  # 制备0 且测得0 的次数(保对角)
    cal11 = np.zeros(num_qubits)  # 制备1 且测得1 的次数
    n0 = np.zeros(num_qubits)  # 相关电路总 shot:制备0
    n1 = np.zeros(num_qubits)  # 相关电路总 shot:制备1
    for counts, pat in zip(counts_list, patterns):
        for raw_key, val in counts.items():
            key = _normalize_counts_key(raw_key, num_qubits)
            for i in range(num_qubits):
                obs = key[num_qubits - 1 - i]
                if pat[i] == "0":
                    cal00[i] += val if obs == "0" else 0.0
                    n0[i] += val
                else:
                    cal11[i] += val if obs == "1" else 0.0
                    n1[i] += val
    return (1.0 - cal00 / n0).tolist(), (1.0 - cal11 / n1).tolist()


def _repo_diagfill_inverse(
    counts_list: list[dict],
    patterns: list[str],
    num_qubits: int,
) -> npt.NDArray[np.float64]:
    """仓库对角填充估计量的整体逆混淆矩阵版(仅 demo 对照用)。

    估算器核心(Kron 逐 2×2 求逆)复用 :func:`_inverse_from_flip_probs`;本函数只
    换 :func:`_repo_diagfill_p01` 这一种翻转率来源,使 demo 能断言"仓库式对角填充
    估计 ≡ diting_q 加权翻转率估计"。不跑真机,直接吃 counts。
    """
    p0, p1 = _repo_diagfill_p01(counts_list, patterns, num_qubits)
    return _inverse_from_flip_probs(p0, p1, num_qubits)


def inverse_confusion_matrix_from_calibration(
    counts_0: dict,
    counts_1: dict,
    num_qubits: int,
) -> npt.NDArray[np.float64]:
    """由局域校准 counts(全0/全1)估算整体逆混淆矩阵。

    Args:
        counts_0: 制备 ``|0...0>`` 时测得的 counts。
        counts_1: 制备 ``|1...1>`` 时测得的 counts。
        num_qubits: 比特数。

    Returns:
        逆混淆矩阵,形状 ``(2**num_qubits, 2**num_qubits)``。约定同
        :mod:`diting_q.rem.inverse_confusion_matrix`(列=真实、行=观测)。
    """
    # 全0/全1 就是 "01" prep 集的特例;唯一实现体在 *_from_calibration_set。
    return inverse_confusion_matrix_from_calibration_set(
        [counts_0, counts_1], "01", num_qubits
    )


def inverse_confusion_matrix_from_calibration_set(
    counts_list: list[dict],
    prep_states,
    num_qubits: int,
) -> npt.NDArray[np.float64]:
    """由任意 prep 设计的校准 counts 估算整体逆混淆矩阵(推广版)。

    Args:
        counts_list: 与 ``prep_states`` 一一对应的 counts 列表。
        prep_states: 见 :func:`generate_calibration_circuits`(``'01'`` /
            ``'balanced'`` / 显式位串集)。
        num_qubits: 比特数。

    Returns:
        逆混淆矩阵,形状 ``(2**num_qubits, 2**num_qubits)``。
    """
    patterns = _resolve_prep_states(num_qubits, prep_states)
    if len(counts_list) != len(patterns):
        raise ValueError(
            f"Got {len(counts_list)} counts dicts but prep set has "
            f"{len(patterns)} states."
        )
    p0, p1 = _per_qubit_flip_probs(counts_list, patterns, num_qubits)
    return _inverse_from_flip_probs(p0, p1, num_qubits)
