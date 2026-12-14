# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithms follow Mitiq's `mitiq/cdr/clifford_utils.py` (GPL-3.0,
# Unitary Foundation), rewritten for Qiskit circuits. `closest_clifford` is
# re-implemented by circular-distance minimisation (Mitiq's case analysis
# misses the 3.5-in-scaled-units tie and silently uses the global RNG); ties
# are broken with the caller's RNG.

"""Clifford 判定与"吸附到最近 Clifford"的门角工具。

CDR 假设电路已编译进 {Rz, sqrt(X), CNOT} 等基底,所有非 Clifford 内容都位于
转角旋转(RZ/RX/RY/P)。因此:

  * 参数化的旋转门按**转角**判断是否 Clifford(转角为 ``pi/2`` 的整数倍时是);
  * 无参门按白名单判断(H/S/SX/CX/... 常见 Clifford);
  * 白名单外的未知门一律保守判为非 Clifford(触发 CDR 训练而非提前返回)。

注意:T/Tdg 不在白名单内(它们是固定角 pi/4 的非 Clifford 旋转)。若电路真按
"Rz 表示一切旋转"编译,非 Clifford 转角会落在 RZ 上,吸附即可处理。
"""

from __future__ import annotations

import numpy as np

from diting_q._rng import as_rng

__all__ = [
    "clifford_gate_names",
    "rotation_gate_names",
    "_CLIFFORD_ANGLES",
    "is_clifford",
    "count_non_cliffords",
    "is_clifford_angle",
    "closest_clifford",
]

# 旋转门转角为 Clifford 时对应的角(pi/2 的整数倍;即 exponent 0,1/2,1,3/2)。
_CLIFFORD_ANGLES = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]

# 无参数、始终为 Clifford 的门名白名单(qiskit 门名小写)。
clifford_gate_names = {
    "id",
    "h",
    "x",
    "y",
    "z",
    "s",
    "sdg",
    "sx",
    "sxdg",
    "cx",
    "cy",
    "cz",
    "swap",
    "iswap",
    "ccx",  # Toffoli
    "cswap",  # Fredkin
    "ch",
    "cs",
    "csdg",
    "dcx",
    "ecr",
}

# 参数为单一转角、转角决定是否 Clifford 的旋转门(可吸附)。
rotation_gate_names = {"rx", "ry", "rz", "p", "r"}

# 分类与吸附时应忽略的门。
_SKIP_NAMES = {"barrier", "measure", "reset"}


def _classify_operation(op) -> str:
    """返回 ``'skip'`` / ``'clifford'`` / ``'nonclifford'`` 之一。"""
    name = op.name
    if name in _SKIP_NAMES:
        return "skip"
    if name in clifford_gate_names:
        return "clifford"
    if name == "r" and len(op.params) == 2:
        try:
            scores, _ = _native_r_scores(op)
        except (TypeError, ValueError):
            return "nonclifford"
        return "clifford" if float(max(scores)) > 1 - 1e-10 else "nonclifford"
    if name in rotation_gate_names and len(op.params) >= 1:
        angle = op.params[0]
        if isinstance(angle, (int, float, np.floating)):
            return "clifford" if is_clifford_angle(float(angle)) else "nonclifford"
        # 未绑定符号参数无法判定:保守视为非 Clifford。
        return "nonclifford"
    return "nonclifford"  # 未知门:保守判为非 Clifford


def _circular_distance(a: float, b: float) -> float:
    d = abs(a - b) % (2 * np.pi)
    return min(d, 2 * np.pi - d)


def is_clifford_angle(angle: float, tol: float = 10**-5) -> bool:
    """转角(弧度)是否是 Clifford 旋转角(``pi/2`` 的整数倍,按 2pi 周期)。"""
    reduced = float(angle) % (2 * np.pi)
    return min(_circular_distance(reduced, c) for c in _CLIFFORD_ANGLES) < tol


def closest_clifford(angle: float, random_state=None) -> float:
    """返回离 ``angle`` 最近的 Clifford 旋转角;等距时用 ``random_state`` 随机取。

    Args:
        angle: 输入转角(弧度)。
        random_state: 打破等距平局的随机源(``None``/``int``/``Generator``,
            统一契约见 :func:`diting_q._rng.as_rng`)。
    """
    rng = as_rng(random_state)
    reduced = float(angle) % (2 * np.pi)
    dists = np.array([_circular_distance(reduced, c) for c in _CLIFFORD_ANGLES])
    best = np.min(dists)
    candidates = [c for c, d in zip(_CLIFFORD_ANGLES, dists) if np.isclose(d, best)]
    return float(rng.choice(candidates))


def is_clifford(circuit) -> bool:
    """输入电路的所有非跳过门是否都是 Clifford(是则返回 True)。"""
    return all(
        _classify_operation(ins.operation) != "nonclifford"
        for ins in circuit.data
    )


def count_non_cliffords(circuit) -> int:
    """统计电路中的非 Clifford 门个数(测量/barrier/reset 不计)。"""
    return sum(
        _classify_operation(ins.operation) == "nonclifford"
        for ins in circuit.data
    )


def snapped_rotation(op, random_state=None):
    """把(转角非 Clifford 的)旋转门替换成同一门型的最近 Clifford 版本。

    Args:
        op: 待吸附的旋转门。
        random_state: 等距平局时传给 :func:`closest_clifford` 的随机源。
    """
    from qiskit.circuit.library import PhaseGate, RXGate, RYGate, RZGate

    if op.name == "r" and len(op.params) == 2:
        scores, candidates = _native_r_scores(op)
        # Maximize phase-independent unitary overlap among equatorial Cliffords.
        best = np.flatnonzero(np.isclose(scores, max(scores), rtol=0, atol=1e-12))
        return candidates[int(as_rng(random_state).choice(best))].copy()

    factory = {
        "rx": RXGate,
        "ry": RYGate,
        "rz": RZGate,
        "p": PhaseGate,
    }.get(op.name)
    if factory is None or not op.params:
        raise ValueError(
            f"Gate {op.name!r} is not a single-angle rotation that CDR can snap."
        )
    new_angle = closest_clifford(float(op.params[0]), random_state=random_state)
    return factory(new_angle)


def _native_r_scores(op):
    """Clifford R gates: identity, X/Y quarter turns, and equatorial half turns.

    Return phase-independent overlaps. Snapping retains one native pulse per
    replaced gate, rather than expanding RPhi into an axis-rotation sequence.
    """
    from qiskit.circuit.library import RGate
    from qiskit.quantum_info import Operator
    angles = [(0., 0.)]
    angles += [(theta, k * np.pi / 2) for theta in (np.pi / 2, 3 * np.pi / 2) for k in range(4)]
    angles += [(np.pi, k * np.pi / 4) for k in range(8)]
    candidates = [RGate(theta, phi) for theta, phi in angles]
    target = Operator(op).data
    scores = np.asarray([abs(np.trace(target.conj().T @ c.to_matrix())) / 2 for c in candidates])
    return scores, candidates
