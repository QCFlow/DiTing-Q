# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Functions follow Mitiq's `mitiq/rem/inverse_confusion_matrix.py`
# (GPL-3.0, Unitary Foundation), adjusted so the input/output are *counts
# dictionaries* (dict[str, int]) instead of Mitiq's MeasurementResult. This
# module is pure numpy/scipy and does not import qiskit.

"""读出误差缓解(REM)的数学层:逆混淆矩阵与概率缓解。

模型:每台真实测量设备会犯错。混淆矩阵 ``A`` 满足
``p_observed = A @ p_true``,约定 **列=真实态、行=观测态**(因此
``A[i][j] = P(测得 i | 真实 j)``)。给定 ``A`` 后,噪声 counts 估计的
``p_observed`` 左乘 ``A^{-1}`` 即得"缓解后"的(准)概率分布,再投影回最近的
合法概率分布(每个分量非负且求和为 1)。

约定(贯穿整个 diting_q.rem):
  * **位序**：Qiskit ``counts`` 键为 c[n-1]...c[0]，最右字符是经典位0。
    量子身份由测量映射决定；概率向量下标 ``index = int(key, 2)``。
    文档与单测都按此约定显式化,避免对称模型下两种序都通过、掩盖位序 bug。
  * **结果**:返回*精确*的缓解分布 × 总 shots(浮点 counts),**不重采样**。
    (Mitiq 为了维持 ``MeasurementResult`` 类型会再抽 shots 次,注入无谓的
    采样噪声且不可复现;我们去掉这一步。)
  * **失效模式**(规范第 6 节):A 来自局域校准/均匀假设时,相关读出误差或
    陈旧校准会使 A^{-1} 放大噪声(负质量变大、投影距离增加,见
    ``return_details`` 诊断);平台侧请保存 layout 与校准时间戳以便追溯。
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce

import numpy as np
import numpy.typing as npt
from diting_q.distributions import canonical_counts, infer_num_bits, measurement_key, normalize_distribution
from diting_q._validation import positive_int

__all__ = [
    "counts_to_probability_vector",
    "closest_positive_distribution",
    "generate_inverse_confusion_matrix",
    "generate_tensored_inverse_confusion_matrix",
    "mitigate_measurements",
    "mitigate_probabilities",
    "mitigate_expectation",
]


def _normalize_counts_key(raw_key, num_qubits: int) -> str:
    """把单个 counts 键统一成 ``num_qubits`` 宽的小端二进制字符串。

    兼容入口，委托共享 ``diting_q.distributions.measurement_key``；整数/hex键
    按显式宽度补零，字符串去寄存器分隔符；非法键、超宽键拒绝。

    Args:
        raw_key: counts 字典的原始键(int 或 str)。
        num_qubits: 测量比特数。

    Returns:
        定宽小端二进制字符串键。

    Raises:
        ValueError: 去掉空格后键长与 ``num_qubits`` 不符。
    """
    return measurement_key(raw_key, num_qubits)


def _normalize_counts(counts: dict, num_qubits: int) -> dict[str, int | float]:
    """把 counts 的键统一成 ``num_qubits`` 宽小端二进制字符串(委托给
    :func:`_normalize_counts_key`)。"""
    return canonical_counts(counts, num_bits=num_qubits)


def counts_to_probability_vector(
    counts: dict,
    num_qubits: int,
) -> npt.NDArray[np.float64]:
    """把 Qiskit counts(``dict[str, int]``)转成经验概率向量。

    向量长度 ``2**num_qubits``，这里的宽度是经典输出位数；下标 i 的第 q 位
    对应经典位 q。counts 可为整数计数、浮点计数或概率，均不截断。

    Args:
        counts: 形如 ``{"00": 491, "11": 509}`` 的计数。
        num_qubits: 测量比特数。零计数键在 counts 中缺失,故必须显式给出。
    """
    positive_int(num_qubits, 'num_qubits')
    pv = np.zeros(2**num_qubits, dtype=np.float64)
    for key, val in normalize_distribution(counts, num_bits=num_qubits).items():
        pv[int(key, 2)] = val
    return pv


def generate_inverse_confusion_matrix(
    num_qubits: int,
    p0: float = 0.01,
    p1: float = 0.01,
) -> npt.NDArray[np.float64]:
    """生成逆混淆矩阵,假设每个比特独立、读出错误均匀。

    Args:
        num_qubits: 系统比特数。
        p0: 真实为 0 却测得 1 的概率。
        p1: 真实为 1 却测得 0 的概率。

    Returns:
        逆混淆矩阵,形状 ``(2**num_qubits, 2**num_qubits)``。
    """
    positive_int(num_qubits, 'num_qubits')
    if not 0.0 <= p0 <= 1.0 or not 0.0 <= p1 <= 1.0:
        raise ValueError("p0 and p1 must lie in [0, 1].")
    cm = np.array([[1.0 - p0, p1], [p0, 1.0 - p1]])
    inv_cm = np.linalg.pinv(cm)
    tensored_inv_cm = reduce(np.kron, [inv_cm] * num_qubits)
    return np.asarray(tensored_inv_cm, dtype=np.float64)


def generate_tensored_inverse_confusion_matrix(
    num_qubits: int,
    confusion_matrices: Sequence[npt.NDArray[np.float64]],
) -> npt.NDArray[np.float64]:
    """由一组(子系统的)混淆矩阵作 Kronecker 积得到整体逆混淆矩阵。

    Args:
        num_qubits: 系统总比特数。
        confusion_matrices: 从最高经典子系统到最低子系统的列归一化混淆矩阵。
            两比特为 [A_c1, A_c0]，不是 [A_c0, A_c1]。

    Returns:
        逆混淆矩阵,形状 ``(2**num_qubits, 2**num_qubits)``。
    """
    positive_int(num_qubits, 'num_qubits')
    if not confusion_matrices:
        raise ValueError("`confusion_matrices` must be a non-empty sequence.")
    matrices = [np.asarray(cm, dtype=float) for cm in confusion_matrices]
    for cm in matrices:
        if (cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] < 2
            or cm.shape[0] & (cm.shape[0]-1) or not np.isfinite(cm).all()
            or np.any(cm < 0) or not np.allclose(cm.sum(axis=0), 1)):
            raise ValueError('Confusion matrices must be finite nonnegative column-stochastic 2**k matrices.')
    inv_matrices = [np.linalg.pinv(cm) for cm in matrices]
    tensored_inv_cm = reduce(np.kron, inv_matrices)

    expected_shape = (2**num_qubits, 2**num_qubits)
    if tensored_inv_cm.shape != expected_shape:
        raise ValueError(
            "The supplied confusion matrices don't produce the correctly sized "
            f"inverse confusion matrix: {tensored_inv_cm.shape} should be "
            f"{expected_shape}."
        )
    return np.asarray(tensored_inv_cm, dtype=np.float64)


def closest_positive_distribution(
    quasi_probabilities: npt.NDArray[np.float64],
) -> list[float]:
    """返回与输入(准)概率分布在 L2 范数下最接近的合法概率分布。

    使用排序阈值算法投影到概率单纯形。先减去最大分量，避免大型 PEC
    准概率使目标函数失去浮点精度。投影允许全负向量；它不要求输入已归一化。
    """
    if np.iscomplexobj(quasi_probabilities):
        raise ValueError("Quasi-probabilities must be a finite real vector.")
    values = np.asarray(quasi_probabilities, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)):
        raise ValueError("Quasi-probabilities must be a nonempty finite vector.")
    # Translation by a multiple of the all-ones vector preserves the minimizer.
    # After max=0 the threshold lies in [-1, 0]; smaller components are inactive.
    # Clipping these differences also handles overflow for finite +/-1e308.
    with np.errstate(over="ignore"):
        shifted = np.maximum(values - np.max(values), -1.0)
    ordered = np.sort(shifted)[::-1]
    ranks = np.arange(1, values.size + 1)
    offsets = (np.cumsum(ordered) - 1.0) / ranks
    active = np.flatnonzero(ordered > offsets)[-1]
    projected = np.maximum(shifted - offsets[active], 0.0)
    projected /= projected.sum()
    return projected.tolist()


def _mitigation_details(num_qubits, total_shots, adjusted_quasi, adjusted):
    """缓解过程的诊断信息(与 IBU 的 ``combine_results(return_details=True)`` 同型)。

    包含输入质量、投影前的准分布质量与负质量、L2 投影距离,均以**输入质量
    单位**(shots)计,便于与 ``input_mass`` 直接比较;``return_details`` 为 True
    时调用方追加逆矩阵条件数(SVD,O(d^3),由调用方决定是否承担)。
    """
    details = {
        "num_qubits": int(num_qubits),
        "input_mass": float(total_shots),
        "quasi_sum": float(np.sum(adjusted_quasi) * total_shots),
        "negative_mass_before_projection": float(
            -np.sum(adjusted_quasi[adjusted_quasi < 0]) * total_shots
        ),
        "projection_l2_distance": float(
            np.linalg.norm(adjusted_quasi - np.asarray(adjusted)) * total_shots
        ),
    }
    return details


def mitigate_measurements(
    noisy_counts: dict,
    inverse_confusion_matrix: npt.NDArray[np.float64],
    *,
    num_qubits: int | None = None,
    return_details: bool = False,
    include_quasi: bool = False,
):
    """用逆混淆矩阵缓解 counts,返回缓解后的分布 × 总 shots(浮点 counts)。

    Args:
        noisy_counts: 未经缓解的 counts(``dict[str, int]``,Qiskit 约定)。
        inverse_confusion_matrix: 逆混淆矩阵,形状 ``(2**n, 2**n)``。
        num_qubits: 测量比特数。缺省时从 counts 键长推断。
        return_details: 为 True 时返回 ``(mitigated_counts, details)`` 二元组,
            与 :func:`diting_q.rem.ibu.combine_results` 同型。``details`` 含
            输入质量、准分布质量、负质量、L2 投影距离;追加
            ``inverse_matrix_condition``(逆矩阵条件数,SVD 计算,仅在此为 True
            时承担其开销)。
        include_quasi: 须与 return_details=True 一起使用，附带未投影的
            ``quasi_distribution``（概率单位）；旧质量诊断仍按 input_mass 计。

    Returns:
        缓解后的 counts(键为定宽小端二进制串、值为浮点期望计数);或
        ``(counts, details)`` 二元组。

    Raises:
        TypeError: ``noisy_counts`` 不是 dict。
        ValueError: 矩阵形状不符 / counts 键长不一致。
    """
    if not isinstance(noisy_counts, dict):
        raise TypeError(
            f"Arg `noisy_counts` must be a dict of counts, got {type(noisy_counts)}."
        )

    if num_qubits is None:
        num_qubits = infer_num_bits(noisy_counts)
    positive_int(num_qubits, 'num_qubits')

    required_shape = (2**num_qubits, 2**num_qubits)
    inv_cm = np.asarray(inverse_confusion_matrix, dtype=np.float64)
    if inv_cm.shape != required_shape:
        raise ValueError(
            "Inverse confusion matrix should have shape "
            f"{required_shape}, but it has {inv_cm.shape} instead."
        )
    if not np.isfinite(inv_cm).all():
        raise ValueError('Inverse confusion matrix must be finite.')
    if include_quasi and not return_details:
        raise ValueError('include_quasi requires return_details=True.')

    normalized = _normalize_counts(noisy_counts, num_qubits)
    total_shots = sum(normalized.values())
    pv = counts_to_probability_vector(normalized, num_qubits)

    adjusted_quasi = inv_cm @ pv
    adjusted = closest_positive_distribution(adjusted_quasi)

    mitigated = {
        format(i, f"0{num_qubits}b"): count * total_shots
        for i, count in enumerate(adjusted)
    }
    if return_details:
        details = _mitigation_details(
            num_qubits, total_shots, adjusted_quasi, adjusted
        )
        details["inverse_matrix_condition"] = float(np.linalg.cond(inv_cm))
        details.update({'projection': 'euclidean_simplex', 'output_kind': 'projected_distribution',
                        'accuracy_certified': False, 'calibration_uncertainty_bound': None,
                        'recovery_target': 'pre_readout_distribution'})
        if include_quasi:
            details['quasi_distribution'] = {format(i, f'0{num_qubits}b'): float(v)
                                             for i, v in enumerate(adjusted_quasi)}
        return mitigated, details
    return mitigated


def mitigate_probabilities(
    noisy_counts, inverse_confusion_matrix, *, num_qubits=None, return_details=False,
    include_quasi=False,
):
    """REM result as unit-mass probabilities; no extra sampling.

    ``mitigate_measurements`` retains its legacy input-mass-preserving output.
    Use this explicit probability API for distribution comparisons/combinations.

    Args:
        return_details: 为 True 时返回 ``(distribution, details)`` 二元组,
            与 :func:`mitigate_measurements` 同型(概率口径下的同一组诊断)。
    """
    if return_details:
        corrected, details = mitigate_measurements(
            noisy_counts, inverse_confusion_matrix,
            num_qubits=num_qubits, return_details=True,
            include_quasi=include_quasi,
        )
        return normalize_distribution(corrected, num_bits=num_qubits), details
    corrected = mitigate_measurements(
        noisy_counts, inverse_confusion_matrix, num_qubits=num_qubits, include_quasi=include_quasi,
    )
    return normalize_distribution(corrected, num_bits=num_qubits)


def mitigate_expectation(noisy_counts, inverse_confusion_matrix, diagonal_ops, *,
                        num_qubits=None, return_details=False):
    """Unprojected linear REM expectation for a diagonal observable.

    diagonal_ops maps fixed-width Qiskit bitstrings to finite real eigenvalues;
    missing strings have eigenvalue zero. No clipping or probability projection
    is applied. Pseudoinverse bias and calibration/model uncertainty are unknown.
    Input masses are not interpreted as independent shot counts.
    """
    from collections.abc import Mapping
    n = infer_num_bits(noisy_counts) if num_qubits is None else num_qubits
    positive_int(n, 'num_qubits')
    if not isinstance(diagonal_ops, Mapping):
        raise TypeError('diagonal_ops must map bitstrings to real eigenvalues.')
    values = np.zeros(2**n)
    for key, value in diagonal_ops.items():
        if not isinstance(key, str) or len(key) != n or set(key) - {'0', '1'}:
            raise ValueError('Observable keys must be fixed-width binary strings.')
        if np.iscomplexobj(value) or not np.isfinite(float(value)):
            raise ValueError('Observable eigenvalues must be finite and real.')
        values[int(key, 2)] = float(value)
    if np.iscomplexobj(inverse_confusion_matrix):
        raise ValueError('Inverse matrix must be real.')
    inv = np.asarray(inverse_confusion_matrix, dtype=float)
    if inv.shape != (2**n, 2**n) or not np.isfinite(inv).all():
        raise ValueError('Inverse matrix must be finite and match the readout width.')
    probabilities = counts_to_probability_vector(_normalize_counts(noisy_counts, n), n)
    scores = values @ inv
    expectation = float(scores @ probabilities)
    if not np.isfinite(expectation) or not np.isfinite(scores).all():
        raise ValueError('Nonfinite unprojected estimate or readout scores.')
    if not return_details:
        return expectation
    return expectation, {'output_kind': 'unprojected_expectation', 'projection': None,
                         'score_bound': float(np.max(np.abs(scores))),
                         'standard_error': None, 'accuracy_certified': False,
                         'calibration_uncertainty_bound': None,
                         'recovery_target': 'pre_readout_expectation'}
