# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Part of diting_q.rem. Wraps the native inverse-confusion-matrix pipeline
# (calibration.py + inverse_confusion_matrix.py) into the unified
# BaseMitigationMethod class contract shared with the migrated method library.
# 2026-11-19: added so that every REM technique exposes the same class interface.

"""原生逆混淆矩阵法的类式统一接口。

把 :mod:`diting_q.rem.calibration` 的局域校准与
:mod:`diting_q.rem.inverse_confusion_matrix` 的矩阵缓解包装成
``BaseMitigationMethod`` 契约：``calibrate()`` 从给定 counts 或局部响应估计
逐比特翻转率 p0/p1 并张量出整体逆混淆矩阵，不执行 backend；``mitigate(counts)``
返回归一化概率分布与元数据（准分布质量、负质量、L2 投影距离、矩阵条件数、
逐比特翻转率）。

噪声假设与原生矩阵法一致：逐比特独立读出误差（与 M3 / Tensored 同模型，
与 CompleteMatrix / Bayesian / CTMP 的比特间相关模型互补）。校准电路数 =
prep 设计大小：默认 ``'01'`` 全0/全1 共 2 条；``'balanced'`` 为 2 的幂阶
Hadamard 平衡集。内存 O(4^n)（稠密 2^n×2^n 逆矩阵），只适用于小规模。
"""

from __future__ import annotations

import time

import numpy as np

from .base_mitigation import BaseMitigationMethod, CalibrationResult, MitigationResult
from .calibration import (
    _inverse_from_flip_probs,
)
from .inverse_confusion_matrix import mitigate_probabilities
from .readout_utils import local_assignment_from_counts, validate_qubits
from .synthetic_calibration import normalize_assignment_matrices


class InverseConfusionMatrixMitigation(BaseMitigationMethod):
    """逆混淆矩阵（原生矩阵法）的统一类式接口。

    与 :func:`diting_q.rem.inverse_confusion_matrix_from_calibration_set`
    同一条估计管线（校准 counts → 逐比特翻转率 → 逐 2×2 求伪逆 →
    Kronecker 张量），校准采集由调用方或显式 interfaces 适配层负责。
    """

    @property
    def name(self):
        return "InverseConfusionMatrix"

    def __init__(self, backend=None, **kwargs):
        super().__init__(backend, **kwargs)
        self.qubits = None
        self.n_qubits = None
        self.inverse_confusion_matrix = None
        self.flip_rates = None

    def calibrate(self, qubits, *, counts_list=None, labels=None,
                  assignment_matrices=None):
        """Fit supplied local responses and build the native dense inverse."""
        started = time.perf_counter()
        self._invalidate_calibration()
        self.inverse_confusion_matrix = self.flip_rates = None
        self.qubits = validate_qubits(qubits)
        self.n_qubits = len(self.qubits)
        if assignment_matrices is not None:
            if counts_list is not None or labels is not None:
                raise ValueError('Provide matrices or counts, not both')
            matrices = normalize_assignment_matrices(assignment_matrices, self.n_qubits)
            circuits = 0
        else:
            counts_list = None if counts_list is None else list(counts_list)
            matrices = local_assignment_from_counts(counts_list, labels, self.n_qubits)
            circuits = len(counts_list)
        self.flip_rates = ([float(a[1, 0]) for a in matrices],
                           [float(a[0, 1]) for a in matrices])
        self.inverse_confusion_matrix = _inverse_from_flip_probs(
            *self.flip_rates, self.n_qubits
        )
        p0, p1 = self.flip_rates
        fidelity = float(np.mean(
            [((1.0 - a) + (1.0 - b)) / 2.0 for a, b in zip(p0, p1)]
        ))
        self._calibration_result = CalibrationResult(
            success=True,
            time_seconds=time.perf_counter() - started,
            matrix_condition_number=float(np.linalg.cond(self.inverse_confusion_matrix)),
            fidelity=fidelity,
            calibration_circuits=circuits,
        )
        self._is_calibrated = True
        return self._calibration_result

    def mitigate(self, counts, **kwargs) -> MitigationResult:
        """用逆混淆矩阵缓解 counts,返回归一化概率分布与诊断元数据。

        元数据含缓解过程诊断（准分布质量、负质量、L2 投影距离、逆矩阵
        条件数）与校准产物（逐比特翻转率 p0/p1）。
        """
        if not self.is_calibrated:
            raise RuntimeError("calibrate before mitigate")
        if set(kwargs) - {'include_quasi'}:
            raise TypeError('ICM mitigate supports only include_quasi.')
        started = time.perf_counter()
        distribution, details = mitigate_probabilities(
            counts,
            self.inverse_confusion_matrix,
            num_qubits=self.n_qubits,
            return_details=True,
            include_quasi=kwargs.get('include_quasi', False),
        )
        p0, p1 = self.flip_rates
        metadata = {
            "method_used": "inverse_confusion_matrix",
            **details,
            "per_qubit_flip_rates": {"p0": list(p0), "p1": list(p1)},
            "response_model": "independent_local_readout",
        }
        return MitigationResult(
            method_name=self.name,
            mitigated_counts=distribution,
            raw_counts=dict(counts),
            execution_time=time.perf_counter() - started,
            metadata=metadata,
        )

    def mitigate_expectation(self, counts, diagonal_ops, *, return_details=False):
        """Evaluate the unprojected quasi expectation; no clipping is performed."""
        from .inverse_confusion_matrix import mitigate_expectation
        if not self.is_calibrated:
            raise RuntimeError('calibrate before mitigate')
        return mitigate_expectation(counts, self.inverse_confusion_matrix, diagonal_ops,
                                    num_qubits=self.n_qubits, return_details=return_details)

    def estimate_cost(self, n_qubits: int):
        return {
            "memory_mb": 8.0 * (2 ** n_qubits) ** 2 / 1024**2,
            "time_seconds": 0.0,
            "calibration_circuits": 2,
            "scalability": "dense 2^n x 2^n inverse confusion matrix",
        }
