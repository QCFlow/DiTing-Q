# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Part of diting_q.rem. Wraps the offline IBU pipeline (ibu.py) into the
# unified BaseMitigationMethod class contract shared with the migrated method
# library. 2026-11-19: added so that every REM technique exposes the same
# class interface. Algorithm logic lives in ibu.py; nothing is duplicated here.

"""迭代贝叶斯展开(IBU)的类式统一接口。

把 :mod:`diting_q.rem.ibu` 的离线管线（marginal 校准 → 每比特 2×2 响应 →
观测支撑上的稀疏响应 → EM 迭代）包装成 ``BaseMitigationMethod`` 契约：
``calibrate(qubits, counts_list=..., labels=...)`` 从已采集数据估计每比特
响应矩阵，也可注入 ``assignment_matrices``；核心不运行 backend。
``mitigate(counts)`` 构建稀疏响应、EM 求解并返回归一化概率分布与
完整诊断元数据（响应构建信息 + 收敛历史/TVD/计时,与
``combine_results(return_details=True)`` 同源）。

噪声假设与离线层一致：独立、平稳的单比特读出误差,校准制备误差可忽略;
潜在支撑恰为观测到正计数的位串(缺失位串不可恢复)。校准开销 2 条电路,
响应构造 O(K^2 n)、存储 O(nnz)。
"""

from __future__ import annotations

import time

import numpy as np

from .base_mitigation import BaseMitigationMethod, CalibrationResult, MitigationResult
from .ibu import (
    build_response,
    combine_results,
    estimate_calibration,
)
from .readout_utils import calibration_pairs, validate_qubits
from .synthetic_calibration import normalize_assignment_matrices


class IBUMitigation(BaseMitigationMethod):
    """迭代贝叶斯展开的统一类式接口（算法逻辑全部委托 :mod:`.ibu`）。"""

    @property
    def name(self):
        return "IBU"

    def __init__(self, backend=None, **kwargs):
        super().__init__(backend, **kwargs)
        self.qubits = None
        self.n_qubits = None
        self.single_qubit_cals = None

    def calibrate(self, qubits, *, counts_list=None, labels=None,
                  assignment_matrices=None):
        """Fit supplied local calibration counts or install matrices, offline."""
        started = time.perf_counter()
        self._invalidate_calibration()
        self.single_qubit_cals = None
        self.qubits = validate_qubits(qubits)
        self.n_qubits = len(self.qubits)
        if assignment_matrices is not None:
            if counts_list is not None or labels is not None:
                raise ValueError('Provide matrices or counts, not both')
            matrices = normalize_assignment_matrices(assignment_matrices, self.n_qubits)
            circuits = 0
        else:
            counts_list, labels = calibration_pairs(counts_list, labels, self.n_qubits)
            matrices = estimate_calibration(counts_list, labels, self.n_qubits)
            circuits = len(counts_list)
        self.single_qubit_cals = np.asarray(matrices, dtype=float)
        fidelity = float(np.mean(
            (self.single_qubit_cals[:, 0, 0] + self.single_qubit_cals[:, 1, 1]) / 2.0
        ))
        self._calibration_result = CalibrationResult(
            success=True,
            time_seconds=time.perf_counter() - started,
            fidelity=fidelity,
            calibration_circuits=circuits,
        )
        self._is_calibrated = True
        return self._calibration_result

    def mitigate(self, counts, **kwargs) -> MitigationResult:
        """构建观测支撑稀疏响应并 EM 求解,返回归一化概率分布与诊断元数据。

        kwargs 中 ``tol`` / ``max_iter`` 控制 EM 收敛,其余透传给
        :func:`diting_q.rem.ibu.build_response`(cutoff / distance /
        max_nonzeros 等)。元数据含响应构建信息与收敛诊断(与
        ``combine_results(return_details=True)`` 同源)。
        """
        if not self.is_calibrated:
            raise RuntimeError("calibrate before mitigate")
        started = time.perf_counter()
        options = dict(kwargs)
        tol = options.pop("tol", 1e-4)
        max_iter = options.pop("max_iter", 200)
        policy = options.pop('on_nonconvergence', 'warn')
        response = build_response(counts, self.single_qubit_cals, **options)
        distribution, details = combine_results(
            counts, response, tol=tol, max_iter=max_iter, return_details=True,
            on_nonconvergence=policy,
        )
        metadata = {"method_used": "iterative_bayesian_unfolding", **details}
        return MitigationResult(
            method_name=self.name,
            mitigated_counts=distribution,
            raw_counts=dict(counts),
            execution_time=time.perf_counter() - started,
            metadata=metadata,
        )

    def estimate_cost(self, n_qubits: int):
        return {
            "memory_mb": 0.0,
            "time_seconds": 0.0,
            "calibration_circuits": 2,
            "scalability": "sparse observed-support response; storage O(nnz)",
        }
