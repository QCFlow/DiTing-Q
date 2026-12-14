# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Migrated from qrem_project/src/methods/complete_matrix.py (2026-10-12).
# 2026-11-19: validate counts/calibration state; retain the inverse estimator.

"""
全状态矩阵求逆方法 - 手动实现（兼容 Qiskit 1.4.2）
不依赖 qiskit.utils.mitigation，使用纯 NumPy 实现
"""

from typing import List, Dict, Optional
import numpy as np
import time
import tracemalloc
from .base_mitigation import BaseMitigationMethod, MitigationResult, CalibrationResult
from .readout_utils import (canonical_counts, positive_integer, validate_qubits,
                            validate_assignment_matrix, full_assignment_from_counts)


class CompleteMatrixMitigation(BaseMitigationMethod):
    """
    全状态测量误差缓解（Full State Matrix Inversion）
    原理：构造 2^n × 2^n 校准矩阵 A，其中 A[i,j] = P(测得i | 实际制备j)
    通过求解 p_ideal = A^{-1} p_noisy 恢复理想分布
    """

    @property
    def name(self):
        return "CompleteMatrix"

    def __init__(self, backend=None, **kwargs):
        super().__init__(backend, **kwargs)
        self.qubits = None
        self.calibration_matrix = None
        self.state_labels = None
        self.calibration_time = 0
        self.dim = 0

        # 安全规模上限（默认 12：12 比特时矩阵约 134MB、结果存储约 1GB）。
        # 实验一测边界时可显式放宽（max_qubits 参数），以便测量真实的
        # 资源边界而非人为截断（2026-10-10 修正）。
        self._max_qubits = kwargs.get('max_qubits', 12)
        n_qubits = kwargs.get('n_qubits', 0)
        if n_qubits > 0:
            self.dim = 2 ** n_qubits
            if n_qubits > self._max_qubits:
                raise MemoryError(f"全状态矩阵方法要求 n≤{self._max_qubits}，当前{n_qubits}比特需要{(self.dim**2)*8/1e9:.2f}GB内存")

    def _int_to_bitstr(self, i: int) -> str:
        """将整数转换为比特串，如 3 -> '011' (n=3)"""
        return format(i, f'0{self.n_qubits}b')

    def _bitstr_to_int(self, bitstr: str) -> int:
        """将比特串转换为整数"""
        return int(bitstr, 2)

    # ===== 统一接口实现 =====
    def calibrate(self, qubits, *, counts_list=None, labels=None,
                  calibration_matrix=None) -> CalibrationResult:
        """Fit a full response from supplied counts or matrix, without execution.

        Labels are prepared c[n-1]...c[0] strings; matrix rows are measured and
        columns prepared. Physical qubits annotate classical layout order.
        """
        self._invalidate_calibration()
        self.calibration_matrix = None
        started = time.perf_counter()
        self.qubits = validate_qubits(qubits)
        self.n_qubits = len(self.qubits)
        if self.n_qubits > self._max_qubits:
            raise MemoryError(f'Full matrix calibration exceeds max_qubits={self._max_qubits}')
        if calibration_matrix is not None:
            if counts_list is not None or labels is not None:
                raise ValueError('Provide either a calibration_matrix or counts_list and labels')
            matrix = validate_assignment_matrix(calibration_matrix, self.n_qubits)
            circuits = 0
        else:
            matrix = full_assignment_from_counts(counts_list, labels, self.n_qubits)
            circuits = 1 << self.n_qubits
        self.dim = 1 << self.n_qubits
        self.state_labels = [format(i, f'0{self.n_qubits}b') for i in range(self.dim)]
        self.calibration_time = time.perf_counter() - started
        condition = float(np.linalg.cond(matrix))
        fidelity = float(np.diag(matrix).mean())
        self.calibration_matrix = matrix
        self._calibration_result = CalibrationResult(
            success=True, time_seconds=time.perf_counter() - started,
            matrix_condition_number=condition, fidelity=fidelity,
            calibration_circuits=circuits)
        self.calibrated = self._is_calibrated = True
        return self._calibration_result

    def mitigate(self, counts: Dict[str, int], **kwargs) -> MitigationResult:
        """统一缓解接口包装"""
        if not self._is_calibrated:
            raise RuntimeError("请先执行calibrate()进行校准")

        raw_counts = dict(counts)
        counts = canonical_counts(counts, self.n_qubits)
        method = kwargs.get('method', 'least_squares')
        if method not in ('least_squares', 'inverse'):
            raise ValueError("method must be 'least_squares' or 'inverse'")

        start_time = time.time()
        tracemalloc.start()

        # 检查矩阵条件数（病态矩阵会导致缓解效果变差）
        condition_number = np.linalg.cond(self.calibration_matrix) if self.calibration_matrix is not None else float('inf')
        max_condition = kwargs.get('max_condition', 1e10)  # 默认阈值

        if condition_number > max_condition:
            # 矩阵过于病态，跳过缓解，直接返回原始 counts
            print(f"[CompleteMatrix] Warning: matrix condition number {condition_number:.2e} "
                  f"> threshold {max_condition:.2e}; skipping mitigation")
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return MitigationResult(
                method_name=self.name,
                mitigated_counts=dict(counts),
                raw_counts=raw_counts,
                execution_time=time.time() - start_time,
                memory_peak_mb=peak / 1024 / 1024,
                metadata={
                    'method_used': 'skipped',
                    'matrix_condition': float(condition_number),
                    'warning': 'Matrix is ill-conditioned, mitigation skipped'
                }
            )

        # 调用原有缓解逻辑
        method = kwargs.get('method', 'least_squares')
        mitigated_dict = self._do_mitigate(counts, method)

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return MitigationResult(
            method_name=self.name,
            mitigated_counts=mitigated_dict,
            raw_counts=raw_counts,
            execution_time=time.time() - start_time,
            memory_peak_mb=peak / 1024 / 1024,
            metadata={
                'method_used': method,
                'matrix_condition': float(condition_number),
                'projection': 'clip_and_renormalize'
            }
        )

    def estimate_cost(self, n_qubits: int) -> Dict[str, float]:
        """预估成本"""
        dim = 2 ** n_qubits
        return {
            'memory_mb': (dim ** 2) * 8 / 1024 / 1024 * 2,
            'time_seconds': dim ** 2.5 / 1e6,
            'calibration_circuits': dim,
            'scalability': 'exponential',
            'estimate_kind': 'heuristic_not_a_runtime_or_peak_memory_bound'
        }

    # ===== 原有实现保留（改为私有方法） =====


    def _do_mitigate(self, counts: Dict[str, int], method: str = 'least_squares') -> Dict[str, float]:
        """原有缓解逻辑（完全保留）"""
        # 构建观测向量 p_noisy（长度 2^n）
        p_noisy = np.zeros(self.dim)
        total_shots = sum(counts.values())

        for bitstr, count in counts.items():
            idx = self._bitstr_to_int(bitstr)
            if idx < self.dim:
                p_noisy[idx] = count / total_shots

        # 求解线性系统 A * p_ideal = p_noisy
        if method == 'inverse':
            A_inv = np.linalg.inv(self.calibration_matrix)
            p_ideal = A_inv @ p_noisy
        else:
            A_inv = np.linalg.pinv(self.calibration_matrix)
            p_ideal = A_inv @ p_noisy

        # Clip and renormalize; this is not Euclidean simplex projection.
        p_ideal = np.maximum(p_ideal, 0)
        if np.sum(p_ideal) > 0:
            p_ideal = p_ideal / np.sum(p_ideal)
        else:
            p_ideal = np.ones(self.dim) / self.dim

        # 转换回字典格式
        result = {}
        for i in range(self.dim):
            bitstr = self._int_to_bitstr(i)
            result[bitstr] = float(p_ideal[i])

        return result

    # ===== 原有公共方法保留（向下兼容） =====
    def get_calibration_matrix(self) -> np.ndarray:
        """获取校准矩阵（用于分析）"""
        return self.calibration_matrix.copy() if self.calibration_matrix is not None else None

    def get_readout_fidelity(self) -> float:
        """计算平均读出保真度（对角线元素的平均）"""
        if self.calibration_matrix is None:
            return 0.0
        return float(np.mean(np.diag(self.calibration_matrix)))
