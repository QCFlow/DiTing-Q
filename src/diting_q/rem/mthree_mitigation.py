# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Migrated from qrem_project/src/methods/mthree_mitigation.py (2026-10-12).
# 2026-11-26: replace the external M3 adapter with a Diting-owned solver.
# 2026-11-19: validate count/layout inputs, calibration state and cost descriptions.

"""
Mthree矩阵无感知缓解方法
利用迭代求解器避免显式构建2^n × 2^n矩阵，支持大规模系统
"""

from qiskit.result import Counts
from typing import List, Dict, Union, Optional
import math
import time
import numpy as np
import tracemalloc
from diting_q._measurement import pauli_label
from .base_mitigation import BaseMitigationMethod, MitigationResult, CalibrationResult
from .readout_utils import (canonical_counts, positive_integer, validate_qubits,
                            local_assignment_from_counts, independent_assignment_from_counts)
from .synthetic_calibration import normalize_assignment_matrices
from ._native_readout import NativeM3


class MThreeMitigation(BaseMitigationMethod):
    """
    M3测量误差缓解（Matrix-free Measurement Mitigation）
    Calibration storage is O(n); solve cost also depends on the observed support K,
    distance and solver choice. Matrix-free does not imply total memory O(n).
    """

    @property
    def name(self):
        return "M3"

    def __init__(self, backend=None, **kwargs):
        super().__init__(backend, **kwargs)
        self.cal_method = kwargs.get('method', 'balanced')
        self._solver_options = {key: kwargs[key] for key in
            ('block_size', 'max_block_elements', 'max_iter', 'tol', 'restart') if key in kwargs}
        self.mit = NativeM3(**self._solver_options)
        self.qubit_list = None
        self.calibrated = False  # 兼容原有属性
        self.calibration_time = 0
        self.qubit_mapping = None

    # ===== 统一接口实现 =====
    def calibrate(self, qubits, *, counts_list=None, labels=None,
                  assignment_matrices=None, method=None) -> CalibrationResult:
        """Install local matrices or fit supplied counts; no system calibration.

        For independent measurements labels/counts use q0|0>, q0|1>, q1|0>, ...
        order with one-bit observed keys. Other designs use full-width counts.
        """
        self._invalidate_calibration()
        self.mit = NativeM3(**self._solver_options)
        started = time.perf_counter()
        if isinstance(qubits, dict):
            if set(qubits) != set(range(len(qubits))):
                raise ValueError('qubit mapping keys must be consecutive classical indices')
            qubits = [qubits[i] for i in range(len(qubits))]
        self.qubit_list = validate_qubits(qubits)
        self.qubit_mapping = dict(enumerate(self.qubit_list))
        selected = self.cal_method if method is None else method
        if selected not in ('balanced', 'marginal', 'independent'):
            raise ValueError('unknown M3 calibration method')
        if assignment_matrices is not None:
            if counts_list is not None or labels is not None:
                raise ValueError('Provide matrices or counts, not both')
            matrices = normalize_assignment_matrices(assignment_matrices, len(self.qubit_list))
            circuits = 0
        else:
            fitter = independent_assignment_from_counts if selected == 'independent' else local_assignment_from_counts
            counts_list = None if counts_list is None else list(counts_list)
            matrices = fitter(counts_list, labels, len(self.qubit_list))
            circuits = len(counts_list)
        self.mit.single_qubit_cals = {q: matrix for q, matrix in zip(self.qubit_list, matrices)}
        self.cal_method = selected
        self.calibration_time = time.perf_counter() - started
        self._calibration_result = CalibrationResult(
            success=True, time_seconds=self.calibration_time, calibration_circuits=circuits)
        self.calibrated = self._is_calibrated = True
        return self._calibration_result

    def mitigate(self, counts: Union[Counts, dict], **kwargs) -> MitigationResult:
        """统一缓解接口包装"""
        if not self.calibrated:
            raise RuntimeError("请先执行calibrate()进行校准")
        if set(kwargs) - {'distance', 'include_quasi'}:
            raise TypeError('M3 mitigate supports only distance and include_quasi.')

        raw_counts = dict(counts)
        counts = canonical_counts(counts, len(self.qubit_list))

        start_time = time.time()
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()

        distance = kwargs.get('distance', None)

        # 调用原有逻辑
        try:
            quasi, solver_details = self.mit.apply_correction(
                counts, qubits=self.qubit_list, distance=distance, details=True)
            probs = quasi.nearest_probability_distribution()
            prob_dict = {k: float(v) for k, v in probs.items()}
            _, peak = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()

        return MitigationResult(
            method_name=self.name,
            mitigated_counts=prob_dict,
            raw_counts=raw_counts,
            execution_time=time.time() - start_time,
            memory_peak_mb=peak / 1024 / 1024,
            metadata={
                'distance': distance,
                'mitigation_overhead': getattr(quasi, 'mitigation_overhead', None),
                'response_model': 'independent_local_readout',
                'projection': 'diting_probability_simplex',
                **solver_details,
                'negative_mass_before_projection': float(-sum(v for v in quasi.values() if v < 0)),
                'projection_l2_distance': float(np.linalg.norm(
                    [prob_dict.get(k, 0) - v for k, v in quasi.items()])),
                'accuracy_certified': False,
                **({'quasi_distribution': {k: float(v) for k, v in quasi.items()}}
                   if kwargs.get('include_quasi', False) else {}),
            }
        )

    def estimate_cost(self, n_qubits: int) -> Dict[str, float]:
        n_qubits = positive_integer(n_qubits, 'n_qubits')
        return {
            'memory_mb': n_qubits * 4 * 8 / 1024**2,
            'calibration_circuits': (2 if self.cal_method == 'marginal' else
                                     2 * n_qubits if self.cal_method == 'independent' else
                                     1 << n_qubits.bit_length()),
            'scalability': 'O(n) calibration storage; solver depends on observed support K',
            'estimate_kind': 'calibration_storage_only'
        }

    # ===== 原有公共方法完全保留 =====
    def mitigate_with_details(self, counts: Union[Counts, dict],
                            distance: Optional[int] = None) -> tuple:
        """应用缓解并返回详细诊断信息（原有功能）"""
        if not self.calibrated:
            raise RuntimeError("请先执行calibrate()进行校准")

        counts = canonical_counts(counts, len(self.qubit_list))
        quasi, details = self.mit.apply_correction(
            counts,
            qubits=self.qubit_list,
            distance=distance,
            details=True
        )

        diag_info = {
            'method_used': details.get('method', 'unknown'),
            'solve_time': details.get('time', 0) or 0,
            'iterations': details.get('iterations'),
            'distance': distance,
            'mitigation_overhead': getattr(quasi, 'mitigation_overhead', 0) or 0,
            'response_model': 'independent_local_readout',
            'projection': 'diting_probability_simplex',
            **details,
            'accuracy_certified': False, 'calibration_uncertainty_bound': None,
        }

        probs = quasi.nearest_probability_distribution()
        prob_dict = {k: float(v) for k, v in probs.items()}

        return prob_dict, diag_info

    def mitigate_expectation_value(self, counts: Union[Counts, dict],
                                   diagonal_ops: Dict[str, float]) -> tuple:
        """Return the native quasi expectation; standard error is unavailable."""
        if not self.calibrated:
            raise RuntimeError("请先执行calibrate()进行校准")

        counts = canonical_counts(counts, len(self.qubit_list))
        quasi = self.mit.apply_correction(counts, qubits=self.qubit_list)

        try:
            expval, stddev = quasi.expval_and_stddev(diagonal_ops)
            return float(expval), None if stddev is None else float(stddev)
        except AttributeError:
            # Outcome spread is not the estimator's standard error. Preserve
            # the quasi expectation and explicitly report unavailable uncertainty.
            expval = sum(quasi.get(state, 0) * coeff for state, coeff in diagonal_ops.items())
            return float(expval), None

    def mitigate_pauli_expectation(self, counts, pauli, *, distance=None):
        """Evaluate an I/Z parity directly on the observed-support M3 quasi distribution."""
        if not self.calibrated:
            raise RuntimeError('calibrate before mitigate')
        n = len(self.qubit_list)
        pauli_label(pauli, n)
        if set(pauli) - {'I', 'Z'}:
            raise ValueError('M3 expects an I/Z label after measurement-basis rotation.')
        counts = canonical_counts(counts, n)
        quasi = self.mit.apply_correction(counts, qubits=self.qubit_list, distance=distance)
        mask = int(''.join('1' if p == 'Z' else '0' for p in pauli), 2)
        return math.fsum(weight * (-1)**((int(key, 2) & mask).bit_count())
                         for key, weight in quasi.items())

    def reset_calibration(self):
        """Clear local data without opening or querying a system."""
        self._invalidate_calibration()
        self.mit = NativeM3(**self._solver_options)
        self.qubit_list = self.qubit_mapping = None

    def get_calibration_info(self) -> dict:
        """获取当前校准状态信息（覆盖基类，添加mthree特定信息）"""
        info = {
            'calibrated': self.calibrated,
            'method': self.cal_method,
            'calibration_time': self.calibration_time,
            'qubits': self.qubit_list,
        }
        if self.calibrated:
            info['calibration_source'] = 'offline'
        return info
