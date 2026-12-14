# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Based on qrem_project/src/methods/tensored_mitigation_localreadouterror.py (2026-10-12);
# corrected for Qiskit 1.4.6 LocalReadoutMitigator axis-remapping behavior and extended
# with calibration caching (save/load assignment matrices).
# 2026-11-19: renamed to tensored_mitigation.py to match the unified
# *_mitigation.py naming of the class-based method files.

"""
本地逐比特张量逆与概率投影，不调用外部读出缓解器。
保留旧类名与校准缓存格式；仅支持局部独立读出响应。
"""

from ._native_readout import NativeLocalReadout
from typing import List, Dict, Optional, Sequence, Any
from pathlib import Path
import json
import numpy as np
import time
import tracemalloc

from .base_mitigation import BaseMitigationMethod, MitigationResult, CalibrationResult
from .readout_utils import (canonical_counts, positive_integer, validate_qubits,
                            local_assignment_from_counts)
from diting_q.distributions import measurement_key


class TensoredMitigation(BaseMitigationMethod):
    """
    使用本地逐轴 2×2 逆作用的张量积缓解
    特点：使用 |0^n⟩ 和 |1^n⟩ 校准，并为每个物理比特构建独立 assignment matrix

    符合 BaseMitigationMethod 统一接口
    """

    @property
    def name(self):
        return "Tensored"

    def __init__(self, backend=None, mit_pattern: Optional[List[List[int]]] = None, **kwargs):
        """
        Args:
            backend: must be None; execution belongs in interfaces.rem
            mit_pattern: 兼容参数；当前本地实现只支持单比特独立模型
        """
        super().__init__(backend, **kwargs)
        self.mit_pattern = mit_pattern
        if mit_pattern is not None:
            normalized = [list(group) for group in mit_pattern]
            if any(len(group) != 1 for group in normalized):
                raise NotImplementedError(
                    "Native Tensored implements independent single-qubit "
                    "assignment matrices; multi-qubit mit_pattern is unsupported"
                )
            self.mit_pattern = normalized
        self.mitigator = None
        self._counts_mitigator = None
        self._layout_qubits = None
        self._max_qubits = positive_integer(kwargs.get('max_qubits', 20), 'max_qubits')
        if "calibration_run_options" in kwargs:
            raise TypeError("Set run options on diting_q.interfaces.rem.calibrate_with_backend")
        self._calibration_source = None
        self.calibrated = False

    def _install_assignment_matrices(self, qubits: List[int], matrices: Sequence[Any]) -> None:
        """Install local matrices while keeping physical and count axes explicit."""
        if len(matrices) != len(qubits):
            raise ValueError("assignment_matrices must contain one 2x2 matrix per qubit")
        normalized = []
        for matrix in matrices:
            array = np.asarray(matrix, dtype=float)
            if array.shape != (2, 2) or not np.isfinite(array).all():
                raise ValueError("each assignment matrix must be a finite 2x2 array")
            if np.any(array < 0) or not np.allclose(array.sum(axis=0), 1.0):
                raise ValueError("assignment matrices must be nonnegative and column-stochastic")
            normalized.append(array)
        self._layout_qubits = tuple(qubits)
        self.mitigator = NativeLocalReadout(
            assignment_matrices=normalized, qubits=list(qubits), max_qubits=self._max_qubits,
        )
        self._counts_mitigator = NativeLocalReadout(
            assignment_matrices=normalized, qubits=list(range(len(qubits))), max_qubits=self._max_qubits,
        )
        self.calibrated = True
        self._is_calibrated = True

    def load_assignment_matrices(self, qubits: List[int], matrices: Sequence[Any],
                                 source: str = "artifact") -> CalibrationResult:
        """Load cached local calibration and skip backend execution."""
        self.calibrated = self._is_calibrated = False
        self._calibration_result = None
        self.mitigator = self._counts_mitigator = None
        started = time.time()
        qubits = validate_qubits(qubits)
        self._install_assignment_matrices(qubits, matrices)
        self._calibration_result = CalibrationResult(
            success=True, time_seconds=time.time() - started,
            memory_mb=0.0, calibration_circuits=0,
        )
        self._calibration_source = source
        return self._calibration_result

    def load_assignment_matrices_json(self, path: str | Path,
                                      qubits: Optional[List[int]] = None) -> CalibrationResult:
        """Load the JSON artifact emitted by ``save_assignment_matrices``."""
        self.calibrated = self._is_calibrated = False
        self._calibration_result = None
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        artifact_qubits = list(payload["qubits"])
        selected_qubits = artifact_qubits if qubits is None else list(qubits)
        if selected_qubits != artifact_qubits:
            raise ValueError("artifact qubits do not match requested physical layout")
        return self.load_assignment_matrices(
            selected_qubits, payload["assignment_matrices"], source=str(path)
        )

    def save_assignment_matrices(self, path: str | Path) -> Path:
        """Save per-qubit matrices for reuse by method-comparison experiments."""
        if not self.calibrated or self._layout_qubits is None:
            raise RuntimeError("calibrate or load assignment matrices first")
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        matrices = [
            np.asarray(self.mitigator.assignment_matrix([q]), dtype=float).tolist()
            for q in self._layout_qubits
        ]
        output.write_text(json.dumps({
            "format": "qrem.tensored.assignment_matrices.v1",
            "qubits": list(self._layout_qubits),
            "assignment_matrices": matrices,
        }, indent=2), encoding="utf-8")
        return output

    def calibrate(self, qubits, *, counts_list=None, labels=None,
                  assignment_matrices=None, assignment_matrices_path=None) -> CalibrationResult:
        """Fit provided local readout data or load an artifact, without execution."""
        self._invalidate_calibration()
        self.mitigator = self._counts_mitigator = None
        qubits = validate_qubits(qubits)
        if sum(x is not None for x in (counts_list, assignment_matrices, assignment_matrices_path)) != 1:
            raise ValueError('Provide exactly one of counts_list, assignment_matrices or assignment_matrices_path')
        if counts_list is None and labels is not None:
            raise ValueError('labels require counts_list')
        if self.mit_pattern is not None and self.mit_pattern != [[q] for q in qubits]:
            raise ValueError('mit_pattern must match the single-qubit calibration layout')
        if assignment_matrices_path is not None:
            return self.load_assignment_matrices_json(assignment_matrices_path, qubits=qubits)
        if assignment_matrices is not None:
            return self.load_assignment_matrices(qubits, assignment_matrices, source='argument')
        started = time.perf_counter()
        counts_list = list(counts_list)
        if len(counts_list) != 2:
            raise ValueError('Tensored calibration requires all-zero and all-one counts')
        expected = ['0' * len(qubits), '1' * len(qubits)]
        if labels is not None and [measurement_key(s, len(qubits)) for s in labels] != expected:
            raise ValueError('Tensored labels must be all-zero then all-one')
        matrices = local_assignment_from_counts(counts_list, expected, len(qubits))
        result = self.load_assignment_matrices(qubits, matrices, source='counts')
        result.time_seconds = time.perf_counter() - started
        result.calibration_circuits = 2
        return result

    def mitigate(self, counts: Dict[str, float], **kwargs) -> MitigationResult:
        """
        应用缓解

        Args:
            counts: Qiskit 位序的原始计数或概率；物理比特按校准布局顺序对应 c0、c1……
            clbits: 可选 classical-bit 索引；按校准物理布局顺序对应

        Returns:
            MitigationResult: 缓解结果
        """
        if not self.calibrated:
            raise RuntimeError("请先执行 calibrate()")
        if set(kwargs) - {'clbits', 'include_quasi'}:
            raise TypeError('Tensored mitigate supports clbits and include_quasi only')

        raw_counts = dict(counts)
        start_time = time.time()
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()

        try:
            # Calibration and target measurements use the same layout order:
            # physical_qubits[i] is measured into c[i]. Native kernels preserve
            # this explicit axis order, independently of physical indices.
            physical_qubits = list(self._layout_qubits)
            n_qubits = len(physical_qubits)
            if self._counts_mitigator is None:
                matrices = [
                    np.asarray(self.mitigator.assignment_matrix([q]), dtype=float)
                    for q in physical_qubits
                ]
                self._counts_mitigator = NativeLocalReadout(
                    assignment_matrices=matrices,
                    qubits=list(range(n_qubits)),
                    max_qubits=getattr(self, '_max_qubits', 20),
                )
            clbits = kwargs.get("clbits")
            if clbits is None:
                counts = canonical_counts(counts, n_qubits)
            else:
                from diting_q.distributions import infer_num_bits
                if (len(clbits) != n_qubits or len(set(clbits)) != n_qubits
                        or any(not isinstance(c, (int, np.integer)) or isinstance(c, bool)
                               or c < 0 for c in clbits)):
                    raise ValueError('clbits must contain one distinct nonnegative index per qubit')
                width = max(clbits) + 1
                # Integer-only keys need explicit width; binary keys may include
                # other classical bits that will be marginalized locally.
                if any(isinstance(k, str) and not k.startswith('0x') for k in counts):
                    width = max(width, infer_num_bits(counts))
                counts = canonical_counts(counts, width)

            # If clbits is supplied, it must identify the classical bits for
            # physical_qubits in this same layout order. Otherwise we use
            # c0, c1, ... according to the circuit's classical registers.
            quasi_kwargs = {"qubits": list(range(n_qubits))}
            if clbits is not None:
                quasi_kwargs["clbits"] = clbits
            quasi_dist = self._counts_mitigator.quasi_probabilities(
                counts,
                **quasi_kwargs,
            )

            # 3. 转换为最近的有效概率分布
            prob_dist = quasi_dist.nearest_probability_distribution()

            mitigated_counts = {key: float(value) for key, value in prob_dist.items()}

            # 获取内存使用
            _, peak = tracemalloc.get_traced_memory()

            return MitigationResult(
                method_name=self.name,
                mitigated_counts=mitigated_counts,
                raw_counts=raw_counts,
                execution_time=time.time() - start_time,
                memory_peak_mb=peak / 1024 / 1024,
                metadata={
                    'implementation': 'diting_native', 'method_used': 'tensor_axis_inverse',
                    'response_model': 'independent_local_readout',
                    'projection': 'diting_probability_simplex',
                    'negative_mass_before_projection': float(-sum(v for v in quasi_dist.values() if v < 0)),
                    'projection_l2_distance': float(np.linalg.norm(
                        [mitigated_counts.get(k, 0) - v for k, v in quasi_dist.items()])),
                    **({'quasi_distribution': dict(quasi_dist)} if kwargs.get('include_quasi') else {}),
                },
            )

        finally:
            if not was_tracing:
                tracemalloc.stop()

    def estimate_cost(self, n_qubits: int) -> dict:
        """Calibration storage only; full distribution processing is exponential."""
        n = positive_integer(n_qubits, 'n_qubits')
        return {'memory_mb': n * 4 * 8 / 1024**2, 'calibration_circuits': 2,
                'scalability': 'O(n) calibration storage; full distribution O(2^n)',
                'estimate_kind': 'calibration_storage_only'}

    def get_assignment_matrix(self, qubits: Optional[List[int]] = None) -> np.ndarray:
        """获取指定比特的联合 assignment matrix"""
        if not self.calibrated:
            raise RuntimeError("未校准")
        return self.mitigator.assignment_matrix(qubits)


# Historical import name only: all numerical work above is Diting-owned.
QiskitExperimentsTensored = TensoredMitigation
