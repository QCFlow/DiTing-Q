# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Migrated from qrem_project/src/methods/base_mitigation.py (2026-10-12).
# Probability-output normalization unified in diting_q on 2026-10-26.

"""七种 REM 方法的统一类式契约(接口 + 结果信封,零算法)。

平台边界(ADDING_A_TECHNIQUE.md 第 2 节):``calibrate()`` 只拟合已采集的
counts 或注入校准模型，不持有 backend、不提交或轮询作业。
需要校准采集时，由调用方显式选择 ``diting_q.interfaces.rem`` 适配层；
核心不反向导入适配层。另一种形态是 :mod:`diting_q.rem.offline` 的函数层
(``generate_*_calibration_circuits`` / ``*_from_calibration`` /
``*_mitigate`` / ``execute_with_*``,executor 契约 ``circuit -> counts``);
两个形态共享同一套缓解算法(离线层经注入委托本契约的类,零逻辑复制)。

错误契约(第 5 节):未校准直接 ``mitigate`` 抛 ``RuntimeError``;counts 类型
/形状错误抛 ``TypeError`` / ``ValueError``(各子类在入口经
``diting_q.distributions`` 校验,不静默丢弃键)。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from diting_q.distributions import normalize_distribution

@dataclass
class MitigationResult:
    """统一的结果容器"""
    method_name: str
    mitigated_counts: Dict[str, float]    # 缓解后的概率分布
    raw_counts: Dict[str, int]            # 原始输入
    execution_time: float                 # 缓解计算耗时（秒）
    memory_peak_mb: float = 0.0           # 峰值内存（MB）
    metadata: Dict[str, Any] = field(default_factory=dict)
    confidence_intervals: Optional[Dict[str, tuple]] = None

    def __post_init__(self):
        # Ill-conditioned fallbacks must obey the same probability contract as
        # successfully corrected results; raw_counts separately retains mass.
        self.mitigated_counts = normalize_distribution(self.mitigated_counts)
        self.metadata = dict(self.metadata)
        self.metadata.setdefault('output_kind', 'probability_distribution')
        self.metadata.setdefault('recovery_target', 'pre_readout_distribution')
        self.metadata.setdefault('accuracy_certified', False)
        self.metadata.setdefault('calibration_uncertainty_bound', None)
        self.metadata.setdefault('drift_bound', None)
        if self.confidence_intervals is not None:
            self.metadata.setdefault('confidence_intervals_scope',
                                     'posterior_conditional_on_fitted_response_and_prior')

    @property
    def mitigated_probabilities(self):
        """Explicit alias for the historical, probability-valued field."""
        return self.mitigated_counts

@dataclass
class CalibrationResult:
    """校准结果统计"""
    success: bool
    time_seconds: float
    matrix_condition_number: Optional[float] = None
    fidelity: Optional[float] = None
    memory_mb: float = 0.0
    # Count groups represented by supplied calibration data; 0 for fitted models.
    # This is not a count of jobs submitted by the offline fitting call.
    calibration_circuits: Optional[int] = None

class BaseMitigationMethod(ABC):
    """统一接口基类"""

    def __init__(self, backend=None, **kwargs):
        if backend is not None:
            raise TypeError('REM core no longer accepts a backend. Construct Method() and '
                            'fit supplied data with calibrate(), or explicitly use '
                            'diting_q.interfaces.rem.calibrate_with_backend().')
        self._is_calibrated = False
        self._calibration_result = None
        self._init_config = kwargs

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated

    @abstractmethod
    def calibrate(self, qubits: List[int], **calibration_data) -> CalibrationResult:
        """Fit supplied counts/matrices offline; never acquire calibration data."""
        pass

    @abstractmethod
    def mitigate(self, counts: Dict[str, int], **kwargs) -> MitigationResult:
        """统一缓解接口"""
        pass

    def _invalidate_calibration(self):
        """Invalidate before fitting or caller-owned acquisition can fail."""
        self._is_calibrated = False
        self._calibration_result = None
        if hasattr(self, 'calibrated'):
            self.calibrated = False

    def estimate_cost(self, n_qubits: int) -> Dict[str, float]:
        """默认成本预估，子类可覆盖"""
        return {
            'memory_mb': 0.0,
            'time_seconds': 0.0,
            'calibration_circuits': 2 ** n_qubits,
            'scalability': 'unknown'
        }

    def get_calibration_info(self) -> Dict[str, Any]:
        """获取校准信息"""
        if not self._is_calibrated:
            return {'calibrated': False}
        return {
            'calibrated': True,
            'result': self._calibration_result,
            'method': self.name
        }
