# SPDX-License-Identifier: GPL-3.0-only
"""机器学习误差缓解使用的轻量数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import math

from qiskit import QuantumCircuit

GateKey = tuple[str, tuple[int, ...]]


@dataclass(frozen=True)
class NoiseProfile:
    """平台无关的错误率快照，或独立保存的平台原始指标。

    ``gate_errors`` 的键为 ``(gate_name, qubit_tuple)``；两比特门保留方向。
    旧版错误率特征的缺失项按零处理，调用方应审计覆盖率。原生平台模式
    通过 provider_data 保存指标，并使用独立编码器；不把保真度转换成错误率。
    """

    gate_errors: Mapping[GateKey, float] = field(default_factory=dict)
    readout_errors: Mapping[int, float] = field(default_factory=dict)
    name: str = "unknown"
    # Provider-reported covariates are not calibrated error probabilities.
    # Keep them separate; never populate gate_errors from an unverified fidelity.
    provider_data: Mapping | None = None

    def __post_init__(self):
        if self.provider_data is not None and not isinstance(self.provider_data, Mapping):
            raise ValueError("provider_data must be a provider snapshot mapping or None.")
        for (gate, qubits), error in self.gate_errors.items():
            if not isinstance(gate, str) or not qubits or any(not isinstance(q, int) or q < 0 for q in qubits):
                raise ValueError("Invalid gate calibration key.")
            if not math.isfinite(float(error)) or not 0 <= float(error) <= 1:
                raise ValueError("Gate errors must be probabilities in [0, 1].")
        for qubit, error in self.readout_errors.items():
            if not isinstance(qubit, int) or qubit < 0 or not math.isfinite(float(error)) or not 0 <= float(error) <= 1:
                raise ValueError("Invalid readout calibration probability/key.")


@dataclass(frozen=True)
class TrainingSample:
    """一条监督训练样本：编译后线路、带噪/理想分布及对应噪声快照。"""

    circuit: QuantumCircuit
    noisy_counts: Mapping[str, float]
    ideal_counts: Mapping[str, float]
    noise_profile: NoiseProfile
    group_id: str | None = None

    def __post_init__(self):
        if self.group_id is not None and (not isinstance(self.group_id, str) or not self.group_id):
            raise ValueError("group_id must be a nonempty source-lineage/group string or None.")
