# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm design follows Mitiq's `mitiq/pec/types/types.py` (GPL-3.0,
# Unitary Foundation). Implemented natively on Qiskit circuits (no cirq / no
# mitiq dependency). diting_q representations are *canonical*: ideal operations
# and noisy operations are always expressed over qubits ``0..k-1`` (positional),
# because Qiskit bit objects do not survive circuit copies.

"""概率误差消除(PEC)用到的数据结构。

PEC 把每个理想门 ``U`` 展开成一个"准概率表示"
``U = sum_alpha c_alpha * O_alpha``:其中 ``O_alpha`` 是在这台噪声机器上真实
可执行的一段电路(这里通常为 ``U`` 再追加密钥门),系数 ``c_alpha`` 可正可负
但求和为 1。执行时按归一化的 ``|c_alpha|`` 概率抽取某个 ``O_alpha`` 去跑,再
按 ``sign(c_alpha)`` 加权取均值，再乘以表示的一范数，即可得到无偏的零噪声估计。

本模块提供:
  * :class:`NoisyOperation` —— 一段真实可执行(因而带噪)的短电路;
  * :class:`OperationRepresentation` —— 理想操作的准概率展开。
"""

from __future__ import annotations

import warnings
from copy import deepcopy

import numpy as np
import numpy.typing as npt
from qiskit import QuantumCircuit

from diting_q._rng import as_rng

__all__ = ["NoisyOperation", "OperationRepresentation"]


class NoisyOperation:
    """一段在某台(特定)噪声量子计算机上可真实执行的短电路。

    Args:
        circuit: 通常是"单个门"或"短门序列"的 :class:`~qiskit.QuantumCircuit`;
            把它在某台噪声机器上执行会产生一个有噪声的信道。
        channel_matrix: 该噪声信道的 superoperator 矩阵(可选;形状
            ``(d**2, d**2)``,其中 ``d = 2 ** num_qubits``)。
    """

    def __init__(
        self,
        circuit: QuantumCircuit,
        channel_matrix: npt.NDArray | None = None,
    ) -> None:
        if not isinstance(circuit, QuantumCircuit):
            raise TypeError(
                "NoisyOperation expects a qiskit.QuantumCircuit, "
                f"got {type(circuit)}."
            )
        self._circuit = circuit.copy()

        dimension = 2**self.num_qubits
        if channel_matrix is None:
            self._channel_matrix: npt.NDArray | None = None
        elif channel_matrix.shape != (dimension**2, dimension**2):
            raise ValueError(
                f"Arg `channel_matrix` has shape {channel_matrix.shape}"
                " but the expected shape is"
                f" {(dimension**2, dimension**2)}."
            )
        else:
            self._channel_matrix = deepcopy(channel_matrix)

    @property
    def circuit(self) -> QuantumCircuit:
        """返回该 NoisyOperation 对应的 Qiskit 电路(拷贝,避免外部修改)。"""
        return self._circuit.copy()

    @property
    def num_qubits(self) -> int:
        return len(self._circuit.qubits)

    @property
    def qubits(self) -> tuple:
        return tuple(self._circuit.qubits)

    @property
    def channel_matrix(self) -> npt.NDArray:
        if self._channel_matrix is None:
            raise ValueError("The channel matrix is unknown.")
        return deepcopy(self._channel_matrix)


class OperationRepresentation:
    """理想操作在一个"带噪可实现操作基"中的展开(准概率表示)。

    Args:
        ideal: 理想操作(单门/短序列的 :class:`~qiskit.QuantumCircuit`)。
        noisy_operations: 基元 :class:`NoisyOperation` 列表。
        coeffs: 与 ``noisy_operations`` 等长的展开系数(可正可负,求和应约为 1)。
        is_qubit_dependent: 保留兼容语义;diting_q 内部一律按"位无关"(门名+参数+
            比特数)匹配表示,因此该参数当前仅用于文档/校验。

    Note:
        约定:理想操作与其基元都作用在规范比特 ``0..k-1`` 上(位置语义),与它们
        最终在宿主电路中的具体物理比特无关。采样时按位置把基元回贴到宿主比特上。
    """

    def __init__(
        self,
        ideal: QuantumCircuit,
        noisy_operations: list[NoisyOperation],
        coeffs: list[float],
        is_qubit_dependent: bool = True,
        *, source_kind: str = 'unspecified',
    ) -> None:
        if not isinstance(ideal, QuantumCircuit):
            raise TypeError(
                "OperationRepresentation expects `ideal` to be a "
                f"qiskit.QuantumCircuit, got {type(ideal)}."
            )
        if not all(isinstance(o, NoisyOperation) for o in noisy_operations):
            raise TypeError("All elements of `noisy_operations` must be NoisyOperation.")
        if not all(isinstance(c, float) for c in coeffs):
            raise TypeError("All elements of `coeffs` must be floats.")

        self._ideal = ideal.copy()
        self._noisy_operations = list(noisy_operations)
        self._coeffs = list(coeffs)
        self._norm = float(sum(abs(c) for c in coeffs))
        self._distribution = [abs(c) / self._norm for c in coeffs]
        self.is_qubit_dependent = is_qubit_dependent
        if source_kind not in {'unspecified', 'depolarizing_model', 'supplied_channel_matrices'}:
            raise ValueError('Unknown PEC representation source_kind.')
        self._source_kind = source_kind
        self._validate()

    @property
    def source_kind(self):
        """Representation evidence source, not a hardware certification claim."""
        return getattr(self, '_source_kind', 'unspecified')

    def _validate(self) -> None:
        """校验初始化参数。"""
        if len(self._noisy_operations) != len(self._coeffs):
            raise ValueError(
                "`noisy_operations` and `coeffs` must have equal length but "
                f"{len(self._noisy_operations)} != {len(self._coeffs)}."
            )
        if not np.isclose(sum(self._coeffs), 1.0, atol=10**-4):
            warnings.warn("The sum of the coefficients is different from 1.")
        for op in self._noisy_operations:
            if op.num_qubits != self._ideal.num_qubits:
                raise ValueError(
                    "The operation to represent and its noisy operations must "
                    "act on the same number of qubits but "
                    f"{self._ideal.num_qubits} != {op.num_qubits}."
                )

    @property
    def ideal(self) -> QuantumCircuit:
        return self._ideal.copy()

    @property
    def basis_expansion(self) -> list[tuple[float, NoisyOperation]]:
        return [(c, o) for c, o in zip(self._coeffs, self._noisy_operations)]

    @property
    def noisy_operations(self) -> list[NoisyOperation]:
        return list(self._noisy_operations)

    @property
    def coeffs(self) -> list[float]:
        return list(self._coeffs)

    @property
    def norm(self) -> float:
        """准概率分布的一范数(采样开销因子 gamma)。"""
        return self._norm

    @property
    def distribution(self) -> list[float]:
        """取绝对值并归一化后的采样概率分布。"""
        return list(self._distribution)

    def sample(
        self, random_state: int | np.random.Generator | None = None
    ) -> tuple[NoisyOperation, int, float]:
        """按分布随机抽一个基元。

        Args:
            random_state: ``None``/整数种子/``numpy.random.Generator``(统一契约见
                :func:`diting_q._rng.as_rng`;旧 ``RandomState`` 不受支持)。

        Returns:
            ``(noisy_op, sign, coeff)``:被抽中的带噪操作、其系数的符号与系数。
        """
        rng = as_rng(random_state)
        idx = int(rng.choice(len(self.coeffs), p=self.distribution))
        coeff, noisy_op = self.basis_expansion[idx]
        return noisy_op, int(np.sign(coeff)), coeff

    def __repr__(self) -> str:
        n_nonzero = sum(1 for c in self.coeffs if not np.isclose(c, 0.0))
        return (
            f"OperationRepresentation(norm={self.norm:.4f}, "
            f"terms={len(self.coeffs)}, nonzero={n_nonzero})"
        )
