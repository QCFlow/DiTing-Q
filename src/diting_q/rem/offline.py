# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Part of diting_q.rem. This module is an additive offline layer built on
# top of the class-based methods migrated from qrem_project/src/methods and ctmp/.
# 2026-11-19: CTMP offline API and validation of terminal measurement mappings.

"""迁移方法的离线函数层（ADDING_A_TECHNIQUE.md 规范化，与原生 rem 体系同化）。

本模块把 ``rem`` 的五个类式方法（CompleteMatrix / M3 / Bayesian /
QiskitExperimentsTensored / CTMP）包装成与原生 ``diting_q.rem`` 相同的**函数式离线接口**：
电路生成与参数估计不执行任何作业，缓解计算**委托给迁移类**（零逻辑复制）；
高层 ``execute_with_*`` 仅按规范第 3 节把离线步骤用 executor 串起来。

executor 契约与原生 rem 一致：``circuit -> counts``（``dict[str, int]``）。
counts 键约定：Qiskit little-endian 定宽二进制串（最右字符 = qubit 0），
平台返回的其他格式须由调用方在进入 diting_q 前转换（规范第 2 节）。

噪声假设与开销（规范第 6 节）：
  * CompleteMatrix / Bayesian：从全部 2^n 个基态校准电路估计**完整** 2^n×2^n
    混淆矩阵，可捕获比特间相关读出误差；校准开销 2^n 条电路，矩阵内存 O(4^n)，
    只适用于小规模（CM 类默认 n≤12）。条件数超过 ``max_condition`` 时跳过
    缓解，返回未缓解 counts 对应的归一化概率（迁移类的护栏路径）。
  * M3：逐比特 2×2 混淆矩阵（假设比特间读出误差独立），由 balanced（严格大于 n 的最小 2 的幂条）、
    independent（逐比特单独测量，2n 条）或 marginal（2 条）估计；
    校准存储 O(n)，求解成本还依赖观测支持集大小。
  * Tensored：本地张量轴求逆，逐比特独立假设，
    校准 2 条电路。
  * CTMP：covering states（O(log n) 条 X/measure 电路）的
    spectator-conditioned 成对拟合，估计单/双比特转移率生成元 G，
    缓解为 ``exp(-G)`` 作用于全分布向量（输出向量 O(2^n)）。
  五种方法输出均为**归一化的非负概率分布**（``dict[str, float]``，和为 1）。

确定性：CompleteMatrix / M3 / Tensored 与 Bayesian 的 MAP 路径完全确定；
Bayesian 的 MCMC 路径接受 ``random_state=None | int | numpy.random.Generator``，
经 ``diting_q._rng.as_rng`` 统一转换（与原生包随机数约定一致）。

电路特性边界（规范第 5 节）：便利执行入口要求末尾 ``q[i] -> c[i]`` 测量；
中途测量、动态控制流和未绑定参数在调用 executor 前拒绝，末尾测量前 reset
允许。REM 不修改数据电路。校准电路均为静态 X/measure，可经 ``diting_q.io``
导出 QASM2 回读。纯 counts 拟合和缓解不接触电路或 backend。

何时可能无改善或变差（规范第 6 节）：校准数据陈旧（读出错误随时间漂移）；
逐比特独立假设不成立时（M3 / Tensored / 原生矩阵法 / IBU 面对相关读出误差）；
校准样本过少导致翻转率估计方差过大；CM / Bayesian 在条件数超过
``max_condition`` 时返回未缓解的归一化概率（护栏路径，metadata 标注
``method_used='skipped'``）。真机使用请按规范第 6 节保存 layout、编译配置
与结果元数据。
"""

from __future__ import annotations

from numbers import Integral
from typing import Callable, List, Sequence, Tuple

import numpy as np

from qiskit import QuantumCircuit

from .inverse_confusion_matrix import _normalize_counts
from diting_q.distributions import measurement_key
from .calibration import generate_calibration_circuits
from .base_mitigation import BaseMitigationMethod  # noqa: F401  (供类型引用)
from .complete_matrix_mitigation import CompleteMatrixMitigation
from .bayesian_mitigation import BayesianMitigation
from .mthree_mitigation import MThreeMitigation
from .ctmp_mitigation import CTMPMitigation, covering_states
from .ibu import execute_with_ibu
from .readout_utils import positive_integer, validate_qubits, full_assignment_from_counts

__all__ = [
    # CompleteMatrix / Bayesian 共用（两者原始实现的校准电路与矩阵估计逐行相同）
    "generate_complete_matrix_calibration_circuits",
    "complete_matrix_from_calibration",
    "complete_matrix_mitigate",
    "execute_with_complete_matrix",
    "bayesian_mitigate",
    "execute_with_bayesian",
    # M3
    "generate_mthree_calibration_circuits",
    "mthree_from_calibration",
    "mthree_mitigate",
    "execute_with_mthree",
    # Tensored
    "generate_tensored_calibration_circuits",
    "tensored_mitigator_from_calibration",
    "tensored_mitigate",
    "execute_with_tensored",
    "generate_ctmp_calibration_circuits",
    "ctmp_from_calibration",
    "ctmp_mitigate",
    "execute_with_ctmp",
]


# ===========================================================================
# 校验辅助（规范第 5 节：类型错误 TypeError，参数/形状错误 ValueError）
# ===========================================================================
def _validate_circuit_executor(circuit, executor) -> None:
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(f"circuit 必须是 QuantumCircuit，收到 {type(circuit).__name__}")
    if not callable(executor):
        raise TypeError(f"executor 必须可调用（circuit -> counts），收到 {type(executor).__name__}")
    if circuit.num_clbits != circuit.num_qubits:
        raise ValueError('REM wrappers require one classical bit per qubit')
    mapping = [(circuit.find_bit(i.qubits[0]).index, circuit.find_bit(i.clbits[0]).index)
               for i in circuit.data if i.operation.name == 'measure']
    if sorted(mapping) != [(q, q) for q in range(circuit.num_qubits)]:
        raise ValueError('REM wrappers require terminal q[i]->c[i] measurements')
    body = circuit.remove_final_measurements(inplace=False)
    if any(i.operation.name == 'measure' or getattr(i.operation, 'blocks', ())
           or getattr(i.operation, 'condition', None) is not None for i in body.data):
        raise ValueError('Mid-circuit measurements and dynamic control flow are unsupported')
    if circuit.num_parameters:
        raise ValueError('Bind circuit parameters before REM execution')


def _resolve_num_qubits(circuit: QuantumCircuit, num_qubits: int | None) -> int:
    n = circuit.num_qubits if num_qubits is None else num_qubits
    n = positive_integer(n, 'num_qubits')
    if n != circuit.num_qubits:
        raise ValueError('num_qubits must match the circuit')
    return n


def _check_counts_dict(counts) -> None:
    if not isinstance(counts, dict):
        raise TypeError(f"counts 必须是 dict[str, int]，收到 {type(counts).__name__}")


def _check_square_confusion_matrix(matrix, num_qubits: int) -> np.ndarray:
    A = np.asarray(matrix, dtype=float)
    dim = 2 ** num_qubits
    if A.shape != (dim, dim):
        raise ValueError(f"calibration_matrix 形状须为 ({dim}, {dim})，收到 {A.shape}")
    if not np.isfinite(A).all() or np.any(A < 0) or not np.allclose(A.sum(axis=0), 1):
        raise ValueError('calibration_matrix must be finite, nonnegative and column-stochastic.')
    return A


# ===========================================================================
# CompleteMatrix / Bayesian 共用的离线构造与估计
# ===========================================================================
def generate_complete_matrix_calibration_circuits(
    num_qubits: int,
) -> Tuple[List[QuantumCircuit], List[str]]:
    """生成 2^n 个基态校准电路（离线，不执行）。

    与迁移类 CompleteMatrixMitigation / BayesianMitigation 的原始校准电路
    逐比特相同：``QuantumCircuit(n, n)``，按标签（小端）在对应比特放 X，
    末尾全测量。返回 ``(circuits, labels)``，顺序一一对应，labels 为
    ``format(i, f"0{n}b")``。

    Args:
        num_qubits: 比特数（须为正整数）。

    Returns:
        (circuits, labels)：校准电路列表与制备标签列表。
    """
    num_qubits = positive_integer(num_qubits, 'num_qubits')
    dim = 2 ** num_qubits
    circuits, labels = [], []
    for i in range(dim):
        label = format(i, f"0{num_qubits}b")
        qc = QuantumCircuit(num_qubits, num_qubits)
        for j, bit in enumerate(label[::-1]):
            if bit == "1":
                qc.x(j)
        for j in range(num_qubits):
            qc.measure(j, j)
        circuits.append(qc)
        labels.append(label)
    return circuits, labels


def complete_matrix_from_calibration(
    counts_list: Sequence[dict], labels: Sequence[str], num_qubits: int
) -> np.ndarray:
    """由基态校准 counts 估计完整混淆矩阵（列归一化，列=真实、行=观测）。

    与迁移类矩阵构建逻辑一致：``A[i, j] = P(测得 i | 制备 labels[j])``。
    counts 键会按原生 rem 约定归一化（去空格、补前导零，宽度 num_qubits）。

    Args:
        counts_list: 每条校准电路的 counts，与 ``labels`` 一一对应。
        labels: 制备标签（来自 :func:`generate_complete_matrix_calibration_circuits`）。
        num_qubits: 比特数。

    Returns:
        ``ndarray`` 形状 ``(2^n, 2^n)`` 的混淆矩阵。

    Raises:
        ValueError: counts 数与 labels 数不符、总数为 0 或键宽不一致。
    """
    return full_assignment_from_counts(counts_list, labels, num_qubits)


# ===========================================================================
# 离线缓解（委托迁移类，零逻辑复制）
# ===========================================================================
def complete_matrix_mitigate(
    counts: dict,
    calibration_matrix,
    *,
    method: str = "least_squares",
    max_condition: float = 1e10,
) -> dict:
    """用完整混淆矩阵缓解 counts（委托 CompleteMatrixMitigation.mitigate）。

    Args:
        counts: 噪声 counts（键将按原生 rem 约定归一化）。
        calibration_matrix: (2^n, 2^n) 混淆矩阵（列=真实、行=观测）。
        method: 'least_squares'（pinv）或 'inverse'（inv）。
        max_condition: 条件数阈值；超过则返回未缓解的归一化概率。

    Returns:
        归一化非负概率分布 ``dict[str, float]``。
    """
    _check_counts_dict(counts)
    shape = np.asarray(calibration_matrix).shape
    if len(shape) != 2 or shape[0] < 2 or shape[0] & (shape[0]-1):
        raise ValueError('calibration_matrix must have square 2**n dimensions with n >= 1.')
    num_qubits = int(np.log2(shape[0]))
    A = _check_square_confusion_matrix(calibration_matrix, num_qubits)
    normalized = _normalize_counts(counts, num_qubits)

    inst = CompleteMatrixMitigation.__new__(CompleteMatrixMitigation)
    inst.calibration_matrix = A
    inst.dim = A.shape[0]
    inst.n_qubits = num_qubits
    inst._is_calibrated = True
    return inst.mitigate(normalized, method=method, max_condition=max_condition).mitigated_counts


def bayesian_mitigate(
    counts: dict,
    calibration_matrix,
    *,
    num_qubits: int,
    method: str = "MAP",
    use_pinv: bool = True,
    tol: float = 1e-10,
    prior_alpha: float = 1.0,
    prior_type: str = "dirichlet",
    max_condition: float = 1e10,
    random_state=None,
) -> dict:
    """用贝叶斯推断缓解 counts（委托 BayesianMitigation.mitigate）。

    Args:
        counts: 噪声 counts（键将按原生 rem 约定归一化）。
        calibration_matrix: (2^n, 2^n) 混淆矩阵。
        num_qubits: 比特数（须与矩阵尺寸一致）。
        method: 'MAP'（最大后验，确定）或 'MCMC'（采样）。
        use_pinv: MAP 是否用伪逆结果作初值。
        tol: MAP 收敛容差。
        prior_alpha / prior_type: 先验参数（dirichlet / log_normal / entropy）。
        max_condition: 条件数阈值（迁移类护栏）。
        random_state: 仅 MCMC 路径使用，接受 ``None | int | numpy.random.Generator``，
            经 ``diting_q._rng.as_rng`` 转换（与原生包随机数约定一致）。

    Returns:
        归一化非负概率分布 ``dict[str, float]``。
    """
    _check_counts_dict(counts)
    A = _check_square_confusion_matrix(calibration_matrix, num_qubits)
    normalized = _normalize_counts(counts, num_qubits)

    inst = BayesianMitigation.__new__(BayesianMitigation)
    inst.calibration_matrix = A
    inst.n_qubits = num_qubits
    inst._is_calibrated = True
    inst.calibrated = True
    inst.prior_alpha = prior_alpha
    inst.prior_type = prior_type
    return inst.mitigate(normalized, method=method, use_pinv=use_pinv, tol=tol,
                         max_condition=max_condition,
                         random_state=random_state).mitigated_counts


# ===========================================================================
# M3 离线层
# ===========================================================================
def generate_mthree_calibration_circuits(
    num_qubits: int, *, method: str = "balanced"
) -> Tuple[List[QuantumCircuit], List[str]]:
    """生成 mthree 校准电路（离线，不执行）。

    Args:
        num_qubits: 比特数。
        method: 'balanced'（本地奇偶设计，``1 << n.bit_length()`` 条）、
            'marginal'（全 0/全 1 共 2 条）或 'independent'（逐比特制备 0/1，
            每条线路只测该比特到 c0；2n 条，其他比特空闲）。

    Returns:
        (circuits, cal_strings)：校准电路与制备串（顺序一一对应）。
    """
    num_qubits = positive_integer(num_qubits, 'num_qubits')
    if method == 'independent':
        circuits, labels = [], []
        for q in range(num_qubits):
            for bit in (0, 1):
                circuit = QuantumCircuit(num_qubits, 1)
                if bit:
                    circuit.x(q)
                circuit.measure(q, 0)
                circuits.append(circuit)
                labels.append(format(bit << q, f'0{num_qubits}b'))
        return circuits, labels
    if method == "balanced":
        # Sylvester/Hadamard characters, excluding the constant column.
        # Match the former 3.x generator without importing its implementation.
        size = 1 << num_qubits.bit_length()
        cal_strings = [''.join(str((row & (column + 1)).bit_count() % 2)
                               for column in range(num_qubits)) for row in range(size)]
        circuits = []
        for label in cal_strings:
            circuit = QuantumCircuit(num_qubits, num_qubits)
            for q, bit in enumerate(reversed(label)):
                if bit == '1':
                    circuit.x(q)
            circuit.measure(range(num_qubits), range(num_qubits))
            circuits.append(circuit)
        return circuits, cal_strings
    if method == "marginal":
        cal_strings = ["0" * num_qubits, "1" * num_qubits]
        circuits = generate_calibration_circuits(num_qubits, prep_states=cal_strings)
        return circuits, cal_strings
    raise ValueError(f"未知校准方法: {method}（支持 'balanced' / 'marginal' / 'independent'）")


def _per_qubit_confusion_matrices(
    counts_list: Sequence[dict], prep_states: Sequence[str], num_qubits: int
) -> np.ndarray:
    """每比特翻转率加权估计 2×2 混淆矩阵。

    与原生 ``diting_q.rem.calibration._per_qubit_flip_probs`` 是同一估计量：
    对每个比特只用把它制备成 0（或 1）的电路、按实际 shots 加权累计翻转。
    返回形状 ``(num_qubits, 2, 2)``，``A[i] = [[1-p0_i, p1_i], [p0_i, 1-p1_i]]``
    （行=测得、列=制备）。
    """
    from .calibration import _per_qubit_flip_probs
    p0, p1 = _per_qubit_flip_probs(list(counts_list), list(prep_states), num_qubits)
    p0, p1 = np.asarray(p0), np.asarray(p1)

    matrices = np.zeros((num_qubits, 2, 2))
    matrices[:, 0, 0] = 1 - p0
    matrices[:, 0, 1] = p1
    matrices[:, 1, 0] = p0
    matrices[:, 1, 1] = 1 - p1
    return matrices


def mthree_from_calibration(
    qubits: Sequence[int],
    counts_list: Sequence[dict],
    cal_strings: Sequence[str],
    num_qubits: int,
    *, method: str = 'balanced',
):
    """由校准 counts 构造已注入局部响应的本地 NativeM3（离线）。

    Args:
        qubits: 物理比特列表。
        counts_list: 校准 counts，与 ``cal_strings`` 一一对应。
        cal_strings: 制备串（来自 :func:`generate_mthree_calibration_circuits`）。
        num_qubits: 比特数。

        method: 与生成线路相同的 'balanced' / 'marginal' / 'independent'。

    Returns:
        本地 ``NativeM3``（``single_qubit_cals`` 已注入每比特 2×2 矩阵）。
    """
    qubits = validate_qubits(qubits)
    if len(qubits) != positive_integer(num_qubits, 'num_qubits'):
        raise ValueError('qubits length must match num_qubits')

    if len(counts_list) != len(cal_strings):
        raise ValueError(
            f"counts_list 长度 ({len(counts_list)}) 与 cal_strings 长度 ({len(cal_strings)}) 不符")
    model = MThreeMitigation(method=method)
    model.calibrate(qubits, counts_list=counts_list, labels=cal_strings)
    return model.mit


def mthree_mitigate(counts: dict, mit, qubits: Sequence[int], *, distance=None) -> dict:
    """用 mthree 校准数据缓解 counts（委托 MThreeMitigation.mitigate）。

    Args:
        counts: 噪声 counts。
        mit: 来自 :func:`mthree_from_calibration` 的本地 ``NativeM3``。
        qubits: 物理比特列表。
        distance: 子集缓解的距离参数（None 为默认）。

    Returns:
        归一化非负概率分布 ``dict[str, float]``。
    """
    _check_counts_dict(counts)
    counts = _normalize_counts(counts, len(qubits))
    inst = MThreeMitigation.__new__(MThreeMitigation)
    inst.mit = mit
    inst.qubit_list = list(qubits)
    inst.calibrated = True
    inst._is_calibrated = True
    return inst.mitigate(counts, distance=distance).mitigated_counts


# ===========================================================================
# Tensored 离线层
# ===========================================================================
def generate_tensored_calibration_circuits(
    physical_qubits: Sequence[int],
) -> List[QuantumCircuit]:
    """生成本地 Tensored 校准电路（离线，不执行）。

    电路顺序固定：全 0 制备、全 1 制备各一条（与 :func:`tensored_mitigator_from_calibration`
    的 state_label 约定一致）。

    Args:
        physical_qubits: 物理比特列表。

    Returns:
        2 条校准电路。
    """
    physical = validate_qubits(physical_qubits)
    n = len(physical)
    return generate_calibration_circuits(n, prep_states=['0' * n, '1' * n])


def tensored_mitigator_from_calibration(
    physical_qubits: Sequence[int], counts_list: Sequence[dict]
):
    """由校准 counts 离线拟合独立响应，构造本地 NativeLocalReadout。

    counts 顺序须与 :func:`generate_tensored_calibration_circuits` 一致
    （第 0 条 = 全 0 制备、第 1 条 = 全 1 制备）。

    Args:
        physical_qubits: 物理比特列表。
        counts_list: 2 条校准电路的 counts。

    Returns:
        本地 ``NativeLocalReadout``，不依赖外部缓解包。
    """
    from .tensored_mitigation import TensoredMitigation
    model = TensoredMitigation()
    model.calibrate(physical_qubits, counts_list=counts_list)
    return model.mitigator


def tensored_mitigate(counts: dict, mitigator, physical_qubits: Sequence[int]) -> dict:
    """用本地张量响应缓解 counts（委托 TensoredMitigation.mitigate）。

    Args:
        counts: 噪声 counts。
        mitigator: 来自 :func:`tensored_mitigator_from_calibration`。
        physical_qubits: 物理比特列表。

    Returns:
        归一化非负概率分布 ``dict[str, float]``。
    """
    _check_counts_dict(counts)
    counts = _normalize_counts(counts, len(physical_qubits))
    from .tensored_mitigation import TensoredMitigation

    inst = TensoredMitigation()
    inst.mitigator = mitigator
    inst.calibrated = True
    inst._is_calibrated = True
    # __new__ 绕过 __init__，补齐修正版 mitigate 依赖的属性；
    # _counts_mitigator 会在 mitigate 内按逻辑轴 0..n-1 惰性重建。
    inst._layout_qubits = tuple(validate_qubits(physical_qubits))
    inst._counts_mitigator = None
    return inst.mitigate(counts).mitigated_counts


# ===========================================================================
# 高层薄封装（规范第 3 节便利入口；executor 契约 circuit -> counts）
# ===========================================================================
def execute_with_complete_matrix(
    circuit: QuantumCircuit,
    executor: Callable,
    *,
    num_qubits: int | None = None,
    method: str = "least_squares",
    max_condition: float = 1e10,
) -> dict:
    """CompleteMatrix 一条龙：校准电路 + 数据电路经 executor 执行后缓解。

    内部仅按顺序调用 :func:`generate_complete_matrix_calibration_circuits` →
    :func:`complete_matrix_from_calibration` → :func:`complete_matrix_mitigate`，
    不维护另一套算法逻辑。``circuit`` 不会被修改。
    """
    _validate_circuit_executor(circuit, executor)
    n = _resolve_num_qubits(circuit, num_qubits)
    circuits, labels = generate_complete_matrix_calibration_circuits(n)
    cal_counts = [executor(c) for c in circuits]
    A = complete_matrix_from_calibration(cal_counts, labels, n)
    return complete_matrix_mitigate(executor(circuit), A, method=method,
                                    max_condition=max_condition)


def execute_with_bayesian(
    circuit: QuantumCircuit,
    executor: Callable,
    *,
    num_qubits: int | None = None,
    method: str = "MAP",
    use_pinv: bool = True,
    tol: float = 1e-10,
    prior_alpha: float = 1.0,
    prior_type: str = "dirichlet",
    max_condition: float = 1e10,
    random_state: int | None = None,
) -> dict:
    """Bayesian 一条龙（薄封装，参数含义见 :func:`bayesian_mitigate`）。"""
    _validate_circuit_executor(circuit, executor)
    n = _resolve_num_qubits(circuit, num_qubits)
    circuits, labels = generate_complete_matrix_calibration_circuits(n)
    cal_counts = [executor(c) for c in circuits]
    A = complete_matrix_from_calibration(cal_counts, labels, n)
    return bayesian_mitigate(executor(circuit), A, num_qubits=n, method=method,
                             use_pinv=use_pinv, tol=tol, prior_alpha=prior_alpha,
                             prior_type=prior_type, max_condition=max_condition,
                             random_state=random_state)


def execute_with_mthree(
    circuit: QuantumCircuit,
    executor: Callable,
    *,
    qubits: Sequence[int] | None = None,
    cal_method: str = "balanced",
    distance=None,
) -> dict:
    """M3 一条龙（薄封装，参数含义见 :func:`mthree_from_calibration` /
    :func:`mthree_mitigate`）。qubits 缺省取 ``range(num_qubits)``。"""
    _validate_circuit_executor(circuit, executor)
    n = circuit.num_qubits
    physical = list(range(n)) if qubits is None else list(qubits)
    physical = validate_qubits(physical)
    if len(physical) != n:
        raise ValueError('qubits length must match the circuit')
    circuits, cal_strings = generate_mthree_calibration_circuits(n, method=cal_method)
    cal_counts = [executor(c) for c in circuits]
    mit = mthree_from_calibration(physical, cal_counts, cal_strings, n, method=cal_method)
    return mthree_mitigate(executor(circuit), mit, physical, distance=distance)


def execute_with_tensored(
    circuit: QuantumCircuit,
    executor: Callable,
    *,
    physical_qubits: Sequence[int] | None = None,
) -> dict:
    """Tensored 一条龙（薄封装，参数含义见 :func:`tensored_mitigator_from_calibration`
    / :func:`tensored_mitigate`）。physical_qubits 缺省取 ``range(num_qubits)``。"""
    _validate_circuit_executor(circuit, executor)
    n = circuit.num_qubits
    physical = list(range(n)) if physical_qubits is None else list(physical_qubits)
    physical = validate_qubits(physical)
    if len(physical) != n:
        raise ValueError('physical_qubits length must match the circuit')
    circuits = generate_tensored_calibration_circuits(physical)
    cal_counts = [executor(c) for c in circuits]
    mitigator = tensored_mitigator_from_calibration(physical, cal_counts)
    return tensored_mitigate(executor(circuit), mitigator, physical)


def generate_ctmp_calibration_circuits(num_qubits):
    """Offline pair-covering X/measure circuits and integer prepared states.

    The deterministic covering design has at most 2+2*ceil(log2(n)) states.
    Every pair sees 00, 01, 10 and 11. Circuits use logical axes q[i]->c[i];
    the caller must compile calibration and target with the same physical layout.
    """
    n = positive_integer(num_qubits, 'num_qubits')
    states = covering_states(n)
    circuits = []
    for state in states:
        circuit = QuantumCircuit(n, n)
        for q in range(n):
            if (state >> q) & 1:
                circuit.x(q)
        circuit.measure(range(n), range(n))
        circuits.append(circuit)
    return circuits, states


def ctmp_from_calibration(qubits, counts_list, prepared_states, num_qubits, *, max_qubits=20,
                          min_conditioned_mass=0.0):
    """Fit a CTMP model from already obtained counts; never submit jobs.

    Prepared states are integers from generate_ctmp_calibration_circuits().
    Counts and prepared states are in classical layout order. Physical labels
    annotate that order, not tensor axes. Spectator conditioning is a model fit,
    not an exact reconstruction guarantee for arbitrary correlated noise.
    """
    n = positive_integer(num_qubits, 'num_qubits')
    physical = validate_qubits(qubits)
    if len(physical) != n:
        raise ValueError('qubits length must match num_qubits')
    counts_list, states = list(counts_list), list(prepared_states)
    if not states or len(counts_list) != len(states):
        raise ValueError('counts_list and prepared_states must be nonempty and have equal length')
    if any(not isinstance(s, Integral) or isinstance(s, bool) or not 0 <= s < 2**n for s in states):
        raise ValueError('prepared_states must be integers in [0, 2**num_qubits)')
    canonical = [measurement_key(state, n) for state in states]
    if len(set(canonical)) != len(canonical):
        raise ValueError('duplicate prepared calibration labels')
    model = CTMPMitigation(None, max_qubits=max_qubits, min_conditioned_mass=min_conditioned_mass)
    model.calibrate(physical, calibration_counts=dict(zip(canonical, counts_list)))
    return model


def ctmp_mitigate(counts, model, *, return_details=False, include_quasi=False):
    """Apply exp(-G) and Euclidean simplex projection using the class core.

    Full distribution storage is exponential. Projection introduces bias;
    include_quasi exposes the unprojected result in optional details.
    """
    if not isinstance(model, CTMPMitigation):
        raise TypeError('model must be a calibrated CTMPMitigation')
    result = model.mitigate(counts, include_quasi=include_quasi)
    return (result.mitigated_counts, result.metadata) if return_details else result.mitigated_counts


def execute_with_ctmp(circuit, executor, *, num_qubits=None, qubits=None, max_qubits=20,
                      return_details=False, include_quasi=False, min_conditioned_mass=0.0):
    """Thin circuit->counts wrapper around offline CTMP construction and fit.

    Requires terminal identity measurements. Reset before final measurement is
    allowed; dynamic control flow and unbound parameters are rejected. The
    executor owns compilation/layout, shots, hardware and all job submission.
    """
    _validate_circuit_executor(circuit, executor)
    n = _resolve_num_qubits(circuit, num_qubits)
    physical = validate_qubits(range(n) if qubits is None else qubits)
    if len(physical) != n:
        raise ValueError('qubits length must match the circuit')
    limit = positive_integer(max_qubits, 'max_qubits')
    if n > limit:
        raise MemoryError('CTMP full-distribution size exceeds max_qubits')
    circuits, labels = generate_ctmp_calibration_circuits(n)
    model = ctmp_from_calibration(physical, [executor(c) for c in circuits], labels, n,
                                  max_qubits=limit, min_conditioned_mass=min_conditioned_mass)
    return ctmp_mitigate(executor(circuit), model, return_details=return_details,
                         include_quasi=include_quasi)


_EXECUTE_WITH = {
    "complete_matrix": execute_with_complete_matrix,
    "bayesian": execute_with_bayesian,
    "mthree": execute_with_mthree,
    "tensored": execute_with_tensored,
    "ctmp": execute_with_ctmp,
    "ibu": execute_with_ibu,
}
