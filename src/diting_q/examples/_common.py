# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Part of diting_q's examples. Shared helpers, not library code.

"""diting_q 示例共享助手(非库代码,仅供 ``examples/*_demo.py`` 引用)。

把各 demo 反复出现的电路 / 后处理 / 模拟器 / 冒烟样板抽到这里,各 demo
只保留"讲各自技术"的骨架、打印与断言。运行方式不变::

    python -m diting_q.examples.<name>_demo

约定(与包内 executor 契约一致):
  * counts 一律取 qiskit little-endian 键;``zz_from_counts`` 只依赖 qubit 0/1
    的测量位,<Z0 Z1> 定义与各模块文档一致。
  * 手搭去极化 + 读错的模拟器统一用 :func:`make_depolarizing_backend`;
    Fake 器件路径见 compare / interface_swap 两个 demo(它们自带转译到器件
    原生基门,经 ``run_counts(..., initial_layout=...)``)。
  * 所有 ``backend.run`` 都走 :func:`run_counts`:固定 ``seed_simulator=0``,
    无经典寄存器时补 ``measure_all()``,保证结果可复现。
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CZGate, HGate, Measure, RXGate, RYGate, RZGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import InstructionProperties, Target
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from diting_q.zne.scaling import fold_gates_at_random

__all__ = [
    "bell_circuit",
    "ghz_circuit",
    "algorithm_circuit",
    "exact_zz",
    "zz_from_counts",
    "run_counts",
    "build_dd_target",
    "fixed_scale_noise",
    "make_depolarizing_backend",
    "estimate_readout_errors",
    "check_api",
]


# ---------------------------------------------------------------------------
# 共享电路
# ---------------------------------------------------------------------------
def bell_circuit() -> QuantumCircuit:
    """2-qubit Bell 电路 (|00>+|11>)/sqrt(2):理想 <Z0 Z1> = +1。"""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def ghz_circuit(n_qubits: int) -> QuantumCircuit:
    """n-qubit GHZ 态 (|0..0>+|1..1>)/sqrt(2):理想下任意 <Zi Zj> = +1。"""
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    for i in range(n_qubits - 1):
        qc.cx(i, i + 1)
    return qc


def algorithm_circuit() -> QuantumCircuit:
    """3-qubit 共享算法电路(H + 3 个非 Clifford 转角 + 2 个 CX)。

    理想 <Z0 Z1> ≈ 0.62;含 4 个非 Clifford 门(CDR 有意义);7 个门够 ZNE 折叠。
    """
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.rz(0.7, 0)
    qc.cx(0, 1)
    qc.ry(0.9, 1)
    qc.rx(0.4, 2)
    qc.cx(1, 2)
    qc.rz(1.1, 0)
    return qc


# ---------------------------------------------------------------------------
# <Z0 Z1> 期望值(精确 / 从 counts)
# ---------------------------------------------------------------------------
def exact_zz(circuit: QuantumCircuit) -> float:
    """精确(无噪声、无采样)计算 <Z0 Z1>。

    statevector 指标为 little-endian:qubit j 是 ``idx`` 的二进制第 j 位。
    电路作用在 |0...0> 上,取幺正阵第一列的幅值分布即可。
    """
    u = Operator(circuit).data
    probs = np.abs(u[:, 0]) ** 2
    value = 0.0
    for idx, p in enumerate(probs):
        b0 = (idx // 1) % 2
        b1 = (idx // 2) % 2
        value += p * (1.0 if b0 == b1 else -1.0)
    return value


def zz_from_counts(counts: dict, shots: int) -> float:
    """从 counts 估计 <Z0 Z1>(只依赖 qubit 0,1 的测量位)。

    key 为 qiskit little-endian:反转后 ``bits[i]`` 对应 qubit i。
    """
    total = 0.0
    for key, cnt in counts.items():
        bits = key[::-1]
        total += cnt * (1.0 if bits[0] == bits[1] else -1.0)
    return total / shots


# ---------------------------------------------------------------------------
# 运行 / 噪声后端
# ---------------------------------------------------------------------------
def run_counts(backend, circuit: QuantumCircuit, shots: int, *, initial_layout=None) -> dict:
    """跑一个电路并取 counts:固定 seed、无测量时补 ``measure_all()``。

    Args:
        backend: 支持 ``run(circuit, shots=..., seed_simulator=0)`` 的后端。
        circuit: 待运行电路(内部会 copy,不被修改)。
        shots: 采样次数。
        initial_layout: 若给则先 ``transpile`` 到该后端(优化级 0、固定
            logical->physical 映射)。Fake 器件路径需要它把电路转到器件原生
            基门;``None`` 则直接运行(手搭 NoiseModel 的模拟器路径,电路
            本就在目标基门上,无需转译)。

    Returns:
        qiskit counts(``dict[str, int]``)。
    """
    c = circuit.copy()
    if c.num_clbits == 0:
        c.measure_all()
    if initial_layout is not None:
        c = transpile(
            c, backend=backend, initial_layout=initial_layout, optimization_level=0
        )
    return backend.run(c, shots=shots, seed_simulator=0).result().get_counts()


def build_dd_target(
    coupling_map,
    *,
    num_qubits: int | None = None,
    dt: float = 16e-9,
    dur_1q: float = 35e-9,
    dur_2q: float = 160e-9,
    dur_measure: float = 1e-6,
    err_1q: float = 1e-4,
    err_2q: float = 3e-2,
    err_measure: float = 1e-2,
    include_measure: bool = True,
) -> Target:
    """自建一个带时长/错误率的 qiskit ``Target``(合成占位,演示用)。

    本 helper 原是 ``diting_q.dd`` 的公共 API;它只是 demo/本地验证用的脚手架(自造
    门时长,仓库其实是用 FakeTianyan 的时长当"天衍占位"),不属包内技术逻辑,
    故移进 examples。真机请传它自己的 ``backend.target``。

    Args:
        coupling_map: 物理耦合边列表,如 ``[[0,1],[1,2]]`` 或已映射的天衍编号链。
        num_qubits: 寄存器宽度;缺省取 coupling 节点数 +1?即 ``max+1`` 由调用方给
            更保险——这里取 coupling_map 出现过的最大编号 +1。
        dt: 时钟周期(调度 delay 的粒度,仓库按 16 ns/cycle 把 delay 转 QCIS)。
        dur_1q/err_1q: 单比特门(rz/rx/ry/h)的时长/错误率。
        dur_2q/err_2q: 两比特门(cz)时长/错误率。
        dur_measure/err_measure: 测量时长/错误率。
        include_measure: 是否把 measure 加进 target(调度到测量需要)。

    Returns:
        qiskit ``Target``(设置 ``dt``,所有时长单位秒)。
    """
    edges = [tuple(sorted(e)) for e in coupling_map]
    nodes = sorted({q for e in edges for q in e})
    n = num_qubits if num_qubits is not None else (max(nodes) + 1 if nodes else 0)
    if n < 1:
        raise ValueError("`coupling_map` 需包含至少一个节点。")
    target = Target(num_qubits=n, dt=dt)

    def add(gate, qargs, dur, err):
        target.add_instruction(
            gate,
            {q: InstructionProperties(duration=dur, error=err) for q in qargs},
        )

    one = [(q,) for q in range(n)]
    for g in (RZGate(0.0), RXGate(0.0), RYGate(0.0), HGate()):
        add(g, one, dur_1q, err_1q)
    two = list(edges) + [(b, a) for a, b in edges]
    add(CZGate(), two, dur_2q, err_2q)
    if include_measure:
        add(Measure(), one, dur_measure, err_measure)
    return target


def fixed_scale_noise(circuit: QuantumCircuit, scale_factor: float) -> QuantumCircuit:
    """固定 ``seed=42`` 的随机局域折叠(ZNE 噪声缩放),保证 demo 可复现。"""
    return fold_gates_at_random(circuit, scale_factor, seed=42)


def make_depolarizing_backend(
    *,
    p1q: float | None = None,
    gates_1q=("h",),
    p2q: float | None = None,
    gates_2q=("cx",),
    readout: tuple[float, float] | None = None,
) -> AerSimulator:
    """构造只含去极化门噪声(可选读错)的 AerSimulator。

    Args:
        p1q / p2q: Aer 的 1/2-qubit 去极化混合系数 lambda，非 PEC 的非恒等
            Pauli 总概率 p；``None`` 表示不加对应层的噪声。
        gates_1q / gates_2q: 受该层噪声作用的门名。注意只列电路真正用到的门
            (曾把 u1/u2/u3、sx 一并列入——它们在该电路里从不出现,是死配置)。
        readout: ``(p0, p1)`` 元组,给**全部**比特加同样的读错(真实 0 测成 1
            的概率 p0、真实 1 测成 0 的概率 p1);``None`` 则不加读错。

    Returns:
        ``AerSimulator(noise_model=...)``。PEC 采样追加的 Pauli 校正门
        (x/y/z) 不在噪声模型里——它们被当作虚拟/完美校正,这正是去极化
        表示背后的假设。
    """
    noise_model = NoiseModel()
    if p1q is not None:
        noise_model.add_all_qubit_quantum_error(
            depolarizing_error(p1q, 1), list(gates_1q)
        )
    if p2q is not None:
        noise_model.add_all_qubit_quantum_error(
            depolarizing_error(p2q, 2), list(gates_2q)
        )
    if readout is not None:
        p0, p1 = readout
        # ReadoutError 行=真实态、列=测得态;真实0: [1-p0, p0];真实1: [p1, 1-p1]。
        noise_model.add_all_qubit_readout_error(
            ReadoutError([[1 - p0, p0], [p1, 1 - p1]])
        )
    return AerSimulator(noise_model=noise_model)


def estimate_readout_errors(counts_0: dict, counts_1: dict, num_qubits: int):
    """由全0/全1 校准 counts 反推每比特 ``p0_i`` / ``p1_i``(仅供打印/讲解)。

    真实器件各比特读错不同,故返回逐比特列表;自建演示里各比特相同。
    """
    tot0 = sum(counts_0.values())
    tot1 = sum(counts_1.values())
    p0: list[float] = []
    p1: list[float] = []
    for i in range(num_qubits):
        ones0 = sum(v for k, v in counts_0.items() if k[::-1][i] == "1")
        ones1 = sum(v for k, v in counts_1.items() if k[::-1][i] == "1")
        p0.append(ones0 / tot0)
        p1.append((tot1 - ones1) / tot1)
    return p0, p1


# ---------------------------------------------------------------------------
# 导入冒烟
# ---------------------------------------------------------------------------
def check_api(module, names) -> None:
    """断言 ``names`` 在 ``module`` 上全部可达并打印一行 OK。

    输出形如::

        diting_q version: 0.1.0
        diting_q.zne API: OK

    供各 demo 的导入自检使用(替代逐 demo 手写的 for-assert)。
    """
    import diting_q

    print("diting_q version:", diting_q.__version__)
    missing = [n for n in names if not hasattr(module, n)]
    assert not missing, f"diting_q 缺少导出: {missing}"
    print(f"{module.__name__} API: OK")
