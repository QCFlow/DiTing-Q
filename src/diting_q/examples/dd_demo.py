# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm mirrors repository/DDPT.py & fullstackqem.py `get_dd_circuit`
# (see diting_q/dd/dd.py header): transpile -> ALAP-schedule -> pad XY4 into idle.

"""DD(动态解耦)端到端演示 + 冒烟自检。

运行方式(工作目录为含 ``diting_q/`` 的仓库根)::

    python -m diting_q.examples.dd_demo

内容:
  1. 导入冒烟:diting_q.dd 各 API 可访问;
  2. 变换自检:4-qubit 链上,``pad_dynamical_decoupling`` 把默认 XY4 插入真实
     空闲窗口(rx/ry > 0、delay > 0),且理想幺正不变(去掉 delay 后与原电路
     酉等价——XY4 整体 = -I,差一个全局相位);
  3. 噪声下效果:Fake 器件式 Aer 噪声(去极化门 + 读错)上,DD 与原电路持平——
     说明它不引入显著开销;针对相干/T2 退相干(低频噪声、串扰)的收益是**非
     Markovian** 的,Aer 里看不到,需真机验证(真机 DD/PT 快速脚本在规划;真机
     ZNE+REM 模式见仓库根 ``tianyan_QEM.py``,走 cqlib ``QasmToQcis``)。

注意:DD 是**电路变换**(不改测量结果含义),不是估计器;把它的返回值交给原
executor 跑即可。布局紧凑、无空闲窗口的电路不插脉冲(空转)属正常。
"""

import diting_q
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes.scheduling import (
    ALAPScheduleAnalysis,
    PadDelay,
)
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from diting_q.dd import (
    dynamical_decoupling,
    pad_dynamical_decoupling,
    xy4_sequence,
)
from diting_q.examples._common import (
    build_dd_target,
    check_api,
    ghz_circuit,
    run_counts,
    zz_from_counts,
)

SHOTS = 60_000
#: 本地自建 target(真机应传 backend.target):3 条边的 4-qubit 链。
COUPLING = [[0, 1], [1, 2], [2, 3]]
_NUM_QUBITS = 4


def _without_delays(circuit: QuantumCircuit) -> QuantumCircuit:
    """删掉 delay(恒等)与 barrier,得到'只含真正门的电路'(供酉等价比较)。"""
    out = QuantumCircuit(*circuit.qregs, *circuit.cregs)
    for ci in circuit.data:
        if ci.operation.name in ("delay", "barrier"):
            continue
        out.append(ci.operation, ci.qubits, ci.clbits)
    return out


def _pad_delay_baseline(circuit: QuantumCircuit, target) -> QuantumCircuit:
    """只调度、不插 DD 脉冲(纯 delay 版)——作为酉等价比较的参考。"""
    durations = target.durations()
    pm = PassManager(
        [
            ALAPScheduleAnalysis(target=target),
            PadDelay(durations=durations),
        ]
    )
    return pm.run(circuit)


def check_transform() -> tuple[int, int]:
    """DD 真插入了 XY4,且理想幺正与原电路等价(酉等价比较容忍全局相位)。"""
    target = build_dd_target(COUPLING, num_qubits=_NUM_QUBITS)
    # 4-qubit GHZ:串行 CX 链让非活跃比特有空闲窗(真实器件的典型空闲来源)。
    base = transpile(
        ghz_circuit(_NUM_QUBITS), target=target, optimization_level=1,
        seed_transpiler=3,
    )
    # 不调度的原电路(基门已落在 target 上)
    padded = pad_dynamical_decoupling(base, target=target, dd_sequence=xy4_sequence())
    n_pulse = padded.count_ops().get("rx", 0) + padded.count_ops().get("ry", 0)
    n_delay = padded.count_ops().get("delay", 0)
    assert n_pulse > 0, "DD 应在 4-qubit GHZ 的空闲窗上插入 XY4 脉冲"
    assert n_delay > 0, "调度应保留 delay(空闲时间)"
    print(f"DD 变换:基门电路({sorted(base.count_ops().items())}) -> "
          f"插入 XY4 共 {n_pulse // 4} 组(rx/ry={n_pulse},delay={n_delay})")

    # 酉等价:去掉 delay 后,DD 电路(脉冲整体=全局相位)应等价于原基门电路。
    ref = _pad_delay_baseline(base, target=target)  # 纯 delay 版(参考)
    u_dd = Operator(_without_delays(padded))
    u_ref = Operator(_without_delays(ref))
    u_base = Operator(base)
    assert u_dd.equiv(u_base), "去掉 delay 后 DD 电路应等价原电路"
    assert u_ref.equiv(u_base), "纯 delay 参考应等价原电路"
    print(f"理想幺正:去掉 delay 后 DD / 纯delay 参考 均与原电路酉等价(全局相位): OK")
    return n_pulse // 4, n_delay


def run_noisy_effect() -> None:
    """Aer 随机噪声(Markov)下 DD 与原电路持平——不引入显著开销,收益在真机。"""
    target = build_dd_target(COUPLING, num_qubits=_NUM_QUBITS)
    qc = ghz_circuit(_NUM_QUBITS)
    base = transpile(qc, target=target, optimization_level=1, seed_transpiler=3)
    dd_c = pad_dynamical_decoupling(base, target=target, dd_sequence=xy4_sequence())

    # 自建 Aer 噪声:与 target 同时含脉冲门(rz/rx/ry/h)与 2Q cz 的去极化 + 读错。
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(
        depolarizing_error(2e-4, 1), ["rz", "rx", "ry", "h"]
    )
    nm.add_all_qubit_quantum_error(depolarizing_error(3e-3, 2), ["cz"])
    nm.add_all_qubit_readout_error(ReadoutError([[0.985, 0.015], [0.015, 0.985]]))
    backend = AerSimulator(noise_model=nm)

    def val(circ: QuantumCircuit) -> float:
        return zz_from_counts(run_counts(backend, circ, SHOTS), SHOTS)

    # 理想 <Z0 Z1> = +1(GHZ 任意两比特奇偶)
    raw = val(base)
    dd_val = val(dd_c)
    ideal = 1.0
    print(f"理想 <Z0 Z1> = {ideal:.3f}")
    print(f"原电路(含门噪声) <Z0 Z1> = {raw:.4f}  |err| = {abs(raw - ideal):.4f}")
    print(f"DD(填 XY4)    <Z0 Z1> = {dd_val:.4f}  |err| = {abs(dd_val - ideal):.4f}")
    # Aer 的噪声是 Markov/随机的:DD 不带来可观测收益,但也不引入显著开销。
    assert abs(dd_val - raw) < 0.03, "DD 在 Markov 噪声下应与原电路基本持平"
    print("持平自检:Markov(Aer)噪声下 DD ≈ 原电路(收益需相干/低频噪声,真机才见)")


def main() -> None:
    check_api(
        diting_q.dd,
        (
            "dynamical_decoupling",
            "pad_dynamical_decoupling",
            "xy4_sequence",
        ),
    )
    check_transform()
    run_noisy_effect()
    print("\n全部自检通过")


if __name__ == "__main__":
    main()
