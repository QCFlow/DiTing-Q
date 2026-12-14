# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers

"""快速更换后端/接口的演示:同一套缓解代码,只换 executor。

运行方式(工作目录为含 ``diting_q/`` 的仓库根)::

    python -m diting_q.examples.interface_swap_demo

diting_q 全部方法只接受 **executor**(``QuantumCircuit -> float`` / counts),内部从不
自己建模拟器或连真机——所以"换后端"= 换 executor 这一个函数,包代码零改动。

本文件在**同一个算法电路**上,用两种完全不同的接口跑同一条缓解流水线
(raw → REM → CDR+REM),证明接口可即插即拔:

  1. ``AerSimulator.from_backend(FakeManilaV2())`` —— 模拟器(上一文件用的);
  2. ``SamplerV2(mode=FakeManilaV2())`` —— **IBM Runtime 原语接口**(Primitives)。
     把 ``mode`` 换成真实设备(见 :func:`counts_from_sampler` 的 docstring)即可接真机。

两个接口由两个适配器工厂(``counts_from_backend_run`` / ``counts_from_sampler``)
包装成统一的 counts executor:唯一区别是"怎么把电路送出去、怎么取回 counts"。
executor 之内负责 ①转译到目标、②提交运行、③取 counts;executor 之外(校准、
REM、CDR、回归)全部原样复用。

电路与精确期望取自 :mod:`.examples._common`。
"""

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from diting_q.rem import (
    generate_calibration_circuits,
    inverse_confusion_matrix_from_calibration,
    mitigate_executor,
)
from diting_q.cdr import execute_with_cdr
from diting_q.examples._common import (
    algorithm_circuit,
    exact_zz,
    run_counts,
    zz_from_counts,
)

NUM_QUBITS = 3
LAYOUT = list(range(NUM_QUBITS))  # 固定 logical i -> physical i(FakeManila 线性链上两 CX 相邻)
PAULI = "IZZ"
SHOTS = 8_000


# ---------------------------------------------------------------------------
# 适配器模板:interface -> counts executor。换接口只需换这一个工厂。
# ---------------------------------------------------------------------------
def counts_from_backend_run(backend, *, initial_layout=None):
    """接口 A/B:任何带 ``.run`` 的后端 → counts executor。

    直接委托 :func:`_common.run_counts`(统一"无测量补 measure_all / 固定 seed /
    给 layout 时转译到该后端原生基门"的样板,见 :mod:`.examples._common`),本
    工厂只负责"选后端 + 选逻辑→物理映射"。取 counts 的键是单经典寄存器、
    little-endian —— 与 diting_q 约定一致。

    Args:
        backend: 支持 ``run(circuit, shots=..., seed_simulator=0)`` 的后端。
        initial_layout: 逻辑→物理映射;Fake/Aer 器件路径需它把电路转到器件
            原生基门(真机可用 ``backend`` 自带 coupling 作转译目标)。
    """
    def counts_executor(circuit: QuantumCircuit) -> dict:
        return run_counts(backend, circuit, SHOTS, initial_layout=initial_layout)
    return counts_executor


def counts_from_sampler(sampler):
    """接口 C:IBM Runtime SamplerV2 原语(``sampler.run([(circ,None,shots)])``)。

    离线演示挂 ``FakeManilaV2()``;接真机只需把 ``mode`` 换成真实设备::

        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        service = QiskitRuntimeService()
        sampler = SamplerV2(mode=service.backend("ibm_brisbane"))
        counts_executor = counts_from_sampler(sampler)

    counts 从 ``pub_result.data.<creg>.get_counts()`` 取回。
    """
    def counts_executor(circuit: QuantumCircuit) -> dict:
        c = circuit.copy()
        if c.num_clbits == 0:
            c.measure_all()
        tc = transpile(c, backend=sampler.backend(), optimization_level=0)
        data = sampler.run([(tc, None, SHOTS)]).result()[0].data
        # 不同电路测量寄存器名不同(measure_all -> 'meas';校准电路自带 -> 'c'),
        # 按电路实际唯一的 creg 名取回 counts,避免写死 'meas'。
        reg_name = tc.cregs[0].name
        return getattr(data, reg_name).get_counts()
    return counts_executor


def run_pipeline(label: str, qc: QuantumCircuit, counts_executor) -> dict:
    """在给定 counts executor(即给定接口/后端)上跑:raw / REM / CDR+REM。"""
    ideal = exact_zz(qc)
    cal = [counts_executor(c) for c in generate_calibration_circuits(NUM_QUBITS)]
    inv_cm = inverse_confusion_matrix_from_calibration(*cal, NUM_QUBITS)

    rem_exec = mitigate_executor(
        counts_executor, inverse_confusion_matrix=inv_cm,
        pauli=PAULI, num_qubits=NUM_QUBITS,
    )
    raw = zz_from_counts(counts_executor(qc), SHOTS)
    rem = rem_exec(qc)
    cdr_rem = execute_with_cdr(
        qc, rem_exec, simulator=exact_zz,
        num_training_circuits=12, fraction_non_clifford=0.5, random_state=1,
    )
    errs = {"raw": abs(raw - ideal), "rem": abs(rem - ideal),
            "cdr+rem": abs(cdr_rem - ideal)}
    print(f"[{label}] 理想 <Z0 Z1> = {ideal:.4f}")
    print(f"   raw     = {raw:.4f}   err {errs['raw']:.4f}")
    print(f"   REM     = {rem:.4f}   err {errs['rem']:.4f}")
    print(f"   CDR+REM = {cdr_rem:.4f}   err {errs['cdr+rem']:.4f}")
    # 每个接口内部都应:缓解优于原始、叠加进一步逼近理想。
    assert errs["rem"] < errs["raw"] / 2, f"{label}: REM 应显著优于 raw"
    assert errs["cdr+rem"] < errs["raw"] / 3, f"{label}: CDR+REM 应显著优于 raw"
    return errs


if __name__ == "__main__":
    qc = algorithm_circuit()

    # 接口 1:模拟器(Fake 器件噪声经 AerSimulator.from_backend)
    sim = AerSimulator.from_backend(FakeManilaV2())
    run_pipeline("AerSimulator.from_backend(FakeManilaV2)",
                 qc, counts_from_backend_run(sim, initial_layout=LAYOUT))

    # 接口 2:IBM Runtime SamplerV2 原语(离线挂在同一个 Fake 后端上)
    sampler = SamplerV2(mode=FakeManilaV2())
    run_pipeline("SamplerV2(mode=FakeManilaV2)",
                 qc, counts_from_sampler(sampler))

    print("\n两条接口都能直接跑同一条流水线;换后端只改了 executor 工厂,")
    print("diting_q 的校准/REM/CDR 代码一个字符都没动")
