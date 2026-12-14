# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers

"""同一个算法电路上的多技术对比 + 叠加演示(Fake 系列含噪后端)。

运行方式(工作目录为含 ``diting_q/`` 的仓库根)::

    python -m diting_q.examples.compare_mitigations_demo

和 zne/pec/rem/cdr_demo 不同(它们在**手搭、恰好匹配每种方法假设**的噪声模型上
各自单独展示),本文件固定一个算法电路,在 **Qiskit Fake 系列的真实器件校准噪声**
上把四套误差缓解都跑一遍并演示叠加——看到的是**更接近真机、也更"不理想"**的
图景:没有哪种噪声是纯去极化/均匀的,方法的表现取决于它多依赖显式噪声模型。

为什么这样取模拟器:qiskit-ibm-runtime 0.45 的 ``Fake…V2().run()`` 面向 Estimator/
Sampler 原语、已不可靠(报 No counts),故用官方本地路径
``AerSimulator.from_backend(FakeManilaV2())``——噪声直接取自 Fake 器件校准,仍是
"Fake 系列含噪模拟器"。电路先 ``transpile``(优化级 0、固定 initial_layout,保证
校准与数据用同一逻辑→物理映射)再运行,噪声作用在器件原生基门上。

**读表要点（校准快照噪声模拟，不是真机实验）：**
  * 读出误差在该器件上占比很大,且读出信道是各比特独立的局域混淆 —— 与 REM 的
    校准模型吻合,故 **REM 单独就能把大部分误差拿掉**;
  * CDR 依赖训练覆盖；PEC-model 的去极化表示是近似，无法用一次结果验证模型。
  * **ZNE** 单用改善有限:电路很短、折叠粒度粗,且真机门噪声非去极化(T1 退相干
    使 <Z> 外推非线性),Richardson 外推易欠/过冲;
  * **叠加**:把 REM(读出,内层)垫到 ZNE 下(``REM→ZNE``)比单独 ZNE 好;
    REM→CDR 与单独 CDR 持平(CDR 已把两种噪声一起学会);
    PEC-model 与 REM 的组合可能退化；不能仅由该结果认定 PEC 已消掉读出偏差。
  * **DD / PT**(电路级抑制类,本包新增)在本例与 raw 持平:DD 把空闲窗换成 XY4
    (Fake 的 Aer 噪声是随机 Markov 的,看不到针对相干/T2 的收益);PT 把确定性
    误差随机化,对已是随机的噪声无增益。叠 REM 后两者都回到 REM 水平。
    可另用相干噪声或低频谱噪声做对照；真机收益仍需实测。
"""

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

import diting_q
from diting_q.cdr import execute_with_cdr
from diting_q.dd.dd import pad_dynamical_decoupling
from diting_q.pec import (
    execute_with_pec,
    represent_operations_in_circuit_with_global_depolarizing_noise,
)
from diting_q.pt import execute_with_pt
from diting_q.rem import (
    generate_calibration_circuits,
    inverse_confusion_matrix_from_calibration,
    mitigate_executor,
)
from diting_q.zne import execute_with_zne
from diting_q.examples._common import (
    algorithm_circuit,
    estimate_readout_errors,
    exact_zz,
    fixed_scale_noise,
    run_counts,
    zz_from_counts,
)

FAKE_NAME = "FakeManilaV2"   # 5-qubit Fake 后端(器件校准噪声)
NUM_QUBITS = 3
LAYOUT = list(range(NUM_QUBITS))  # 固定 logical i -> physical i(两 CX 都在耦合上)
PAULI = "IZZ"               # 大端:Z 作用在 q1、q0(<Z0 Z1>),q2 只看 I
SHOTS = 12_000
PEC_P = 0.02                # PEC 去极化表示的假设噪声(近似该器件净门噪声幅度)
PEC_PRECISION = 0.06
CDR_TRAINING = 24
CDR_FRAC = 0.5
NON_CLIFF_GATES = 4
PT_NUM = 10                 # PT 随机 twirl 平均的变体数
# DD/PT 会往电路里插入器件原生基门之外的脉冲(rx/ry 等)。Fake 的 Aer 模拟器若
# 只认原生基门会直接报 unknown instruction,故另开一个"同一器件噪声模型 + 通用
# 基门"的模拟器来跑这些调度/旋转后的物理电路(噪声仍取自 Fake 器件校准)。
_UBASIS = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "rx", "ry", "rz",
           "sx", "cx", "cz", "delay", "measure", "reset"]


def _build_fake_sim():
    """用 Fake 器件校准噪声构造含噪模拟器(runtime 0.45 的 Fake V2 需走 from_backend)。"""
    fake = FakeManilaV2()
    sim = AerSimulator.from_backend(fake)
    return sim, fake


def main() -> None:
    print("diting_q version:", diting_q.__version__)
    qc = algorithm_circuit()
    ideal = exact_zz(qc)

    sim, fake = _build_fake_sim()
    print(f"含噪模拟器: {FAKE_NAME} ({fake.num_qubits}-qubit 器件校准噪声)"
          f" via AerSimulator.from_backend")
    print(f"共享算法电路: {NUM_QUBITS}-qubit, {len(qc.data)} 门,"
          f"非 Clifford 转角 {NON_CLIFF_GATES} 个;理想 <Z0 Z1> = {ideal:.4f}")

    def counts_exec(circuit: QuantumCircuit) -> dict:
        # Fake 器件路径:固定 initial_layout 转译到原生基门后再跑。
        return run_counts(sim, circuit, SHOTS, initial_layout=LAYOUT)

    def noisy_float(circuit: QuantumCircuit) -> float:
        return zz_from_counts(counts_exec(circuit), SHOTS)

    # 读出校准(在含噪后端上跑全0/全1)
    cal_counts = [counts_exec(c) for c in generate_calibration_circuits(NUM_QUBITS)]
    inv_cm = inverse_confusion_matrix_from_calibration(*cal_counts, NUM_QUBITS)
    p0, p1 = estimate_readout_errors(*cal_counts, NUM_QUBITS)
    print(f"[校准] 每比特读错 p0_i ≈ {np.round(p0, 4).tolist()},"
          f"p1_i ≈ {np.round(p1, 4).tolist()}")

    # REM 适配器:counts executor -> 缓解后 float executor(可垫在任何方法下面)
    rem_exec = mitigate_executor(
        counts_exec, inverse_confusion_matrix=inv_cm, pauli=PAULI,
        num_qubits=NUM_QUBITS,
    )

    # ------------------------------------------------------------------
    # 逐方法跑(单一 / 叠加)
    # ------------------------------------------------------------------
    rows: list[tuple[str, float, str]] = []

    def add(label, value, note=""):
        rows.append((label, value, note))

    raw = noisy_float(qc)
    add("raw", raw, "(未缓解)")

    add("REM", rem_exec(qc), "只读错")

    sfs = [1.0, 2.0, 3.0]
    add("ZNE", execute_with_zne(qc, noisy_float, scale_noise=fixed_scale_noise,
                                scale_factors=sfs), "只门噪声")
    add("ZNE+REM", execute_with_zne(qc, rem_exec, scale_noise=fixed_scale_noise,
                                    scale_factors=sfs), "REM内层+ZNE外层")

    reps = represent_operations_in_circuit_with_global_depolarizing_noise(qc, PEC_P)
    pec, pec_info = execute_with_pec(
        qc, noisy_float, representations=reps, precision=PEC_PRECISION,
        force_run_all=False, random_state=3, full_output=True,
    )
    add("PEC-model", pec, "复用采样结果，未估计相关标准误")
    pec_rem, pec_rem_info = execute_with_pec(
        qc, rem_exec, representations=reps, precision=PEC_PRECISION,
        force_run_all=False, random_state=3, full_output=True,
    )
    add("REM+PEC-model", pec_rem, "近似模型；复用采样结果，未估计相关标准误")

    cdr = execute_with_cdr(qc, noisy_float, simulator=exact_zz,
                           num_training_circuits=CDR_TRAINING,
                           fraction_non_clifford=CDR_FRAC, random_state=1)
    add("CDR", cdr, "经验回归,免噪声模型")
    cdr_rem = execute_with_cdr(qc, rem_exec, simulator=exact_zz,
                               num_training_circuits=CDR_TRAINING,
                               fraction_non_clifford=CDR_FRAC, random_state=1)
    add("CDR+REM", cdr_rem, "与 CDR 持平")

    # ------------------------------------------------------------------
    # 电路级抑制:PT(随机 Pauli 帧)与 DD(物理空闲窗口填 XY4)
    # ------------------------------------------------------------------
    # PT 作用在逻辑电路上(twirl 每个 CX),变体经 counts_exec 转译/运行并求平均。
    # Fake 器件的 2Q 噪声已是随机(Markov)的,PT 把相干误差随机化的优势体现不
    # 出来 → 与 raw 持平(真机/相干噪声才显著;见 pt_demo)。
    add("PT", execute_with_pt(qc, noisy_float, num_circuits=PT_NUM, random_state=1),
        "CX 随机 Pauli 帧平均")
    add("PT+REM", execute_with_pt(qc, rem_exec, num_circuits=PT_NUM, random_state=1),
        "帧平均外层 + REM 读出内层")

    # DD 需要"物理布局 + 已调度"的电路,而这类电路含器件外基门(rx/ry/delay),
    # 原生基门的 Aer 模拟器跑不了 → 用同一噪声模型、通用基门的模拟器跑。
    sim_uni = AerSimulator(
        noise_model=NoiseModel.from_backend(fake), basis_gates=_UBASIS
    )
    # 先把逻辑电路转译到物理布局(固定 initial_layout),再 ALAP+填 XY4
    dd_c = pad_dynamical_decoupling(
        transpile(qc, backend=fake, initial_layout=LAYOUT, optimization_level=0),
        target=fake,
    )
    dd_pulses = dd_c.count_ops().get("rx", 0) + dd_c.count_ops().get("ry", 0)
    dd_idle = dd_c.count_ops().get("delay", 0)

    def _run_dd_physical(circ: QuantumCircuit, shots: int, rem: bool = False) -> float:
        """对调度后的 DD 电路补测 3 个物理比特(layout 内),跑并取 <Z0 Z1>。"""
        c = circ.copy()
        if c.num_clbits == 0:
            c.add_register(ClassicalRegister(NUM_QUBITS, "meas"))
            c.measure(LAYOUT, range(NUM_QUBITS))
        cnt = sim_uni.run(c, shots=shots, seed_simulator=0).result().get_counts()
        if rem:
            from diting_q.rem import mitigate_measurements

            cnt = mitigate_measurements(
                cnt, inv_cm, num_qubits=NUM_QUBITS
            )  # 返回缓解后 counts(不重采样)
        return zz_from_counts(cnt, shots)

    dd_val = _run_dd_physical(dd_c, SHOTS)
    dd_rem_val = _run_dd_physical(dd_c, SHOTS, rem=True)
    add("DD", dd_val, f"空闲窗填 XY4×{dd_pulses // 4}(delay×{dd_idle});"
                      " 对随机噪声≈持平,针对相干/T2 退相干")
    add("DD+REM", dd_rem_val, "DD 物理电路上叠 REM 读出纠正")

    # ------------------------------------------------------------------
    # 汇总表
    # ------------------------------------------------------------------
    print("\n========== 同一线路,不同误差缓解 & 叠加(Fake 含噪后端) ==========")
    print(f"{'方法':<9}{'<Z0 Z1>':>10}{'|err|':>10}   备注")
    errs: dict[str, float] = {}
    for label, value, note in rows:
        errs[label] = abs(value - ideal)
        print(f"{label:<9}{value:>10.4f}{errs[label]:>10.4f}   {note}")

    # ------------------------------------------------------------------
    # 结论式断言(依据上面实测值,给足裕量)
    # ------------------------------------------------------------------
    # 1) 每种技术(含组合)都优于未缓解;
    for name in ("REM", "ZNE", "ZNE+REM", "PEC-model", "REM+PEC-model", "CDR", "CDR+REM"):
        assert errs[name] < errs["raw"], f"{name} 应优于未缓解"
    # 2) 读错在这台器件上是大头:REM 单独应把误差压到 1/3 以下;
    assert errs["REM"] < errs["raw"] / 3
    # 3) 叠加 REM 应让"只靠门噪声外推"的 ZNE 明显更好;
    assert errs["ZNE+REM"] < errs["ZNE"]
    assert errs["ZNE+REM"] < errs["raw"] / 3
    # 4) CDR 数据回归在本例应接近理想(到 shot 噪声量级);
    for name in ("CDR", "CDR+REM"):
        assert errs[name] < 0.02
    # 5) PEC 单用在净噪声幅度近似匹配时接近理想,但 +REM 会过校正(本例明确更差);
    assert errs["PEC-model"] < errs["raw"] / 2
    assert errs["REM+PEC-model"] < errs["raw"]

    # --- DD / PT(电路级抑制)---
    # 6) DD 真的插入了 XY4(delay 也进了调度):只验证"变换生效"与"不比 raw 显著差"
    #    (Fake 噪声是随机/Markov 的,DD 的相干/T2 收益不体现;真机才显著);
    assert dd_pulses > 0, "DD 应在真实器件调度上插入脉冲"
    assert dd_idle > 0, "DD 调度应保留 delay(空闲时间)"
    assert errs["DD"] <= errs["raw"] + 0.01, "DD 不应显著劣于未缓解"
    # 7) PT:把相干误差随机化,对已是随机的 Fake 噪声 ≈ raw;叠 REM 应贴近 REM 单独;
    assert errs["PT"] <= errs["raw"] + 0.005
    assert errs["PT+REM"] <= errs["REM"] + 0.01
    assert errs["DD+REM"] <= errs["REM"] + 0.01

    print("\n全部自检通过")
    print('\n上述数字仅针对这一线路的 Pauli 期望和固定 Fake 快照噪声。'
          '\nPEC-model 为近似；组合退化不直接证明重复消偏。'
          '\nDD/PT 的收益需要相应噪声与时长对照，不能外推为真机结论。')


if __name__ == "__main__":
    main()
