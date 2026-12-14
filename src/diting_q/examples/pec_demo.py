# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers

"""PEC 端到端演示 + 冒烟自检。

运行方式(工作目录为含 ``diting_q/`` 的仓库根)::

    python -m diting_q.examples.pec_demo

内容:
  1. 导入冒烟:diting_q.pec 各 API 可访问;
  2. 表示自检:全局/局域去极化表示的系数和约等于 1、作用比特数一致;
  3. 端到端:在带(Aer 去极化)**门噪声**的 4-qubit GHZ 电路上,用
     ``execute_with_pec`` 把 <Z0 Z1>(理想 +1)从原始噪声值拉回。

噪声模型精确匹配 PEC 的表示假设,让缓解几乎只受采样噪声限制:
  * 用**全局去极化**表示,``noise_level = p``;
  * Aer 噪声只加在电路自带的 ``h`` / ``cx`` 门上，按门宽度将 p 转为 lambda；
  * PEC 采样追加的 Pauli 校正门(``x/y/z``)**不进噪声模型**(虚拟/完美校正,
    这正是去极化表示背后的假设,否则会多叠一层去极化)。

电路 / 后处理 / 模拟器样板统一取自 :mod:`.examples._common`。
"""

import numpy as np
from qiskit import QuantumCircuit

import diting_q
from diting_q.pec import (
    execute_with_pec,
    represent_operation_with_global_depolarizing_noise,
    represent_operation_with_local_depolarizing_noise,
    represent_operations_in_circuit_with_global_depolarizing_noise,
    aer_parameter_from_depolarizing_probability,
)
from diting_q.examples._common import (
    check_api,
    exact_zz,
    ghz_circuit,
    make_depolarizing_backend,
    run_counts,
    zz_from_counts,
)

NOISE_P = 0.08   # 非恒等 Pauli 总概率；Aer 混合系数需要按门宽度换算
SHOTS = 12_000
PRECISION = 0.05  # PEC 采样精度(决定采样数 ~ (gamma/precision)^2)


# ---------------------------------------------------------------------------
# 1. 表示自检
# ---------------------------------------------------------------------------
def check_representations() -> None:
    single = QuantumCircuit(1)
    single.rz(0.3, 0)  # 任意 1-qubit 门(转角非 Clifford 也无妨)
    two = QuantumCircuit(2)
    two.cx(0, 1)

    for noise_level in (0.01, NOISE_P):
        rep1 = represent_operation_with_global_depolarizing_noise(single, noise_level)
        rep2 = represent_operation_with_global_depolarizing_noise(two, noise_level)
        rep2l = represent_operation_with_local_depolarizing_noise(two, noise_level)

        # 系数和应 ≈ 1;基元作用比特数应与 ideal 一致
        for tag, rep in (("1Q global", rep1), ("2Q global", rep2), ("2Q local", rep2l)):
            assert abs(sum(rep.coeffs) - 1.0) < 1e-4, f"{tag} 系数和不等于 1"
            assert all(o.num_qubits == rep.ideal.num_qubits for o in rep.noisy_operations)
        print(
            f"noise_level={noise_level}: "
            f"1Q global norm={rep1.norm:.4f} terms={len(rep1.coeffs)} | "
            f"2Q global norm={rep2.norm:.4f} terms={len(rep2.coeffs)} | "
            f"2Q local  norm={rep2l.norm:.4f} terms={len(rep2l.coeffs)}"
        )

    # 1Q 局域委托给全局(单独重算,不依赖上面循环的末轮变量)
    rep_loc = represent_operation_with_local_depolarizing_noise(single, NOISE_P)
    rep1g = represent_operation_with_global_depolarizing_noise(single, NOISE_P)
    assert np.isclose(rep_loc.norm, rep1g.norm)
    print("表示自检:系数和≈1、基元比特一致、1Q 局域==全局: OK")


# ---------------------------------------------------------------------------
# 2. 端到端 PEC(带噪声)
# ---------------------------------------------------------------------------
def run_end_to_end() -> None:
    qc = ghz_circuit(4)
    ideal = exact_zz(qc)
    assert abs(ideal - 1.0) < 1e-9
    print(f"理想 <Z0 Z1> = {ideal}")

    reps = represent_operations_in_circuit_with_global_depolarizing_noise(qc, NOISE_P)
    # p 与 Aer lambda 不同；校正门与测量保持理想以匹配表示假设。
    backend = make_depolarizing_backend(
        p1q=aer_parameter_from_depolarizing_probability(NOISE_P, 1), gates_1q=("h",),
        p2q=aer_parameter_from_depolarizing_probability(NOISE_P, 2), gates_2q=("cx",)
    )

    def noisy_executor(circuit: QuantumCircuit) -> float:
        counts = run_counts(backend, circuit, SHOTS)
        return zz_from_counts(counts, SHOTS)

    raw = noisy_executor(qc)
    print(f"未缓解(噪声采样)      <Z0 Z1> = {raw:.4f}")

    # 一次运行同时拿缓解值与 full_output 统计:采样数、精度等信息都在 info 里,
    # 不必再为打印 num_samples 额外 construct 一遍电路。
    mitigated, info = execute_with_pec(
        qc,
        noisy_executor,
        representations=reps,
        precision=PRECISION,
        random_state=0,
        full_output=True,
    )
    print(f"precision={PRECISION} -> num_samples ≈ {info['num_samples']}")
    print(f"PEC 缓解后            <Z0 Z1> = {mitigated:.4f}")

    err_raw = abs(raw - ideal)
    err_mit = abs(mitigated - ideal)
    print(f"|raw - ideal|      = {err_raw:.4f}")
    print(f"|mitigated - ideal|= {err_mit:.4f}")
    # 缓解应显著比原始更接近理想。误差是采样噪声(pec_error);seed 固定使
    # 演示可复现。
    assert err_mit < err_raw / 3, "PEC 应显著改善 <Z0Z1>"

    for key in (
        "num_samples",
        "precision",
        "pec_value",
        "pec_error",
        "unbiased_estimators",
        "measured_expectation_values",
    ):
        assert key in info, f"full_output 缺 {key}"
    print(f"full_output: num_samples={info['num_samples']}, "
          f"pec_error = {info['pec_error']:.4f} (采样噪声估计)")


def main() -> None:
    check_api(
        diting_q.pec,
        (
            "execute_with_pec",
            "construct_circuits",
            "combine_results",
            "OperationRepresentation",
            "NoisyOperation",
            "sample_circuit",
        ),
    )
    check_representations()
    run_end_to_end()
    print("\n全部自检通过")


if __name__ == "__main__":
    main()
