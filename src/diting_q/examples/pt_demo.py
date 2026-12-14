# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm follows Mitiq's `mitiq/pt` (GPL-3.0, Unitary Foundation), rewritten
# Qiskit-native: no mitiq / no cirq dependency (see diting_q/pt/twirling.py).

"""PT(Pauli 旋转)端到端演示 + 冒烟自检。

运行方式(工作目录为含 ``diting_q/`` 的仓库根)::

    python -m diting_q.examples.pt_demo

内容:
  1. 导入冒烟:diting_q.pt 各 API 可访问;
  2. 理想不变自检:每个随机 twirl 变体的精确幺正与原电路相同(<Z0 Z1> 不变);
  3. 端到端:**相干**门噪声下的抑制——给 CX 的 control 比特挂一个确定性小过旋
     ``RX(θ)``(相干串扰/过旋占位,每次 CX 都朝同一方向错),``execute_with_pt``
     用随机 Pauli 帧把它随机化,统计平均后期望明显更接近理想。读出/1Q 去极化
     (随机噪声)PT 不处理,故缓解值停在"无相干项"的随机噪声底,而不是 0;
  4. 随机化对**随机(去极化)噪声**基本无效(留给 FAKE demo 展示,见
     ``compare_mitigations_demo``),此处不重复。

电路 / 后端 / 后处理样板统一取自 :mod:`.examples._common`。
"""

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    coherent_unitary_error,
    depolarizing_error,
)

import diting_q
from diting_q.examples._common import (
    algorithm_circuit,
    check_api,
    exact_zz,
    run_counts,
    zz_from_counts,
)
from diting_q.pt import execute_with_pt, generate_pauli_twirl_variants

SHOTS = 80_000
#: CX control 比特上确定性的相干过旋角(rad):每次都朝同一方向错 → 系统偏差。
THETA = 0.24
P_RO = 0.012  # 每比特读错(小:让相干项是主导误差)
P_1Q = 0.002  # 1Q 门上的去极化(随机噪声,PT 不处理)
PT_NUM = 10


def _coherent_ctl_overrotation(theta: float) -> Operator:
    """CX 每次执行时,control 比特附带一个确定性的小 ``RX(θ)`` 过旋。

    用作附在 ``cx`` 上的相干误差 ``U_err = RX(θ)⊗I``(列=真/行=测),等价于
    "CX 的 control 过旋/串扰":每次 2Q 门触发都多转同一个固定角度。真实器件里
    这类**确定性、同向**的错误正是 twirling 的目标 —— 去极化噪声是随机的,
    单次平均消除不了,而相干偏差方向固定,随机帧平均后互相抵消。
    """
    u = QuantumCircuit(2)
    u.rx(theta, 0)
    return Operator(u)


def _make_backend() -> AerSimulator:
    """相干 CX 过旋 + 弱 1Q 去极化 + 读错(Aer)。"""
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(
        coherent_unitary_error(_coherent_ctl_overrotation(THETA)), ["cx"]
    )
    nm.add_all_qubit_quantum_error(
        depolarizing_error(P_1Q, 1), ["h", "rz", "ry", "rx"]
    )
    nm.add_all_qubit_readout_error(ReadoutError([[1 - P_RO, P_RO], [P_RO, 1 - P_RO]]))
    return AerSimulator(noise_model=nm)


def _floor_backend() -> AerSimulator:
    """去掉相干项(只剩随机 1Q 去极化 + 读错)——PT 能恢复到的'随机噪声底'。"""
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(
        depolarizing_error(P_1Q, 1), ["h", "rz", "ry", "rx"]
    )
    nm.add_all_qubit_readout_error(ReadoutError([[1 - P_RO, P_RO], [P_RO, 1 - P_RO]]))
    return AerSimulator(noise_model=nm)


def check_ideal_invariance() -> None:
    qc = algorithm_circuit()
    ideal = exact_zz(qc)
    for _ in range(5):
        variant = generate_pauli_twirl_variants(qc, num_circuits=1, random_state=0)[0]
        assert abs(exact_zz(variant) - ideal) < 1e-9, "twirl 变体理想幺正应不变"
    print(f"理想不变自检:5 个随机 twirl 变体 <Z0 Z1> 均 = {ideal:.6f}: OK")


def run_end_to_end() -> None:
    qc = algorithm_circuit()
    ideal = exact_zz(qc)
    backend = _make_backend()

    def executor(circuit: QuantumCircuit) -> float:
        return zz_from_counts(run_counts(backend, circuit, SHOTS), SHOTS)

    raw = executor(qc)
    print(f"理想 <Z0 Z1>          = {ideal:.4f}")
    print(f"[相干CX过旋] 未缓解     <Z0 Z1> = {raw:.4f}")

    print("PT 平均(随机 Pauli 帧,固定 seed):")
    results = {}
    for n in (5, 10, 20):
        v = execute_with_pt(qc, executor, num_circuits=n, random_state=11)
        results[n] = v
        print(f"  PT(num_circuits={n:2}) <Z0 Z1> = {v:.4f}   "
              f"|err| = {abs(v - ideal):.4f}")

    floor_val = zz_from_counts(
        run_counts(_floor_backend(), qc, SHOTS), SHOTS
    )
    print(f"无相干项噪声底(只读错+1Q去极化) <Z0 Z1> = {floor_val:.4f}  "
          f"|err| = {abs(floor_val - ideal):.4f}")

    err_raw = abs(raw - ideal)
    best = min((abs(results[n] - ideal), n) for n in results)
    err_pt, n_best = best
    assert err_pt < err_raw / 2, f"PT 应显著降低相干偏差 (raw={err_raw:.4f}, pt={err_pt:.4f})"
    assert n_best >= PT_NUM - 5  # 用足够的变体数
    print(f"|raw-ideal| = {err_raw:.4f}  ->  |PT(n={n_best})-ideal| = {err_pt:.4f}"
          f"(降了 {100 * (1 - err_pt / err_raw):.0f}%)")


def main() -> None:
    check_api(
        diting_q.pt,
        (
            "construct_circuits",
            "combine_results",
            "execute_with_pt",
            "generate_pauli_twirl_variants",
            "TWIRLABLE_2Q_GATES",
        ),
    )
    check_ideal_invariance()
    run_end_to_end()
    print("\n全部自检通过")


if __name__ == "__main__":
    main()
