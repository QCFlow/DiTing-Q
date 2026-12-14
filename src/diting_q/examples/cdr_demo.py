# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers

"""CDR 端到端演示 + 冒烟自检。

运行方式(工作目录为含 ``diting_q/`` 的仓库根)::

    python -m diting_q.examples.cdr_demo

内容:
  1. 导入冒烟:diting_q.cdr 各 API 可访问;
  2. Clifford 判定自检:纯 Clifford 电路 / 含非 Clifford 转角电路;
  3. 端到端:带(Aer 去极化)门噪声的 3-qubit 电路,``execute_with_cdr`` 把
     <Z0 Z1>(理想 ≈ 0.62)从原始噪声值拉回;
  4. Clifford 目标无独立训练数据时明确报错，不借用目标理想值。

电路 / 后端 / 后处理样板统一取自 :mod:`.examples._common`。
"""

import numpy as np
from qiskit import QuantumCircuit

import diting_q
from diting_q.cdr import execute_with_cdr, generate_training_circuits
from diting_q.cdr.clifford_utils import count_non_cliffords, is_clifford
from diting_q.examples._common import (
    algorithm_circuit,
    bell_circuit,
    check_api,
    exact_zz,
    fixed_scale_noise,
    make_depolarizing_backend,
    run_counts,
    zz_from_counts,
)

SHOTS = 60_000
P1Q, P2Q = 0.01, 0.03  # 1/2-qubit 门上的去极化概率


# ---------------------------------------------------------------------------
# 1. Clifford 判定自检
# ---------------------------------------------------------------------------
def check_clifford_detection() -> None:
    cliff = QuantumCircuit(2)
    cliff.h(0)
    cliff.cx(0, 1)
    cliff.s(1)
    assert is_clifford(cliff) and count_non_cliffords(cliff) == 0

    noncliff = QuantumCircuit(1)
    noncliff.ry(1.2, 0)  # 非 Clifford 转角
    assert not is_clifford(noncliff) and count_non_cliffords(noncliff) == 1

    # RZ(pi/2) 这类转角是 Clifford
    ok = QuantumCircuit(1)
    ok.rz(np.pi / 2, 0)
    assert is_clifford(ok)
    print("Clifford 判定: 纯 Clifford / 非 Clifford 转角 / RZ(pi/2): OK")


# ---------------------------------------------------------------------------
# 2 & 3. 端到端 CDR(带噪声)
# ---------------------------------------------------------------------------
def run_end_to_end() -> None:
    qc = algorithm_circuit()
    # 1Q 门噪声加在电路真正用到的门(h/rz/ry/rx)上;2Q 门只有 cx。
    backend = make_depolarizing_backend(
        p1q=P1Q, gates_1q=("h", "rz", "ry", "rx"), p2q=P2Q, gates_2q=("cx",)
    )

    print(f"非 Clifford 门数: {count_non_cliffords(qc)};电路本身非 Clifford:"
          f" {not is_clifford(qc)}")

    def noisy_executor(circuit: QuantumCircuit) -> float:
        counts = run_counts(backend, circuit, SHOTS)
        return zz_from_counts(counts, SHOTS)

    ideal = exact_zz(qc)
    raw = noisy_executor(qc)
    print(f"理想 <Z0 Z1>     = {ideal:.4f}")
    print(f"未缓解(噪声采样) <Z0 Z1> = {raw:.4f}")

    # 训练电路的非 Clifford 计数 ≈ round(fraction * 原计数)
    frac = 0.5
    trains = generate_training_circuits(
        qc, num_training_circuits=5, fraction_non_clifford=frac, random_state=0
    )
    counts_train = [count_non_cliffords(t) for t in trains]
    assert all(c == round(frac * count_non_cliffords(qc)) for c in counts_train), \
        "训练电路的非 Clifford 门数不符 fraction 语义"
    print(f"训练电路每条约保留非 Clifford 门数: {counts_train} "
          f"(期望 {round(frac * count_non_cliffords(qc))})")

    mitigated = execute_with_cdr(
        qc,
        noisy_executor,
        simulator=exact_zz,
        num_training_circuits=20,
        fraction_non_clifford=frac,
        random_state=0,
    )
    print(f"CDR 缓解后 <Z0 Z1> = {mitigated:.4f}")

    err_raw = abs(raw - ideal)
    err_mit = abs(mitigated - ideal)
    print(f"|raw - ideal|      = {err_raw:.4f}")
    print(f"|mitigated - ideal|= {err_mit:.4f}")
    assert err_mit < err_raw / 3, "CDR 应显著改善 <Z0Z1>"

    # vnCDR: 给多个 scale_factor 也能跑(同一套多元回归)。缩放固定 seed 使可复现。
    vn = execute_with_cdr(
        qc,
        noisy_executor,
        simulator=exact_zz,
        num_training_circuits=10,
        fraction_non_clifford=frac,
        scale_factors=(1.0, 2.0, 3.0),
        scale_noise=fixed_scale_noise,
        random_state=0,
    )
    print(f"vnCDR(scale_factors=1,2,3) <Z0 Z1> = {vn:.4f}")
    assert abs(vn - ideal) < err_raw, "vnCDR 也应改善"


def run_clifford_short_circuit() -> None:
    """Clifford 目标须提供独立训练线路。"""
    qc = bell_circuit()

    calls = {"exec": 0}

    def noisy_executor(circuit: QuantumCircuit) -> float:
        calls["exec"] += 1
        return 0.0  # 不应被调用

    try:
        execute_with_cdr(qc, noisy_executor, simulator=exact_zz, random_state=0)
    except ValueError as exc:
        assert 'independent training' in str(exc)
    else:
        raise AssertionError('Clifford target needs independent training data')
    assert calls['exec'] == 0
    print('Clifford 目标未借用理想参考: OK')


def main() -> None:
    check_api(
        diting_q.cdr,
        (
            "construct_circuits",
            "combine_results",
            "execute_with_cdr",
            "generate_training_circuits",
            "linear_fit_function",
            "linear_fit_function_no_intercept",
        ),
    )
    check_clifford_detection()
    run_end_to_end()
    run_clifford_short_circuit()
    print("\n全部自检通过")


if __name__ == "__main__":
    main()
