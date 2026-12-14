# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers

"""ZNE 端到端演示 + 冒烟自检。

运行方式(工作目录为含 ``diting_q/`` 的仓库根)::

    python -m diting_q.examples.zne_demo

内容:
  1. 导入冒烟:diting_q.zne 高层 API 可访问;
  2. 缩放自检:fold_gates_at_random 的门数近似放大 / 幺正等价 / 中途测量报错
     (用小而好验证的 2-qubit Bell 电路);
  3. 外推自检:在解析已知数据上校验 Richardson/Poly/Exp(含已知/未知 asymptote);
  4. 端到端:在有(Aer 去极化)噪声的 4-qubit GHZ 电路上,用 ``execute_with_zne``
     把 <Z0 Z1> 的期望值(理想为 +1)从原始噪声值拉回。

     GHZ 电路门数足够多,sf=1/2/3 的随机局域折叠能给出噪声逐级放大的三个
     采样点,Richardson 外推不会像 2 门小电路那样因折叠粒度过粗而过冲。

电路 / 后处理 / 模拟器样板统一取自 :mod:`.examples._common`。
"""

import numpy as np
from qiskit import QuantumCircuit

import diting_q
from diting_q.zne import (
    execute_with_zne,
    exp_extrapolate,
    fold_gates_at_random,
    poly_extrapolate,
    richardson_extrapolate,
)
from diting_q.examples._common import (
    bell_circuit,
    check_api,
    exact_zz,
    fixed_scale_noise,
    ghz_circuit,
    make_depolarizing_backend,
    run_counts,
    zz_from_counts,
)


# ---------------------------------------------------------------------------
# 1. 缩放自检
# ---------------------------------------------------------------------------
def check_folding() -> None:
    qc = bell_circuit()
    n0 = len(qc)  # 指令数(无 barrier/measure 时 == 门数)

    folded_1 = fold_gates_at_random(qc, 1.0, seed=0)
    folded_3 = fold_gates_at_random(qc, 3.0, seed=0)
    assert len(folded_1) == n0, "scale=1 不应改变门数"
    assert len(folded_3) == 3 * n0, "scale=3 应把每个门都折一次(G G^dag G)"
    print(f"folding 门数: sf=1 -> {len(folded_1)}, sf=3 -> {len(folded_3)} (原 {n0})")

    # 幺正等价性:无噪声时,折叠不改变理想期望 <Z0 Z1> = +1
    for sf in (1.0, 2.0, 3.0):
        folded = fold_gates_at_random(qc, sf, seed=1)
        exp_zz = exact_zz(folded)
        assert abs(exp_zz - 1.0) < 1e-9, f"sf={sf} 折叠破坏了幺正性"
    print("folding 幺正等价性(sf=1,2,3 的 <Z0Z1> 均保持 +1): OK")

    # 中途测量 -> 应抛 UnfoldableCircuitError
    bad = QuantumCircuit(2, 1)
    bad.h(0)
    bad.measure(0, 0)
    bad.cx(0, 1)
    try:
        fold_gates_at_random(bad, 2.0)
    except diting_q.zne.scaling.UnfoldableCircuitError:
        print("folding 中途测量报错: OK")
    else:
        raise AssertionError("中途测量电路应报 UnfoldableCircuitError")


# ---------------------------------------------------------------------------
# 2. 外推自检(解析已知数据)
# ---------------------------------------------------------------------------
def check_extrapolation() -> None:
    sfs = [1.0, 2.0, 3.0]

    # 精确二次: y = 1 - 0.1 x^2, 外推回 0 应得 1
    ys = [1.0 - 0.1 * x**2 for x in sfs]
    assert abs(richardson_extrapolate(sfs, ys) - 1.0) < 1e-9
    assert abs(poly_extrapolate(sfs, ys, order=2) - 1.0) < 1e-9
    print(f"richardson / poly(order=2) 精确二次外推: {richardson_extrapolate(sfs, ys):.6f}")

    # 精确指数: y = 0.2 + exp(-x), asymptote=0.2 (log 线性化情形)
    ys_exp = [0.2 + np.exp(-x) for x in sfs]
    got = exp_extrapolate(sfs, ys_exp, asymptote=0.2)
    assert abs(got - 1.2) < 1e-4, f"exp(log-linearized) 外推应为 1.2, 得 {got}"
    print(f"exp_extrapolate(asymptote=0.2) 精确指数外推: {got:.6f}")

    # 未知 asymptote 情形(非线性拟合)也能回到 1.2。
    # 多取几个点,让非线性拟合有足够自由度去估计协方差(否则会发
    # ExtrapolationWarning,但拟合本身仍会成功)。
    sfs5 = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys_exp5 = [0.2 + np.exp(-x) for x in sfs5]
    got2 = exp_extrapolate(sfs5, ys_exp5)
    assert abs(got2 - 1.2) < 1e-4, f"exp(未知 asymptote) 外推应为 1.2, 得 {got2}"
    print(f"exp_extrapolate(未知 asymptote, 5点) 外推: {got2:.6f} (期望 1.2)")


# ---------------------------------------------------------------------------
# 3. 端到端 ZNE(带噪声)
# ---------------------------------------------------------------------------
def run_end_to_end() -> None:
    qc = ghz_circuit(4)
    ideal = exact_zz(qc)
    assert abs(ideal - 1.0) < 1e-9, f"GHZ 态 <Z0Z1> 理想应为 +1, 得 {ideal}"
    print(f"理想 <Z0 Z1> = {ideal}")

    # 去极化门噪声:1Q 门 h 上 p=0.02、2Q 门 cx 上 p=0.05(只列电路用到的门)。
    backend = make_depolarizing_backend(p1q=0.02, gates_1q=("h",), p2q=0.05, gates_2q=("cx",))
    shots = 50_000

    def noisy_executor(circuit: QuantumCircuit) -> float:
        counts = run_counts(backend, circuit, shots)
        return zz_from_counts(counts, shots)

    # 固定 seed,让 demo 可复现(随机局域折叠选择固定)
    sfs = [1.0, 2.0, 3.0]
    noisy_vals = [noisy_executor(fixed_scale_noise(qc, sf)) for sf in sfs]
    print("三个噪声缩放点的采样值 <Z0 Z1>: "
          + ", ".join(f"sf={sf}: {v:.4f}" for sf, v in zip(sfs, noisy_vals)))

    raw = noisy_vals[0]
    print(f"未缓解(scale=1 噪声采样)      <Z0 Z1> = {raw:.4f}")

    mitigated = execute_with_zne(
        qc,
        noisy_executor,
        scale_noise=fixed_scale_noise,
        scale_factors=sfs,
        extrapolate=richardson_extrapolate,
    )
    print(f"ZNE 缓解后(Richardson)         <Z0 Z1> = {mitigated:.4f}")

    err_raw = abs(raw - ideal)
    err_mit = abs(mitigated - ideal)
    print(f"|raw - ideal|      = {err_raw:.4f}")
    print(f"|mitigated - ideal|= {err_mit:.4f}")
    # 缓解应比原始更接近理想(此配置下富余量足够大,稳健)
    assert err_mit < err_raw, "ZNE 应比未缓解更接近理想值"


def main() -> None:
    check_api(
        diting_q.zne,
        (
            "execute_with_zne",
            "construct_circuits",
            "combine_results",
            "fold_gates_at_random",
            "richardson_extrapolate",
        ),
    )
    check_folding()
    check_extrapolation()
    run_end_to_end()
    print("\n全部自检通过")


if __name__ == "__main__":
    main()
