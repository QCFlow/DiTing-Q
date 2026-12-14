# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers

"""REM 端到端演示 + 冒烟自检。

运行方式(工作目录为含 ``diting_q/`` 的仓库根)::

    python -m diting_q.examples.rem_demo

内容:
  1. 导入冒烟:diting_q.rem 各 API 可访问;
  2. 校准自检:全0/全1 校准电路估出的逆混淆矩阵能解耦"自身带来的读错";
  3. repo 对齐自检:
     a. 平衡(Hadamard)prep 集 ≡ mthree ``HadamardGenerator`` 的位串(独立重建
        参考序列核验),且还原的逆矩阵 ≈ 解析逆;
     b. repository/rem.py 的**对角填充**估计量(经修正分母)≡ diting_q 加权翻转率
        估计量 —— 证明仓库估计路径与 diting_q 一致;
     c. 物理 layout(宽度 > n、只测子集)与逻辑校准等价;
     d. 基无关纠正:测 **X parity** 的数据(非 ``H⊗H`` 对称电路)用普通 Z 校准即可
        缓解(纯 numpy/本地后端,不依赖 mthree);
  4. 读出噪声端到端:Aer 读错后端上,用校准估逆矩阵,``execute_with_rem``
     把 Bell 态 <Z0 Z1>(理想 +1)从噪声 counts 拉回;
  5. 嵌套:把 counts executor 包成 float executor 喂给 ``diting_q.zne``,在
     同时含**门噪声+读错**的后端上,ZNE(门)+REM(读出)叠加优于单独 ZNE。

电路 / 后端 / 后处理样板统一取自 :mod:`.examples._common`。
"""

import numpy as np
from qiskit import QuantumCircuit

import diting_q
from diting_q.rem import (
    balanced_calibration_states,
    execute_with_rem,
    generate_calibration_circuits,
    generate_inverse_confusion_matrix,
    inverse_confusion_matrix_from_calibration,
    inverse_confusion_matrix_from_calibration_set,
    mitigate_executor,
)
from diting_q.rem.calibration import _repo_diagfill_inverse  # 仓库估计量的核验用私有函数
from diting_q.examples._common import (
    bell_circuit,
    check_api,
    estimate_readout_errors,
    exact_zz,
    fixed_scale_noise,
    make_depolarizing_backend,
    run_counts,
    zz_from_counts,
)

P0, P1 = 0.08, 0.12  # 每比特读错: 真实0测成1 与 真实1测成0 的概率
SHOTS = 50_000


# ---------------------------------------------------------------------------
# 1. 校准自检(无后端,解析 counts)
# ---------------------------------------------------------------------------
def check_calibration_math() -> None:
    """用按 P0/P1 生成的"无采样噪声"counts,校准应精确还原 generate_* 的结果。"""
    num_qubits = 2

    def ideal_counts(prepared_one: bool) -> dict:
        # 制备 |b...b> 经独立读错信道后的理想 counts(概率×大数,取整)
        import itertools

        total = 10**6
        out: dict[str, float] = {}
        # 每个比特独立: 真实值 t(0/1);测得 1 的概率 = p0 若 t=0, (1-p1) 若 t=1
        for bits in itertools.product((0, 1), repeat=num_qubits):
            prob = 1.0
            for b in bits:
                p1 = P0 if not prepared_one else (1.0 - P1)
                prob *= p1 if b == 1 else (1.0 - p1)
            key = "".join(str(b) for b in reversed(bits))  # little-endian
            out[key] = prob * total
        return {k: int(v) for k, v in out.items()}

    cal0 = ideal_counts(prepared_one=False)
    cal1 = ideal_counts(prepared_one=True)
    inv_from_cal = inverse_confusion_matrix_from_calibration(cal0, cal1, num_qubits)

    inv_analytic = generate_inverse_confusion_matrix(num_qubits, p0=P0, p1=P1)
    assert np.allclose(inv_from_cal, inv_analytic, atol=1e-3), "校准矩阵偏离解析值"
    print("校准自检:全0/全1 counts 还原的逆矩阵 ≈ 解析逆矩阵: OK")


# ---------------------------------------------------------------------------
# 2. (repo 对齐自检) 平衡集 / 物理 layout / 对角填充估计量 / 基无关纠正
# ---------------------------------------------------------------------------
def _noisy_counts_synthetic(pattern: str, num_qubits: int, p0: float, p1: float,
                            total: int = 10**6) -> dict:
    """制备 ``pattern`` 经独立读错信道后的无采样理想 counts(供等价性自检)。

    counts 键 little-endian;每个比特独立:P(测得1)= p0(若真实0)或 1-p1(若真实1)。
    """
    out: dict[str, float] = {}
    for bits in range(2**num_qubits):
        prob = 1.0
        for i in range(num_qubits):
            truth = int(pattern[i])
            measured_bit = (bits >> i) & 1
            if truth == 0:
                q = p0 if measured_bit == 1 else 1.0 - p0
            else:
                q = p1 if measured_bit == 0 else 1.0 - p1
            prob *= q
        out[format(bits, f"0{num_qubits}b")] = prob * total
    return {k: int(v) for k, v in out.items()}


def _mthree_hadamard_reference(num_qubits: int) -> list[str]:
    """按 mthree ``HadamardGenerator`` 的算法独立重建平衡位串(用于核验,不跑真机)。

    重建自 mthree/generators/hadamard.pyx 的 ``_generate_array``:设
    ``p = floor(log2(n)) + 1``、``length = 2**p``;对每个 ``index`` ∈ [0, length),
    输出比特 ``kk = parity(index & (kk + 1))``(kk 从 0 起)。这与 diting_q 的
    Sylvester-Hadamard 构造是两条**独立**的生成路线,故相等是对
    :func:`balanced_calibration_states` 的非平凡核验。
    """
    p = int(np.floor(np.log2(num_qubits))) + 1
    states: list[str] = []
    for index in range(2**p):
        bits = []
        for kk in range(num_qubits):
            parity = 0
            for jj in range(p):
                if (index >> jj) & 1 and ((kk + 1) >> jj) & 1:
                    parity ^= 1
            bits.append(str(parity))
        states.append("".join(bits))
    return states


def _non_symmetric_xbase() -> QuantumCircuit:
    """2-qubit 电路:Bell + 单比特 RZ —— 不是 ``H⊗H`` 对称(故测 X 有意义)。

    理想 <X0 X1> ≈ 0.62 而 <Z0 Z1> = 1.0:两可观测不等,纠正 X-parity 数据是否
    用对了 Z 校准才能被检验(旧版用纯 Bell:``H⊗H|Bell>=|Bell>``,X/Z parity 恒等,
    是循环论证)。
    """
    qc = bell_circuit()
    qc.rz(0.9, 0)  # 破坏 H⊗H 对称性(单比特相位在 H 基下不再平凡)
    return qc


def check_repo_alignment() -> None:
    """证明 diting_q 校准与 repository(平衡集/物理 layout/对角填充/基无关)对齐。"""
    # --- (a) balanced == mthree HadamardGenerator(独立重建核验)+ 还原解析逆 ---
    n = 2
    states = balanced_calibration_states(n)
    assert states, "balanced_calibration_states 为空"
    assert all(len(s) == n for s in states)
    # 平衡性:每比特在恰好一半电路被制备 1
    for i in range(n):
        ones = sum(1 for s in states if s[i] == "1")
        assert ones == len(states) / 2, f"比特{i} 平衡性被破坏"
    # 与 mthree HadamardGenerator 位级一致(mthree 无依赖,故按 pyx 算法重建)
    for m in range(1, 5):  # 多测几个尺寸,不只在 demo 用到的 n 上
        assert balanced_calibration_states(m) == _mthree_hadamard_reference(m), \
            f"balanced_calibration_states({m}) ≠ mthree HadamardGenerator"
    print("repo 对齐:balanced 平衡集 ≡ mthree HadamardGenerator(独立重建核验, n=1..4): OK")

    cal_list = [_noisy_counts_synthetic(s, n, P0, P1) for s in states]
    inv_bal = inverse_confusion_matrix_from_calibration_set(cal_list, "balanced", n)
    inv_analytic = generate_inverse_confusion_matrix(n, p0=P0, p1=P1)
    assert np.allclose(inv_bal, inv_analytic, atol=5e-3), "平衡集还原偏离解析逆"
    print("repo 对齐:平衡(Hadamard)prep 集还原的逆矩阵 ≈ 解析逆: OK")

    # --- (b) repository 对角填充估计量的逆 ≡ diting_q 校准集逆 ---
    inv_repo_diag = _repo_diagfill_inverse(cal_list, states, n)
    assert np.allclose(inv_repo_diag, inv_bal, atol=5e-3), "对角填充与 diting_q 估计不一致"
    print("repo 对齐:对角填充估计量(repo, 逐 2×2 求逆张量) ≡ diting_q 加权翻转率估计: OK")

    # --- (c) 物理 layout(宽度 > n、只测子集)与原逻辑等价 ---
    layout = [4, 9]
    circs_layout = generate_calibration_circuits(n, prep_states="01", layout=layout)
    for c in circs_layout:
        assert c.num_qubits == max(layout) + 1, "layout 电路宽度应为 max(layout)+1"
        # 测量作用在 layout 的物理比特上(按 measure 指令顺序 = clbit 顺序)
        meas_q = [c.find_bit(q).index for ci in c.data
                  if ci.operation.name == "measure" for q in ci.qubits]
        assert meas_q == layout, f"layout 电路测量比特 {meas_q} 应等于 {layout}"
    # 在同一(逐比特同 p)读错后端上跑 layout 电路: 结果应等价于逻辑布局
    backend = make_depolarizing_backend(readout=(P0, P1))
    cal_counts = [run_counts(backend, c, SHOTS) for c in circs_layout]
    inv_layout = inverse_confusion_matrix_from_calibration_set(
        cal_counts, "01", n
    )
    assert np.allclose(inv_layout, inv_analytic, atol=0.02), "layout 校准偏离解析逆"
    print("repo 对齐:物理 layout 校准(测 2 比特,宽 10) ≈ 逻辑校准: OK")

    # --- (d) 基无关纠正:非 H⊗H 对称电路测 X parity,用普通 Z 校准即可缓解 ---
    # 读出混淆 A 是 Z 分析器的性质,与数据测量前是否做了基旋转(H)无关;校准不用
    # 加 H,直接对最终 bitstring 施加 A^{-1}(详细推理见 diting_q/rem/calibration.py)。
    base = _non_symmetric_xbase()
    xdata = base.copy()
    xdata.h([0, 1])  # X 基测量 = Z 基测量前加理想 H(旋转门本身无噪声)
    ideal_x = exact_zz(xdata)  # <Z0 Z1>_xdata = <X0 X1>_base
    assert abs(ideal_x - 1.0) > 0.1, "理想 X parity 应远离 1,否则测试退化(循环)"

    calz = generate_calibration_circuits(n, prep_states="01")
    calz_counts = [run_counts(backend, c, SHOTS) for c in calz]
    inv_z = inverse_confusion_matrix_from_calibration_set(calz_counts, "01", n)
    x_exec = lambda c: run_counts(backend, c, SHOTS)  # noqa: E731
    raw_x = zz_from_counts(x_exec(xdata), SHOTS)
    mit_x = execute_with_rem(xdata, x_exec, inv_z, pauli="ZZ", num_qubits=n)
    print(f"repo 对齐:测 X parity 数据(非 HxH 对称) 理想 <X0X1>={ideal_x:.3f}  "
          f"raw={raw_x:.3f} -> REM={mit_x:.3f}")
    err_raw, err_mit = abs(raw_x - ideal_x), abs(mit_x - ideal_x)
    assert err_mit < 0.05 and err_mit < err_raw / 5, \
        f"Z 校准未能纠正 X-parity 数据 (|raw-ideal|={err_raw:.3f}, |mit-ideal|={err_mit:.3f})"
    print("repo 对齐:Z 校准纠正非对称电路的 X-parity 数据(基无关): OK")


# ---------------------------------------------------------------------------
# 3. 读出噪声端到端(Bell 态)
# ---------------------------------------------------------------------------
def run_readout_only() -> None:
    num_qubits = 2
    qc = bell_circuit()
    # 只含读错(门无噪声):单独展示 REM 的效果。
    backend = make_depolarizing_backend(readout=(P0, P1))

    # 自校准: 跑全0/全1 电路,由真实 counts 估逆矩阵
    circuits = generate_calibration_circuits(num_qubits)
    cal_counts = [run_counts(backend, c, SHOTS) for c in circuits]
    inv_cm = inverse_confusion_matrix_from_calibration(*cal_counts, num_qubits)
    # 打印从校准 counts 实际估出的 P0/P1(而不是回显配置常量)
    p0_hat, p1_hat = estimate_readout_errors(*cal_counts, num_qubits)
    print("自校准完成: 每比特 P0/P1 ≈ "
          f"{np.mean(p0_hat):.2f}/{np.mean(p1_hat):.2f} "
          "(由校准 counts 反推,含采样误差)")

    def counts_executor(circuit: QuantumCircuit) -> dict:
        return run_counts(backend, circuit, SHOTS)

    raw_counts = counts_executor(qc)
    raw = zz_from_counts(raw_counts, SHOTS)
    print(f"未缓解(仅读错)      <Z0 Z1> = {raw:.4f}")

    mitigated = execute_with_rem(
        qc, counts_executor, inv_cm, pauli="ZZ", num_qubits=num_qubits
    )
    print(f"REM 缓解后           <Z0 Z1> = {mitigated:.4f}")

    ideal = 1.0
    err_raw, err_mit = abs(raw - ideal), abs(mitigated - ideal)
    print(f"|raw - ideal|      = {err_raw:.4f}")
    print(f"|mitigated - ideal|= {err_mit:.4f}")
    assert err_mit < err_raw / 5, "REM 应显著纠正读错"


# ---------------------------------------------------------------------------
# 4. 嵌套: REM(读出) + ZNE(门)
# ---------------------------------------------------------------------------
def run_rem_within_zne() -> None:
    from diting_q.zne import execute_with_zne

    num_qubits = 2
    qc = bell_circuit()
    # 门噪声 + 读错。
    backend = make_depolarizing_backend(
        p1q=0.02, gates_1q=("h",), p2q=0.04, gates_2q=("cx",), readout=(P0, P1)
    )

    # 用后端直接校准(后端同时含门噪声不影响校准电路——它们没有门)。
    circuits = generate_calibration_circuits(num_qubits)
    cal_counts = [run_counts(backend, c, SHOTS) for c in circuits]
    inv_cm = inverse_confusion_matrix_from_calibration(*cal_counts, num_qubits)

    def counts_executor(circuit: QuantumCircuit) -> dict:
        return run_counts(backend, circuit, SHOTS)

    # REM 适配器: counts executor -> 缓解后 float executor
    rem_float_exec = mitigate_executor(
        counts_executor, inverse_confusion_matrix=inv_cm, pauli="ZZ", num_qubits=num_qubits
    )

    sfs = [1.0, 2.0, 3.0]
    raw = zz_from_counts(counts_executor(qc), SHOTS)

    # ZNE-only: 把读错当成门噪声的一部分一起外推(不做 REM)。
    def noisy_float_executor(circuit: QuantumCircuit) -> float:
        return zz_from_counts(counts_executor(circuit), SHOTS)

    zne_only = execute_with_zne(
        qc, noisy_float_executor,
        scale_noise=fixed_scale_noise, scale_factors=sfs,
    )
    # 叠加: REM 缓解读错 -> 再交给 ZNE 外推门噪声
    combined = execute_with_zne(
        qc, rem_float_exec,
        scale_noise=fixed_scale_noise, scale_factors=sfs,
    )

    ideal = 1.0
    print(f"[门噪声+读错] 未缓解  <Z0 Z1> = {raw:.4f}")
    print(f"[门噪声+读错] ZNE-only<Z0 Z1> = {zne_only:.4f}")
    print(f"[门噪声+读错] REM+ZNE <Z0 Z1> = {combined:.4f}")
    err_raw = abs(raw - ideal)
    err_zne = abs(zne_only - ideal)
    err_comb = abs(combined - ideal)
    assert err_comb < err_raw, "REM+ZNE 应优于未缓解"
    assert err_comb < err_zne, "REM+ZNE 应优于仅 ZNE"
    print(f"|raw-ideal|={err_raw:.4f} |zne-ideal|={err_zne:.4f} |rem+zne-ideal|={err_comb:.4f}")


def main() -> None:
    check_api(
        diting_q.rem,
        (
            "execute_with_rem",
            "mitigate_executor",
            "mitigate_measurements",
            "expectation_from_counts",
            "generate_inverse_confusion_matrix",
            "generate_calibration_circuits",
            "inverse_confusion_matrix_from_calibration",
            "inverse_confusion_matrix_from_calibration_set",
            "balanced_calibration_states",
        ),
    )
    check_calibration_math()
    check_repo_alignment()
    run_readout_only()
    run_rem_within_zne()
    print("\n全部自检通过")


if __name__ == "__main__":
    main()
