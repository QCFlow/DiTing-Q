# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Part of diting_q's examples. Shared helpers, not library code.

"""七种类式 REM 方法端到端验证 demo(统一 ``BaseMitigationMethod`` 接口)::

    CompleteMatrix / M3 / Bayesian / QiskitExperimentsTensored / CTMP
    (自 qrem_project / ctmp 迁移)+ InverseConfusionMatrix(原生矩阵法)
    + IBU(迭代贝叶斯展开)

两段自检:
  * 第一段 类式接口:显式适配层采集校准数据，核心类仅拟合/缓解;
  * 第二段 离线函数层:六条离线路径的 construct/estimate/mitigate
    离线流程与 ``execute_with_*`` 薄封装(ADDING_A_TECHNIQUE.md 第 3/5/7 节)。

验证点:
  * 每种方法缓解后的 <Z0 Z1> 比未缓解更接近理想值(Bell 态理想 <Z0 Z1> = +1);
  * ``execute_with_*`` 与同一组离线步骤数值一致;
  * 输入电路不被原地修改;
  * MAP 确定可复现、MCMC 固定种子可复现;
  * 非法参数抛 TypeError / ValueError;
  * 校准电路 QASM2 导出后可回读。

运行方式(在 diting_q 仓库根下,或 editable 安装后任意干净目录)::

    python -m diting_q.examples.rem_methods_demo
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

import diting_q
from diting_q.rem import (
    BayesianMitigation,
    CompleteMatrixMitigation,
    CTMPMitigation,
    IBUMitigation,
    InverseConfusionMatrixMitigation,
    MThreeMitigation,
    get_qiskit_experiments_tensored,
    ibu,
    # 离线函数层
    bayesian_mitigate,
    complete_matrix_from_calibration,
    complete_matrix_mitigate,
    ctmp_from_calibration,
    ctmp_mitigate,
    execute_with_bayesian,
    execute_with_complete_matrix,
    execute_with_ctmp,
    execute_with_ibu,
    execute_with_mthree,
    execute_with_tensored,
    generate_complete_matrix_calibration_circuits,
    generate_ctmp_calibration_circuits,
    generate_mthree_calibration_circuits,
    generate_tensored_calibration_circuits,
    mthree_from_calibration,
    mthree_mitigate,
    tensored_mitigate,
    tensored_mitigator_from_calibration,
)
from diting_q.examples._common import check_api, make_depolarizing_backend, run_counts
from diting_q.interfaces.rem import calibrate_with_backend

SHOTS = 8192
QUBITS = [0, 1]
IDEAL_ZZ = 1.0  # Bell 态理想 <Z0 Z1> = +1


def zz_from_probs(dist: dict) -> float:
    """从概率分布(和为 1)计算 <Z0 Z1>(键为 qiskit little-endian)。"""
    return sum(v * (1.0 if k[0] == k[1] else -1.0) for k, v in dist.items())


def _bell_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def _data_counts(backend) -> dict:
    """跑 Bell 电路取带读错的 counts(固定 seed,可复现)。"""
    return run_counts(backend, _bell_circuit(), SHOTS)


def _check_distribution(dist: dict) -> None:
    """断言缓解输出是合法概率分布(定宽二进制键、非负、归一)。"""
    assert all(len(k) == 2 and set(k) <= {"0", "1"} for k in dist), f"键格式错误: {dist}"
    assert all(v >= 0 for v in dist.values()), "出现负概率"
    assert abs(sum(dist.values()) - 1.0) < 1e-6, f"概率和偏离 1: {sum(dist.values())}"


def _section_class_based(backend, counts, raw_zz) -> None:
    print("=" * 64)
    print("第一段: 类式统一接口(calibrate / mitigate)")
    print("=" * 64)
    err_raw = abs(raw_zz - IDEAL_ZZ)
    print(f"未缓解 <Z0 Z1> = {raw_zz:+.4f}  |err| = {err_raw:.4f} (理想 {IDEAL_ZZ})")
    print("\n方法                   估计值      |err|      相对raw   结论")
    print("-" * 64)

    TensoredCls = get_qiskit_experiments_tensored()
    for cls in (CompleteMatrixMitigation, MThreeMitigation,
                BayesianMitigation, TensoredCls, CTMPMitigation,
                InverseConfusionMatrixMitigation, IBUMitigation):
        inst = cls()
        cal = calibrate_with_backend(inst, backend, QUBITS, shots=SHOTS,
                                     run_options={'seed_simulator': 3407})
        assert cal.success, f"{cls.__name__} 校准失败"
        res = inst.mitigate(dict(counts))
        _check_distribution(res.mitigated_counts)
        mit_zz = zz_from_probs(res.mitigated_counts)
        err_mit = abs(mit_zz - IDEAL_ZZ)
        assert err_mit < err_raw, f"{cls.__name__} 缓解后误差未减小 ({err_mit} >= {err_raw})"
        print(f"{res.method_name:<22} {mit_zz:+.4f}   {err_mit:.4f}   "
              f"{err_mit / err_raw:.2f}x   改善")
    print("\n类式接口七种方法验证通过")


def _section_offline(backend, counts, raw_zz) -> None:
    print("=" * 64)
    print("第二段: 离线函数层(ADDING_A_TECHNIQUE.md 规范化)")
    print("=" * 64)
    executor = lambda c: run_counts(backend, c, SHOTS)  # noqa: E731
    err_raw = abs(raw_zz - IDEAL_ZZ)

    # --- 2.1 CompleteMatrix: 离线三步 + execute 一致性 ---
    circs, labels = generate_complete_matrix_calibration_circuits(2)
    assert len(circs) == 4 and labels == ["00", "01", "10", "11"]
    A = complete_matrix_from_calibration([executor(c) for c in circs], labels, 2)
    manual = complete_matrix_mitigate(dict(counts), A)
    one_shot = execute_with_complete_matrix(_bell_circuit(), executor)
    assert manual == one_shot, "execute_with_complete_matrix 与离线步骤不一致"
    _check_distribution(one_shot)
    print(f"[CM 离线]        <Z0 Z1> = {zz_from_probs(one_shot):+.4f}  "
          f"(execute 与离线步骤一致: OK)")

    # --- 2.2 Bayesian: MAP 确定性 + MCMC 种子可复现 ---
    manual_b = bayesian_mitigate(dict(counts), A, num_qubits=2)
    manual_b2 = bayesian_mitigate(dict(counts), A, num_qubits=2)
    assert manual_b == manual_b2, "MAP 两次运行不一致"
    one_shot_b = execute_with_bayesian(_bell_circuit(), executor)
    assert manual_b == one_shot_b, "execute_with_bayesian 与离线步骤不一致"
    mcmc1 = bayesian_mitigate(dict(counts), A, num_qubits=2, method="MCMC", random_state=0)
    mcmc2 = bayesian_mitigate(dict(counts), A, num_qubits=2, method="MCMC", random_state=0)
    assert mcmc1 == mcmc2, "MCMC int 种子两次运行不一致"
    mcmc3 = bayesian_mitigate(dict(counts), A, num_qubits=2, method="MCMC",
                              random_state=np.random.default_rng(0))
    mcmc4 = bayesian_mitigate(dict(counts), A, num_qubits=2, method="MCMC",
                              random_state=np.random.default_rng(0))
    assert mcmc3 == mcmc4, "MCMC Generator 随机源两次运行不一致"
    _check_distribution(mcmc1)
    _check_distribution(mcmc3)
    print(f"[Bayesian 离线]  <Z0 Z1> = {zz_from_probs(one_shot_b):+.4f}  "
          f"(MAP 确定 / MCMC int 与 Generator 随机源均可复现: OK)")

    # --- 2.3 M3: balanced 校准串 + 注入式离线校准 ---
    m3_circs, cal_strings = generate_mthree_calibration_circuits(2, method="balanced")
    assert len(m3_circs) == 4, "balanced 模式应生成 2n=4 条校准电路"
    mit = mthree_from_calibration(QUBITS, [executor(c) for c in m3_circs], cal_strings, 2)
    manual_m3 = mthree_mitigate(dict(counts), mit, QUBITS)
    one_shot_m3 = execute_with_mthree(_bell_circuit(), executor)
    assert manual_m3 == one_shot_m3, "execute_with_mthree 与离线步骤不一致"
    _check_distribution(one_shot_m3)
    print(f"[M3 离线]        <Z0 Z1> = {zz_from_probs(one_shot_m3):+.4f}  "
          f"(execute 与离线步骤一致: OK)")

    # --- 2.4 Tensored: 离线电路 + 离线分析 ---
    t_circs = generate_tensored_calibration_circuits(QUBITS)
    assert len(t_circs) == 2, "LocalReadoutError 应生成 2 条校准电路"
    mitigator = tensored_mitigator_from_calibration(QUBITS, [executor(c) for c in t_circs])
    manual_t = tensored_mitigate(dict(counts), mitigator, QUBITS)
    one_shot_t = execute_with_tensored(_bell_circuit(), executor)
    assert manual_t == one_shot_t, "execute_with_tensored 与离线步骤不一致"
    _check_distribution(one_shot_t)
    print(f"[Tensored 离线]  <Z0 Z1> = {zz_from_probs(one_shot_t):+.4f}  "
          f"(execute 与离线步骤一致: OK)")

    # --- 2.5 CTMP: covering-states 校准 + 一条龙 ---
    ct_circuits, ct_states = generate_ctmp_calibration_circuits(2)
    assert ct_states == [0, 1, 2, 3], "covering_states(2) 应覆盖全部基态"
    ct_model = ctmp_from_calibration(QUBITS, [executor(c) for c in ct_circuits],
                                     ct_states, 2)
    manual_ct = ctmp_mitigate(dict(counts), ct_model)
    one_shot_ct = execute_with_ctmp(_bell_circuit(), executor)
    assert manual_ct == one_shot_ct, "execute_with_ctmp 与离线步骤不一致"
    _check_distribution(one_shot_ct)
    print(f"[CTMP 离线]      <Z0 Z1> = {zz_from_probs(one_shot_ct):+.4f}  "
          f"(execute 与离线步骤一致: OK)")

    # --- 2.6 IBU: marginal 校准 + EM(ibu.py 的离线管线) ---
    ibu_circuits, ibu_strings = ibu.construct_circuits(2)
    assert ibu_strings == ["00", "11"], "IBU marginal prep 串应为全0/全1"
    ibu_cals = ibu.estimate_calibration(
        [executor(c) for c in ibu_circuits], ibu_strings, 2)
    response = ibu.build_response(dict(counts), ibu_cals)
    manual_ibu = ibu.combine_results(dict(counts), response)
    one_shot_ibu = execute_with_ibu(_bell_circuit(), executor)
    assert manual_ibu == one_shot_ibu, "execute_with_ibu 与离线步骤不一致"
    _check_distribution(one_shot_ibu)
    print(f"[IBU 离线]       <Z0 Z1> = {zz_from_probs(one_shot_ibu):+.4f}  "
          f"(execute 与离线步骤一致: OK)")

    # --- 2.7 输入电路不被原地修改 ---
    qc = _bell_circuit()
    qasm_before = diting_q.io.dumps_qasm(qc)
    execute_with_complete_matrix(qc, executor)
    assert diting_q.io.dumps_qasm(qc) == qasm_before, "execute_with_* 修改了输入电路"
    print("[输入不变性]    execute_with_* 不修改输入电路: OK")

    # --- 2.8 非法参数(TypeError / ValueError) ---
    def _expect(exc, fn, *a, **kw):
        try:
            fn(*a, **kw)
        except exc:
            return
        raise AssertionError(f"{fn.__name__} 未按预期抛出 {exc.__name__}")

    _expect(TypeError, complete_matrix_mitigate, [1, 2], np.eye(4))
    _expect(ValueError, complete_matrix_mitigate, dict(counts), np.eye(3))
    _expect(ValueError, complete_matrix_from_calibration, [dict(counts)], labels, 2)
    _expect(TypeError, execute_with_complete_matrix, qc, "not callable")
    _expect(ValueError, generate_mthree_calibration_circuits, 2, method="bogus")
    _expect(ValueError, tensored_mitigator_from_calibration, QUBITS, [dict(counts)])
    _expect(TypeError, bayesian_mitigate, dict(counts), A,
            num_qubits=2, method="MCMC", random_state=1.5)
    print("[错误规则]      非法参数按规范抛 TypeError / ValueError: OK")

    # --- 2.9 QASM2 回读 ---
    text = diting_q.io.dumps_qasm(circs[0])
    back = diting_q.io.loads_qasm(text)
    assert diting_q.io.dumps_qasm(back) == text, "QASM2 回读后电路不一致"
    print("[QASM2 回读]    校准电路导出后可重新读入: OK")

    # --- 2.10 离线路径改善性 ---
    for name, dist in [("CM", one_shot), ("Bayesian", one_shot_b),
                       ("M3", one_shot_m3), ("Tensored", one_shot_t),
                       ("CTMP", one_shot_ct), ("IBU", one_shot_ibu)]:
        err_mit = abs(zz_from_probs(dist) - IDEAL_ZZ)
        assert err_mit < err_raw, f"{name} 离线路径未改善 ({err_mit} >= {err_raw})"
    print("[改善性]        六条离线路径缓解后误差均小于未缓解: OK")

    print("\n离线函数层验证通过")


def main() -> None:
    check_api(
        diting_q.rem,
        (
            "BaseMitigationMethod",
            "MitigationResult",
            "CalibrationResult",
            "CompleteMatrixMitigation",
            "MThreeMitigation",
            "BayesianMitigation",
            "CTMPMitigation",
            "InverseConfusionMatrixMitigation",
            "IBUMitigation",
            "execute_with_ibu",
            "get_qiskit_experiments_tensored",
            "generate_complete_matrix_calibration_circuits",
            "complete_matrix_from_calibration",
            "complete_matrix_mitigate",
            "execute_with_complete_matrix",
            "bayesian_mitigate",
            "execute_with_bayesian",
            "generate_mthree_calibration_circuits",
            "mthree_from_calibration",
            "mthree_mitigate",
            "execute_with_mthree",
            "generate_tensored_calibration_circuits",
            "tensored_mitigator_from_calibration",
            "tensored_mitigate",
            "execute_with_tensored",
            "generate_ctmp_calibration_circuits",
            "ctmp_from_calibration",
            "ctmp_mitigate",
            "execute_with_ctmp",
        ),
    )

    backend = make_depolarizing_backend(readout=(0.08, 0.12))
    counts = _data_counts(backend)
    raw_zz = zz_from_probs({k: v / SHOTS for k, v in counts.items()})

    _section_class_based(backend, counts, raw_zz)
    print()
    _section_offline(backend, counts, raw_zz)

    print("\n" + "=" * 64)
    print("七种类式方法 + 六条离线路径全部验证通过")


if __name__ == "__main__":
    main()
