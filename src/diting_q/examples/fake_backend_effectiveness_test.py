# SPDX-License-Identifier: GPL-3.0-only
"""在 Qiskit Fake 器件校准噪声上比较 diting_q 各技术的效果。

运行方式（在包含 ``diting_q/`` 的仓库根目录）：

    python -m diting_q.examples.fake_backend_effectiveness_test

本程序刻意使用离线工作流：diting_q 只生成线路和合并数值；中间的批量编译与执行
由本文件承担，和真实平台 notebook 的职责划分一致。Fake 后端的 Markov 噪声不
保证每项技术都改善，输出中的“改善/持平/变差”是本次实验结论。
"""

from __future__ import annotations

from dataclasses import dataclass

from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.circuit.library import XGate
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

import diting_q
from diting_q.cdr import combine_results as combine_cdr
from diting_q.cdr import construct_circuits as construct_cdr
from diting_q.dd import pad_dynamical_decoupling
from diting_q.examples._common import algorithm_circuit, exact_zz
from diting_q.pec import combine_results as combine_pec
from diting_q.pec import construct_circuits as construct_pec
from diting_q.pec import (
    represent_operations_in_circuit_with_global_depolarizing_noise,
)
from diting_q.pt import combine_results as combine_pt
from diting_q.pt import construct_circuits as construct_pt
from diting_q.rem import (
    expectation_from_counts,
    generate_calibration_circuits,
    inverse_confusion_matrix_from_calibration,
    mitigate_measurements,
)
from diting_q.zne import combine_results as combine_zne
from diting_q.zne import construct_circuits as construct_zne

SHOTS = 8_000
SEED = 7
NUM_QUBITS = 3
LAYOUT = [0, 1, 2]
PAULI = "IZZ"  # Qiskit 大端标签：测量 <Z0 Z1>


@dataclass(frozen=True)
class Row:
    method: str
    value: float
    baseline: float
    circuits: int
    note: str = ""


def _counts_to_expectation(counts: dict) -> float:
    return expectation_from_counts(counts, PAULI, num_qubits=NUM_QUBITS)


def _run_logical_batch(
    simulator: AerSimulator,
    circuits: list[QuantumCircuit],
) -> list[dict]:
    """固定 layout 编译并批量运行逻辑线路，返回同序 counts。"""
    measured = []
    for source in circuits:
        circuit = source.copy()
        if not any(item.operation.name == "measure" for item in circuit.data):
            circuit.measure_all()
        measured.append(circuit)

    isa_circuits = transpile(
        measured,
        backend=simulator,
        initial_layout=LAYOUT,
        optimization_level=0,
        seed_transpiler=SEED,
    )
    result = simulator.run(
        isa_circuits,
        shots=SHOTS,
        seed_simulator=SEED,
    ).result()
    counts = result.get_counts()
    return [counts] if isinstance(counts, dict) else list(counts)


def _run_physical(
    simulator: AerSimulator,
    circuit: QuantumCircuit,
) -> dict:
    """运行已布局/调度的物理线路；不再次转译，以免删除 DD 调度。"""
    measured = circuit.copy()
    if not any(item.operation.name == "measure" for item in measured.data):
        measured.add_register(ClassicalRegister(NUM_QUBITS, "meas"))
        measured.measure(LAYOUT, range(NUM_QUBITS))
    return simulator.run(
        measured,
        shots=SHOTS,
        seed_simulator=SEED,
    ).result().get_counts()


def _status(error: float, baseline_error: float) -> str:
    ratio = error / baseline_error if baseline_error else 0.0
    if ratio < 0.9:
        return "改善"
    if ratio <= 1.1:
        return "持平"
    return "变差"


def main() -> None:
    fake = FakeManilaV2()
    simulator = AerSimulator.from_backend(fake)
    circuit = algorithm_circuit()
    ideal = exact_zz(circuit)

    raw_counts = _run_logical_batch(simulator, [circuit])[0]
    raw = _counts_to_expectation(raw_counts)
    rows = [Row("raw", raw, raw, 1, "未缓解")]

    # REM：校准线路和目标线路均由调用方执行，diting_q 只估矩阵和修正结果。
    calibration = generate_calibration_circuits(NUM_QUBITS)
    calibration_counts = _run_logical_batch(simulator, calibration)
    inverse_cm = inverse_confusion_matrix_from_calibration(
        calibration_counts[0], calibration_counts[1], NUM_QUBITS
    )
    rem_counts = mitigate_measurements(raw_counts, inverse_cm, num_qubits=NUM_QUBITS)
    rows.append(Row("REM", _counts_to_expectation(rem_counts), raw, len(calibration)))

    # ZNE：生成三个折叠噪声点，外部批量执行，再 Richardson 外推。
    scale_factors = [1.0, 2.0, 3.0]
    zne_circuits = construct_zne(circuit, scale_factors)
    zne_values = [
        _counts_to_expectation(item)
        for item in _run_logical_batch(simulator, zne_circuits)
    ]
    rows.append(
        Row("ZNE", combine_zne(scale_factors, zne_values), raw, len(zne_circuits))
    )

    # PEC：为了让测试在几十秒内结束，显式限制为 256 个准概率样本。
    representations = (
        represent_operations_in_circuit_with_global_depolarizing_noise(
            circuit, noise_level=0.02
        )
    )
    pec_circuits, signs, norm = construct_pec(
        circuit,
        representations,
        num_samples=256,
        random_state=SEED,
    )
    pec_values = [
        _counts_to_expectation(item)
        for item in _run_logical_batch(simulator, pec_circuits)
    ]
    rows.append(
        Row(
            "PEC",
            combine_pec(pec_values, norm, signs),
            raw,
            len(pec_circuits),
            "p=0.02, 256 samples",
        )
    )

    # CDR：带噪线路交 Fake 后端，参考线路由本地精确模拟函数计算。
    cdr_circuits, references = construct_cdr(
        circuit,
        num_training_circuits=16,
        fraction_non_clifford=0.5,
        random_state=SEED,
    )
    cdr_noisy = [
        _counts_to_expectation(item)
        for item in _run_logical_batch(simulator, cdr_circuits)
    ]
    cdr_ideal = [exact_zz(item) for item in references]
    rows.append(
        Row("CDR", combine_cdr(cdr_noisy, cdr_ideal), raw, len(cdr_circuits))
    )

    # PT：Fake 噪声基本是随机 Markov 噪声，通常只会持平；相干噪声下才更明显。
    pt_circuits = construct_pt(circuit, num_circuits=12, random_state=SEED)
    pt_values = [
        _counts_to_expectation(item)
        for item in _run_logical_batch(simulator, pt_circuits)
    ]
    rows.append(Row("PT", combine_pt(pt_values), raw, len(pt_circuits)))

    # DD：调度后的 rx/ry/delay 不是 FakeManila 原生基门，用同一校准噪声模型的
    # 通用基门 Aer 模拟器运行；raw 与 DD 使用同一条物理线路基线。
    physical = transpile(
        circuit,
        backend=fake,
        initial_layout=LAYOUT,
        optimization_level=0,
        seed_transpiler=SEED,
    )
    universal_basis = [
        "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "rx", "ry",
        "rz", "sx", "cx", "cz", "delay", "measure", "reset",
    ]
    dd_simulator = AerSimulator(
        noise_model=NoiseModel.from_backend(fake),
        basis_gates=universal_basis,
    )
    dd_baseline = _counts_to_expectation(_run_physical(dd_simulator, physical))
    # FakeManila exposes calibrated X durations, not native RX/RY pulses.
    dd_circuit = pad_dynamical_decoupling(physical, target=fake, dd_sequence=[XGate(), XGate()])
    dd_value = _counts_to_expectation(_run_physical(dd_simulator, dd_circuit))
    pulses = dd_circuit.metadata['diting_q_dd']['pulse_gate_count_delta']
    rows.append(Row("DD", dd_value, dd_baseline, 1, f"X-X 脉冲门数净增 {pulses}"))

    print(f"diting_q {diting_q.__version__} | FakeManilaV2 | shots={SHOTS}")
    print(f"理想 <Z0 Z1> = {ideal:.6f}\n")
    print(f"{'方法':<7}{'估计值':>11}{'绝对误差':>11}{'相对基线':>11}{'线路数':>9}{'结论':>8}  说明")
    print("-" * 78)
    improved = []
    for row in rows:
        error = abs(row.value - ideal)
        baseline_error = abs(row.baseline - ideal)
        ratio = error / baseline_error if baseline_error else 0.0
        status = "基线" if row.method == "raw" else _status(error, baseline_error)
        if status == "改善":
            improved.append(row.method)
        print(
            f"{row.method:<7}{row.value:>11.6f}{error:>11.6f}"
            f"{ratio:>10.2f}x{row.circuits:>9}{status:>8}  {row.note}"
        )

    # FakeManilaV2 的读出噪声与 REM 模型匹配，应稳定看到至少 REM 的改善。
    assert "REM" in improved, "REM 在该 Fake 后端上应降低读出误差"
    assert improved, "本次实验没有任何技术降低误差"
    assert pulses > 0, "DD 测试线路没有插入任何脉冲"
    print(f"\n有效技术（本次固定种子实验）：{', '.join(improved)}")
    print("注意：持平或变差不等于实现错误，可能是噪声模型与技术假设不匹配。")


if __name__ == "__main__":
    main()
