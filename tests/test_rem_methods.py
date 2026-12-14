"""七种类式读出误差缓解方法的集成测试。

测试使用 Aer 后端，在两个物理比特上分别设置不同的非对称读出错误。
先检查理想概率是否遵循电路中的量子比特到经典比特测量映射，再验证
七种方法（CompleteMatrix / M3 / Bayesian / Tensored / CTMP / IBU / 原生矩阵）在反向物理
布局下能否完成校准并改善测量分布。这里独立实现少量评分辅助函数，
避免导入需要可选依赖 mqt.bench 的完整基准示例。
"""

import math

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError
from qiskit.quantum_info import Statevector

from diting_q.rem import (
    BayesianMitigation,
    CompleteMatrixMitigation,
    CTMPMitigation,
    IBUMitigation,
    InverseConfusionMatrixMitigation,
    MThreeMitigation,
    get_qiskit_experiments_tensored,
)
from diting_q.interfaces.rem import calibrate_with_backend


def classical_fidelity(ideal, measured):
    """計算兩個結果分布的經典保真度。"""
    return float(sum(math.sqrt(ideal.get(key, 0.0) * measured.get(key, 0.0))
                     for key in ideal) ** 2)


def ideal_measurement_distribution(circuit):
    """按電路的量子位到經典位映射生成理想測量分布。"""
    measurement_map = []
    measured_qubits = set()
    for instruction in circuit.data:
        if instruction.operation.name != "measure":
            continue
        qubit = circuit.find_bit(instruction.qubits[0]).index
        clbit = circuit.find_bit(instruction.clbits[0]).index
        measurement_map.append((qubit, clbit))
        measured_qubits.add(qubit)

    state = Statevector(circuit.remove_final_measurements(inplace=False))
    quantum_probabilities = state.probabilities_dict(qargs=sorted(measured_qubits))
    ideal = {}
    for quantum_key, probability in quantum_probabilities.items():
        classical_bits = ["0"] * circuit.num_clbits
        for position, (_, clbit) in enumerate(sorted(measurement_map)):
            classical_bits[circuit.num_clbits - 1 - clbit] = quantum_key[
                len(measured_qubits) - 1 - position
            ]
        key = "".join(classical_bits)
        ideal[key] = ideal.get(key, 0.0) + float(probability)
    return ideal


def _asymmetric_readout_backend():
    """为物理比特 0 和 1 设置不同的读出 assignment matrix。"""
    noise = NoiseModel()
    noise.add_readout_error(ReadoutError([[0.80, 0.20], [0.05, 0.95]]), [0])
    noise.add_readout_error(ReadoutError([[0.97, 0.03], [0.15, 0.85]]), [1])
    return AerSimulator(noise_model=noise)


def test_ideal_distribution_respects_measurement_mapping():
    """交换测量映射后，理想分布的经典结果键也应相应交换。"""
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.measure(0, 1)
    circuit.measure(1, 0)

    assert ideal_measurement_distribution(circuit) == pytest.approx(
        {"00": 0.5, "10": 0.5}
    )


@pytest.mark.parametrize(
    "method_name",
    [
        "complete_matrix",
        "mthree",
        "bayesian",
        "tensored",
        "ctmp",
        "ibu",
        "inverse_confusion_matrix",
    ],
)
def test_readout_methods_mitigate_asymmetric_noise(method_name):
    """检查校准成功、输出归一化，以及保真度有实质提升。"""
    backend = _asymmetric_readout_backend()
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.measure(0, 0)
    circuit.measure(1, 1)

    # 反转逻辑比特到物理比特的布局，检查校准与目标 counts 是否正确对齐。
    transpiled = transpile(circuit, backend, initial_layout=[1, 0])
    counts = backend.run(transpiled, shots=8192, seed_simulator=0).result().get_counts()
    ideal = ideal_measurement_distribution(circuit)
    raw = {key: count / 8192 for key, count in counts.items()}

    # Both branches use local kernels, including the legacy Tensored factory.
    if method_name == "tensored":
        method_class = get_qiskit_experiments_tensored()
    else:
        method_class = {
            "complete_matrix": CompleteMatrixMitigation,
            "mthree": MThreeMitigation,
            "bayesian": BayesianMitigation,
            "ctmp": CTMPMitigation,
            "ibu": IBUMitigation,
            "inverse_confusion_matrix": InverseConfusionMatrixMitigation,
        }[method_name]
    method = method_class()
    calibration = calibrate_with_backend(method, backend, [1, 0], shots=8192,
                                         run_options={'seed_simulator': 7})
    mitigated = method.mitigate(counts).mitigated_counts

    # 校准应成功，输出概率总和应为 1，且保真度提升应超过采样波动的量级。
    assert calibration.success
    assert sum(mitigated.values()) == pytest.approx(1.0)
    assert classical_fidelity(ideal, mitigated) > classical_fidelity(ideal, raw) + 0.1


def _bell_counts_executor(backend, shots=8192):
    """返回 ``circuit -> counts`` 的固定种子 executor。"""
    return lambda c: backend.run(  # noqa: E731
        c, shots=shots, seed_simulator=0
    ).result().get_counts()


@pytest.mark.parametrize("method_name", ["mthree", "ibu"])
def test_mitigate_executor_method_wrapper_matches_offline_steps(method_name):
    """统一入口 ``mitigate_executor(method=...)`` 与离线分步数值一致。"""
    from diting_q.rem import (
        execute_with_ibu,
        execute_with_mthree,
        expectation_from_counts,
        mitigate_executor,
    )


    backend = _asymmetric_readout_backend()
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    executor = _bell_counts_executor(backend)
    execute_fn = {"mthree": execute_with_mthree, "ibu": execute_with_ibu}[method_name]

    float_exec = mitigate_executor(executor, pauli="ZZ", method=method_name)
    value = float_exec(circuit)
    manual = expectation_from_counts(execute_fn(circuit, executor), "ZZ")
    assert value == pytest.approx(manual)

    # 固定种子下缓解结果应比未缓解更接近 Bell 态理想值 <Z0 Z1> = 1。
    raw = expectation_from_counts(executor(circuit), "ZZ")
    assert abs(value - 1.0) < abs(raw - 1.0)


@pytest.mark.parametrize("method_name", ["mthree", "ibu"])
def test_mitigate_executor_zne_composition(method_name):
    """mitigate_executor 输出的 float executor 可直接喂给 ZNE(REM + ZNE 叠加)。

    ZNE 折叠只动测量前的门、测量保持末尾,方法路径的末端测量校验不受影响。
    """
    from diting_q.rem import mitigate_executor
    from diting_q.zne import execute_with_zne


    backend = _asymmetric_readout_backend()
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    executor = _bell_counts_executor(backend)

    float_exec = mitigate_executor(executor, pauli="ZZ", method=method_name)
    zne_value = execute_with_zne(
        circuit, float_exec, scale_factors=(1.0, 2.0), random_state=0
    )
    assert isinstance(zne_value, float)


def test_mitigate_executor_native_path_and_error_contract():
    """原生矩阵法路径回归(旧签名行为不变) + 参数校验(不依赖可选包)。"""
    from diting_q.rem import (
        generate_inverse_confusion_matrix,
        mitigate_executor,
    )

    backend = _asymmetric_readout_backend()
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    executor = _bell_counts_executor(backend)

    # 原生矩阵法路径回归。
    inv_cm = generate_inverse_confusion_matrix(2, p0=0.08, p1=0.05)
    native_exec = mitigate_executor(executor, inverse_confusion_matrix=inv_cm, pauli="ZZ")
    assert isinstance(native_exec(circuit), float)

    # 错误契约:必须且只能给 inverse_confusion_matrix / method 之一。
    with pytest.raises(ValueError):
        mitigate_executor(executor, pauli="ZZ")
    with pytest.raises(ValueError):
        mitigate_executor(executor, inverse_confusion_matrix=inv_cm,
                          method="mthree", pauli="ZZ")
    with pytest.raises(ValueError):
        mitigate_executor(executor, method="bogus", pauli="ZZ")
    with pytest.raises(TypeError):
        mitigate_executor("not callable", method="mthree", pauli="ZZ")


def test_new_class_interfaces_expose_diagnostics_metadata():
    """原生矩阵法与 IBU 的类式接口返回与既有方法同型的诊断元数据。"""
    backend = _asymmetric_readout_backend()
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.measure(0, 0)
    circuit.measure(1, 1)
    counts = backend.run(circuit, shots=8192, seed_simulator=0).result().get_counts()

    icm = InverseConfusionMatrixMitigation()
    cal = calibrate_with_backend(icm, backend, [0, 1], shots=4096,
                                 run_options={'seed_simulator': 7})
    assert cal.success
    assert cal.fidelity > 0.5
    assert cal.matrix_condition_number > 1.0
    result = icm.mitigate(counts)
    assert result.method_name == "InverseConfusionMatrix"
    assert result.metadata["method_used"] == "inverse_confusion_matrix"
    assert "per_qubit_flip_rates" in result.metadata
    assert "inverse_matrix_condition" in result.metadata
    assert "projection_l2_distance" in result.metadata
    assert sum(result.mitigated_counts.values()) == pytest.approx(1.0)

    ibu = IBUMitigation()
    cal = calibrate_with_backend(ibu, backend, [0, 1], shots=4096,
                                 run_options={'seed_simulator': 7})
    assert cal.success
    assert cal.calibration_circuits == 2
    result = ibu.mitigate(counts)
    assert result.method_name == "IBU"
    assert result.metadata["method_used"] == "iterative_bayesian_unfolding"
    assert result.metadata["converged"]
    assert "forward_tvd" in result.metadata
    assert "build_seconds" in result.metadata
    assert sum(result.mitigated_counts.values()) == pytest.approx(1.0)

    with pytest.raises(RuntimeError):
        InverseConfusionMatrixMitigation().mitigate(counts)
    with pytest.raises(RuntimeError):
        IBUMitigation().mitigate(counts)


def test_class_mitigate_rejects_overwide_keys():
    """规范第 5 节:类式 mitigate 入口经 canonical_counts 拒绝超宽键。

    迁移类原实现会静默丢弃 idx >= dim 的键且仍计入分母(有偏);
    2026-11-19 修复后与离线层一致:尽早抛 ValueError。
    """
    backend = _asymmetric_readout_backend()
    cm = CompleteMatrixMitigation()
    calibrate_with_backend(cm, backend, [0, 1], shots=4096)
    with pytest.raises(ValueError):
        cm.mitigate({"100": 100})  # 3-bit key on 2 qubits

    bm = BayesianMitigation()
    calibrate_with_backend(bm, backend, [0, 1], shots=4096)
    with pytest.raises(ValueError):
        bm.mitigate({"100": 100})
