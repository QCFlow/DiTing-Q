# SPDX-License-Identifier: GPL-3.0-only
"""在 FakeManilaV2 上训练并测试 QEMOS 风格 ML 误差缓解。

运行：``python -m diting_q.examples.ml_demo``。训练与测试线路严格分开；模型只看
编译后线路特征和带噪 counts，不读取测试线路的理想结果。
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

import diting_q
from diting_q.ml import (
    TrainingSample,
    combine_results,
    execute_with_ml,
    hellinger_distance,
    noise_profile_from_backend,
    train_random_forest,
)

SHOTS = 4_000
LAYOUT = [0, 1]
SEED = 3407


def _circuit(theta: float, phi: float, variant: int) -> QuantumCircuit:
    circuit = QuantumCircuit(2)
    circuit.ry(theta, 0)
    circuit.rx(phi, 1)
    circuit.cx(0, 1)
    if variant % 2:
        circuit.rz(0.5 * theta - 0.25 * phi, 1)
        circuit.sx(0)
    if variant % 3 == 0:
        circuit.cx(0, 1)
        circuit.ry(0.3 * phi, 0)
    return circuit


def _ideal_distribution(circuit: QuantumCircuit) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in Statevector.from_instruction(circuit).probabilities_dict().items()
    }


def _compile(circuit: QuantumCircuit, backend) -> QuantumCircuit:
    measured = circuit.copy()
    measured.measure_all()
    return transpile(
        measured,
        backend=backend,
        initial_layout=LAYOUT,
        optimization_level=0,
        seed_transpiler=SEED,
    )


def _run_batch(simulator, circuits: list[QuantumCircuit]) -> list[dict]:
    result = simulator.run(
        circuits,
        shots=SHOTS,
        seed_simulator=SEED,
    ).result().get_counts()
    return [result] if isinstance(result, dict) else list(result)


def main() -> None:
    fake = FakeManilaV2()
    simulator = AerSimulator.from_backend(fake)
    profile = noise_profile_from_backend(fake)
    rng = np.random.default_rng(SEED)

    logical_train = [
        _circuit(rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi), index)
        for index in range(64)
    ]
    logical_test = [
        _circuit(rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi), index + 100)
        for index in range(20)
    ]
    compiled_train = [_compile(circuit, fake) for circuit in logical_train]
    compiled_test = [_compile(circuit, fake) for circuit in logical_test]
    noisy_train = _run_batch(simulator, compiled_train)
    noisy_test = _run_batch(simulator, compiled_test)

    samples = [
        TrainingSample(compiled, noisy, _ideal_distribution(logical), profile)
        for logical, compiled, noisy in zip(logical_train, compiled_train, noisy_train)
    ]
    model = train_random_forest(
        samples,
        n_estimators=200,
        max_depth=10,
        random_state=SEED,
    )

    raw_distances = []
    mitigated_distances = []
    improved = 0
    for logical, compiled, noisy in zip(logical_test, compiled_test, noisy_test):
        ideal = _ideal_distribution(logical)
        mitigated = combine_results(
            noisy,
            circuit=compiled,
            model=model,
            noise_profile=profile,
        )
        raw_h = hellinger_distance(ideal, noisy)
        mitigated_h = hellinger_distance(ideal, mitigated)
        raw_distances.append(raw_h)
        mitigated_distances.append(mitigated_h)
        improved += mitigated_h < raw_h

    # 便利入口必须与同一离线 combine 步骤完全一致，且不得修改输入线路。
    probe = compiled_test[0]
    before = probe.copy()
    direct = combine_results(
        noisy_test[0], circuit=probe, model=model, noise_profile=profile
    )
    wrapped = execute_with_ml(
        probe,
        lambda _: noisy_test[0],
        model=model,
        noise_profile=profile,
    )
    assert direct == wrapped
    assert probe == before

    raw_mean = float(np.mean(raw_distances))
    mitigated_mean = float(np.mean(mitigated_distances))
    print(f"diting_q {diting_q.__version__} | {profile.name} | shots={SHOTS}")
    print(f"训练线路={len(samples)}, 独立测试线路={len(logical_test)}, 特征维度=18")
    print(f"平均 Hellinger 距离: raw={raw_mean:.6f}, ML={mitigated_mean:.6f}")
    print(f"改善线路: {improved}/{len(logical_test)}")
    print(f"平均误差变化: {(1.0 - mitigated_mean / raw_mean) * 100:.1f}%")

    assert mitigated_mean < raw_mean, "ML-QEM 在独立测试集上未降低平均误差"
    assert improved >= len(logical_test) // 2, "改善的独立测试线路不足一半"
    print("ML-QEM Fake 后端自检通过")


if __name__ == "__main__":
    main()
