"""CTMP readout mitigation checks (unittest).

Mirrors tests/test_ibu.py: the offline cases drive both calibration and the
observed counts with exact synthetic assignment matrices, so no backend
execution is needed. The final test explicitly invokes the optional backend
adapter followed by spectator-conditioned fitting on Aer.
"""
import math
import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector

from diting_q.interfaces.rem import calibrate_with_backend
from diting_q.rem import (
    CTMPMitigation,
    ctmp_from_calibration,
    ctmp_mitigate,
    execute_with_ctmp,
    expectation_from_counts,
    generate_ctmp_calibration_circuits,
    mitigate_executor,
)
from diting_q.rem.ctmp_mitigation import covering_states, conditioned_assignment
from diting_q.rem.readout_utils import (canonical_counts, probability_vector,
                                          project_probability_simplex,
                                          vector_distribution, validate_qubits)
from diting_q.rem.synthetic_calibration import (normalize_assignment_matrices,
                                                  tensor_assignment_matrix)


def kron_assignment(matrices):
    """A[n-1] kron ... kron A[0] acting on c[n-1]...c[0] keys."""
    result = np.asarray([[1.0]])
    for matrix in reversed(matrices):
        result = np.kron(result, matrix)
    return result


def exact_calibration_data(matrices, weight=1_000_000.0):
    """Expected-count calibration samples for every prepared basis state."""
    full = kron_assignment(matrices)
    n = len(matrices)
    return {x: {y: float(full[y, x] * weight) for y in range(2**n)}
            for x in range(2**n)}


def synthetic_readout_executor(matrices, shots=100_000.0):
    """circuit -> counts 的合成 executor（无 backend）。

    校准电路（只含 x/measure）按制备态、数据电路按理想状态分布，都经
    Kronecker assignment matrix 加读错后返回定宽二进制键 counts。
    """
    n = len(matrices)
    full = kron_assignment(matrices)

    def executor(circuit):
        if circuit.num_qubits != n or circuit.num_clbits != n:
            raise ValueError("synthetic executor expects one clbit per qubit")
        prepared = 0
        calibration = True
        for inst in circuit.data:
            if inst.operation.name == "x":
                prepared |= 1 << circuit.find_bit(inst.qubits[0]).index
            elif inst.operation.name != "measure":
                calibration = False
        if calibration:
            ideal = np.zeros(2**n)
            ideal[prepared] = 1.0
        else:
            state = Statevector.from_instruction(
                circuit.remove_final_measurements(inplace=False))
            ideal = np.zeros(2**n)
            for key, prob in state.probabilities_dict().items():
                ideal[int(key, 2)] = prob
        observed = full @ ideal
        return {format(y, f"0{n}b"): float(observed[y] * shots) for y in range(2**n)}

    return executor


class CTMPOfflineTests(unittest.TestCase):
    def test_covering_states_cover_every_pair_pattern(self):
        for n in range(1, 7):
            states = covering_states(n)
            self.assertEqual(states, sorted(set(states)), n)
            for q in range(n):
                for r in range(q + 1, n):
                    covered = {((s >> q) & 1) + 2 * ((s >> r) & 1) for s in states}
                    self.assertEqual(covered, {0, 1, 2, 3}, (n, q, r))
        for bad in (0, -2, 2.5, True):
            with self.assertRaises(ValueError):
                covering_states(bad)

    def test_conditioned_assignment_matches_independent_product(self):
        a0 = np.array([[.90, .08], [.10, .92]])
        a1 = np.array([[.95, .12], [.05, .88]])
        a2 = np.array([[.87, .21], [.13, .79]])
        matrices = [a0, a1, a2]
        data = exact_calibration_data(matrices)
        for q, r in [(0, 1), (0, 2), (1, 2)]:
            got = conditioned_assignment(data, 3, (q, r))
            want = np.kron(matrices[r], matrices[q])
            np.testing.assert_allclose(got, want, atol=1e-12, err_msg=f"subset {(q, r)}")

    def test_conditioned_assignment_rejects_empty_columns(self):
        # Prepared 000, observed 010: the spectator qubit 1 is misread, so no
        # sample survives the subset-(0,) conditioning.
        with self.assertRaises(ValueError):
            conditioned_assignment({0b000: {0b010: 100.0}}, 3, (0,))

    def test_assignment_matrices_path_recovers_exact_distribution(self):
        matrices = {
            1: [np.array([[.92, .10], [.08, .90]])],
            2: [np.array([[.90, .08], [.10, .92]]),
                np.array([[.95, .12], [.05, .88]])],
            3: [np.array([[.90, .08], [.10, .92]]),
                np.array([[.95, .12], [.05, .88]]),
                np.array([[.87, .21], [.13, .79]])],
        }
        for n in (1, 2, 3):
            with self.subTest(n=n):
                method = CTMPMitigation(None)
                cal = method.calibrate(list(range(n)),
                                       assignment_matrices=matrices[n])
                self.assertTrue(cal.success)
                self.assertEqual(method.fit_diagnostics["source"],
                                 "independent_assignment_matrices")
                self.assertEqual(len(method.generator_terms), 2 * n)
                p_true = np.arange(1, 2**n + 1, dtype=float)
                p_true /= p_true.sum()
                full = kron_assignment(matrices[n])
                counts = {format(i, f"0{n}b"): float((full @ p_true)[i])
                          for i in range(2**n)}
                result = method.mitigate(counts)
                self.assertEqual(result.method_name, "CTMP")
                got = [result.mitigated_counts[format(i, f"0{n}b")]
                       for i in range(2**n)]
                np.testing.assert_allclose(got, p_true, atol=1e-5)
                self.assertEqual(result.metadata["method_used"],
                                 "ctmp_full_distribution_expm")
                self.assertAlmostEqual(sum(result.mitigated_counts.values()), 1.0)

    def test_assignment_matrices_respect_reversed_qubit_order(self):
        # qubits=[1,0]: matrix[0] acts on physical 1 (c[0]), matrix[1] on
        # physical 0 (c[1]), so the full assignment is kron(A0, A1).
        a0 = np.array([[.90, .08], [.10, .92]])
        a1 = np.array([[.95, .12], [.05, .88]])
        method = CTMPMitigation(None)
        cal = method.calibrate([1, 0], assignment_matrices=[a1, a0])
        self.assertTrue(cal.success)
        p_true = np.array([.3, .2, .1, .4])
        counts = {format(i, "02b"): float((np.kron(a0, a1) @ p_true)[i])
                  for i in range(4)}
        result = method.mitigate(counts)
        got = [result.mitigated_counts[format(i, "02b")] for i in range(4)]
        np.testing.assert_allclose(got, p_true, atol=1e-5)

    def test_calibration_counts_path_recovers_exact_distribution(self):
        matrices = {
            2: [np.array([[.90, .08], [.10, .92]]),
                np.array([[.95, .12], [.05, .88]])],
            3: [np.array([[.90, .08], [.10, .92]]),
                np.array([[.95, .12], [.05, .88]]),
                np.array([[.87, .21], [.13, .79]])],
        }
        for n in (2, 3):
            with self.subTest(n=n):
                data = exact_calibration_data(matrices[n])
                method = CTMPMitigation(None)
                cal = method.calibrate(list(range(n)), calibration_counts=data)
                self.assertTrue(cal.success)
                self.assertEqual(cal.calibration_circuits, len(data))
                self.assertEqual(method.fit_diagnostics["source"],
                                 "spectator_conditioned_calibration")
                expected_terms = 4 * n * (n - 1) // 2 + 2 * n
                self.assertEqual(len(method.generator_terms), expected_terms)
                p_true = np.arange(1, 2**n + 1, dtype=float)
                p_true /= p_true.sum()
                full = kron_assignment(matrices[n])
                counts = {format(i, f"0{n}b"): float((full @ p_true)[i])
                          for i in range(2**n)}
                result = method.mitigate(counts)
                got = [result.mitigated_counts[format(i, f"0{n}b")]
                       for i in range(2**n)]
                np.testing.assert_allclose(got, p_true, atol=1e-5)

    def test_explicit_generator_terms_operator_and_trace(self):
        terms = [
            {"qubits": (0,), "source": 0, "target": 1, "rate": 0.5},
            {"qubits": (1,), "source": 1, "target": 0, "rate": 0.3},
            {"qubits": (0, 1), "source": 0, "target": 3, "rate": 0.2},
            {"qubits": (0, 1), "source": 1, "target": 2, "rate": 0.0},
        ]
        method = CTMPMitigation(None)
        cal = method.calibrate([0, 1], generator_terms=terms)
        self.assertTrue(cal.success)
        self.assertEqual(method.fit_diagnostics["source"], "explicit_generator")
        self.assertEqual(len(method.generator_terms), 4)
        operator, trace = method.generator_operator()
        self.assertEqual(operator.shape, (4, 4))
        self.assertAlmostEqual(trace, -(0.5 * 2 + 0.3 * 2 + 0.2))
        v = np.arange(1.0, 5.0)
        np.testing.assert_allclose(operator @ v,
                                   [0.2, 1.7, -2.4, 0.5], atol=1e-12)
        # Generator columns sum to zero: G^T @ 1 = 0.
        np.testing.assert_allclose(operator.rmatvec(np.ones(4)), 0.0, atol=1e-12)
        w = np.array([2.0, -1.0, 0.5, 3.0])
        self.assertAlmostEqual(float(v @ (operator.rmatvec(w))),
                               float((operator @ v) @ w))
        from scipy.sparse.linalg import expm_multiply
        # exp(-G) is column-stochastic: exp(-G^T) @ 1 = 1.
        np.testing.assert_allclose(
            expm_multiply(-operator.T, np.ones(4), traceA=-trace),
            np.ones(4), atol=1e-9)

    def test_invalid_generator_terms_are_rejected(self):
        cases = [
            {"qubits": (0,), "source": 0, "target": 1, "rate": -0.5},
            {"qubits": (0, 1, 2), "source": 0, "target": 7, "rate": 0.1},
            {"qubits": (0, 1), "source": 0, "target": 1, "rate": 0.1},
            {"qubits": (5,), "source": 0, "target": 1, "rate": 0.1},
            {"qubits": (0,), "source": 1.5, "target": 0, "rate": 0.1},
            {"qubits": (0,), "source": 0, "target": 1, "rate": np.inf},
            {"qubits": (0, 0), "source": 0, "target": 3, "rate": 0.1},
        ]
        for term in cases:
            with self.assertRaises(ValueError, msg=term):
                CTMPMitigation(None).calibrate([0, 1, 2], generator_terms=[term])

    def test_singular_and_complex_log_rejections(self):
        singular = [[1.0, 1.0], [0.0, 0.0]]   # column-stochastic but singular
        permutation = [[0.0, 1.0], [1.0, 0.0]]  # complex matrix logarithm
        for bad in (singular, permutation):
            with self.assertRaises(ValueError):
                CTMPMitigation(None).calibrate([0], assignment_matrices=[bad])

    def test_mutually_exclusive_and_missing_models(self):
        method = CTMPMitigation(None)
        with self.assertRaises(ValueError):
            method.calibrate([0, 1],
                             generator_terms=[{"qubits": (0,), "source": 0,
                                               "target": 1, "rate": 0.1}],
                             assignment_matrices=[np.eye(2), np.eye(2)])
        with self.assertRaises(ValueError):
            CTMPMitigation(None).calibrate([0, 1])  # no model, no backend

    def test_mitigate_and_generator_require_calibration(self):
        method = CTMPMitigation(None)
        with self.assertRaises(RuntimeError):
            method.generator_operator()
        with self.assertRaises(RuntimeError):
            method.mitigate({"00": 100})

    def test_duplicate_prepared_state_is_rejected(self):
        data = {0: {0: 100.0}, "0": {0: 100.0}}
        with self.assertRaises(ValueError):
            CTMPMitigation(None).calibrate([0], calibration_counts=data)

    def test_quasi_distribution_metadata(self):
        method = CTMPMitigation(None)
        method.calibrate([0], assignment_matrices=[np.eye(2)])
        result = method.mitigate({"0": 300, "1": 100}, include_quasi=True)
        quasi = result.metadata["quasi_distribution"]
        self.assertEqual(set(quasi), {"0", "1"})
        self.assertAlmostEqual(sum(quasi.values()),
                               result.metadata["quasi_sum"])
        self.assertGreaterEqual(result.metadata["negative_mass_before_projection"], 0.0)

    def test_cost_estimate(self):
        method = CTMPMitigation(None)
        cost = method.estimate_cost(3)
        self.assertEqual(cost["calibration_circuits"], len(covering_states(3)))
        self.assertAlmostEqual(cost["memory_mb"], 8 * 8 / 1024**2)


class CTMPReadoutUtilsTests(unittest.TestCase):
    def test_canonical_counts_merges_equivalent_keys(self):
        self.assertEqual(canonical_counts({"0x2": 1, "10": 1, 2: 1}, 2),
                         {"10": 3.0})
        self.assertEqual(canonical_counts({"1 0": 1, "0b10": 2}, 2), {"10": 3.0})
        # Delegated to diting_q.distributions: '_' separators are accepted.
        self.assertEqual(canonical_counts({"1_0": 1}, 2), {"10": 1.0})
        # Zero-weight entries are retained without changing the total mass.
        self.assertEqual(canonical_counts({"0": 0, "1": 1}, 1), {"0": 0.0, "1": 1.0})

    def test_canonical_counts_rejects_invalid_input(self):
        for bad in ({"102": 1}, {"111": 1}, {"0": -1}, {4: 1}, {True: 1},
                    {"0": float("nan")}, {"x": 1}, {}):
            with self.assertRaises(ValueError, msg=bad):
                canonical_counts(bad, 2)
        with self.assertRaises(TypeError):
            canonical_counts({1.5: 1}, 2)
        with self.assertRaises(TypeError):
            canonical_counts([("0", 1)], 2)
        with self.assertRaises(ValueError):
            canonical_counts({"0": 1}, 0)

    def test_probability_and_distribution_vectors(self):
        np.testing.assert_allclose(probability_vector({"01": 1, "11": 1}, 2),
                                   [0.0, 0.5, 0.0, 0.5])
        np.testing.assert_allclose(probability_vector({"00": 25, "10": 75}, 2),
                                   [0.25, 0.0, 0.75, 0.0])
        self.assertEqual(vector_distribution(np.arange(4.0), 2),
                         {"00": 0.0, "01": 1.0, "10": 2.0, "11": 3.0})

    def test_project_probability_simplex(self):
        np.testing.assert_array_equal(project_probability_simplex([2e20, 1e20, -3e20]),
                                      [1, 0, 0])
        np.testing.assert_allclose(project_probability_simplex([-.1, .3, .8]),
                                   [0.0, .25, .75])
        for bad in ([np.nan, 0.0], [[1.0, 0.0], [0.0, 1.0]], [np.inf, 0.0]):
            with self.assertRaises(ValueError):
                project_probability_simplex(bad)

    def test_validate_qubits(self):
        self.assertEqual(validate_qubits([2, 0]), [2, 0])
        for bad in ([], [0, 0], [-1], [True], [0, 1.5], ["0"]):
            with self.assertRaises(ValueError):
                validate_qubits(bad)

    def test_assignment_matrix_utilities(self):
        a0 = np.array([[.90, .08], [.10, .92]])
        a1 = np.array([[.95, .12], [.05, .88]])
        np.testing.assert_allclose(tensor_assignment_matrix([a0, a1]),
                                   np.kron(a1, a0))
        normalized = normalize_assignment_matrices([a0, a1], 2)
        self.assertEqual(len(normalized), 2)
        for bad in ([[a0]], [a0, a0, a0], [np.zeros((2, 2))],
                    [np.array([[.9, .1], [.1, .7]])], [np.array([[1, 0], [np.nan, 1]])]):
            with self.assertRaises(ValueError):
                normalize_assignment_matrices(bad, 2)


class CTMPBackendAdapterTests(unittest.TestCase):
    def test_explicit_adapter_and_mitigation_on_aer(self):
        """End-to-end explicit adapter, pair fitting and mitigation."""
        backend = AerSimulator()
        circuit = QuantumCircuit(3, 3)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.x(2)
        circuit.measure(range(3), range(3))
        counts = backend.run(circuit, shots=16384,
                             seed_simulator=7).result().get_counts()
        ideal = Statevector.from_instruction(
            circuit.remove_final_measurements(inplace=False)).probabilities_dict()

        method = CTMPMitigation()
        cal = calibrate_with_backend(method, backend, [0, 1, 2], shots=4096,
                                      run_options={'seed_simulator': 3})
        self.assertTrue(cal.success)
        self.assertEqual(cal.calibration_circuits, len(covering_states(3)))
        self.assertEqual(method.fit_diagnostics["source"],
                         "spectator_conditioned_calibration")
        result = method.mitigate(counts)

        def fidelity(distribution):
            return sum(math.sqrt(ideal.get(key, 0.0) * distribution.get(key, 0.0))
                       for key in ideal) ** 2

        raw = {key: value / 16384 for key, value in counts.items()}
        # Noiseless backend: mitigation must not make the distribution worse.
        self.assertGreaterEqual(fidelity(result.mitigated_counts),
                                fidelity(raw) - 1e-3)
        self.assertAlmostEqual(fidelity(result.mitigated_counts),
                               fidelity(raw), delta=1e-2)


class CTMPOfflineLayerTests(unittest.TestCase):
    """CTMP 离线函数层（与原生 rem 同化的 generate/estimate/mitigate/execute）。

    全部走合成 executor（无 backend 执行），对应 ADDING_A_TECHNIQUE.md 第
    3/5/7 节的离线优先边界、错误契约与 execute 一致性要求。
    """

    A0 = np.array([[.90, .08], [.10, .92]])
    A1 = np.array([[.95, .12], [.05, .88]])
    A2 = np.array([[.87, .21], [.13, .79]])

    def test_generate_ctmp_calibration_circuits_structure(self):
        for n in (1, 2, 3):
            with self.subTest(n=n):
                circuits, states = generate_ctmp_calibration_circuits(n)
                self.assertEqual(states, covering_states(n))
                self.assertEqual(len(circuits), len(states))
                for qc, state in zip(circuits, states):
                    self.assertEqual(qc.num_qubits, n)
                    self.assertEqual(qc.num_clbits, n)
                    xs = [qc.find_bit(inst.qubits[0]).index
                          for inst in qc.data if inst.operation.name == "x"]
                    self.assertEqual(
                        set(xs), {q for q in range(n) if (state >> q) & 1})
                    meas = [(qc.find_bit(inst.qubits[0]).index,
                             qc.find_bit(inst.clbits[0]).index)
                            for inst in qc.data if inst.operation.name == "measure"]
                    self.assertEqual(meas, [(q, q) for q in range(n)])
        with self.assertRaises(ValueError):
            generate_ctmp_calibration_circuits(0)

    def test_offline_steps_recover_exact_distribution(self):
        for n, matrices in {2: [self.A0, self.A1],
                            3: [self.A0, self.A1, self.A2]}.items():
            with self.subTest(n=n):
                states = covering_states(n)
                full = kron_assignment(matrices)
                counts_list = [{format(y, f"0{n}b"): float(full[y, s] * 1e6)
                                for y in range(2**n)} for s in states]
                model = ctmp_from_calibration(list(range(n)), counts_list, states, n)
                self.assertTrue(model.is_calibrated)
                self.assertEqual(model.fit_diagnostics["source"],
                                 "spectator_conditioned_calibration")

                p_true = np.arange(1, 2**n + 1, dtype=float)
                p_true /= p_true.sum()
                noisy = {format(i, f"0{n}b"): float((full @ p_true)[i])
                         for i in range(2**n)}
                dist = ctmp_mitigate(noisy, model)
                got = [dist[format(i, f"0{n}b")] for i in range(2**n)]
                np.testing.assert_allclose(got, p_true, atol=1e-5)
                self.assertAlmostEqual(sum(dist.values()), 1.0)

                # 与类式 calibration_counts 路径逐位一致（同一委托实现）。
                method = CTMPMitigation(None)
                method.calibrate(list(range(n)),
                                 calibration_counts=exact_calibration_data(matrices))
                np.testing.assert_allclose(
                    got,
                    [method.mitigate(noisy).mitigated_counts[format(i, f"0{n}b")]
                     for i in range(2**n)],
                    atol=1e-15)

    def test_offline_error_contract(self):
        circuits, states = generate_ctmp_calibration_circuits(2)
        with self.assertRaises(ValueError):
            ctmp_from_calibration([0, 1], [{"00": 100}], states, 2)  # 长度不符
        with self.assertRaises(ValueError):
            ctmp_from_calibration([0], [{"00": 100}] * 4, states, 2)  # qubits 长度不符
        with self.assertRaises(ValueError):
            ctmp_from_calibration([0, 1], [{"00": 100}] * 4, [0, 4, 1, 2], 2)  # 越界
        # 退化数据（全部测得 00）无法成对拟合 → ValueError（迁移类护栏）。
        with self.assertRaises(ValueError):
            ctmp_from_calibration([0, 1], [{"00": 100}] * 4, states, 2)
        full = kron_assignment([self.A0, self.A1])
        counts_list = [{format(y, "02b"): float(full[y, s] * 1e6)
                        for y in range(4)} for s in states]
        model = ctmp_from_calibration([0, 1], counts_list, states, 2)
        with self.assertRaises(TypeError):
            ctmp_mitigate([("00", 1)], model)  # counts 非 dict
        with self.assertRaises(TypeError):
            ctmp_mitigate({"00": 1}, "not a model")  # 模型类型错误
        with self.assertRaises(TypeError):
            execute_with_ctmp("not a circuit", lambda c: {})
        with self.assertRaises(TypeError):
            execute_with_ctmp(circuits[0], "not callable")

    def test_execute_with_ctmp_thin_wrapper_and_input_invariance(self):
        import diting_q

        bell = QuantumCircuit(2, 2)
        bell.h(0)
        bell.cx(0, 1)
        bell.measure(0, 0)
        bell.measure(1, 1)
        executor = synthetic_readout_executor([self.A0, self.A1])
        qasm_before = diting_q.io.dumps_qasm(bell)

        one_shot = execute_with_ctmp(bell, executor)
        # 一条龙与离线分步数值一致（规范第 7.7 节）。
        circuits, states = generate_ctmp_calibration_circuits(2)
        model = ctmp_from_calibration([0, 1], [executor(c) for c in circuits],
                                      states, 2)
        manual = ctmp_mitigate(executor(bell), model)
        self.assertEqual(one_shot, manual)
        self.assertAlmostEqual(sum(one_shot.values()), 1.0)

        # 缓解后经典保真度优于原始分布。
        ideal = {"00": 0.5, "11": 0.5}
        raw = executor(bell)
        raw_dist = {k: v / sum(raw.values()) for k, v in raw.items()}

        def fidelity(distribution):
            return sum(math.sqrt(ideal.get(key, 0.0) * distribution.get(key, 0.0))
                       for key in ideal) ** 2

        self.assertGreater(fidelity(one_shot), fidelity(raw_dist))
        # 输入电路不被原地修改（规范第 5 节）。
        self.assertEqual(diting_q.io.dumps_qasm(bell), qasm_before)

    def test_mitigate_executor_ctmp_unified_combo_seam(self):
        """mitigate_executor(method="ctmp") 与离线分步一致且缓解改善。"""
        bell = QuantumCircuit(2, 2)
        bell.h(0)
        bell.cx(0, 1)
        bell.measure(0, 0)
        bell.measure(1, 1)
        executor = synthetic_readout_executor([self.A0, self.A1])

        float_exec = mitigate_executor(executor, pauli="ZZ", method="ctmp")
        value = float_exec(bell)
        manual = expectation_from_counts(execute_with_ctmp(bell, executor), "ZZ")
        self.assertAlmostEqual(value, manual)
        raw = expectation_from_counts(executor(bell), "ZZ")
        self.assertLess(abs(value - 1.0), abs(raw - 1.0))
        with self.assertRaises(ValueError):
            mitigate_executor(executor, method="bogus", pauli="ZZ")


if __name__ == "__main__":
    unittest.main()
