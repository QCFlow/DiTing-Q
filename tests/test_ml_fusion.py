# SPDX-License-Identifier: GPL-3.0-only
"""Offline regression checks for the fused ML algorithm and platform contracts.

Run from the repository root: python -m unittest discover -s tests -v
No credentials, vendor SDK, network, or hardware allocation are used.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit_aer import AerSimulator

from diting_q.interfaces import QiskitExecutor, TianyanExecutor
from diting_q.ml import (
    FEATURE_NAMES, FEATURE_NAMES_2666, FEATURE_NAMES_CZ, NoiseProfile, TrainingSample,
    build_training_data, collect_training_samples, combine_results, encode_features,
    evaluate_model, execute_with_ml, feature_names, generate_training_circuits,
    hellinger_distance, ideal_probabilities, load_legacy_samples, load_model,
    load_samples, noise_profile_from_tianyan, save_model, save_samples,
    split_samples, train_and_evaluate, train_random_forest,
)
from diting_q.ml.dataset import circuit_fingerprint


def circuit(theta):
    qc = QuantumCircuit(2, 2)
    qc.ry(theta, 0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def sample(theta):
    qc = circuit(theta)
    ideal = ideal_probabilities(qc)
    noisy = {format(i, '02b'): 0.85 * ideal.get(format(i, '02b'), 0) + 0.15 / 4 for i in range(4)}
    return TrainingSample(qc, noisy, ideal, NoiseProfile({('ry', (0,)): .01, ('cx', (0, 1)): .03}))


class TestFeatures(unittest.TestCase):
    def test_old_schema_unchanged(self):
        s = sample(.7)
        matrix, states = encode_features(s.circuit, s.noisy_counts, s.noise_profile)
        self.assertEqual(matrix.shape, (4, 18))
        self.assertEqual(len(FEATURE_NAMES), 18)
        np.testing.assert_allclose(matrix[:, 0], .04)
        self.assertEqual(states, ['00', '01', '10', '11'])

    def test_2666_schema_and_order(self):
        qc = QuantumCircuit(2, 2)
        qc.rx(np.pi / 2, 0)
        qc.ry(.4, 1)
        qc.rz(.8, 0)
        qc.h(1)
        qc.cx(1, 0)
        qc.measure([0, 1], [0, 1])
        profile = NoiseProfile({('rx', (0,)): .01, ('ry', (1,)): .02, ('rz', (0,)): .03,
                                ('h', (1,)): .04, ('cx', (1, 0)): .05,
                                ('cx', (0, 1)): .9})
        matrix, _ = encode_features(qc, {'10': 7, '00': 3}, profile, feature_set='mitigation2666')
        self.assertEqual(matrix.shape, (4, 22))
        self.assertEqual(len(FEATURE_NAMES_2666), 22)
        np.testing.assert_allclose(matrix[0, :5], [.01, .02, .03, .04, .05])
        # Source gate-count order is sorted(cx,rz,sx,x); last columns are p,b,n.
        np.testing.assert_allclose(matrix[0, 5:9], [.01, .01, 0, 0])
        np.testing.assert_allclose(matrix[2, -3:], [.7, .02, .02])

    def test_ideal_never_selects_feature_support(self):
        s = sample(.7)
        a = TrainingSample(s.circuit, {'00': 1}, {'11': 1}, s.noise_profile)
        b = TrainingSample(s.circuit, {'00': 1}, {'10': 1}, s.noise_profile)
        xa, _ = build_training_data([a], include_all_states=False, feature_set='mitigation2666')
        xb, _ = build_training_data([b], include_all_states=False, feature_set='mitigation2666')
        np.testing.assert_array_equal(xa, xb)
        self.assertEqual(xa.shape[0], 1)

    def test_invalid_feature_configuration(self):
        with self.assertRaises(ValueError):
            feature_names('unknown')
        with self.assertRaises(ValueError):
            feature_names('mitigation2666', ['cx'] * 5)

    def test_invalid_counts_and_parameter(self):
        s = sample(.7)
        for counts in ({}, {'00': -1}, {'00': float('nan')}, {'000': 1}):
            with self.assertRaises(ValueError):
                encode_features(s.circuit, counts, s.noise_profile)
        with self.assertRaises(TypeError):
            encode_features(s.circuit, [], s.noise_profile)

    def test_nonunitary_and_dynamic_rejected(self):
        for kind in ('reset', 'mid'):
            qc = QuantumCircuit(1, 1)
            if kind == 'reset':
                qc.reset(0)
            else:
                qc.measure(0, 0)
                qc.x(0)
            with self.assertRaises(ValueError):
                ideal_probabilities(qc)
        from qiskit.circuit import Parameter
        qc = QuantumCircuit(1)
        qc.rx(Parameter('a'), 0)
        with self.assertRaises(ValueError):
            ideal_probabilities(qc)


class TestCZFeatures(unittest.TestCase):
    def test_cz_counts_and_errors_use_executed_physical_edges(self):
        qc = QuantumCircuit(8, 2)
        qc.sx(5)
        qc.x(2)
        qc.rz(.2, 5)
        qc.cz(5, 2)
        qc.cz(2, 7)
        qc.cz(5, 2)
        qc.measure(5, 1)
        qc.measure(2, 0)
        profile = NoiseProfile(
            {('sx', (5,)): .01, ('x', (2,)): .02, ('rz', (5,)): .9,
             ('cz', (5, 2)): .03, ('cz', (2, 7)): .04, ('cz', (0, 1)): .99},
            {5: .05, 2: .06, 7: .8},
        )
        matrix, states = encode_features(qc, {'10': 7, '00': 3}, profile,
                                         feature_set='qemos_cz_v1')
        names = feature_names('qemos_cz_v1')
        self.assertEqual(names, FEATURE_NAMES_CZ)
        self.assertEqual(matrix.shape, (4, 20))
        self.assertEqual(states, ['00', '01', '10', '11'])
        # The repeated CZ is counted twice. Unused-edge and unmeasured-qubit
        # calibrations must not enter the feature, nor virtual RZ gate error.
        np.testing.assert_allclose(matrix[:, names.index('gate_count_cz')], .03)
        np.testing.assert_allclose(matrix[:, names.index('gate_error_cz')], .1)
        np.testing.assert_allclose(matrix[:, names.index('accumulated_error')], .24)
        np.testing.assert_allclose(matrix[2, -3:], [.7, .02, .02])
        old, _ = encode_features(qc, {'10': 7, '00': 3}, profile)
        np.testing.assert_array_equal(matrix[:, :15], old[:, :15])
        np.testing.assert_array_equal(matrix[:, -3:], old[:, -3:])

    def test_cz_calibration_is_required_not_replaced_by_cx_or_other_edges(self):
        qc = QuantumCircuit(4, 2)
        qc.cz(3, 1)
        qc.measure([3, 1], [0, 1])
        for errors in ({}, {('cx', (3, 1)): .02}, {('cz', (0, 1)): .02},
                       {('cz', (1, 3)): .02}):
            with self.subTest(errors=errors):
                with self.assertRaisesRegex(ValueError, 'Missing CZ calibration.*3, 1'):
                    encode_features(qc, {'00': 1}, NoiseProfile(errors),
                                    feature_set='qemos_cz_v1')
        # A reported zero is different from an absent calibration entry.
        features, _ = encode_features(qc, {'00': 1}, NoiseProfile({('cz', (3, 1)): 0.}),
                                      feature_set='qemos_cz_v1')
        np.testing.assert_allclose(features[:, FEATURE_NAMES_CZ.index('gate_error_cz')], 0.)

    def test_no_cz_circuit_needs_no_cz_calibration(self):
        qc = QuantumCircuit(1, 1)
        qc.measure(0, 0)
        features, _ = encode_features(qc, {'0': 1}, NoiseProfile(), feature_set='qemos_cz_v1')
        self.assertEqual(features.shape, (2, 20))
        for name in ('gate_count_cz', 'gate_error_cz'):
            np.testing.assert_array_equal(features[:, FEATURE_NAMES_CZ.index(name)], 0.)

    def test_native_cz_training_residual_inference_and_model_roundtrip(self):
        def native_sample(theta):
            logical = circuit(theta)
            prepared = transpile(logical, basis_gates=['rz', 'sx', 'x', 'cz'],
                                 optimization_level=0, seed_transpiler=3407)
            ideal = ideal_probabilities(prepared)
            noisy = {format(i, '02b'): .8 * ideal.get(format(i, '02b'), 0.) + .05
                     for i in range(4)}
            profile = NoiseProfile({('cz', (0, 1)): .03}, {0: .02, 1: .02})
            return TrainingSample(prepared, noisy, ideal, profile)

        training = [native_sample(t) for t in (.1, .4, .8, 1.2, 1.8, 2.4)]
        held = native_sample(.6)
        matrix, labels = build_training_data(training, feature_set='qemos_cz_v1',
                                             training_target='residual')
        self.assertEqual(matrix.shape, (24, 20))
        np.testing.assert_allclose(labels[:4],
                                   [training[0].ideal_counts.get(format(i, '02b'), 0.)
                                    - matrix[i, -3] for i in range(4)])
        model = train_random_forest(training, feature_set='qemos_cz_v1', n_estimators=8,
                                    training_target='residual', probability_constraint='simplex',
                                    random_state=3407, n_jobs=1)
        report = evaluate_model(model, [held])
        self.assertEqual(model.n_features_in_, 20)
        with tempfile.TemporaryDirectory() as root:
            path = save_model(model, Path(root) / 'cz.pkl')
            restored = load_model(path, trusted=True)
            self.assertEqual(evaluate_model(restored, [held]), report)
            metadata = json.loads(Path(str(path) + '.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['feature_set'], 'qemos_cz_v1')
            self.assertEqual(metadata['feature_names'], list(FEATURE_NAMES_CZ))
        mitigated = report['circuits'][0]['mitigated']
        self.assertAlmostEqual(sum(mitigated.values()), 1.)
        self.assertTrue(all(np.isfinite(p) and p >= 0 for p in mitigated.values()))
        with self.assertRaisesRegex(ValueError, 'Feature schema/order'):
            combine_results(held.noisy_counts, circuit=held.circuit, model=model,
                            noise_profile=held.noise_profile, feature_set='qemos18')
        changed = TrainingSample(held.circuit, held.noisy_counts, {'01': 1.}, held.noise_profile)
        self.assertEqual(evaluate_model(model, [changed])['circuits'][0]['mitigated'], mitigated)


class TestReferencesAndDatasets(unittest.TestCase):
    def test_sparse_physical_and_classical_mapping(self):
        qc = QuantumCircuit(287, 3)
        qc.x(110)
        qc.measure(110, 2)
        qc.measure(119, 0)
        self.assertEqual(ideal_probabilities(qc), {'100': 1.0})
        copy = qc.copy()
        ideal_probabilities(qc)
        self.assertEqual(copy, qc)

    def test_partial_measurement_matches_aer(self):
        qc = QuantumCircuit(3, 2)
        qc.x(2)
        qc.h(0)
        qc.measure(2, 0)
        qc.measure(0, 1)
        self.assertEqual(set(ideal_probabilities(qc)), {'01', '11'})
        result = AerSimulator().run(qc, shots=3000, seed_simulator=1).result().get_counts()
        self.assertLess(hellinger_distance(ideal_probabilities(qc), result), .03)

    def test_circuit_generation_reproducible_and_validated(self):
        first = generate_training_circuits([1, 2], num_circuits=3, random_state=4)
        second = generate_training_circuits([1, 2], num_circuits=3, random_state=4)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        with self.assertRaises(ValueError):
            generate_training_circuits([0])
        with self.assertRaises(ValueError):
            generate_training_circuits([2], min_depth=4, max_depth=2)
        with self.assertRaises(ValueError):
            generate_training_circuits([2], num_circuits=0)

    def test_json_roundtrip(self):
        samples = [sample(.3), sample(.9)]
        with tempfile.TemporaryDirectory() as root:
            path = save_samples(samples, Path(root) / 'samples.json')
            recovered = load_samples(path)
        self.assertEqual([circuit_fingerprint(s.circuit) for s in samples],
                         [circuit_fingerprint(s.circuit) for s in recovered])
        self.assertEqual(samples[0].noise_profile, recovered[0].noise_profile)
        np.testing.assert_allclose(list(samples[0].noisy_counts.values()),
                                   list(recovered[0].noisy_counts.values()), rtol=1e-14)

    def test_native_sx_roundtrip_preserves_measurement_map(self):
        from diting_q.io import dump_qasm, load_qasm, dumps_qasm, loads_qasm
        qc = QuantumCircuit(3, 2)
        qc.sx(0)
        qc.sxdg(1)
        qc.rz(.23, 1)
        qc.cx(0, 1)
        qc.measure(0, 1)
        qc.measure(1, 0)
        ideal = ideal_probabilities(qc)
        record = TrainingSample(qc, ideal, ideal, NoiseProfile())
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            saved = load_samples(save_samples([record], root / 'native.json'))[0]
            dump_qasm(qc, root / 'native.qasm')
            legacy = root / 'legacy.json'
            legacy.write_text(json.dumps([{'circuit': qasm2.dumps(qc),
                'ideal_exp_value': ideal, 'noisy_exp_values_1': ideal}]))
            legacy_record = load_legacy_samples(legacy, noise_profile=NoiseProfile())[0]
            for restored in (saved.circuit, load_qasm(root / 'native.qasm'),
                             loads_qasm(dumps_qasm(qc)), legacy_record.circuit):
                self.assertEqual(circuit_fingerprint(restored), circuit_fingerprint(qc))
                self.assertEqual(restored.count_ops(), qc.count_ops())
                self.assertEqual(ideal_probabilities(restored), ideal)

    def test_legacy_plain_data_import_and_normalization(self):
        entry = {'circuit': qasm2.dumps(circuit(.8)), 'ideal_exp_value': {'00': 100},
                 'noisy_exp_values_1': {'00': 8, '11': 2}}
        with tempfile.TemporaryDirectory() as root:
            for suffix in ('.pk', '.json'):
                path = Path(root) / ('legacy' + suffix)
                path.write_bytes(pickle.dumps([entry])) if suffix == '.pk' else path.write_text(json.dumps([entry]))
                result = load_legacy_samples(path, noise_profile=NoiseProfile())
                self.assertEqual(result[0].ideal_counts, {'00': 1.})
                self.assertEqual(result[0].noisy_counts, {'00': .8, '11': .2})

    def test_legacy_loader_blocks_objects(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'object.pk'
            path.write_bytes(pickle.dumps(Path('never-executed')))
            with self.assertRaises(ValueError):
                load_legacy_samples(path, noise_profile=NoiseProfile())

    def test_duplicate_circuits_stay_together(self):
        data = [sample(.2), sample(.4), sample(.6), sample(.2)]
        train, test = split_samples(data, random_state=2)
        self.assertFalse({circuit_fingerprint(s.circuit) for s in train}
                         & {circuit_fingerprint(s.circuit) for s in test})
        self.assertEqual(len(train) + len(test), 4)
        with self.assertRaises(ValueError):
            split_samples([data[0], data[0]])


class TestTrainingAndTesting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = [sample(x) for x in (.1, .4, .8, 1.2, 1.6, 2., 2.4, 2.8)]
        cls.test = [sample(.6), sample(1.9)]
        cls.model = train_random_forest(cls.train, feature_set='mitigation2666',
                                       n_estimators=20, random_state=123, n_jobs=1)

    def test_train_save_reload_evaluate(self):
        report = evaluate_model(self.model, self.test)
        with tempfile.TemporaryDirectory() as root:
            path = save_model(self.model, Path(root) / 'model.pkl')
            with self.assertRaises(ValueError):
                load_model(path)
            restored = load_model(path, trusted=True)
            self.assertEqual(report, evaluate_model(restored, self.test))
            self.assertEqual(len(json.loads(Path(str(path) + '.json').read_text())['feature_names']), 22)
        self.assertEqual(report['summary']['num_circuits'], 2)
        for row in report['circuits']:
            self.assertAlmostEqual(sum(row['mitigated'].values()), 1)
            self.assertTrue(all(v >= 0 for v in row['mitigated'].values()))

    def test_schema_order_mismatch_rejected(self):
        s = self.test[0]
        with self.assertRaises(ValueError):
            combine_results(s.noisy_counts, circuit=s.circuit, model=self.model,
                            noise_profile=s.noise_profile, feature_set='qemos18')
        with self.assertRaises(ValueError):
            combine_results(s.noisy_counts, circuit=s.circuit, model=self.model,
                            noise_profile=s.noise_profile, error_gates=('cx', 'rx', 'ry', 'rz', 'h'))

    def test_random_seed_reproducible(self):
        other = train_random_forest(self.train, feature_set='mitigation2666',
                                    n_estimators=20, random_state=123, n_jobs=1)
        x, _ = build_training_data(self.test, feature_set='mitigation2666')
        np.testing.assert_array_equal(self.model.predict(x), other.predict(x))
        model = train_random_forest(self.train, n_estimators=2, random_state=np.random.default_rng(2))
        self.assertEqual(model.n_features_in_, 18)

    def test_holdout_rejects_training_circuits(self):
        with self.assertRaises(ValueError):
            evaluate_model(self.model, [self.train[0]])
        with self.assertRaises(ValueError):
            train_and_evaluate(self.train, test_samples=[self.train[0]], n_estimators=2)

    def test_prediction_does_not_read_ideal(self):
        s = self.test[0]
        changed = TrainingSample(s.circuit, s.noisy_counts, {'01': 1.}, s.noise_profile)
        first = evaluate_model(self.model, [s])['circuits'][0]
        second = evaluate_model(self.model, [changed])['circuits'][0]
        self.assertEqual(first['mitigated'], second['mitigated'])
        self.assertNotEqual(first['hld_mitigated'], second['hld_mitigated'])

    def test_execute_equals_offline_and_preserves_input(self):
        s = self.test[0]
        original = s.circuit.copy()
        offline = combine_results([s.noisy_counts], circuit=s.circuit, model=self.model,
                                   noise_profile=s.noise_profile)
        online = execute_with_ml(s.circuit, lambda _: s.noisy_counts, model=self.model,
                                  noise_profile=s.noise_profile)
        self.assertEqual(online, offline)
        self.assertEqual(original, s.circuit)

    def test_bad_model_outputs(self):
        class BadModel:
            def __init__(self, output): self.output = output
            def predict(self, x): return self.output
        s = self.test[0]
        for output in ([1], [0]*4, [float('nan')]*4):
            with self.assertRaises(ValueError):
                combine_results(s.noisy_counts, circuit=s.circuit, model=BadModel(output), noise_profile=s.noise_profile)


class TestPlatformInterfaces(unittest.TestCase):
    def test_qiskit_prepare_collect_and_qasm(self):
        executor = QiskitExecutor(AerSimulator(), shots=500, run_options={'seed_simulator': 4})
        logical = circuit(.7)
        before = logical.copy()
        prepared = executor.prepare(logical)
        samples = collect_training_samples([prepared], executor, noise_profile=NoiseProfile())
        self.assertEqual(logical, before)
        self.assertEqual(samples[0].circuit, prepared)
        self.assertEqual(qasm2.loads(qasm2.dumps(prepared)), prepared)
        self.assertLess(hellinger_distance(samples[0].noisy_counts, samples[0].ideal_counts), .1)

    def test_tianyan_submission_contract_and_bit_order(self):
        class Platform:
            def submit_job(self, **kwargs):
                self.submitted = kwargs
                return 'fake-job'
            def query_experiment(self, **kwargs):
                self.queried = kwargs
                return [{'readout': {'001': 8, '100': 2}}]
        platform = Platform()
        seen = []
        executor = TianyanExecutor(platform, lab_id='fake-lab', shots=100,
                                   qasm_to_qcis=lambda text: seen.append(qasm2.loads(text)) or 'QCIS',
                                   result_decoder=lambda item: item['readout'], reverse_bits=True)
        qc = QuantumCircuit(3)
        qc.x(0)
        prepared = executor.prepare(qc)
        self.assertEqual(executor(prepared), {'100': .8, '001': .2})
        self.assertEqual(platform.submitted['num_shots'], 100)
        self.assertEqual(platform.submitted['lab_id'], 'fake-lab')
        self.assertEqual(platform.queried['max_wait_time'], 120)
        self.assertEqual(seen[0], prepared)
        self.assertEqual(qc.num_clbits, 0)

    def test_tianyan_training_and_test_use_same_workflow(self):
        class Platform:
            def submit_job(self, **kwargs):
                self.circuit = qasm2.loads(kwargs['circuit'])
                return 'local-contract'
            def query_experiment(self, **kwargs):
                ideal = ideal_probabilities(self.circuit)
                return [{format(i, '02b'): .85 * ideal.get(format(i, '02b'), 0) + .15/4 for i in range(4)}]
        executor = TianyanExecutor(Platform(), lab_id='offline', qasm_to_qcis=lambda text: text,
                                   result_decoder=lambda record: record,
                                   prepare_circuit=lambda c: transpile(c, basis_gates=['rx', 'ry', 'rz', 'h', 'cx'], optimization_level=0))
        circuits = [executor.prepare(circuit(theta)) for theta in (.1, .4, .8, 1.3, 1.8, 2.3, 2.8)]
        samples = collect_training_samples(circuits, executor, noise_profile=NoiseProfile())
        model, report = train_and_evaluate(samples, feature_set='mitigation2666', n_estimators=5)
        self.assertEqual(model.n_features_in_, 22)
        self.assertGreater(report['summary']['num_circuits'], 0)

    def test_tianyan_profile_explicit_units(self):
        data = {'singleQubit_error': {'Q110': 1.}, 'CZ_error': {'(110, 119)': 3.},
                'singleQubit_readoutError': {'Q110': 5.}}
        profile = noise_profile_from_tianyan(data, units='percent')
        self.assertEqual(profile.gate_errors[('cz', (119, 110))], .03)
        self.assertEqual(profile.readout_errors[110], .05)
        self.assertNotIn(('cx', (110, 119)), profile.gate_errors)
        with self.assertRaises(ValueError):
            noise_profile_from_tianyan(data, units='unknown')
        with self.assertRaises(ValueError):
            noise_profile_from_tianyan({}, units='percent')


if __name__ == '__main__':
    unittest.main()
