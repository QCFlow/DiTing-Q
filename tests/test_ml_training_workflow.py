# SPDX-License-Identifier: GPL-3.0-only
"""Regression checks for source parity, residual inference and honest holdouts."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.converters import circuit_to_dag

from diting_q.ml import (
    NoiseProfile, TrainingSample, build_training_data, calibration_coverage,
    combine_results, evaluate_model, ideal_probabilities, load_legacy_samples, load_model, load_samples,
    save_model, save_samples, select_model, split_samples, train_and_evaluate,
    train_random_forest,
)
from diting_q.ml.dataset import circuit_fingerprint


def make_sample(theta, group=None):
    c = QuantumCircuit(2, 2)
    c.ry(theta, 0)
    c.cx(0, 1)
    c.measure([0, 1], [0, 1])
    ideal = ideal_probabilities(c)
    noisy = {format(i, '02b'): .8 * ideal.get(format(i, '02b'), 0.) + .05 for i in range(4)}
    return TrainingSample(c, noisy, ideal, NoiseProfile({('ry', (0,)): .01, ('cx', (0, 1)): .02}), group)


class TrainingWorkflow(unittest.TestCase):
    def test_residual_labels_and_zero_correction_preserve_observation(self):
        s = make_sample(.7)
        x, y = build_training_data([s], training_target='residual')
        np.testing.assert_allclose(y, [s.ideal_counts.get(format(i, '02b'), 0.) - x[i, -3] for i in range(4)])
        class ZeroCorrection:
            diting_q_training_target_ = 'residual'
            diting_q_probability_constraint_ = 'simplex'
            def predict(self, x): return np.zeros(len(x))
        actual = combine_results(s.noisy_counts, circuit=s.circuit, model=ZeroCorrection(), noise_profile=s.noise_profile)
        np.testing.assert_allclose(list(actual.values()), list(s.noisy_counts.values()), atol=1e-15)

    def test_residual_model_roundtrip_and_no_ideal_in_prediction(self):
        training = [make_sample(t, f'train-{i}') for i, t in enumerate(np.linspace(.1, 3., 10))]
        held = make_sample(.9, 'test')
        model = train_random_forest(training, training_target='residual', probability_constraint='simplex',
                                    feature_set='mitigation2666', n_estimators=12, n_jobs=1)
        with tempfile.TemporaryDirectory() as root:
            restored = load_model(save_model(model, Path(root) / 'model.pkl'), trusted=True)
            self.assertEqual(restored.diting_q_training_target_, 'residual')
            self.assertEqual(restored.diting_q_probability_constraint_, 'simplex')
            self.assertEqual(evaluate_model(model, [held]), evaluate_model(restored, [held]))
            changed = TrainingSample(held.circuit, held.noisy_counts, {'01': 1.}, held.noise_profile, 'test')
            self.assertEqual(evaluate_model(restored, [held])['circuits'][0]['mitigated'],
                             evaluate_model(restored, [changed])['circuits'][0]['mitigated'])

    def test_group_and_duplicate_chains_do_not_cross_holdout(self):
        # a and b share a lineage; b and c share executable QASM, with a second
        # lineage; c and d share that second lineage. All four must stay together.
        a, b = make_sample(.1, 'first'), make_sample(.2, 'first')
        c, d = make_sample(.2, 'second'), make_sample(.3, 'second')
        e = make_sample(.4, 'third')
        train, test = split_samples([a, b, c, d, e], random_state=4)
        self.assertEqual(sorted([len(train), len(test)]), [1, 4])
        self.assertFalse({circuit_fingerprint(s.circuit) for s in train} & {circuit_fingerprint(s.circuit) for s in test})

    def test_group_overlap_is_rejected_after_model_reload(self):
        a, b = make_sample(.2, 'family-a'), make_sample(.8, 'family-a')
        model = train_random_forest([a], n_estimators=2)
        with self.assertRaises(ValueError): evaluate_model(model, [b])
        with self.assertRaises(ValueError): train_and_evaluate([a], test_samples=[b], n_estimators=2)
        with tempfile.TemporaryDirectory() as root:
            restored = load_model(save_model(model, Path(root) / 'model.pkl'), trusted=True)
            with self.assertRaises(ValueError): evaluate_model(restored, [b])
            recovered = load_samples(save_samples([a, b], Path(root) / 'data.json'))
            self.assertEqual([s.group_id for s in recovered], ['family-a', 'family-a'])

    def test_selection_uses_whole_circuit_validation_and_refits(self):
        training = [make_sample(.1), make_sample(.5), make_sample(1.3)]
        validation = [make_sample(.8), make_sample(1.8)]
        test = [make_sample(2.3)]
        candidates = [{'training_target': 'ideal_probability'},
                      {'training_target': 'residual', 'probability_constraint': 'simplex'}]
        model, report = select_model(training, validation, candidates=candidates, n_estimators=8, n_jobs=1)
        best = max(report['candidates'], key=lambda r: r['validation']['hellinger_fidelity_mitigated'])
        self.assertEqual(report['selected_candidate'], best['candidate'])
        self.assertEqual(len(model.diting_q_training_fingerprints_), 5)
        with self.assertRaises(ValueError): evaluate_model(model, validation)
        self.assertEqual(evaluate_model(model, test)['summary']['num_circuits'], 1)
        with self.assertRaises(ValueError): select_model(training, training, candidates=candidates)

    def test_calibration_audit_distinguishes_omission_from_missing(self):
        c = QuantumCircuit(2)
        c.sx(0)
        c.cx(1, 0)
        profile = NoiseProfile({('sx', (0,)): .02, ('cx', (0, 1)): .1})
        audit = calibration_coverage(c, profile)
        self.assertEqual(audit['omitted_error_channels'], {'sx': 1})
        self.assertEqual(audit['missing_calibration'], {'cx:1,0': 1})
        self.assertEqual(audit['calibrated_occurrences'], 1)

    def test_legacy_mid_measurement_error_identifies_bad_record(self):
        c = QuantumCircuit(1, 1)
        c.measure(0, 0)
        c.x(0)
        entry = {'circuit': qasm2.dumps(c), 'noisy_exp_values_1': {'0': 1}, 'ideal_exp_value': {'0': 1}}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'legacy.json'
            path.write_text(json.dumps([entry]), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'record 0'):
                load_legacy_samples(path, noise_profile=NoiseProfile())


class Source2666Parity(unittest.TestCase):
    def test_exact_user_reference_encoder_on_fully_calibrated_support(self):
        reference_root = os.environ.get('DITING_Q_REFERENCE_ROOT')
        if not reference_root:
            self.skipTest('Optional source parity: set DITING_Q_REFERENCE_ROOT explicitly.')
        source = Path(reference_root) / 'module' / 'machine_learning.py'
        if not source.is_file():
            self.skipTest('User reference directory is not distributed with the package.')
        names = {'encode_data_QEMOS', 'get_gate_info', 'get_error_info', 'get_circuit_info',
                 'count_lenth', 'binary_to_decimal', 'count_gates_by_rotation_angle', 'update_noisy_dict'}
        tree = ast.parse(source.read_text(encoding='utf-8-sig'))
        selected = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
        self.assertEqual(len(selected.body), len(names))
        # Execute only the eight pure numerical definitions, never the source
        # module's cloud imports/top-level code. NumPy implements its tiny tensor
        # allocation interface, avoiding a PyTorch dependency in diting_q tests.
        tensor = types.SimpleNamespace(zeros=lambda shape: np.zeros(shape, dtype=np.float32),
                                       tensor=lambda x, dtype=None: np.asarray(x, dtype=dtype or np.float32),
                                       float32=np.float32, float=np.float32)
        namespace = {'np': np, 'torch': tensor, 'circuit_to_dag': circuit_to_dag}
        exec(compile(selected, str(source), 'exec'), namespace)
        gates = ('rx', 'ry', 'rz', 'h', 'cx')
        properties = {'gates_set': list(gates), 'gate_props': {}}
        calibration = {}
        for name, qubits, error in [('rx', (0,), .01), ('ry', (1,), .02), ('rz', (0,), .03),
                                     ('h', (1,), .04), ('cx', (0, 1), .05)]:
            properties['gate_props'][name + '_' + '_'.join(map(str, qubits))] = {'gate_error': error}
            calibration[(name, qubits)] = error
        for theta in (.2, 1.1, 2.3):
            c = QuantumCircuit(2, 2)
            c.rx(theta, 0); c.ry(-theta / 2, 1); c.rz(.6, 0); c.h(1); c.cx(0, 1)
            c.measure([0, 1], [0, 1])
            ideal = ideal_probabilities(c)
            noisy = {format(i, '02b'): .8 * ideal.get(format(i, '02b'), 0.) + .05 for i in range(4)}
            ideal = {k: ideal.get(k, 0.) for k in noisy}
            with contextlib.redirect_stdout(io.StringIO()):
                source_x, source_y = namespace['encode_data_QEMOS']([c], ['chip'], {'chip': properties}, [ideal.copy()], [noisy.copy()])
            own_x, own_y = build_training_data([TrainingSample(c, noisy, ideal, NoiseProfile(calibration))], feature_set='mitigation2666')
            np.testing.assert_allclose(own_x, source_x, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(own_y, source_y, rtol=1e-6, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
