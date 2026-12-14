# SPDX-License-Identifier: GPL-3.0-only
"""Contracts for native raw covariates; all calibration numbers here are test fixtures."""
import copy
import unittest
import numpy as np
from qiskit import QuantumCircuit
from diting_q.ml import NoiseProfile, TrainingSample, train_random_forest, combine_results
from diting_q.ml.features import encode_features, feature_names


class LogicalQubitFeatures(unittest.TestCase):
    def setUp(self):
        self.qc = QuantumCircuit(2, 2)
        self.qc.sx(0)
        self.qc.cz(0, 1)
        self.qc.measure([0, 1], [0, 1])
        self.data = {'provider': 'logicalqubit', 'physical_layout': [7, 3], 'snapshot': {
            'properties': {'qubit_metrics': [dict(id=q, xeb_fidelity=.98, measure_f0=.96,
                measure_f1=.94, t1=50., t2=30.) for q in [3, 7]],
                'coupler_metrics': [{'qubits': [3, 7], 'cz_fidelity': .91}]}}}

    def test_physical_edge_raw_fidelity_and_cz_count_are_separate(self):
        matrix, states = encode_features(self.qc, {'00': 30, '11': 10},
            NoiseProfile(provider_data=self.data), feature_set='logicalqubit_native_v1')
        names = feature_names('logicalqubit_native_v1')
        self.assertEqual(matrix.shape, (4, len(names)))
        self.assertEqual(states, ['00', '01', '10', '11'])
        self.assertAlmostEqual(matrix[0, names.index('cz_mean')], .91)
        self.assertAlmostEqual(matrix[0, names.index('gate_count_cz')], .01)
        self.assertAlmostEqual(matrix[0, names.index('noisy_probability')], .75)

    def test_missing_or_invalid_calibration_never_becomes_zero_error(self):
        for field, value in [('coupler_metrics', []), ('qubit_metrics', [])]:
            broken = copy.deepcopy(self.data)
            broken['snapshot']['properties'][field] = value
            with self.assertRaises((KeyError, ValueError)):
                encode_features(self.qc, {'00': 1}, NoiseProfile(provider_data=broken),
                                feature_set='logicalqubit_native_v1')
        with self.assertRaises(ValueError):
            encode_features(self.qc, {'00': 1}, NoiseProfile(provider_data=self.data), feature_set='qemos18')

    def test_native_training_and_inference_use_the_same_schema(self):
        profile = NoiseProfile(provider_data=self.data)
        samples = [TrainingSample(self.qc, {'00': 70, '11': 30}, {'00': .5, '11': .5}, profile)]
        model = train_random_forest(samples, feature_set='logicalqubit_native_v1',
            n_estimators=8, random_state=10, n_jobs=1, training_target='residual', probability_constraint='simplex')
        output = combine_results({'00': 60, '11': 40}, circuit=self.qc, model=model, noise_profile=profile)
        self.assertAlmostEqual(sum(output.values()), 1.)
        self.assertTrue(np.all(np.asarray(list(output.values())) >= 0))


if __name__ == '__main__':
    unittest.main()
