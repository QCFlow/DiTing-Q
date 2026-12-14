# SPDX-License-Identifier: GPL-3.0-only
"""The package rename must preserve saved models, datasets and experiment IDs."""
import hashlib
import io
import json
import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np
from qiskit import QuantumCircuit

from diting_q import ml
from diting_q.experiment.schema import ExperimentManifest, SCHEMA_VERSION
from diting_q.ml.persistence import _TrustedModelUnpickler


class PackageRename(unittest.TestCase):
    def sample(self):
        circuit = QuantumCircuit(1, 1)
        circuit.ry(.7, 0)
        circuit.measure(0, 0)
        return ml.TrainingSample(circuit, {'0': 80, '1': 20},
                                 ml.ideal_probabilities(circuit),
                                 ml.NoiseProfile({('ry', (0,)): .01}))

    def test_legacy_model_is_migrated_without_modifying_file_or_prediction(self):
        sample = self.sample()
        model = ml.train_random_forest([sample], n_estimators=3, n_jobs=1,
                                       training_target='residual', probability_constraint='simplex')
        expected = ml.combine_results(sample.noisy_counts, circuit=sample.circuit,
                                      model=model, noise_profile=sample.noise_profile)
        with tempfile.TemporaryDirectory() as directory:
            path = ml.save_model(model, Path(directory)/'old.pkl')
            bundle = pickle.loads(path.read_bytes())
            bundle['metadata']['format'] = 'myqem-ml-model/1.0'
            for name in list(vars(bundle['model'])):
                if name.startswith('diting_q_'):
                    setattr(bundle['model'], 'myqem_' + name[len('diting_q_'):],
                            getattr(bundle['model'], name))
                    delattr(bundle['model'], name)
            path.write_bytes(pickle.dumps(bundle, protocol=5))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                ml.load_model(path)
            restored = ml.load_model(path, trusted=True)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            self.assertFalse(any(name.startswith('myqem_') for name in vars(restored)))
            actual = ml.combine_results(sample.noisy_counts, circuit=sample.circuit,
                                        model=restored, noise_profile=sample.noise_profile)
            np.testing.assert_array_equal(list(expected.values()), list(actual.values()))
            new_path = ml.save_model(restored, Path(directory)/'new.pkl')
            self.assertEqual(json.loads(Path(str(new_path)+'.json').read_text())['format'],
                             'diting-q-ml-model/1.0')

    def test_legacy_class_path_resolves_to_current_class(self):
        restored = _TrustedModelUnpickler(io.BytesIO(b'cmyQEM.ml.types\nNoiseProfile\n.')).load()
        self.assertIs(restored, ml.NoiseProfile)

    def test_previous_release_model_keeps_prediction_and_source_bytes(self):
        sample = self.sample()
        model = ml.train_random_forest([sample], n_estimators=3, n_jobs=1,
                                       training_target='residual', probability_constraint='simplex')
        expected = ml.combine_results(sample.noisy_counts, circuit=sample.circuit,
                                      model=model, noise_profile=sample.noise_profile)
        previous_package = 'diting_q' + 'em'
        with tempfile.TemporaryDirectory() as directory:
            path = ml.save_model(model, Path(directory)/'previous.pkl')
            bundle = pickle.loads(path.read_bytes())
            bundle['metadata']['format'] = bundle['metadata']['format'].replace('-q-', '-qem-')
            for name in list(vars(bundle['model'])):
                if name.startswith('diting_q_'):
                    setattr(bundle['model'], previous_package + '_' + name[len('diting_q_'):],
                            getattr(bundle['model'], name))
                    delattr(bundle['model'], name)
            path.write_bytes(pickle.dumps(bundle, protocol=5))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                ml.load_model(path)
            restored = ml.load_model(path, trusted=True)
            actual = ml.combine_results(sample.noisy_counts, circuit=sample.circuit,
                                        model=restored, noise_profile=sample.noise_profile)
            np.testing.assert_array_equal(list(expected.values()), list(actual.values()))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            self.assertFalse(any(n.startswith(previous_package + '_') for n in vars(restored)))
            old_class = f'c{previous_package}.ml.types\nNoiseProfile\n.'.encode('ascii')
            self.assertIs(_TrustedModelUnpickler(io.BytesIO(old_class)).load(), ml.NoiseProfile)

    def test_old_dataset_loads_and_new_dataset_uses_new_format(self):
        sample = self.sample()
        with tempfile.TemporaryDirectory() as directory:
            path = ml.save_samples([sample], Path(directory)/'samples.json')
            payload = json.loads(path.read_text())
            self.assertEqual(payload['format'], 'diting-q-ml-dataset/1.0')
            payload['format'] = 'myqem-ml-dataset/1.0'
            path.write_text(json.dumps(payload), encoding='utf-8')
            recovered = ml.load_samples(path)
            self.assertEqual(recovered[0].noisy_counts, {'0': .8, '1': .2})
            self.assertEqual(recovered[0].circuit, sample.circuit)
            payload['format'] = 'diting-q-ml-dataset/1.0'.replace('-q-', '-qem-')
            path.write_text(json.dumps(payload), encoding='utf-8')
            self.assertEqual(ml.load_samples(path)[0].circuit, sample.circuit)

    def test_old_manifest_roundtrip_preserves_schema_and_id(self):
        manifest = ExperimentManifest('saved-experiment', '2026-10-27T00:00:00Z', 7, (), ())
        self.assertEqual(manifest.schema_version, 'diting-q-experiment/1.0')
        payload = manifest.to_dict()
        payload['schema_version'] = 'myqem-experiment/1.0'
        recovered = ExperimentManifest.from_dict(payload)
        self.assertEqual(recovered.to_dict(), payload)
        self.assertEqual(SCHEMA_VERSION, 'diting-q-experiment/1.0')


if __name__ == '__main__':
    unittest.main()
