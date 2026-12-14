# SPDX-License-Identifier: GPL-3.0-only
"""Numerical regressions exposed by large-norm PEC estimates."""
import unittest
import numpy as np
from diting_q.rem import closest_positive_distribution


class SimplexProjectionTests(unittest.TestCase):
    def test_large_values_require_projection_not_clipping_and_normalization(self):
        np.testing.assert_array_equal(closest_positive_distribution([2e20, 1e20, -3e20]), [1, 0, 0])
        np.testing.assert_array_equal(closest_positive_distribution([1e308, -1e308]), [1, 0])

    def test_ties_and_negative_vectors_have_valid_projections(self):
        np.testing.assert_allclose(closest_positive_distribution([1e25, 1e25, -1e25]), [.5, .5, 0])
        np.testing.assert_allclose(closest_positive_distribution([-4, -4, -6]), [.5, .5, 0])

    def test_known_solution_and_translation_invariance(self):
        q = np.array([-.1, .3, .8])
        np.testing.assert_allclose(closest_positive_distribution(q), [0, .25, .75])
        np.testing.assert_allclose(closest_positive_distribution(q + 1000), [0, .25, .75], atol=1e-12)

    def test_random_inputs_satisfy_optimality_conditions(self):
        rng = np.random.default_rng(3407)
        for size in [2, 8, 64]:
            for _ in range(10):
                q = rng.normal(size=size)
                p = np.asarray(closest_positive_distribution(q))
                self.assertAlmostEqual(float(p.sum()), 1)
                self.assertTrue(np.all(p >= 0))
                active = p > 1e-12
                threshold = float(np.mean(q[active] - p[active]))
                np.testing.assert_allclose(q[active] - p[active], threshold, atol=1e-12)
                self.assertTrue(np.all(q[~active] <= threshold + 1e-12))

    def test_invalid_vectors_are_rejected(self):
        for values in [[], [[1, 0]], [np.nan, 0], [np.inf], [1j]]:
            with self.assertRaises(ValueError):
                closest_positive_distribution(values)


if __name__ == '__main__':
    unittest.main()
