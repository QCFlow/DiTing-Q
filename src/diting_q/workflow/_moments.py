# SPDX-License-Identifier: GPL-3.0-only
"""Computational-basis reconstruction. Bit 0 denotes the rightmost qubit."""
import numpy as np

from diting_q.distributions import normalize_distribution
from diting_q._validation import positive_int
from diting_q.rem.readout_utils import project_probability_simplex


class UnsupportedOutputError(ValueError):
    """The selected protocol does not supply all the requested statistics."""


class StateLimitError(ValueError):
    """Full reconstruction exceeds the explicit classical state budget."""


def diagonal_labels(n, limit, method):
    if limit is None:
        raise UnsupportedOutputError(
            f'{method} native estimator does not return a full distribution. '
            'Set distribution_max_states to opt into diagonal-moment reconstruction.')
    limit = positive_int(limit, 'distribution_max_states')
    if 2**n > min(limit, 4096):
        raise StateLimitError(f'Reconstruction needs {2**n} states, limit {min(limit, 4096)}.')
    table = str.maketrans('01', 'IZ')
    return [format(i, f'0{n}b').translate(table) for i in range(1, 2**n)]


def _walsh(values):
    x = np.asarray(values, dtype=float).copy()
    step = 1
    while step < len(x):
        pairs = x.reshape(-1, 2, step)
        a, b = pairs[:, 0], pairs[:, 1]
        a[:], b[:] = a + b, a - b
        step *= 2
    return x


def moments(counts, n):
    weights = np.zeros(2**n)
    for key, value in normalize_distribution(counts, num_bits=n).items():
        weights[int(key, 2)] = value
    return _walsh(weights)[1:]


def reconstruct(estimates, n):
    # The identity is exactly one. Keep signed masses until after PT averaging.
    weights = _walsh([1., *estimates]) / (2**n)
    return {format(i, f'0{n}b'): float(w) for i, w in enumerate(weights)}


def project(signed):
    weights = np.array(list(signed.values()))
    projected = project_probability_simplex(weights)
    diagnostics = {'negative_mass': float(-np.minimum(weights, 0.).sum()),
                   'projection_l1': float(np.abs(weights - projected).sum())}
    return dict(zip(signed, projected.tolist())), diagnostics
