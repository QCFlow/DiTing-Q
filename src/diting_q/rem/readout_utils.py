# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Migrated from ctmp/readout_utils.py (2026-11-18).
# Adaptations to native diting_q conventions:
#   * canonical_counts delegates to diting_q.distributions.canonical_counts
#     (ADDING_A_TECHNIQUE.md: data validation reuses diting_q.distributions);
#     non-mapping/float keys now raise TypeError and '_' separators are accepted.
#   * project_probability_simplex delegates to the native
#     rem.inverse_confusion_matrix.closest_positive_distribution so that extreme
#     magnitudes (e.g. 1e20-scale PEC-style vectors) keep floating-point precision
#     and empty/complex inputs raise ValueError instead of failing silently.
# 2026-11-19: remove backend execution; share pure-data response fitting helpers.

"""Shared readout conventions: qubits[i] -> c[i], keys c[n-1]...c[0]."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from diting_q._validation import positive_int as positive_integer


def validate_qubits(qubits):
    result = list(qubits)
    if (not result or len(set(result)) != len(result)
            or any(not isinstance(q, Integral) or isinstance(q, bool) or q < 0 for q in result)):
        raise ValueError("qubits must be distinct nonnegative physical indices")
    return [int(q) for q in result]


def canonical_counts(counts, n_qubits):
    """Validate weights and canonicalize binary/register/hex/int keys without truncation."""
    from diting_q.distributions import canonical_counts as _canonical_counts
    return _canonical_counts(counts, num_bits=positive_integer(n_qubits, 'n_qubits'))


def probability_vector(counts, n_qubits):
    normalized = canonical_counts(counts, n_qubits)
    result = np.zeros(2**n_qubits, dtype=float)
    total = sum(normalized.values())
    for key, value in normalized.items():
        result[int(key, 2)] += value / total
    return result


def validate_assignment_matrix(matrix, n_qubits):
    matrix = np.asarray(matrix, dtype=float)
    dimension = 2**n_qubits
    if (matrix.shape != (dimension, dimension) or not np.isfinite(matrix).all()
            or np.any(matrix < 0) or not np.allclose(matrix.sum(axis=0), 1.0)):
        raise ValueError("assignment matrix must be finite, nonnegative and column-stochastic")
    return matrix.copy()


def vector_distribution(vector, n_qubits):
    return {format(index, f"0{n_qubits}b"): float(value)
            for index, value in enumerate(vector)}


def project_probability_simplex(vector):
    """Euclidean projection of a quasi distribution onto the probability simplex."""
    from .inverse_confusion_matrix import closest_positive_distribution
    return np.asarray(closest_positive_distribution(vector), dtype=float)


def calibration_pairs(counts_list, labels, n_qubits):
    """Validate ordered data, with labels in classical c[n-1]...c[0] order."""
    from diting_q.distributions import measurement_key
    n = positive_integer(n_qubits, 'n_qubits')
    if counts_list is None or labels is None:
        raise ValueError('Provide counts_list and labels, or a calibration matrix; '
                         'backend execution belongs in diting_q.interfaces.rem')
    counts_list, labels = list(counts_list), list(labels)
    if not labels or len(counts_list) != len(labels):
        raise ValueError('counts_list and labels must be nonempty and have equal length')
    keys = [measurement_key(label, n) for label in labels]
    return [canonical_counts(counts, n) for counts in counts_list], keys


def full_assignment_from_counts(counts_list, labels, n_qubits):
    """Fit a full column-stochastic response; every prepared state occurs once."""
    counts, labels = calibration_pairs(counts_list, labels, n_qubits)
    dim = 1 << n_qubits
    if len(labels) != dim or len(set(labels)) != dim:
        raise ValueError('Full calibration requires each computational-basis label exactly once.')
    matrix = np.zeros((dim, dim))
    for observed, label in zip(counts, labels):
        total = sum(observed.values())
        for key, weight in observed.items():
            matrix[int(key, 2), int(label, 2)] = weight / total
    return matrix


def local_assignment_from_counts(counts_list, labels, n_qubits):
    """Fit qubit-0-first local responses from joint counts; reuse native REM."""
    from .calibration import _per_qubit_flip_probs
    counts, labels = calibration_pairs(counts_list, labels, n_qubits)
    p0, p1 = _per_qubit_flip_probs(counts, [s[::-1] for s in labels], n_qubits)
    return [np.array([[1 - a, b], [a, 1 - b]]) for a, b in zip(p0, p1)]


def independent_assignment_from_counts(counts_list, labels, n_qubits):
    """Fit individually measured M3 cals: (q0|0>, q0|1>, q1|0>, ...).

    Each circuit has n logical qubits and one classical bit; unmeasured qubits
    remain idle. Labels are full prepared strings, not one-bit result keys.
    """
    from diting_q.distributions import measurement_key
    n = positive_integer(n_qubits, 'n_qubits')
    if counts_list is None or labels is None:
        raise ValueError('Provide independent counts_list and labels')
    counts_list, labels = list(counts_list), list(labels)
    expected = [format(bit << q, f'0{n}b') for q in range(n) for bit in (0, 1)]
    if len(counts_list) != 2 * n or [measurement_key(s, n) for s in labels] != expected:
        raise ValueError('Independent calibration requires q0|0>, q0|1>, q1|0>, ... order')
    return [np.column_stack([probability_vector(counts_list[2*q + bit], 1)
                             for bit in (0, 1)]) for q in range(n)]
