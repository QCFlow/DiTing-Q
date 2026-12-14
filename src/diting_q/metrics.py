# SPDX-License-Identifier: GPL-3.0-only
"""One definition of distribution metrics for every diting_q technique.

Hellinger fidelity is squared classical fidelity, not quantum state fidelity.
No ideal reference is involved in mitigation: these functions are evaluation.
"""
from __future__ import annotations
import math
from .distributions import infer_num_bits, normalize_distribution

__all__ = ['hellinger_fidelity', 'hellinger_distance', 'total_variation_distance']


def _aligned(first, second, num_bits):
    width = infer_num_bits(first, second) if num_bits is None else num_bits
    p = normalize_distribution(first, num_bits=width)
    q = normalize_distribution(second, num_bits=width)
    return p, q, p.keys() | q.keys()


def hellinger_fidelity(first, second, *, num_bits=None):
    """F = (sum sqrt(p_i q_i))**2, in [0, 1]; higher is better.

    Accept counts or probabilities. This matches Qiskit's hellinger_fidelity.
    """
    p, q, keys = _aligned(first, second, num_bits)
    overlap = math.fsum(math.sqrt(p.get(k, 0.0)) * math.sqrt(q.get(k, 0.0)) for k in keys)
    return float(min(1.0, max(0.0, overlap**2)))


def hellinger_distance(first, second, *, num_bits=None):
    """H = sqrt(sum((sqrt(p_i)-sqrt(q_i))**2)/2); lower is better.

    F = (1-H**2)**2. In particular, F is not 1-H or 1-H**2.
    """
    p, q, keys = _aligned(first, second, num_bits)
    square = math.fsum((math.sqrt(p.get(k, 0.0)) - math.sqrt(q.get(k, 0.0)))**2 for k in keys) / 2
    return float(math.sqrt(min(1.0, max(0.0, square))))


def total_variation_distance(first, second, *, num_bits=None):
    """TVD = sum(abs(p_i-q_i))/2, in [0, 1]; lower is better."""
    p, q, keys = _aligned(first, second, num_bits)
    return float(min(1.0, math.fsum(abs(p.get(k, 0.0)-q.get(k, 0.0)) for k in keys)/2))
