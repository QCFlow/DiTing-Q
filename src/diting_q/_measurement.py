# SPDX-License-Identifier: GPL-3.0-only
"""Pauli measurement conventions shared by offline counts adapters."""
import math

from diting_q.distributions import normalize_distribution


def pauli_label(value, width, name='observable'):
    if not isinstance(value, str) or len(value) != width or set(value) - set('IXYZ'):
        raise ValueError(f'{name} must be a length-{width} I/X/Y/Z Pauli label.')
    return value


def rotate_basis(circuit, observable):
    """Rotate each data qubit into its Pauli eigenbasis, in place."""
    pauli_label(observable, circuit.num_qubits)
    for q, axis in enumerate(reversed(observable)):
        if axis == 'Y':
            circuit.sdg(q)
        if axis in 'XY':
            circuit.h(q)


def parity(counts, observable):
    probabilities = normalize_distribution(counts, num_bits=len(observable))
    return math.fsum(v * (-1)**sum(b == '1' and p != 'I' for b, p in zip(k, observable))
                     for k, v in probabilities.items())
