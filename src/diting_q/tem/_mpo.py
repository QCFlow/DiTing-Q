# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DiTing-Q contributors
"""Real PTM matrix product operators; site order q0,...,q[n-1].

Each core has axes (left bond, output IXYZ, input IXYZ, right bond).
Independent NumPy implementation; no external tensor-network code copied.
"""
from itertools import product
import math

import numpy as np
from qiskit.quantum_info import Pauli


class TEMStabilityError(ValueError):
    """The requested inverse map is numerically unstable."""


class TEMResourceError(ValueError):
    """An MPO operation would exceed the explicit element budget."""


def _finite(array):
    if not np.all(np.isfinite(array)):
        raise TEMStabilityError('Nonfinite MPO entries; reduce inverse gains or circuit depth.')
    return array


def identity_mpo(n):
    return [np.eye(4).reshape(1, 4, 4, 1).copy() for _ in range(n)]


def local_unitary_ptm(unitary, width):
    # Local tuple order is qarg0, qarg1; Qiskit matrix labels reverse it.
    basis = [Pauli(''.join(reversed(p))).to_matrix()
             for p in product('IXYZ', repeat=width)]
    evolved = [unitary @ p @ unitary.conj().T for p in basis]
    matrix = np.array([[np.trace(p @ q) / 2**width for q in evolved] for p in basis])
    if np.max(np.abs(matrix.imag)) > 1e-10:
        raise TEMStabilityError('Unitary PTM is not real to numerical precision.')
    return _finite(matrix.real)


def update_pair(cores, site, left, right, element_budget, *, swap=False):
    """Apply a full local middle-out update before any bond truncation.

    swap=True exchanges paired physical (out,in) axes, routing MPO sites
    internally without adding SWAP gates to a quantum measurement circuit.
    """
    first, second = cores[site:site+2]
    a, b = first.shape[0], second.shape[3]
    rank = min(a*16, b*16)
    core_elements = sum(c.size for c in cores) - first.size - second.size + (a+b)*16*rank
    peak = max(core_elements, a*b*256)
    if peak > element_budget:
        raise TEMResourceError(
            f'Two-site MPO update needs up to {peak} tensor elements; '
            f'max_intermediate_elements={element_budget}.')
    block = np.einsum('aoim,mpjb->aoipjb', first, second, optimize=True)
    if swap:
        block = block.transpose(0, 3, 4, 1, 2, 5)
    else:
        matrix = block.transpose(0, 1, 3, 2, 4, 5).reshape(a, 16, 16, b)
        matrix = _finite(np.einsum('ox,axyb,yi->aoib', left, matrix, right, optimize=True))
        block = matrix.reshape(a, 4, 4, 4, 4, b).transpose(0, 1, 3, 2, 4, 5)
    u, s, vh = np.linalg.svd(block.reshape(a*16, 16*b), full_matrices=False)
    cores[site] = u.reshape(a, 4, 4, rank)
    cores[site+1] = _finite((s[:, None] * vh).reshape(rank, 4, 4, b))
    return peak


def update_single(core, left, right):
    return _finite(np.einsum('ox,axyb,yi->aoib', left, core, right, optimize=True))


def compress(cores, max_bond, cutoff):
    """Right-canonicalize then truncate left-to-right by ordinary SVD.

    The returned discarded norm is a local compression diagnostic. Later
    inverse maps can amplify it; it is not a final observable-error bound.
    """
    cores = [c.copy() for c in cores]
    for i in range(len(cores) - 1, 0, -1):
        a, _, _, b = cores[i].shape
        q, r = np.linalg.qr(cores[i].reshape(a, 16*b).T, mode='reduced')
        cores[i] = q.T.reshape(q.shape[1], 4, 4, b)
        cores[i-1] = _finite(np.tensordot(cores[i-1], r.T, axes=(-1, 0)))
    discarded_norm = 0.0
    for i in range(len(cores) - 1):
        a, _, _, b = cores[i].shape
        u, s, vh = np.linalg.svd(cores[i].reshape(a*16, b), full_matrices=False)
        rank = max(1, min(max_bond, int(np.sum(s > cutoff * s[0]))))
        discarded_norm = math.hypot(discarded_norm, *s[rank:])
        cores[i] = u[:, :rank].reshape(a, 4, 4, rank)
        cores[i+1] = _finite(np.tensordot(s[:rank, None] * vh[:rank], cores[i+1], axes=(-1, 0)))
    for core in cores:
        _finite(core)
    return cores, discarded_norm


def contract(cores, pauli, duals):
    vector = np.ones(1)
    for core, axis, dual in zip(cores, reversed(pauli), duals):
        vector = np.einsum('a,asb,s->b', vector, core[:, 'IXYZ'.index(axis), :, :], dual,
                           optimize=True)
    value = float(vector[0])
    if not np.isfinite(value):
        raise TEMStabilityError('Nonfinite TEM contraction.')
    return value
