# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) Unitary Foundation
# Copyright (C) 2026 DiTing-Q contributors
# Adapted 2026-11-20 from Mitiq experimental/vd/{vd.py,vd_utils.py}, GPL v3,
# commit 325e00f99ba43864e767ecd4e22c52917b78f59f. Changes: Qiskit circuits,
# native CX/CH diagonalizer, counts aggregation, explicit layout/normalization
# guards and offline diagnostics. No Mitiq or Cirq dependency.
"""Two-copy VD: estimate Tr(Z_i rho^2)/Tr(rho^2) from one joint readout.

Independent identically prepared copies and a sufficiently accurate joint
diagonalizer are required. This returns local expectations, not probabilities
or ideal samples. Finite-shot ratio bias and residual coherent error remain.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

from qiskit import QuantumCircuit

from diting_q._stateprep import state_preparation
from diting_q._validation import positive_int
from diting_q.distributions import canonical_counts, infer_num_bits


class UnstableNormalizationError(ValueError):
    """The estimated purity is nonpositive or below the chosen numerical guard."""


def _threshold(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError('min_denominator must be finite and strictly between 0 and 1.')
    return float(value)


def construct_circuits(circuit: QuantumCircuit) -> list[QuantumCircuit]:
    """Return one 2n-qubit circuit with two copies and full identity readout.

    Copy 0 occupies q[0:n], copy 1 q[n:2n]. For each pair (a=i,b=n+i),
    CX(a,b), CH(b,a), CX(a,b) implement Mitiq's diagonalizing matrix in
    |a b> order. Classical bits have the same indices as quantum bits.
    Only bound static unitary preparations (or full identity final readout)
    are accepted. The caller controls compilation, copy noise and all jobs.
    """
    prepared = state_preparation(circuit)
    n = prepared.num_qubits
    joint = QuantumCircuit(2 * n, name='vd_two_copy')
    joint.compose(prepared, qubits=range(n), inplace=True)
    joint.compose(prepared, qubits=range(n, 2 * n), inplace=True)
    for i in range(n):
        joint.cx(i, n + i)
        joint.ch(n + i, i)
        joint.cx(i, n + i)
    joint.measure_all()
    return [joint]


def combine_results(results, *, num_qubits=None, min_denominator=1e-8,
                    return_details=False) -> dict:
    """Combine one full 2n-bit counts/probabilities mapping into local Z_i values.

    Return {'Z0': ..., 'Z1': ...} in original logical-qubit order, or details
    including the estimated purity and unnormalized local numerators.
    The threshold is a numerical guard, not a confidence certificate. No
    clipping is performed: finite-shot estimates can exceed [-1,1].
    """
    threshold = _threshold(min_denominator)
    if isinstance(results, Mapping):
        raise TypeError('Pass a length-one sequence of result mappings.')
    results = list(results)
    if len(results) != 1:
        raise ValueError('Two-copy VD expects exactly one result mapping.')
    if num_qubits is None:
        width = infer_num_bits(results[0])
        if width % 2:
            raise ValueError('VD readout width must be even; provide num_qubits explicitly.')
        n = width // 2
    else:
        n = positive_int(num_qubits, 'num_qubits')
    counts = canonical_counts(results[0], num_bits=2 * n)
    total = math.fsum(counts.values())
    denominator = 0.0
    numerators = [0.0] * n
    for key, mass in counts.items():
        # Display keys are c[2n-1]...c[0]; index logical qubits explicitly.
        first = [int(key[-1 - i]) for i in range(n)]
        second = [int(key[-1 - n - i]) for i in range(n)]
        factors = [-1 if a == 1 and b == 0 else 1 for a, b in zip(first, second)]
        product = math.prod(factors)
        probability = mass / total
        denominator += probability * product
        for i, (a, b) in enumerate(zip(first, second)):
            numerators[i] += probability * product * factors[i] * (1 - a - b)
    if denominator <= threshold:
        raise UnstableNormalizationError(
            f'Estimated purity {denominator:g} is <= min_denominator {threshold:g}.')
    expectations = {f'Z{i}': value / denominator for i, value in enumerate(numerators)}
    if not return_details:
        return expectations
    return {'expectations': expectations, 'denominator': denominator,
            'numerators': {f'Z{i}': value for i, value in enumerate(numerators)},
            'min_denominator': threshold, 'input_mass': total, 'num_copies': 2,
            'num_qubits': n}


def execute_with_vd(circuit, executor, *, min_denominator=1e-8,
                    return_details=False) -> dict:
    """Thin wrapper; executor receives the 2n-bit readout circuit and returns counts."""
    if not callable(executor):
        raise TypeError('executor must be callable.')
    _threshold(min_denominator)
    circuits = construct_circuits(circuit)
    return combine_results([executor(circuits[0])], num_qubits=circuit.num_qubits,
                           min_denominator=min_denominator, return_details=return_details)
