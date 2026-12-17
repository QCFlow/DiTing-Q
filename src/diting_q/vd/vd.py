# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) Unitary Foundation
# Copyright (C) 2026 DiTing-Q contributors
# Adapted 2026-11-20 from Mitiq experimental/vd/{vd.py,vd_utils.py}, GPL v3,
# commit 325e00f99ba43864e767ecd4e22c52917b78f59f. Changes: Qiskit circuits,
# native CX/CH diagonalizer, counts aggregation, explicit layout/normalization
# guards and offline diagnostics. No Mitiq or Cirq dependency.
"""Two-copy VD: local Z diagonalization or arbitrary Pauli Hadamard tests.

Independent identically prepared copies and a sufficiently accurate joint
diagonalizer are required. This returns expectations, not probabilities
or ideal samples. Finite-shot ratio bias and residual coherent error remain.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

from qiskit import QuantumCircuit

from diting_q._stateprep import state_preparation
from diting_q._validation import positive_int
from diting_q._measurement import pauli_label
from diting_q.distributions import canonical_counts, infer_num_bits


class UnstableNormalizationError(ValueError):
    """The estimated purity is nonpositive or below the chosen numerical guard."""


def _threshold(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError('min_denominator must be finite and strictly between 0 and 1.')
    return float(value)


def _ancilla_expectation(result, n):
    counts = canonical_counts(result, num_bits=2*n+1)
    total = math.fsum(counts.values())
    return math.fsum(v * (1 if k[0] == '0' else -1) for k, v in counts.items()) / total, total


def _checked_purity(estimate, threshold):
    if estimate <= threshold:
        raise UnstableNormalizationError(
            f'Estimated purity {estimate:g} is <= min_denominator {threshold:g}.')
    return estimate


def check_denominator(result, *, num_qubits, min_denominator=1e-8):
    """Check the 2n+1-bit purity test before submitting a Pauli VD numerator.

    Use the same counts processing as in combine_results. Passing this numerical
    guard does not establish that the joint circuit estimates purity accurately.
    """
    n = positive_int(num_qubits, 'num_qubits')
    threshold = _threshold(min_denominator)
    value, _ = _ancilla_expectation(result, n)
    return _checked_purity(value, threshold)


def construct_circuits(circuit: QuantumCircuit, *, observable=None) -> list[QuantumCircuit]:
    """Return one 2n-qubit circuit with two copies and full identity readout.

    Copy 0 occupies q[0:n], copy 1 q[n:2n]. For each pair (a=i,b=n+i),
    CX(a,b), CH(b,a), CX(a,b) implement Mitiq's diagonalizing matrix in
    |a b> order. Classical bits have the same indices as quantum bits.
    With ``observable`` return denominator then numerator Hadamard-test jobs
    of width 2n+1. Ancilla q[2n] controls SWAP then P on copy 0, estimating
    Re Tr(S rho⊗rho) and Re Tr((P⊗I) S rho⊗rho), respectively. For identical
    copies their ratio is Tr(P rho²)/Tr(rho²), for any I/X/Y/Z Pauli string.
    Only bound static unitary preparations (or full identity final readout)
    are accepted. The caller controls compilation, copy noise and all jobs.
    """
    prepared = state_preparation(circuit)
    n = prepared.num_qubits
    if observable is not None:
        pauli_label(observable, n)
        jobs = []
        for numerator in (False, True):
            joint = QuantumCircuit(2*n+1, name='vd_numerator' if numerator else 'vd_purity')
            joint.compose(prepared, qubits=range(n), inplace=True)
            joint.compose(prepared, qubits=range(n, 2*n), inplace=True)
            ancilla = 2*n
            joint.h(ancilla)
            for q in range(n):
                joint.cswap(ancilla, q, n+q)
            if numerator:
                for q, axis in enumerate(reversed(observable)):
                    if axis != 'I':
                        getattr(joint, 'c'+axis.lower())(ancilla, q)
            joint.h(ancilla)
            joint.measure_all()
            joint.metadata = {'diting_q_vd': {'observable': observable,
                'role': 'numerator' if numerator else 'denominator', 'ancilla': ancilla,
                'num_copies': 2, 'num_data_qubits': n}}
            jobs.append(joint)
        return jobs
    joint = QuantumCircuit(2 * n, name='vd_two_copy')
    joint.compose(prepared, qubits=range(n), inplace=True)
    joint.compose(prepared, qubits=range(n, 2 * n), inplace=True)
    for i in range(n):
        joint.cx(i, n + i)
        joint.ch(n + i, i)
        joint.cx(i, n + i)
    joint.measure_all()
    return [joint]


def combine_results(results, *, num_qubits=None, observable=None, min_denominator=1e-8,
                    return_details=False):
    """Combine local-Z readout or denominator/numerator Pauli Hadamard tests.

    Return {'Z0': ..., 'Z1': ...} in original logical-qubit order, or details
    including the estimated purity and unnormalized local numerators.
    With observable, return a scalar from two 2n+1-bit mappings ordered
    denominator then numerator; details contain expectation/numerator/denominator.
    The threshold guards against division by small purity estimates.
    Finite-shot estimates remain unclipped and can exceed [-1,1].
    """
    threshold = _threshold(min_denominator)
    if isinstance(results, Mapping):
        raise TypeError('Pass a length-one sequence of result mappings.')
    results = list(results)
    if observable is not None:
        n = len(observable) if num_qubits is None else positive_int(num_qubits, 'num_qubits')
        pauli_label(observable, n)
        if len(results) != 2:
            raise ValueError('Pauli VD expects denominator then numerator counts (two mappings).')
        denominator, mass_den = _ancilla_expectation(results[0], n)
        _checked_purity(denominator, threshold)
        numerator, mass_num = _ancilla_expectation(results[1], n)
        value = numerator / denominator
        if not return_details:
            return value
        return {'expectation': value, 'observable': observable, 'numerator': numerator,
                'denominator': denominator, 'input_mass': [mass_den, mass_num], 'num_copies': 2,
                'num_qubits': n, 'min_denominator': threshold}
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
    _checked_purity(denominator, threshold)
    expectations = {f'Z{i}': value / denominator for i, value in enumerate(numerators)}
    if not return_details:
        return expectations
    return {'expectations': expectations, 'denominator': denominator,
            'numerators': {f'Z{i}': value for i, value in enumerate(numerators)},
            'min_denominator': threshold, 'input_mass': total, 'num_copies': 2,
            'num_qubits': n}


def execute_with_vd(circuit, executor, *, observable=None, min_denominator=1e-8,
                    return_details=False):
    """Thin wrapper; executor receives complete measured circuits and returns counts."""
    if not callable(executor):
        raise TypeError('executor must be callable.')
    _threshold(min_denominator)
    circuits = construct_circuits(circuit, observable=observable)
    first = executor(circuits[0])
    if observable is not None:
        check_denominator(first, num_qubits=circuit.num_qubits, min_denominator=min_denominator)
    return combine_results([first] + [executor(c) for c in circuits[1:]], num_qubits=circuit.num_qubits,
                           observable=observable,
                           min_denominator=min_denominator, return_details=return_details)
