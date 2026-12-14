# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DiTing-Q contributors
# Independent implementation of Bonet-Monroig et al., PRA 98, 062339 (2018),
# https://arxiv.org/abs/1807.10050. Qermit PostselectMgr was reviewed as a
# comparison, not copied; see THIRD_PARTY_NOTICES.md.
"""Verify diagonal I/Z symmetries or fixed Hamming weight from terminal counts.

The caller must know that the ideal state belongs to the requested sector.
This conditions a measured distribution; it cannot detect sector-preserving
errors. No ancilla verification or arbitrary X/Y symmetry is implemented.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral

from qiskit import QuantumCircuit

from diting_q._stateprep import state_preparation
from diting_q._validation import positive_int
from diting_q.distributions import canonical_counts, infer_num_bits


class NoAcceptedResultsError(ValueError):
    """No positive result mass remains in the requested symmetry sector."""


def _conditions(symmetries, sectors, hamming_weight, width):
    if isinstance(symmetries, str):
        raise TypeError('symmetries must be a sequence of I/Z strings, not one string.')
    symmetries = tuple(symmetries)
    if any(not isinstance(s, str) or len(s) != width or set(s) - {'I', 'Z'}
           for s in symmetries):
        raise ValueError(f'Each symmetry must be an I/Z string of length {width}.')
    sectors = (1,) * len(symmetries) if sectors is None else tuple(sectors)
    if len(sectors) != len(symmetries) or any(
        isinstance(s, bool) or not isinstance(s, Integral) or s not in (-1, 1)
        for s in sectors
    ):
        raise ValueError('Provide one integer sector (+1 or -1) per symmetry.')
    known = {}
    for symmetry, sector in zip(symmetries, sectors):
        if (symmetry == 'I' * width and sector == -1) or (
            symmetry in known and known[symmetry] != sector
        ):
            raise ValueError('Contradictory symmetry sectors.')
        known[symmetry] = sector
    if hamming_weight is not None:
        if isinstance(hamming_weight, bool) or not isinstance(hamming_weight, Integral) or not 0 <= hamming_weight <= width:
            raise ValueError('hamming_weight must be an integer between 0 and num_qubits.')
    if not symmetries and hamming_weight is None:
        raise ValueError('Provide symmetries or hamming_weight.')
    return symmetries, sectors


def construct_circuits(circuit: QuantumCircuit) -> list[QuantumCircuit]:
    """Return one copied preparation with full q[i] -> c[i] Z readout.

    Existing full identity terminal readout is accepted. Partial/swapped or
    mid-circuit readout, reset, delay and unbound parameters are rejected.
    """
    return [state_preparation(circuit).measure_all(inplace=False)]


def combine_results(results, *, symmetries=(), sectors=None, hamming_weight=None,
                    num_qubits=None, return_details=False) -> dict:
    """Condition the single counts/probabilities result on known ideal sectors.

    ``results`` is a length-one sequence of mappings. Both symmetry strings
    and keys use c[n-1]...c[0]; no marginalization or bit reversal occurs.
    Return normalized surviving probabilities, or a diagnostic dictionary.
    Mass is not inferred to be shots; zero acceptance raises an explicit error.
    """
    if isinstance(results, Mapping):
        raise TypeError('Pass a length-one sequence of result mappings.')
    results = list(results)
    if len(results) != 1:
        raise ValueError('SV expects exactly one result mapping.')
    width = infer_num_bits(results[0]) if num_qubits is None else positive_int(num_qubits, 'num_qubits')
    symmetries, sectors = _conditions(symmetries, sectors, hamming_weight, width)
    counts = canonical_counts(results[0], num_bits=width)
    retained = {}
    for key, mass in counts.items():
        if hamming_weight is not None and key.count('1') != hamming_weight:
            continue
        if all((-1) ** sum(bit == '1' and op == 'Z' for bit, op in zip(key, symmetry)) == sector
               for symmetry, sector in zip(symmetries, sectors)) and mass > 0:
            retained[key] = mass
    accepted = math.fsum(retained.values())
    if accepted <= 0:
        raise NoAcceptedResultsError('No positive result mass survives symmetry verification.')
    probabilities = {key: float(value / accepted) for key, value in retained.items()}
    if not return_details:
        return probabilities
    total = math.fsum(counts.values())
    return {'probabilities': probabilities, 'acceptance_rate': accepted / total,
            'accepted_mass': accepted, 'input_mass': total, 'discarded_mass': total - accepted,
            'symmetries': list(symmetries), 'sectors': list(sectors),
            'hamming_weight': hamming_weight, 'num_qubits': width}


def execute_with_sv(circuit, executor, *, symmetries=(), sectors=None,
                    hamming_weight=None, return_details=False) -> dict:
    """Thin construct/execute/combine wrapper; executor(circuit) returns counts."""
    if not callable(executor):
        raise TypeError('executor must be callable.')
    circuits = construct_circuits(circuit)
    symmetries, sectors = _conditions(symmetries, sectors, hamming_weight, circuit.num_qubits)
    return combine_results([executor(circuits[0])], symmetries=symmetries, sectors=sectors,
                           hamming_weight=hamming_weight, num_qubits=circuit.num_qubits,
                           return_details=return_details)
