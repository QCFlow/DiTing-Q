# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DiTing-Q contributors
# Independent implementation of Bonet-Monroig et al., PRA 98, 062339 (2018),
# https://arxiv.org/abs/1807.10050. Qermit PostselectMgr was reviewed as a
# comparison, not copied; see THIRD_PARTY_NOTICES.md.
"""Symmetry verification by diagonal postselection or Pauli syndrome readout.

The caller must know that the ideal state belongs to the requested sector.
This conditions a measured distribution; it cannot detect sector-preserving
errors. Commuting Pauli generators can be verified with one ancilla each,
followed by data readout in the requested observable's local Pauli bases.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral

from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli

from diting_q._stateprep import state_preparation
from diting_q._validation import positive_int
from diting_q._measurement import pauli_label, parity
from diting_q.distributions import canonical_counts, infer_num_bits


class NoAcceptedResultsError(ValueError):
    """No positive result mass remains in the requested symmetry sector."""


def _conditions(symmetries, sectors, hamming_weight, width, *, general=False):
    if isinstance(symmetries, str):
        raise TypeError('symmetries must be a sequence of I/Z strings, not one string.')
    symmetries = tuple(symmetries)
    allowed = set('IXYZ' if general else 'IZ')
    if any(not isinstance(s, str) or len(s) != width or set(s) - allowed
           for s in symmetries):
        raise ValueError(f'Each symmetry must use {sorted(allowed)} with length {width}.')
    if general and any(not Pauli(a).commutes(Pauli(b))
                       for i, a in enumerate(symmetries) for b in symmetries[i+1:]):
        raise ValueError('Pauli symmetry generators must commute pairwise.')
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
    if general:
        # Signed symplectic elimination catches dependent contradictions,
        # including XX*YY = -ZZ, before any acquisition occurs.
        pivots = {}
        for symmetry, sector in zip(symmetries, sectors):
            current, target = Pauli(symmetry), sector
            while True:
                bits = tuple(current.x) + tuple(current.z)
                pivot = next((i for i, bit in enumerate(bits) if bit), None)
                if pivot is None:
                    if abs((-1j)**int(current.phase)-target) > 1e-12:
                        raise ValueError('Contradictory symmetry sectors, including dependent generators.')
                    break
                if pivot not in pivots:
                    pivots[pivot] = current, target
                    break
                other, eigenvalue = pivots[pivot]
                current = current.dot(other)
                target *= eigenvalue
    if hamming_weight is not None:
        if isinstance(hamming_weight, bool) or not isinstance(hamming_weight, Integral) or not 0 <= hamming_weight <= width:
            raise ValueError('hamming_weight must be an integer between 0 and num_qubits.')
    if not symmetries and hamming_weight is None:
        raise ValueError('Provide symmetries or hamming_weight.')
    return symmetries, sectors


def _selection(symmetries, sectors, hamming_weight, width, observable):
    symmetries = tuple(symmetries) if not isinstance(symmetries, str) else symmetries
    if observable is not None:
        pauli_label(observable, width)
    symmetries, sectors = _conditions(symmetries, sectors, hamming_weight, width, general=True)
    ancillas = any(set(s) - set('IZ') for s in (*symmetries, observable or ''))
    if ancillas and hamming_weight is not None:
        raise ValueError('Hamming-weight selection requires computational-basis data readout and I/Z symmetries.')
    return symmetries, sectors, ancillas


def construct_circuits(circuit: QuantumCircuit, *, symmetries=(), sectors=None,
                       hamming_weight=None, observable=None) -> list[QuantumCircuit]:
    """Return diagonal readout or commuting-Pauli syndrome measurements.

    Existing full identity terminal readout is accepted. Partial/swapped or
    mid-circuit readout, reset, delay and unbound parameters are rejected.
    X/Y symmetries or observable use n+k qubits, with syndrome j at q[n+j].
    Every q[i] is measured to c[i]. Hamming weight requires diagonal readout.
    """
    prepared = state_preparation(circuit)
    # The no-options API remains a plain computational-basis acquisition job.
    if not symmetries and hamming_weight is None and observable is None and sectors is None:
        return [prepared.measure_all(inplace=False)]
    n = prepared.num_qubits
    symmetries, sectors, ancillas = _selection(symmetries, sectors, hamming_weight, n, observable)
    if not ancillas:
        return [prepared.measure_all(inplace=False)]
    joint = QuantumCircuit(n+len(symmetries), name='sv_pauli_syndromes')
    joint.compose(prepared, qubits=range(n), inplace=True)
    for j, symmetry in enumerate(symmetries):
        ancilla = n+j
        joint.h(ancilla)
        for q, axis in enumerate(reversed(symmetry)):
            if axis != 'I':
                getattr(joint, 'c'+axis.lower())(ancilla, q)
        joint.h(ancilla)
    # Rotations apply to data only; syndrome ancillas remain in Z.
    for q, axis in enumerate(reversed(observable or 'Z'*n)):
        if axis == 'Y':
            joint.sdg(q)
        if axis in 'XY':
            joint.h(q)
    joint.measure_all()
    joint.metadata = {'diting_q_sv': {'num_data_qubits': n,
        'symmetries': list(symmetries), 'sectors': list(sectors),
        'syndrome_qubits': list(range(n, n+len(symmetries))),
        'observable': observable, 'measurement': 'ancilla_pauli'}}
    return [joint]


def combine_results(results, *, symmetries=(), sectors=None, hamming_weight=None,
                    num_qubits=None, observable=None, return_details=False):
    """Condition counts on known ideal sectors, optionally return a Pauli mean.

    ``results`` is a length-one sequence of mappings. Both symmetry strings
    and keys use highest index on the left. In the ancilla path, retain the
    entire n+k-bit record: syndrome bits are selected then marginalized.
    Return normalized surviving probabilities, or a diagnostic dictionary.
    Mass is not inferred to be shots; zero acceptance raises an explicit error.
    """
    if isinstance(results, Mapping):
        raise TypeError('Pass a length-one sequence of result mappings.')
    results = list(results)
    if len(results) != 1:
        raise ValueError('SV expects exactly one result mapping.')
    if num_qubits is None:
        # Non-diagonal symmetry labels/observable specify data width; the full
        # record includes syndrome bits and cannot determine it by itself.
        width = (len(observable) if isinstance(observable, str) else
                 len(symmetries[0]) if symmetries and not isinstance(symmetries, str)
                 else infer_num_bits(results[0]))
    else:
        width = positive_int(num_qubits, 'num_qubits')
    symmetries, sectors, ancillas = _selection(symmetries, sectors, hamming_weight, width, observable)
    counts = canonical_counts(results[0], num_bits=width+(len(symmetries) if ancillas else 0))
    retained = {}
    for key, mass in counts.items():
        if ancillas:
            if all((1 if key[-1-width-j] == '0' else -1) == sector
                   for j, sector in enumerate(sectors)) and mass > 0:
                data = key[-width:]
                retained[data] = retained.get(data, 0.) + mass
            continue
        if hamming_weight is not None and key.count('1') != hamming_weight:
            continue
        if all((-1) ** sum(bit == '1' and op == 'Z' for bit, op in zip(key, symmetry)) == sector
               for symmetry, sector in zip(symmetries, sectors)) and mass > 0:
            retained[key] = mass
    accepted = math.fsum(retained.values())
    if accepted <= 0:
        raise NoAcceptedResultsError('No positive result mass survives symmetry verification.')
    probabilities = {key: float(value / accepted) for key, value in retained.items()}
    value = probabilities if observable is None else parity(probabilities, observable)
    if not return_details:
        return value
    total = math.fsum(counts.values())
    return {'probabilities': probabilities, 'expectation': None if observable is None else value,
            'observable': observable, 'measurement': 'ancilla_pauli' if ancillas else 'diagonal',
            'acceptance_rate': accepted / total,
            'accepted_mass': accepted, 'input_mass': total, 'discarded_mass': total - accepted,
            'symmetries': list(symmetries), 'sectors': list(sectors),
            'hamming_weight': hamming_weight, 'num_qubits': width}


def execute_with_sv(circuit, executor, *, symmetries=(), sectors=None,
                    hamming_weight=None, observable=None, return_details=False):
    """Thin construct/execute/combine wrapper; executor(circuit) returns counts."""
    if not callable(executor):
        raise TypeError('executor must be callable.')
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError('circuit must be a QuantumCircuit.')
    symmetries, sectors, _ = _selection(symmetries, sectors, hamming_weight,
                                       circuit.num_qubits, observable)
    circuits = construct_circuits(circuit, symmetries=symmetries, sectors=sectors,
                                  hamming_weight=hamming_weight, observable=observable)
    return combine_results([executor(circuits[0])], symmetries=symmetries, sectors=sectors,
                           hamming_weight=hamming_weight, num_qubits=circuit.num_qubits,
                           observable=observable,
                           return_details=return_details)
