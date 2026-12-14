# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DiTing-Q contributors
# Independent implementation of McClean et al., arXiv:1603.05681 (2016).
# Mitiq mitiq/qse/{qse.py,qse_utils.py}, GPL v3, commit
# 325e00f99ba43864e767ecd4e22c52917b78f59f was reviewed for workflow comparison;
# no implementation code is copied. See 使用手册.md (QSE section) and THIRD_PARTY_NOTICES.md.
"""Pauli QSE with complex matrix elements and a truncated Hermitian metric.

For supplied Pauli checks E_i, construct S_ij=<E_i^dagger E_j>,
H_ij=<E_i^dagger H E_j>, and O_ij=<E_i^dagger O E_j>. Minimize c^dagger H c
subject to c^dagger S c=1 in the retained positive metric subspace, then return
c^dagger O c / (c^dagger S c). The filter sum_i c_i E_i need not be a projector.
Only expectations are returned; this is not an ideal-state sampler or GSE.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

import numpy as np
from qiskit import QuantumCircuit

from diting_q._stateprep import state_preparation
from diting_q.distributions import canonical_counts


class QSEStabilityError(ValueError):
    """The overlap metric is materially indefinite or has no retained support."""


# Unphased Pauli products: left * right = phase * result.
_PRODUCT = {
    ('X', 'Y'): (1j, 'Z'), ('Y', 'X'): (-1j, 'Z'),
    ('Y', 'Z'): (1j, 'X'), ('Z', 'Y'): (-1j, 'X'),
    ('Z', 'X'): (1j, 'Y'), ('X', 'Z'): (-1j, 'Y'),
}


def _multiply(left, right):
    phase, label = 1, []
    for a, b in zip(left, right):
        if a == 'I':
            factor, p = 1, b
        elif b == 'I':
            factor, p = 1, a
        elif a == b:
            factor, p = 1, 'I'
        else:
            factor, p = _PRODUCT[a, b]
        phase *= factor
        label.append(p)
    return phase, ''.join(label)


def _label(value, width=None):
    if not isinstance(value, str):
        raise TypeError('Pauli labels must be strings.')
    if not value or set(value) - set('IXYZ') or (width is not None and len(value) != width):
        raise ValueError('Use nonempty, equal-width, unphased I/X/Y/Z labels.')
    return value


def _real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f'{name} must be a real number.')
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite.')
    return float(value)


def _operator(value, width, name):
    if not isinstance(value, Mapping):
        raise TypeError(f'{name} must be a mapping of Pauli labels to real coefficients.')
    if not value:
        raise ValueError(f'{name} must not be empty; use an identity term with coefficient 0 for zero.')
    return {_label(p, width): _real(c, f'{name} coefficient') for p, c in value.items()}


def _problem(check_operators, hamiltonian, observable):
    if isinstance(check_operators, (str, Mapping, set, frozenset)):
        raise TypeError('check_operators must be an ordered sequence of Pauli labels.')
    checks = tuple(check_operators)
    if not checks:
        raise ValueError('At least one check operator is required.')
    _label(checks[0])
    width = len(checks[0])
    for p in checks:
        _label(p, width)
    if len(set(checks)) != len(checks):
        raise ValueError('Duplicate check operators are not allowed.')
    hamiltonian = _operator(hamiltonian, width, 'hamiltonian')
    observable = hamiltonian if observable is None else _operator(observable, width, 'observable')
    identity = 'I' * width

    def expand(operator):
        entries = []
        for left in checks:
            row = []
            for right in checks:
                terms = {}
                for p, coefficient in operator.items():
                    phase1, intermediate = _multiply(left, p)
                    phase2, label = _multiply(intermediate, right)
                    terms[label] = terms.get(label, 0) + coefficient * phase1 * phase2
                row.append({p: c for p, c in terms.items() if c != 0})
            entries.append(row)
        return entries

    expansions = (expand({identity: 1.0}), expand(hamiltonian), expand(observable))
    paulis = sorted({p for matrix in expansions for row in matrix
                     for entry in row for p in entry if p != identity})
    return checks, identity, expansions, paulis


def measurement_paulis(check_operators, hamiltonian, observable=None) -> list[str]:
    """Return sorted unique nonidentity Pauli labels needed for S, H and O.

    Checks are distinct, unphased Pauli strings; H and O are nonempty mappings
    {label: real coefficient}. All labels use q[n-1]...q[0] order and have the
    same width. O defaults to H. Identity moments are exactly one and omitted.
    Include I in the checks to retain the unfiltered state as a candidate.
    No Pauli grouping or automatic subspace selection is performed.
    """
    return _problem(check_operators, hamiltonian, observable)[3]


def construct_circuits(circuit: QuantumCircuit, check_operators, hamiltonian,
                       observable=None) -> list[QuantumCircuit]:
    """Construct one full-width readout per label from measurement_paulis().

    Prepare the same static bound circuit each time, rotate X with H and Y
    with Sdg then H, and measure q[i] into c[i]. Identity positions are also
    measured but ignored when computing parity. Labels are recorded in
    metadata['diting_q_qse_pauli']. No backend or ideal target is accessed.
    Full identity terminal readout may be supplied and is replaced; dynamic
    circuits, resets and state initialization instructions are rejected.
    """
    prepared = state_preparation(circuit)
    _, identity, _, paulis = _problem(check_operators, hamiltonian, observable)
    if prepared.num_qubits != len(identity):
        raise ValueError('Circuit width must equal the Pauli label width.')
    circuits = []
    for p in paulis:
        measured = prepared.copy()
        measured.name = f'qse_{p}'
        measured.metadata['diting_q_qse_pauli'] = p
        for qubit, axis in enumerate(reversed(p)):
            if axis == 'Y':
                measured.sdg(qubit)
            if axis in 'XY':
                measured.h(qubit)
        measured.measure_all()
        circuits.append(measured)
    return circuits


def _tolerances(rcond, psd_tolerance):
    rcond = _real(rcond, 'rcond')
    tolerance = _real(psd_tolerance, 'psd_tolerance')
    if not 0 < rcond < 1 or tolerance < 0:
        raise ValueError('Require 0 < rcond < 1 and psd_tolerance >= 0.')
    return rcond, tolerance


def _moments(results, paulis, identity):
    if isinstance(results, Mapping):
        if set(results) != set(paulis):
            raise ValueError('Expectation mapping keys must exactly match measurement_paulis().')
        moments = {p: _real(results[p], f'<{p}>') for p in paulis}
        input_mass = None
    else:
        results = list(results)
        if len(results) != len(paulis):
            raise ValueError('Results must have one counts mapping per measurement Pauli, in order.')
        moments, input_mass = {}, []
        for p, data in zip(paulis, results):
            counts = canonical_counts(data, num_bits=len(identity))
            total = math.fsum(counts.values())
            support = [i for i, axis in enumerate(p) if axis != 'I']
            moments[p] = math.fsum((mass / total) * (-1 if sum(int(key[i]) for i in support) % 2 else 1)
                                    for key, mass in counts.items())
            input_mass.append(total)
    moments[identity] = 1.0
    return moments, input_mass


def combine_results(results, check_operators, hamiltonian, observable=None, *,
                    rcond=1e-8, psd_tolerance=1e-8, return_details=False):
    """Fit a minimum-energy QSE filter and return its un-clipped O expectation.

    results is either a sequence of full-width counts/probability mappings in
    measurement_paulis() order, or {Pauli label: real expectation} with exactly
    those keys. No identity measurement is needed; an all-identity problem
    accepts [] or {}. Input objects are never modified.

    Retain eigenvalues of S strictly above rcond*max_eigenvalue(S). If any
    eigenvalue is below -psd_tolerance*max(1,max_abs_eigenvalue(S)), raise
    QSEStabilityError. Smaller negative values are discarded and reported.
    Whiten the retained metric, then diagonalize a Hermitian reduced H.
    Tolerances are numerical choices, not statistical confidence bounds.

    return_details includes complex coefficients and S/H/O matrices, retained
    rank/condition, metric spectrum, energy and reduced energy gap. A zero
    energy gap implies a nonunique filter; an independent O may then depend
    on the eigensolver's choice within the ground eigenspace. Finite-shot
    fitting and truncation can introduce bias; improvement is not guaranteed.
    """
    rcond, tolerance = _tolerances(rcond, psd_tolerance)
    checks, identity, expansions, paulis = _problem(check_operators, hamiltonian, observable)
    moments, input_mass = _moments(results, paulis, identity)

    def evaluate(entries):
        matrix = np.array([[sum(c * moments[p] for p, c in entry.items())
                            for entry in row] for row in entries], dtype=complex)
        matrix = matrix / 2 + matrix.conj().T / 2
        if not np.all(np.isfinite(matrix)):
            raise QSEStabilityError('Nonfinite matrix entries; reduce operator or moment scales.')
        return matrix

    overlap, energy_matrix, observable_matrix = map(evaluate, expansions)
    metric_values, metric_vectors = np.linalg.eigh(overlap)
    scale = max(1.0, float(np.max(np.abs(metric_values))))
    if metric_values[0] < -tolerance * scale:
        raise QSEStabilityError(
            f'Overlap matrix is indefinite: min eigenvalue={metric_values[0]:g}. '
            'Acquire more data or revise the subspace; no PSD projection was applied.')
    cutoff = rcond * max(0.0, float(metric_values[-1]))
    retained = metric_values > cutoff
    if not np.any(retained):
        raise QSEStabilityError('Overlap matrix has no retained positive support.')
    whitening = metric_vectors[:, retained] / np.sqrt(metric_values[retained])
    reduced = whitening.conj().T @ energy_matrix @ whitening
    reduced = reduced / 2 + reduced.conj().T / 2
    if not np.all(np.isfinite(reduced)):
        raise QSEStabilityError('Nonfinite reduced Hamiltonian; revise scales or the metric cutoff.')
    energies, vectors = np.linalg.eigh(reduced)
    coefficients = whitening @ vectors[:, 0]
    # Fix arbitrary global phase for reproducible diagnostics.
    pivot = int(np.argmax(np.abs(coefficients)))
    coefficients *= np.exp(-1j * np.angle(coefficients[pivot]))
    denominator = float(np.vdot(coefficients, overlap @ coefficients).real)
    if not math.isfinite(denominator) or denominator <= 0:
        raise QSEStabilityError('Nonpositive or nonfinite filter normalization.')
    expectation = float((np.vdot(coefficients, observable_matrix @ coefficients) / denominator).real)
    energy = float((np.vdot(coefficients, energy_matrix @ coefficients) / denominator).real)
    if not math.isfinite(expectation) or not math.isfinite(energy):
        raise QSEStabilityError('Nonfinite QSE output; inspect the operator scales and metric cutoff.')
    if not return_details:
        return expectation
    positive = metric_values[retained]
    return {
        'expectation': expectation, 'energy': energy, 'coefficients': coefficients,
        'check_operators': list(checks), 'measurement_paulis': paulis,
        'overlap_matrix': overlap, 'hamiltonian_matrix': energy_matrix,
        'observable_matrix': observable_matrix, 'metric_eigenvalues': metric_values,
        'retained_rank': int(np.sum(retained)), 'discarded_rank': int(np.sum(~retained)),
        'discarded_negative_eigenvalues': int(np.sum(metric_values < 0)),
        'retained_condition': float(positive[-1] / positive[0]),
        'metric_cutoff': cutoff, 'rcond': rcond, 'psd_tolerance': tolerance,
        'energy_gap': float(energies[1] - energies[0]) if len(energies) > 1 else None,
        'denominator': denominator, 'input_mass': input_mass,
        'num_measurement_circuits': len(paulis),
        'estimation_mode': 'same_data_fit_and_evaluate',
        'weights_are_data_dependent': True,
        'standard_error': None, 'accuracy_certified': False,
        'evidence_missing': ['finite_data_filter_selection', 'subspace_target_bias',
                             'metric_truncation_uncertainty'],
    }


def fit_filter(results, check_operators, hamiltonian, *, rcond=1e-8, psd_tolerance=1e-8):
    """Fit and freeze coefficients using fitting data only.

    Acquire fitting results in measurement_paulis(checks, H) order. For later
    confirmation of O, acquire NEW results in measurement_paulis(checks, O)
    order and call evaluate_filter. Independence is a caller obligation.
    """
    details = combine_results(results, check_operators, hamiltonian, rcond=rcond,
                              psd_tolerance=psd_tolerance, return_details=True)
    coefficients = details['coefficients'].copy()
    coefficients.setflags(write=False)
    return {'check_operators': tuple(details['check_operators']),
            'coefficients': coefficients, 'fit_diagnostics': details,
            'accuracy_certified': False}


def evaluate_filter(results, fitted_filter, observable, *, min_denominator=1e-8,
                    return_details=False):
    """Evaluate frozen QSE coefficients on caller-supplied confirmation data.

    No eigensolve, coefficient refit, clipping or confidence claim is performed.
    min_denominator is a numerical guard, not a confidence lower bound. The
    result remains a ratio; fixed coefficients alone do not certify precision.
    """
    if not isinstance(fitted_filter, Mapping):
        raise TypeError('fitted_filter must be returned by fit_filter.')
    guard = _real(min_denominator, 'min_denominator')
    if guard <= 0:
        raise ValueError('min_denominator must be positive.')
    checks, identity, expansions, paulis = _problem(
        fitted_filter.get('check_operators', ()), observable, observable)
    coefficients = np.asarray(fitted_filter.get('coefficients'), dtype=complex)
    if coefficients.shape != (len(checks),) or not np.isfinite(coefficients).all():
        raise ValueError('Frozen coefficients must be finite and match check_operators.')
    moments, mass = _moments(results, paulis, identity)
    matrices = [np.array([[sum(c * moments[p] for p, c in entry.items())
                           for entry in row] for row in expansion], dtype=complex)
                for expansion in (expansions[0], expansions[2])]
    denominator = _real(np.vdot(coefficients, matrices[0] @ coefficients).real, 'denominator')
    if denominator <= guard:
        raise QSEStabilityError('Frozen filter confirmation denominator is below min_denominator.')
    numerator = _real(np.vdot(coefficients, matrices[1] @ coefficients).real, 'numerator')
    value = numerator / denominator
    if not math.isfinite(value):
        raise QSEStabilityError('Nonfinite frozen-filter expectation.')
    if not return_details:
        return value
    return {'expectation': value, 'numerator': numerator, 'denominator': denominator,
            'measurement_paulis': paulis, 'input_mass': mass,
            'estimation_mode': 'fixed_filter_confirmation', 'coefficients_refitted': False,
            'independent_confirmation_required': True, 'independence_verified': False,
            'standard_error': None, 'accuracy_certified': False,
            'evidence_missing': ['confirmation_independence', 'ratio_concentration',
                                 'subspace_target_bias']}


def execute_with_qse(circuit, executor, check_operators, hamiltonian,
                     observable=None, *, rcond=1e-8, psd_tolerance=1e-8,
                     return_details=False):
    """Thin convenience wrapper: executor(readout_circuit) -> counts mapping."""
    if not callable(executor):
        raise TypeError('executor must be callable.')
    _tolerances(rcond, psd_tolerance)
    # Materialize once so a caller-supplied iterator is not consumed twice.
    checks, _, _, _ = _problem(check_operators, hamiltonian, observable)
    circuits = construct_circuits(circuit, checks, hamiltonian, observable)
    return combine_results([executor(item) for item in circuits], checks,
                           hamiltonian, observable, rcond=rcond,
                           psd_tolerance=psd_tolerance, return_details=return_details)
