# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DiTing-Q contributors
# Independent implementation of Filippov, Leahy, Rossi and Garcia-Perez,
# arXiv:2307.11740v2, Eq. (1), Appendices A and G. No Algorithmiq, PNA,
# quimb, monoprop or portc implementation code is copied. GPL-3.0-only.
"""Given-model TEM: middle-out MPO inversion and local Pauli IC estimation.

Noise after gate l is N_l = exp(sum_j rate_j (P_j . P_j - I)).
Build M_l = U_l M_{l-1} U_l^{-1} N_l^{-1}, starting from identity.
The map is contracted with product duals D=(I+3*sigma_axis*sign)/2.
Only a scalar expectation is returned. Model learning, hardware jobs and
readout mitigation are caller responsibilities. Compression introduces bias.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from itertools import product
from numbers import Integral, Real

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from diting_q._rng import as_rng
from diting_q._measurement import parity
from diting_q._stateprep import state_preparation
from diting_q._validation import positive_int
from diting_q.distributions import canonical_counts
from diting_q.pea import PauliLindbladNoise
from ._mpo import (TEMResourceError, TEMStabilityError, compress, contract,
                   identity_mpo, local_unitary_ptm, update_pair, update_single)


def _real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f'{name} must be real.')
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite.')
    return float(value)


def _basis_labels(labels, n):
    if isinstance(labels, (str, Mapping, set, frozenset)):
        raise TypeError('measurement_bases must be an ordered sequence of XYZ labels.')
    labels = list(labels)
    if not labels:
        raise ValueError('At least one measurement basis is required.')
    for label in labels:
        if not isinstance(label, str):
            raise TypeError('Measurement basis labels must be strings.')
        if len(label) != n or set(label) - set('XYZ'):
            raise ValueError('Each measurement basis must contain exactly n X/Y/Z symbols.')
    return labels


def construct_circuits(circuit: QuantumCircuit, *, measurement_bases=None,
                       num_samples=None, random_state=None) -> list[QuantumCircuit]:
    """Return IC local-Pauli readout circuits, ordered and without deduplication.

    If bases are not supplied, draw num_samples (default 100) independent
    uniform XYZ labels with as_rng(random_state). Alternatively supply explicit
    measurement_bases; then num_samples and random_state must be omitted.
    Labels are q[n-1]...q[0], readout is q[i]->c[i]. Each circuit metadata has
    diting_q_tem.basis. Equal averaging is valid for independent uniform basis
    draws, or exhaustive uniformly balanced basis enumeration, not arbitrary
    biased/fixed basis collections. No quantum job is submitted.
    """
    prepared = state_preparation(circuit)
    n = prepared.num_qubits
    if measurement_bases is None:
        samples = positive_int(100 if num_samples is None else num_samples, 'num_samples')
        rng = as_rng(random_state)
        labels = [''.join(rng.choice(list('XYZ'), size=n)) for _ in range(samples)]
    else:
        if num_samples is not None or random_state is not None:
            raise ValueError('Explicit measurement_bases cannot be combined with sampling options.')
        labels = _basis_labels(measurement_bases, n)
    circuits = []
    for index, label in enumerate(labels):
        measured = prepared.copy()
        measured.name = f'tem_{index}_{label}'
        measured.metadata = deepcopy(prepared.metadata or {})
        measured.metadata['diting_q_tem'] = {
            'basis': label, 'basis_probability_per_qubit': 1/3 if measurement_bases is None else None}
        for qubit, axis in enumerate(reversed(label)):
            if axis == 'Y':
                measured.sdg(qubit)
            if axis in 'XY':
                measured.h(qubit)
        measured.measure_all()
        circuits.append(measured)
    return circuits


def _inverse_noise_ptm(model, max_inverse_gain):
    diagonal = []
    for axes in product('IXYZ', repeat=len(model.paulis[0])):
        label = ''.join(axes)  # qarg0 first, unlike model labels
        strength = 0.0
        for generator, rate in zip(model.paulis, model.rates):
            anticommutes = sum(a != 'I' and b != 'I' and a != b
                               for a, b in zip(label, reversed(generator))) % 2
            if anticommutes:
                strength += 2 * rate
        if not math.isfinite(strength) or strength > math.log(max_inverse_gain):
            raise TEMStabilityError('Local inverse noise gain exceeds max_inverse_gain; '
                                    'this is a numerical resource guard, not a physical threshold.')
        diagonal.append(math.exp(strength))
    return np.diag(diagonal)


def build_mitigation_map(circuit: QuantumCircuit, noise_models, *,
                         max_bond_dimension=32, svd_cutoff=1e-12,
                         max_intermediate_elements=8_000_000,
                         max_inverse_gain=1e6) -> dict:
    """Build a compressed PTM MPO using the paper's middle-out recurrence.

    noise_models maps ORIGINAL circuit.data indices to PauliLindbladNoise,
    reusing PEA's integrated-rate convention and qarg bit order. All other
    gates are ideal in this model, but still propagate earlier errors. Noise
    acts after the specified gate, on its one/two qargs only. Barriers count
    in indices. Bound static one/two-qubit unitary gates are supported,
    including nonadjacent and reversed qargs; compile larger gates externally
    before attaching index models. Full identity terminal readout is stripped.

    No global dense 4**n map is formed. Each local recurrence is applied before
    compression. Nonadjacent gates use paired MPO-site swaps and compression,
    not extra quantum gates. max_intermediate_elements bounds uncompressed core
    storage and the largest two-site block (not total RAM/SVD workspace).
    Relative singular cutoff and max bond dimension control local SVD truncation.
    The result contains real cores and local truncation diagnostics.
    Evaluate overall bias on independent references. The input model is unchanged.
    """
    prepared = state_preparation(circuit)
    bond = positive_int(max_bond_dimension, 'max_bond_dimension')
    budget = positive_int(max_intermediate_elements, 'max_intermediate_elements')
    cutoff = _real(svd_cutoff, 'svd_cutoff')
    gain = _real(max_inverse_gain, 'max_inverse_gain')
    if not 0 <= cutoff < 1 or gain < 1:
        raise ValueError('Require 0 <= svd_cutoff < 1 and max_inverse_gain >= 1.')
    if not isinstance(noise_models, Mapping):
        raise TypeError('noise_models must map original instruction indices to noise models.')
    n = prepared.num_qubits
    if n * 16 > budget:
        raise TEMResourceError('Identity MPO already exceeds max_intermediate_elements.')
    models = {}
    for index, model in noise_models.items():
        if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(circuit.data):
            raise ValueError('Noise indices must identify original unitary gate instructions.')
        item = circuit.data[index]
        if item.operation.name in ('barrier', 'measure'):
            raise ValueError('A barrier or measurement cannot carry a gate-noise model.')
        if not isinstance(model, PauliLindbladNoise):
            raise TypeError('Every noise model must be PauliLindbladNoise.')
        if len(model.paulis[0]) != len(item.qubits):
            raise ValueError('Noise Pauli width must match gate qargs.')
        models[int(index)] = model

    # Validate all gates and inverse gains before constructing the MPO.
    gates = []
    max_gain_seen = 1.0
    for index, item in enumerate(prepared.data):
        if item.operation.name == 'barrier':
            continue
        if not 1 <= len(item.qubits) <= 2:
            raise ValueError('TEM currently supports only one/two-qubit gates; compile first.')
        unitary = Operator(item.operation).data
        if not np.isfinite(unitary).all() or not np.allclose(
                unitary.conj().T @ unitary, np.eye(len(unitary)), atol=1e-10, rtol=1e-10):
            raise ValueError('Gate matrix must be finite and unitary.')
        qargs = [prepared.find_bit(q).index for q in item.qubits]
        inverse = _inverse_noise_ptm(models[index], gain) if index in models else None
        if inverse is not None:
            max_gain_seen = max(max_gain_seen, float(np.max(inverse)))
        gates.append((index, qargs, unitary, inverse))

    cores = identity_mpo(n)
    records = []
    peak = n * 16
    active = False
    compression_bound = 0.0
    log_inverse_gain = 0.0
    local_gains = {}
    for index, qargs, unitary, inverse in gates:
        if not active and inverse is None:
            continue  # U I U^-1 = I before the first modeled noise
        active = True
        local_gain = 1.0 if inverse is None else float(np.max(inverse))
        local_gains[index] = local_gain
        log_inverse_gain += math.log(local_gain)
        compression_bound *= local_gain
        ptm = local_unitary_ptm(unitary, len(qargs))
        right = ptm.T if inverse is None else ptm.T @ inverse

        def finish(name):
            nonlocal cores, compression_bound
            cores, discarded = compress(cores, bond, cutoff)
            # Route-before errors still pass through this gate's inverse noise.
            error = math.sqrt(n - 1) * discarded
            compression_bound += error * (local_gain if name == 'route_pair' else 1.0)
            records.append({'instruction_index': index, 'factor': name,
                            'discarded_frobenius': discarded})

        if len(qargs) == 1:
            cores[qargs[0]] = update_single(cores[qargs[0]], ptm, right)
            finish('middle_out')
        else:
            low, high = sorted(qargs)
            if qargs[0] > qargs[1]:
                ptm = ptm.reshape(4, 4, 4, 4).transpose(1, 0, 3, 2).reshape(16, 16)
                right = right.reshape(4, 4, 4, 4).transpose(1, 0, 3, 2).reshape(16, 16)
            routing = list(range(high-1, low, -1))
            for site in routing:
                peak = max(peak, update_pair(cores, site, None, None, budget, swap=True))
                finish('route_pair')
            peak = max(peak, update_pair(cores, low, ptm, right, budget))
            finish('middle_out')
            for site in reversed(routing):
                peak = max(peak, update_pair(cores, site, None, None, budget, swap=True))
                finish('unroute_pair')
    for core in cores:
        core.setflags(write=False)
    return {'num_qubits': n, 'cores': tuple(cores), 'diagnostics': {
        'max_bond_dimension': bond, 'bond_dimensions': [c.shape[3] for c in cores[:-1]],
        'svd_cutoff': cutoff, 'compression_records': records,
        'modeled_instruction_indices': sorted(models), 'max_local_inverse_gain': max_gain_seen,
        'max_intermediate_elements': budget, 'peak_tensor_elements': peak,
        'stored_core_elements': sum(c.size for c in cores), 'max_inverse_gain': gain,
        'local_inverse_gains': local_gains, 'log_total_inverse_gain_bound': log_inverse_gain,
        'compression_frobenius_error_bound_exact_arithmetic': compression_bound,
        'compression_bound_assumptions': 'isometric QR/SVD environments; exact arithmetic; supplied gate model',
        'floating_point_error_bound': None, 'channel_model_error_bound': None,
        'accuracy_certified': False,
    }}


def _validated_map(mitigation_map):
    if not isinstance(mitigation_map, Mapping):
        raise TypeError('mitigation_map must be a dictionary returned by build_mitigation_map.')
    n = positive_int(mitigation_map.get('num_qubits'), 'mitigation_map.num_qubits')
    cores = mitigation_map.get('cores', ())
    if len(cores) != n:
        raise ValueError('One MPO core per qubit is required.')
    result, left_bond = [], 1
    for core in cores:
        if np.iscomplexobj(core):
            raise ValueError('MPO cores must be real PTM arrays.')
        array = np.asarray(core, dtype=float)
        if (array.ndim != 4 or array.shape[0] != left_bond or array.shape[1:3] != (4, 4)
                or array.shape[3] < 1 or not np.isfinite(array).all()):
            raise ValueError('Invalid MPO core shape, bond dimensions or finite entries.')
        result.append(array)
        left_bond = array.shape[3]
    if left_bond != 1:
        raise ValueError('The last MPO core must have right bond 1.')
    return n, result


def _observable(observable, n):
    if not isinstance(observable, Mapping):
        raise TypeError('observable must map Pauli labels to finite real coefficients.')
    if not observable:
        raise ValueError('observable must not be empty.')
    terms = {}
    for p, c in observable.items():
        if not isinstance(p, str):
            raise TypeError('Observable labels must be strings.')
        if len(p) != n or set(p) - set('IXYZ'):
            raise ValueError('Observable labels must be n-bit I/X/Y/Z strings.')
        terms[p] = _real(c, 'observable coefficient')
    return terms


def _compatible(pauli, basis):
    return all(p == 'I' or p == b for p, b in zip(pauli, basis))


def _omitted_row_bound(cores, pauli):
    # Bound the L1 norm of the omitted PTM entries using nonnegative
    # contractions. Track paths with and without an off-diagonal choice.
    diagonal = np.ones(1)
    omitted = np.zeros(1)
    with np.errstate(over='ignore', invalid='ignore'):
        for core, p in zip(cores, reversed(pauli)):
            index = 'IXYZ'.index(p)
            row = np.abs(core[:, index, :, :])
            same = row[:, index, :]
            other = np.sum(row[:, [j for j in range(4) if j != index], :], axis=1)
            omitted = omitted @ (same + other) + diagonal @ other
            diagonal = diagonal @ same
    return float(omitted[0])


def _diagonal_terms(cores, terms):
    bounds = {p: _omitted_row_bound(cores, p) for p, c in terms.items() if c}
    if not all(math.isfinite(v) for v in bounds.values()):
        raise TEMStabilityError('Nonfinite bound for omitted Pauli transfer terms.')
    bound = math.fsum(abs(terms[p]) * v for p, v in bounds.items())
    if bound > 1e-8:
        raise ValueError('Pauli-diagonal TEM would omit significant transfer terms; use IC measurements.')
    return bound


def _required_settings(terms, labels):
    if any(c and not any(_compatible(p, b) for b in labels) for p, c in terms.items()):
        raise ValueError('TEM measurement bases do not cover every nonzero observable term.')


def pauli_measurement_bases(mitigation_map, observable, *, measurement_bases=None):
    """Plan compatible XYZ bases for the requested Pauli terms of a diagonal PTM.

    Refuse if omitted transfer entries can contribute appreciably for the
    supplied map. Explicit bases are also allowed if they cover all terms.
    """
    n, cores = _validated_map(mitigation_map)
    terms = _observable(observable, n)
    _diagonal_terms(cores, terms)
    if measurement_bases is not None:
        labels = _basis_labels(measurement_bases, n)
        _required_settings(terms, labels)
        return labels
    groups = []
    for p in sorted((p for p, c in terms.items() if c), key=lambda p: (p.count('I'), p)):
        for i, group in enumerate(groups):
            if all(a == b or 'I' in (a, b) for a, b in zip(group, p)):
                groups[i] = ''.join(b if a == 'I' else a for a, b in zip(group, p))
                break
        else:
            groups.append(p)
    return [group.replace('I', 'Z') for group in groups] or ['Z' * n]


def _combine_diagonal(results, labels, cores, terms, mitigation_map, return_details):
    bound = _diagonal_terms(cores, terms)
    _required_settings(terms, labels)
    counts = [canonical_counts(item, num_bits=len(labels[0])) for item in results]
    raw, corrected = {}, {}
    eye = np.eye(4)
    for p, coefficient in terms.items():
        if not coefficient:
            continue
        estimates = [parity(item, p) for item, b in zip(counts, labels) if _compatible(p, b)]
        raw[p] = math.fsum(estimates) / len(estimates)
        gain = contract(cores, p, [eye['IXYZ'.index(axis)] for axis in reversed(p)])
        corrected[p] = raw[p] * gain
    expectation = math.fsum(terms[p] * value for p, value in corrected.items())
    if not math.isfinite(expectation):
        raise TEMStabilityError('Nonfinite TEM expectation.')
    if not return_details:
        return expectation
    return {'expectation': expectation,
            'unmitigated_expectation': math.fsum(terms[p] * value for p, value in raw.items()),
            'per_term_expectations': corrected, 'per_term_unmitigated': raw,
            'measurement_bases': labels, 'num_measurement_circuits': len(labels),
            'input_mass': [math.fsum(item.values()) for item in counts],
            'standard_error': None, 'measurement_design': 'pauli_diagonal',
            'measurement_design_verified': True, 'accuracy_certified': False,
            'omitted_transfer_bound_exact_arithmetic': bound,
            'map_diagnostics': deepcopy(mitigation_map.get('diagnostics', {}))}


def combine_results(results, measurement_bases, mitigation_map, observable, *, return_details=False,
                    measurement_design=None):
    """Contract IC measurement duals through the given MPO, returning an expectation.

    observable is {n-bit Pauli label: finite real coefficient}. Each results
    item is full-width counts/probabilities for the matching XYZ basis. Average
    within each setting, then average settings EQUALLY, including duplicates;
    unequal shot counts do not change basis probabilities. Valid for uniform
    independent random bases or exhaustive balanced XYZ bases. Ordinary fixed
    Z counts do not supply informationally complete data. No normalization or
    physical clipping of the TEM estimate is performed.

    Details include the same-data unmitigated IC estimate, setting means and
    masses. standard_error=None unless measurement_design='random_uniform'
    explicitly declares independent uniform setting draws. Then sample SE uses
    setting clusters, not total shots; fewer than two settings still yields None.
    'balanced' checks exhaustive equal XYZ multiplicities without inferring SE.
    'pauli_diagonal' uses only compatible settings for each requested term,
    and checks that the omitted transfer terms of the supplied MPO are negligible.
    No confidence certificate or calibration/model uncertainty is inferred.
    """
    n, cores = _validated_map(mitigation_map)
    labels = _basis_labels(measurement_bases, n)
    if measurement_design not in {None, 'random_uniform', 'balanced', 'pauli_diagonal'}:
        raise ValueError('Unknown TEM measurement design.')
    if measurement_design == 'balanced':
        from collections import Counter
        frequencies = Counter(labels)
        if len(frequencies) != 3**n or len(set(frequencies.values())) != 1:
            raise ValueError('balanced requires every XYZ basis equally often.')
    if isinstance(results, Mapping):
        raise TypeError('Pass a sequence of readout mappings, one per measurement setting.')
    results = list(results)
    if len(results) != len(labels):
        raise ValueError('Result count must match measurement_bases, including repeated settings.')
    terms = _observable(observable, n)
    if measurement_design == 'pauli_diagonal':
        return _combine_diagonal(results, labels, cores, terms, mitigation_map, return_details)
    estimates, raw_estimates, masses = [], [], []
    for label, data in zip(labels, results):
        counts = canonical_counts(data, num_bits=n)
        mass = math.fsum(counts.values())
        masses.append(mass)
        contributions, raw_contributions = [], []
        for key, weight in counts.items():
            duals = []
            for axis, bit in zip(reversed(label), reversed(key)):
                dual = np.zeros(4)
                dual[0] = 1
                dual['IXYZ'.index(axis)] = 3 * (1 - 2 * int(bit))
                duals.append(dual)
            score = math.fsum(c * contract(cores, p, duals) for p, c in terms.items())
            raw = math.fsum(c * math.prod(d['IXYZ'.index(axis)] for d, axis in zip(duals, reversed(p)))
                            for p, c in terms.items())
            contributions.append(weight / mass * score)
            raw_contributions.append(weight / mass * raw)
        estimates.append(math.fsum(contributions))
        raw_estimates.append(math.fsum(raw_contributions))
    expectation = math.fsum(estimates) / len(labels)
    if not math.isfinite(expectation):
        raise TEMStabilityError('Nonfinite TEM expectation.')
    if not return_details:
        return expectation
    # Requires the caller's explicit independent uniform random-setting contract.
    # A sample SE is not a high-probability bound or a model-bias certificate.
    standard_error = (float(np.std(estimates, ddof=1) / math.sqrt(len(estimates)))
                      if measurement_design == 'random_uniform' and len(estimates) > 1 else None)
    return {'expectation': expectation,
            'unmitigated_expectation': math.fsum(raw_estimates) / len(labels),
            'per_setting_estimates': estimates, 'per_setting_unmitigated': raw_estimates,
            'measurement_bases': labels, 'input_mass': masses,
            'num_measurement_circuits': len(labels), 'standard_error': standard_error,
            'measurement_design': measurement_design,
            'independent_statistical_units': (len(labels) if measurement_design == 'random_uniform' else None),
            'uncertainty_scope': 'setting_cluster_sampling_only',
            'measurement_design_verified': measurement_design == 'balanced',
            'accuracy_certified': False,
            'evidence_missing': ['channel_model_error', 'readout_and_basis_change_error',
                                 'floating_point_error', 'total_bias_and_confidence_bound'],
            'map_diagnostics': deepcopy(mitigation_map.get('diagnostics', {}))}


def execute_with_tem(circuit, executor, noise_models, observable, *,
                     measurement_bases=None, num_samples=None, random_state=None,
                     max_bond_dimension=32, svd_cutoff=1e-12,
                     max_intermediate_elements=8_000_000, max_inverse_gain=1e6,
                     return_details=False, measurement_design=None):
    """Thin build/construct/execute/combine wrapper; executor returns counts."""
    if not callable(executor):
        raise TypeError('executor must be callable.')
    mitigation_map = build_mitigation_map(
        circuit, noise_models, max_bond_dimension=max_bond_dimension,
        svd_cutoff=svd_cutoff, max_intermediate_elements=max_intermediate_elements,
        max_inverse_gain=max_inverse_gain)
    _observable(observable, circuit.num_qubits)
    design = measurement_design
    if design == 'pauli_diagonal':
        measurement_bases = pauli_measurement_bases(mitigation_map, observable,
                                                   measurement_bases=measurement_bases)
    elif design is not None:
        if design == 'balanced':
            from collections import Counter
            if measurement_bases is None:
                raise ValueError('balanced requires explicit XYZ bases.')
            measurement_bases = _basis_labels(measurement_bases, circuit.num_qubits)
            frequencies = Counter(measurement_bases)
            if len(frequencies) != 3**circuit.num_qubits or len(set(frequencies.values())) != 1:
                raise ValueError('balanced requires every XYZ basis equally often.')
        elif design != 'random_uniform' or measurement_bases is not None:
            raise ValueError('random_uniform requires randomly generated bases; unknown or conflicting design.')
    else:
        design = 'random_uniform' if measurement_bases is None else None
    circuits = construct_circuits(circuit, measurement_bases=measurement_bases,
                                  num_samples=num_samples, random_state=random_state)
    bases = [item.metadata['diting_q_tem']['basis'] for item in circuits]
    return combine_results([executor(item) for item in circuits], bases, mitigation_map,
                           observable, return_details=return_details,
                           measurement_design=design)
