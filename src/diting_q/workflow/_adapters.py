# SPDX-License-Identifier: GPL-3.0-only
"""Native offline adapters. One counts record per fully measured experiment."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from copy import deepcopy
import inspect
import math

from qiskit import QuantumCircuit

from diting_q import cdr, ml, pea, pec, pt, qse, rem, sv, tem, vd, zne
from diting_q._stateprep import state_preparation
from diting_q._validation import finite_vector, positive_int
from diting_q._measurement import parity, rotate_basis
from diting_q.distributions import normalize_distribution
from ._moments import moments, reconstruct


class MissingArtifactError(ValueError):
    """Supply the missing model, calibration or other required input."""


def checked_options(function, options, *, excluded=()):
    allowed = set(inspect.signature(function).parameters) - set(excluded)
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f'{function.__module__}.{function.__name__}: unknown options {sorted(unknown)}')
    return dict(options)


def measured(circuit, pauli=None):
    prepared = state_preparation(circuit)
    if pauli is not None:
        rotate_basis(prepared, pauli)
    prepared.measure_all()
    return prepared


def average(values, kind):
    if kind == 'expectation':
        return math.fsum(float(v) for v in values) / len(values)
    result = {}
    for value in values:
        for key, mass in value.items():
            result[key] = result.get(key, 0.) + mass / len(values)
    return result


@dataclass
class NativePlan:
    circuits: list
    reduce: object
    metadata: dict
    baseline: object = None
    first_result_guard: object = None


def native_plan(circuit, method, options, artifacts, observable, output_kind, diagonal=None):
    """All adapters use the same measured-counts executor contract.

    The input is a bound static preparation. Native module APIs retain their
    original, potentially broader domains. No simulator/reference labels are
    generated here, and unknown options are never silently discarded.
    """
    n = circuit.num_qubits
    o = dict(options)
    meta = {}
    baseline = first_result_guard = None

    def need(key):
        if artifacts.get(key) is None:
            raise MissingArtifactError(f'{method} requires caller-supplied {key}.')
        return artifacts[key]

    def take(function, excluded):
        return checked_options(function, o, excluded=excluded)

    def estimate(data, estimator):
        if diagonal is None:
            return estimator([parity(item, observable) for item in data], 0)
        # All diagonal observables share each setting, including its random draw.
        columns = zip(*(moments(item, n) for item in data))
        return reconstruct((estimator(list(v), i) for i, v in enumerate(columns)), n)

    def distribution_or_scalar(value):
        return value if output_kind == 'distribution' else parity(value, observable)

    def matched(indices):
        indices = tuple(indices)
        if not indices:
            return None
        meta['matched_baseline_setting_indices'] = list(indices)
        return lambda data: average([
            parity(data[i], observable) if output_kind == 'expectation'
            else normalize_distribution(data[i], num_bits=n) for i in indices], output_kind)

    if diagonal is not None:
        observable = 'Z' * n
    if method in {'raw', 'REM', 'ML'}:
        # ML sees the actual measured circuit later, including DD if requested.
        jobs = [measured(circuit, observable if output_kind == 'expectation' else None)]
        baseline = matched([0])
        if method == 'raw':
            checked_options(lambda: None, o)
            reduce = lambda data, final: distribution_or_scalar(
                normalize_distribution(data[0], num_bits=n))
        elif method == 'REM':
            checked_options(lambda: None, o)
            model = artifacts.get('mitigator')
            if model is None:
                model = rem.InverseConfusionMatrixMitigation()
                model.calibrate(list(range(n)), assignment_matrices=need('assignment_matrices'))
            if not getattr(model, 'is_calibrated', False):
                raise MissingArtifactError('REM mitigator must be calibrated offline before preparation.')
            if getattr(model, 'qubits', None) is not None and len(model.qubits) != n:
                raise ValueError('REM calibration width must match the measured circuit.')
            pauli_estimator = getattr(model, 'mitigate_pauli_expectation', None)
            dense_estimator = getattr(model, 'mitigate_expectation', None)
            if not callable(getattr(model, 'mitigate', None)) and (
                    output_kind == 'distribution' or not (callable(pauli_estimator) or callable(dense_estimator))):
                raise TypeError('REM mitigator does not implement the requested estimator.')
            rotated_pauli = ''.join('I' if p == 'I' else 'Z' for p in observable)

            def reduce(data, final):
                # Preserve the native unprojected linear expectation where available.
                if output_kind == 'expectation' and callable(pauli_estimator):
                    return pauli_estimator(data[0], rotated_pauli)
                if output_kind == 'expectation' and callable(dense_estimator):
                    eigenvalues = {format(i, f'0{n}b'): (-1)**sum(
                        b == '1' and p != 'I' for b, p in zip(format(i, f'0{n}b'), observable))
                        for i in range(2**n)}
                    return dense_estimator(data[0], eigenvalues)
                return distribution_or_scalar(model.mitigate(data[0]).mitigated_probabilities)
            meta['readout_estimator'] = ('native_unprojected_expectation'
                if output_kind == 'expectation' and (callable(pauli_estimator) or callable(dense_estimator))
                else 'native_probability_constraint')
        elif method == 'ML':
            opts = take(ml.combine_results, {'results', 'circuit', 'model', 'noise_profile', 'return_details'})
            model, profile = need('model'), need('noise_profile')
            if not callable(getattr(model, 'predict', None)) or not isinstance(profile, ml.NoiseProfile):
                raise TypeError('ML requires model.predict(X) and a NoiseProfile.')
            limit = opts.get('max_states', 1_000_000)
            if opts.get('include_all_states', True) and limit is not None and 2**n > limit:
                raise ValueError('ML feature space exceeds max_states.')
            reduce = lambda data, final: distribution_or_scalar(ml.combine_results(
                data, circuit=final[0], model=model, noise_profile=profile, **opts))
    elif method == 'SV':
        selection = deepcopy(dict(need('selection')))
        if set(selection) & set(o):
            raise ValueError('SV selection and options must not duplicate keys.')
        opts = checked_options(sv.construct_circuits, {**selection, **o},
                               excluded={'circuit', 'observable'})
        if not opts.get('symmetries') and opts.get('hamming_weight') is None:
            raise ValueError('SV requires symmetries or hamming_weight before acquisition.')
        target = observable if output_kind == 'expectation' else None
        jobs = sv.construct_circuits(circuit, observable=target, **opts)
        reduce = lambda data, final: sv.combine_results(data, num_qubits=n, observable=target, **opts)
        meta['measurement'] = ('ancilla_pauli' if jobs[0].num_qubits > n else 'diagonal')
        meta['selection'] = deepcopy(opts)
    elif method == 'PT':
        opts = take(pt.construct_circuits, {'circuit'})
        preparations = pt.construct_circuits(circuit, **opts)
        jobs = [measured(c, observable if output_kind == 'expectation' else None) for c in preparations]
        reduce = lambda data, final: average(
            [distribution_or_scalar(normalize_distribution(v, num_bits=n)) for v in data], output_kind)
        baseline = matched(range(len(jobs)))
    elif method == 'ZNE':
        allowed = set(inspect.signature(zne.construct_circuits).parameters) - {'circuit'}
        if set(o) - allowed - {'extrapolate'}:
            raise ValueError(f'Unknown ZNE options: {sorted(set(o) - allowed - {"extrapolate"})}')
        extrapolate = o.pop('extrapolate', zne.richardson_extrapolate)
        requested_scales = tuple(o.pop('scale_factors', (1., 3., 5.)))
        preparations = zne.construct_circuits(circuit, requested_scales, **o)
        repeats = o.get('num_to_average', 1)
        builtin_folding = o.get('scale_method', zne.fold_gates_at_random) is zne.fold_gates_at_random
        fit_scales = (zne.fold_weight_scales(preparations, num_to_average=repeats)
                      if builtin_folding else requested_scales)
        meta.update(requested_scale_factors=requested_scales, fit_scale_factors=fit_scales,
                    scale_source='fold_weight_ratio' if builtin_folding else 'caller_supplied',
                    repeats_per_scale=repeats)
        jobs = [measured(c, observable) for c in preparations]
        reduce = lambda data, final: estimate(data, lambda v, i: zne.combine_results(
            fit_scales, v, extrapolate, num_to_average=repeats))
        # A user-supplied scale method may transform the circuit even at 1.
        if builtin_folding:
            baseline = matched(i*repeats + r for i, s in enumerate(fit_scales)
                               if s == 1 and requested_scales[i] == 1 for r in range(repeats))
    elif method in {'PEC', 'PEC-model'}:
        opts = take(pec.construct_circuits, {'circuit', 'representations'})
        reps = (list(need('representations')) if method == 'PEC' else
                pec.represent_operations_in_circuit_with_global_depolarizing_noise(circuit, need('noise_level')))
        if not all(isinstance(r, pec.OperationRepresentation) for r in reps):
            raise TypeError('PEC requires OperationRepresentation objects.')
        if method == 'PEC' and any(r.source_kind == 'depolarizing_model' for r in reps):
            raise ValueError('Depolarizing-model representations must retain the PEC-model label.')
        from diting_q.pec.sampling import representation_coverage
        meta['representation_coverage'] = representation_coverage(circuit, reps)
        if not meta['representation_coverage']['matched']:
            raise ValueError('PEC needs a representation matching at least one gate in this circuit.')
        preparations, signs, norm = pec.construct_circuits(circuit, reps, **opts)
        jobs = [measured(c, observable) for c in preparations]
        reduce = lambda data, final: estimate(data, lambda v, i: pec.combine_results(v, norm, signs))
        meta.update(norm=float(norm), representation_sources=sorted({r.source_kind for r in reps}))
    elif method == 'CDR':
        ctor_keys = set(inspect.signature(cdr.construct_circuits).parameters) - {'circuit', 'training_circuits'}
        fit_keys = set(inspect.signature(cdr.combine_results).parameters) - {
            'noisy_results', 'ideal_results', 'scale_factors', 'return_details'}
        if set(o) - ctor_keys - fit_keys:
            raise ValueError(f'Unknown CDR options: {sorted(set(o) - ctor_keys - fit_keys)}')
        ctor = {k: v for k, v in o.items() if k in ctor_keys}
        ctor['scale_factors'] = tuple(ctor.get('scale_factors', (1.,)))
        preparations, reference = cdr.construct_circuits(
            circuit, training_circuits=need('training_circuits'), **ctor)
        label_key = 'ideal_distributions' if diagonal is not None else 'ideal_results'
        labels = list(need(label_key))
        if len(labels) != len(reference):
            raise ValueError(f'CDR {label_key} must match independent training_circuits.')
        if diagonal is not None:
            targets = list(zip(*(moments(label, n) for label in labels)))
        else:
            targets = [finite_vector(labels, 'CDR ideal_results')]
        jobs = [measured(c, observable) for c in preparations]
        fit = {k: v for k, v in o.items() if k in fit_keys}
        fn = fit.get('fit_function', cdr.linear_fit_function)
        parameters = fit.get('num_fit_parameters')
        if not callable(fn):
            raise TypeError('CDR fit_function must be callable.')
        if parameters is None:
            if fn not in (cdr.linear_fit_function, cdr.linear_fit_function_no_intercept):
                raise ValueError('CDR custom fit requires num_fit_parameters.')
            parameters = len(ctor['scale_factors']) + int(fn is cdr.linear_fit_function)
        if positive_int(parameters, 'num_fit_parameters') > len(labels):
            raise ValueError('CDR needs at least one training value per fit parameter.')
        reduce = lambda data, final: estimate(data, lambda v, i: cdr.combine_results(
            v, targets[i], scale_factors=ctor['scale_factors'], **fit))
        meta['reference_circuits_supplied'] = len(reference)
        if ctor.get('scale_noise', zne.fold_gates_at_random) is zne.fold_gates_at_random:
            baseline = matched(i for i, s in enumerate(ctor['scale_factors']) if s == 1)
    elif method == 'VD':
        opts = take(vd.combine_results, {'results', 'num_qubits', 'observable', 'return_details'})
        if diagonal is not None:
            jobs = []
            for p in diagonal:
                purity, numerator = vd.construct_circuits(circuit, observable=p)
                if not jobs:
                    jobs.append(purity)
                jobs.append(numerator)
            first_result_guard = lambda data: vd.check_denominator(data, num_qubits=n, **opts)
            reduce = lambda data, final: reconstruct((vd.combine_results(
                [data[0], record], num_qubits=n, observable=p, **opts)
                for p, record in zip(diagonal, data[1:])), n)
            meta.update(measurement='shared_purity_diagonal', numerator_requires_purity_check=True)
        elif not set(observable) - set('IZ') and observable.count('Z') == 1:
            jobs = vd.construct_circuits(circuit)
            local = next(i for i, p in enumerate(reversed(observable)) if p == 'Z')
            reduce = lambda data, final: vd.combine_results(data, num_qubits=n, **opts)[f'Z{local}']
            meta['measurement'] = 'two_copy_local_diagonalizer'
        else:
            jobs = vd.construct_circuits(circuit, observable=observable)
            first_result_guard = lambda data: vd.check_denominator(data, num_qubits=n, **opts)
            reduce = lambda data, final: vd.combine_results(data, num_qubits=n, observable=observable, **opts)
            meta['measurement'] = 'two_copy_ancilla_hadamard'
            meta['numerator_requires_purity_check'] = True
    elif method == 'PEA':
        ctor_keys = set(inspect.signature(pea.construct_circuits).parameters) - {'circuit', 'noise_models'}
        if set(o) - ctor_keys - {'extrapolate'}:
            raise ValueError(f'Unknown PEA options: {sorted(set(o) - ctor_keys - {"extrapolate"})}')
        extrapolate = o.pop('extrapolate', zne.richardson_extrapolate)
        o['scale_factors'] = tuple(o.get('scale_factors', (1., 2., 3.)))
        samples = o.get('num_samples', 100)
        jobs = [measured(c, observable) for c in pea.construct_circuits(circuit, need('noise_models'), **o)]
        reduce = lambda data, final: estimate(data, lambda v, i: pea.combine_results(
            o['scale_factors'], v, num_samples=samples, extrapolate=extrapolate))
        baseline = matched(i*samples + r for i, s in enumerate(o['scale_factors'])
                           if s == 1 for r in range(samples))
    elif method == 'QSE':
        opts = take(qse.combine_results, {'results', 'check_operators', 'hamiltonian', 'observable', 'return_details'})
        checks, hamiltonian = deepcopy(need('check_operators')), deepcopy(need('hamiltonian'))
        operators = diagonal or [observable]
        jobs = qse.construct_circuits(circuit, checks, hamiltonian, dict.fromkeys(operators, 1.))
        index = {job.metadata['diting_q_qse_pauli']: i for i, job in enumerate(jobs)}
        def reduce(data, final):
            def single(p):
                required = qse.measurement_paulis(checks, hamiltonian, {p: 1.})
                return qse.combine_results([data[index[key]] for key in required],
                                           checks, hamiltonian, {p: 1.}, **opts)
            return single(observable) if diagonal is None else reconstruct(map(single, diagonal), n)
    elif method == 'TEM':
        map_keys = set(inspect.signature(tem.build_mitigation_map).parameters) - {'circuit', 'noise_models'}
        ctor_keys = set(inspect.signature(tem.construct_circuits).parameters) - {'circuit'}
        if set(o) - map_keys - ctor_keys - {'measurement_design'}:
            raise ValueError(f'Unknown TEM options: {sorted(set(o) - map_keys - ctor_keys - {"measurement_design"})}')
        mapping = tem.build_mitigation_map(circuit, need('noise_models'),
            **{k: v for k, v in o.items() if k in map_keys})
        constructor = {k: v for k, v in o.items() if k in ctor_keys}
        design = o.get('measurement_design', 'balanced' if 'measurement_bases' in o else 'random_uniform')
        if design not in {'balanced', 'random_uniform', 'pauli_diagonal'}:
            raise ValueError('Unknown TEM measurement design.')
        if design == 'pauli_diagonal':
            constructor['measurement_bases'] = tem.pauli_measurement_bases(
                mapping, dict.fromkeys(diagonal or [observable], 1.),
                measurement_bases=constructor.get('measurement_bases'))
        elif (design == 'balanced') != (constructor.get('measurement_bases') is not None):
            raise ValueError('Explicit TEM bases require balanced or pauli_diagonal design.')
        jobs = tem.construct_circuits(circuit, **constructor)
        bases = [c.metadata['diting_q_tem']['basis'] for c in jobs]
        if design == 'balanced':
            # Caller-selected fixed settings must actually form balanced IC data.
            from collections import Counter
            frequencies = Counter(bases)
            if len(frequencies) != 3**n or len(set(frequencies.values())) != 1:
                raise ValueError('Explicit TEM bases must cover all XYZ settings equally often.')
        elif design == 'pauli_diagonal':
            baseline = matched(i for i, basis in enumerate(bases)
                               if all(p == 'I' or p == b for p, b in zip(observable, basis)))
        def reduce(data, final):
            def single(p):
                return tem.combine_results(data, bases, mapping, {p: 1.}, measurement_design=design)
            return single(observable) if diagonal is None else reconstruct(map(single, diagonal), n)
        meta['map_diagnostics'] = mapping['diagnostics']
        meta['measurement_design'] = design
        meta['measurement_bases'] = bases
    else:
        raise ValueError(f'Unknown technique: {method}')
    return NativePlan(jobs, reduce, meta, baseline, first_result_guard)
