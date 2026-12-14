# SPDX-License-Identifier: GPL-3.0-only
"""Native offline adapters. One counts record per fully measured experiment."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from copy import deepcopy
import inspect
import math

from qiskit import QuantumCircuit

from diting_q import cdr, dd, ml, pea, pec, pt, qse, rem, sv, tem, vd, zne
from diting_q._stateprep import state_preparation
from diting_q._measurement import parity, rotate_basis
from diting_q.distributions import normalize_distribution


class MissingArtifactError(ValueError):
    """Required caller-supplied material is absent; not a family impossibility."""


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


def native_plan(circuit, method, options, artifacts, observable, output_kind):
    """All adapters use the same measured-counts executor contract.

    The input is a bound static preparation. Native module APIs retain their
    original, potentially broader domains. No simulator/reference labels are
    generated here, and unknown options are never silently discarded.
    """
    n = circuit.num_qubits
    o = dict(options)
    meta = {}

    def need(key):
        if key not in artifacts:
            raise MissingArtifactError(f'{method} requires caller-supplied {key}.')
        return artifacts[key]

    def take(function, excluded):
        return checked_options(function, o, excluded=excluded)

    def scalar(data):
        return [parity(item, observable) for item in data]

    def distribution_or_scalar(value):
        return value if output_kind == 'distribution' else parity(value, observable)

    if output_kind == 'distribution' and method not in {'raw', 'REM', 'PT', 'DD', 'ML', 'SV'}:
        raise ValueError(f'{method} native estimator does not return a full distribution.')
    if method in {'raw', 'REM', 'ML'}:
        # ML sees the actual measured circuit later, including DD if requested.
        jobs = [measured(circuit, observable if output_kind == 'expectation' else None)]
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
            def reduce(data, final):
                # Preserve the native unprojected linear expectation where available.
                if output_kind == 'expectation' and callable(getattr(model, 'mitigate_expectation', None)):
                    eigenvalues = {format(i, f'0{n}b'): (-1)**sum(
                        b == '1' and p != 'I' for b, p in zip(format(i, f'0{n}b'), observable))
                        for i in range(2**n)}
                    return model.mitigate_expectation(data[0], eigenvalues)
                return distribution_or_scalar(model.mitigate(data[0]).mitigated_probabilities)
            meta['readout_estimator'] = ('native_unprojected_if_available' if output_kind == 'expectation'
                                          else 'native_probability_constraint')
        elif method == 'ML':
            opts = take(ml.combine_results, {'results', 'circuit', 'model', 'noise_profile', 'return_details'})
            model, profile = need('model'), need('noise_profile')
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
    elif method in {'PT', 'DD'}:
        if method == 'PT':
            opts = take(pt.construct_circuits, {'circuit'})
            preparations = pt.construct_circuits(circuit, **opts)
            jobs = [measured(c, observable if output_kind == 'expectation' else None) for c in preparations]
        else:
            opts = take(dd.pad_dynamical_decoupling, {'circuit', 'target', 'return_details'})
            scheduled, details = dd.pad_dynamical_decoupling(
                measured(circuit, observable if output_kind == 'expectation' else None),
                target=need('target'), return_details=True, **opts)
            jobs = [scheduled]
            meta['dd_diagnostics'] = [details]
        reduce = lambda data, final: average(
            [distribution_or_scalar(normalize_distribution(v, num_bits=n)) for v in data], output_kind)
    elif method == 'ZNE':
        allowed = set(inspect.signature(zne.construct_circuits).parameters) - {'circuit'}
        if set(o) - allowed - {'extrapolate'}:
            raise ValueError(f'Unknown ZNE options: {sorted(set(o) - allowed - {"extrapolate"})}')
        extrapolate = o.pop('extrapolate', zne.richardson_extrapolate)
        scales = tuple(o.pop('scale_factors', (1., 2., 3.)))
        preparations = zne.construct_circuits(circuit, scales, **o)
        jobs = [measured(c, observable) for c in preparations]
        reduce = lambda data, final: zne.combine_results(scales, scalar(data), extrapolate,
                                                       num_to_average=o.get('num_to_average', 1))
    elif method in {'PEC', 'PEC-model'}:
        opts = take(pec.construct_circuits, {'circuit', 'representations'})
        reps = (list(need('representations')) if method == 'PEC' else
                pec.represent_operations_in_circuit_with_global_depolarizing_noise(circuit, need('noise_level')))
        if method == 'PEC' and any(r.source_kind == 'depolarizing_model' for r in reps):
            raise ValueError('Depolarizing-model representations must retain the PEC-model label.')
        preparations, signs, norm = pec.construct_circuits(circuit, reps, **opts)
        jobs = [measured(c, observable) for c in preparations]
        reduce = lambda data, final: pec.combine_results(scalar(data), norm, signs)
        meta.update(norm=float(norm), representation_sources=sorted({r.source_kind for r in reps}))
    elif method == 'CDR':
        ctor_keys = set(inspect.signature(cdr.construct_circuits).parameters) - {'circuit', 'training_circuits'}
        fit_keys = set(inspect.signature(cdr.combine_results).parameters) - {
            'noisy_results', 'ideal_results', 'scale_factors', 'return_details'}
        if set(o) - ctor_keys - fit_keys:
            raise ValueError(f'Unknown CDR options: {sorted(set(o) - ctor_keys - fit_keys)}')
        ctor = {k: v for k, v in o.items() if k in ctor_keys}
        ctor.setdefault('scale_factors', (1.,))
        preparations, reference = cdr.construct_circuits(
            circuit, training_circuits=need('training_circuits'), **ctor)
        labels = list(need('ideal_results'))
        if len(labels) != len(reference):
            raise ValueError('CDR ideal_results must match independent training_circuits.')
        jobs = [measured(c, observable) for c in preparations]
        fit = {k: v for k, v in o.items() if k in fit_keys}
        reduce = lambda data, final: cdr.combine_results(scalar(data), labels,
            scale_factors=ctor['scale_factors'], **fit)
        meta['reference_circuits_supplied'] = len(reference)
    elif method == 'VD':
        opts = take(vd.combine_results, {'results', 'num_qubits', 'observable', 'return_details'})
        if not set(observable) - set('IZ') and observable.count('Z') == 1:
            jobs = vd.construct_circuits(circuit)
            local = next(i for i, p in enumerate(reversed(observable)) if p == 'Z')
            reduce = lambda data, final: vd.combine_results(data, num_qubits=n, **opts)[f'Z{local}']
            meta['measurement'] = 'two_copy_local_diagonalizer'
        else:
            jobs = vd.construct_circuits(circuit, observable=observable)
            reduce = lambda data, final: vd.combine_results(data, num_qubits=n, observable=observable, **opts)
            meta['measurement'] = 'two_copy_ancilla_hadamard'
    elif method == 'PEA':
        ctor_keys = set(inspect.signature(pea.construct_circuits).parameters) - {'circuit', 'noise_models'}
        if set(o) - ctor_keys - {'extrapolate'}:
            raise ValueError(f'Unknown PEA options: {sorted(set(o) - ctor_keys - {"extrapolate"})}')
        extrapolate = o.pop('extrapolate', zne.richardson_extrapolate)
        o.setdefault('scale_factors', (1., 2., 3.))
        jobs = [measured(c, observable) for c in pea.construct_circuits(circuit, need('noise_models'), **o)]
        reduce = lambda data, final: pea.combine_results(o['scale_factors'], scalar(data),
            num_samples=o.get('num_samples', 100), extrapolate=extrapolate)
    elif method == 'QSE':
        opts = take(qse.combine_results, {'results', 'check_operators', 'hamiltonian', 'observable', 'return_details'})
        checks, hamiltonian = deepcopy(need('check_operators')), deepcopy(need('hamiltonian'))
        jobs = qse.construct_circuits(circuit, checks, hamiltonian, {observable: 1.})
        reduce = lambda data, final: qse.combine_results(data, checks, hamiltonian, {observable: 1.}, **opts)
    elif method == 'TEM':
        map_keys = set(inspect.signature(tem.build_mitigation_map).parameters) - {'circuit', 'noise_models'}
        ctor_keys = set(inspect.signature(tem.construct_circuits).parameters) - {'circuit'}
        if set(o) - map_keys - ctor_keys - {'measurement_design'}:
            raise ValueError(f'Unknown TEM options: {sorted(set(o) - map_keys - ctor_keys - {"measurement_design"})}')
        mapping = tem.build_mitigation_map(circuit, need('noise_models'),
            **{k: v for k, v in o.items() if k in map_keys})
        jobs = tem.construct_circuits(circuit, **{k: v for k, v in o.items() if k in ctor_keys})
        bases = [c.metadata['diting_q_tem']['basis'] for c in jobs]
        design = o.get('measurement_design', 'balanced' if 'measurement_bases' in o else 'random_uniform')
        if design not in {'balanced', 'random_uniform'}:
            raise ValueError('Unified TEM requires balanced or independent random_uniform IC design.')
        if 'measurement_bases' in o:
            # Caller-selected fixed settings must actually form balanced IC data.
            from collections import Counter
            frequencies = Counter(bases)
            if design != 'balanced' or len(frequencies) != 3**n or len(set(frequencies.values())) != 1:
                raise ValueError('Explicit TEM bases must cover all XYZ settings equally often.')
        reduce = lambda data, final: tem.combine_results(data, bases, mapping, {observable: 1.},
                                                         measurement_design=design)
        meta['map_diagnostics'] = mapping['diagnostics']
    else:
        raise ValueError(f'Unknown technique: {method}')
    return NativePlan(jobs, reduce, meta)
