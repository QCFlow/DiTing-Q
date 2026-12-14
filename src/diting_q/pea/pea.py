# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DiTing-Q contributors
# Offline sampling/averaging workflow follows Mitiq experimental/pea/pea.py,
# GPL v3, Copyright (C) Unitary Foundation, commit
# 325e00f99ba43864e767ecd4e22c52917b78f59f (reviewed 2026-11-20).
# Independent specialization: nonnegative Pauli-Lindblad semigroup sampling,
# instruction-index models and Generator RNG; no upstream coefficient-scaling
# helpers copied. See van den Berg et al., https://arxiv.org/abs/2201.09866.
"""PEA noise scaling with a caller-supplied nonnegative Pauli-Lindblad model.

For a native post-gate channel exp(sum_j rate_j*(P_j . P_j - I)), insert
an independent P_j with probability (1-exp(-2*(s-1)*rate_j))/2. With ideal
insertions and a matching native channel the ensemble channel is its s-th
power. Model learning, twirling, noise on inserted gates and drift are caller
responsibilities. This is a ZNE amplification program, not a new estimator.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral, Real

from qiskit import QuantumCircuit

from diting_q._rng import as_rng
from diting_q._stateprep import state_preparation
from diting_q._validation import finite_vector, positive_int, scales
from diting_q.zne import combine_results as combine_zne
from diting_q.zne.inference import richardson_extrapolate


@dataclass(frozen=True)
class PauliLindbladNoise:
    """Immutable local labels/rates in a gate's qarg order (rightmost = qarg 0).

    Dimensionless rates are integrated over one native occurrence, not average
    gate infidelities, Aer depolarizing parameters or CTMP readout rates.
    Nonnegative rates only; arbitrary Pauli channels need not have this form.
    """
    paulis: tuple[str, ...]
    rates: tuple[float, ...]

    def __post_init__(self):
        if isinstance(self.paulis, str):
            raise TypeError('paulis must be a sequence of labels.')
        labels, rates = tuple(self.paulis), tuple(self.rates)
        if not labels or any(not isinstance(p, str) or not p or set(p) - set('IXYZ') for p in labels):
            raise ValueError('Provide nonempty Pauli labels.')
        if len({len(p) for p in labels}) != 1 or len(set(labels)) != len(labels):
            raise ValueError('Pauli labels must have equal width and be distinct.')
        if any(set(p) == {'I'} for p in labels):
            raise ValueError('Identity generators have no effect and must be omitted.')
        if len(rates) != len(labels) or any(
            isinstance(r, bool) or not isinstance(r, Real) or not math.isfinite(r) or r < 0
            for r in rates
        ):
            raise ValueError('Provide one finite nonnegative rate per Pauli label.')
        object.__setattr__(self, 'paulis', labels)
        object.__setattr__(self, 'rates', tuple(float(r) for r in rates))

    def insertion_probabilities(self, scale_factor):
        """Probabilities for the extra channel at s>=1; stable at small rates."""
        if isinstance(scale_factor, bool) or not isinstance(scale_factor, Real) or not math.isfinite(scale_factor) or scale_factor < 1:
            raise ValueError('scale_factor must be finite and >= 1.')
        probabilities = []
        for rate in self.rates:
            strength = (float(scale_factor) - 1) * rate
            probabilities.append(-0.5 * math.expm1(-2 * strength))
        return tuple(probabilities)


def construct_circuits(circuit: QuantumCircuit, noise_models, *, scale_factors=(1, 2, 3),
                       num_samples=100, random_state=None) -> list[QuantumCircuit]:
    """Return scale-major sampled circuits, with exactly num_samples per scale.

    noise_models maps ORIGINAL circuit.data instruction indices to local
    PauliLindbladNoise models. Only listed gates are amplified; others are
    explicitly outside the model. Barriers count in instruction indices.
    Existing full identity terminal readout is retained. Each output has
    metadata['diting_q_pea'] recording its scale, sample and modeled indices.
    Sampling does not execute, characterize, twirl or deduplicate any jobs.
    """
    prepared = state_preparation(circuit)
    factors = scales(scale_factors)
    samples = positive_int(num_samples, 'num_samples')
    if not isinstance(noise_models, Mapping):
        raise TypeError('noise_models must map instruction indices to PauliLindbladNoise.')
    if not noise_models:
        raise ValueError('Provide at least one explicitly modeled gate.')
    models = {}
    for index, model in noise_models.items():
        if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(circuit.data):
            raise ValueError('Noise-model indices must identify original circuit instructions.')
        item = circuit.data[index]
        if item.operation.name in ('barrier', 'measure'):
            raise ValueError('Only unitary gate instructions can carry a noise model.')
        if not isinstance(model, PauliLindbladNoise):
            raise TypeError('Every model must be PauliLindbladNoise.')
        if len(model.paulis[0]) != len(item.qubits):
            raise ValueError('Pauli width must match the modeled gate qargs.')
        models[int(index)] = model
    # state_preparation only removes terminal readout/barriers after readout;
    # preceding instruction indices and gate qargs are unchanged.
    rng = as_rng(random_state)
    variants = []
    has_readout = any(item.operation.name == 'measure' for item in circuit.data)
    for factor in factors:
        probabilities = {i: model.insertion_probabilities(factor) for i, model in models.items()}
        for sample in range(samples):
            variant = QuantumCircuit(prepared.num_qubits)
            variant.global_phase = prepared.global_phase
            for index, item in enumerate(prepared.data):
                qargs = [prepared.find_bit(q).index for q in item.qubits]
                variant.append(item.operation.copy(), qargs)
                if index in models:
                    for pauli, probability in zip(models[index].paulis, probabilities[index]):
                        if rng.random() < probability:
                            for symbol, qubit in zip(reversed(pauli), qargs):
                                if symbol != 'I':
                                    getattr(variant, symbol.lower())(qubit)
            variant.metadata = deepcopy(prepared.metadata or {})
            variant.metadata['diting_q_pea'] = {
                'scale_factor': factor, 'sample_index': sample,
                'modeled_instruction_indices': sorted(models),
            }
            if has_readout:
                variant.measure_all()
            variants.append(variant)
    return variants


def combine_results(scale_factors, results, *, num_samples=100,
                    extrapolate=richardson_extrapolate, return_details=False):
    """Average flat scale-major float results, then reuse Diting's ZNE fit.

    At least two distinct scales are required for extrapolation. Outputs are
    unclipped expectations, not probabilities. Sample count is not a precision
    certificate; no fit or finite-shot confidence guarantee is implied.
    """
    factors = scales(scale_factors, min_size=2)
    samples = positive_int(num_samples, 'num_samples')
    values = finite_vector(results, 'results')
    if len(values) != len(factors) * samples:
        raise ValueError('Expected len(scale_factors) * num_samples flat results.')
    means = values.reshape(len(factors), samples).mean(axis=1).tolist()
    estimate = combine_zne(factors, means, extrapolate)
    if not return_details:
        return estimate
    return {'expectation': estimate, 'scale_factors': factors, 'per_scale_means': means,
            'num_samples': samples, 'num_circuits': len(values)}


def execute_with_pea(circuit, executor, noise_models, *, scale_factors=(1, 2, 3),
                     num_samples=100, random_state=None,
                     extrapolate=richardson_extrapolate, return_details=False):
    """Thin sampling/execute/extrapolate wrapper; executor returns a scalar."""
    if not callable(executor) or not callable(extrapolate):
        raise TypeError('executor and extrapolate must be callable.')
    factors = scales(scale_factors, min_size=2)
    circuits = construct_circuits(circuit, noise_models, scale_factors=factors,
                                  num_samples=num_samples, random_state=random_state)
    return combine_results(factors, [executor(c) for c in circuits], num_samples=num_samples,
                           extrapolate=extrapolate, return_details=return_details)
