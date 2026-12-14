# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Migrated from ctmp/ctmp_mitigation.py (2026-11-18).
# 2026-11-19: bounded full-distribution output, strict options and offline API.

"""CTMP readout model, Bravyi et al., Phys. Rev. A 103, 042605 (2021).

Fits single/pair transition rates using spectator-conditioned calibration data.
For the repository's distribution API, exp(-G) acts on a full 2**n vector via
a LinearOperator. This deterministic distribution variant is NOT the paper's
scalable randomized observable estimator. Keys follow Qiskit c[n-1]...c[0].
"""

from __future__ import annotations

from itertools import combinations
from numbers import Integral
import time

import numpy as np
from scipy.linalg import expm, logm
from scipy.sparse.linalg import LinearOperator, expm_multiply

from .base_mitigation import BaseMitigationMethod, CalibrationResult, MitigationResult
from .readout_utils import (canonical_counts, probability_vector, project_probability_simplex,
                            validate_qubits, vector_distribution,
                            positive_integer)
from .synthetic_calibration import normalize_assignment_matrices


def covering_states(n):
    """Cover all four input states on each pair with O(log n) X/measure circuits."""
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")
    mask = (1 << n) - 1
    states = {0, mask}
    for bit in range((n - 1).bit_length()):
        plane = sum(((q >> bit) & 1) << q for q in range(n))
        states.update((plane, mask ^ plane))
    return sorted(states)


def conditioned_assignment(data, n, subset, *, min_conditioned_mass=0.0,
                           return_details=False):
    """A[y,x] conditioned on every qubit outside subset being read correctly.

    subset[0] is the local least significant bit. Calibration samples are pooled
    before column normalization, as in the published fitting construction.
    """
    if (isinstance(min_conditioned_mass, bool) or not np.isfinite(min_conditioned_mass)
            or min_conditioned_mass < 0):
        raise ValueError('min_conditioned_mass must be finite and nonnegative.')
    outside = ((1 << n) - 1) ^ sum(1 << q for q in subset)
    dim = 1 << len(subset)
    matrix = np.zeros((dim, dim))
    total = np.zeros(dim)
    for prepared, measured in data.items():
        x = sum(((prepared >> q) & 1) << i for i, q in enumerate(subset))
        total[x] += sum(measured.values())
        for observed, weight in measured.items():
            if (prepared & outside) == (observed & outside):
                y = sum(((observed >> q) & 1) << i for i, q in enumerate(subset))
                matrix[y, x] += weight
    sums = matrix.sum(axis=0)
    if np.any(sums <= 0):
        raise ValueError(f"no spectator-conditioned calibration samples for subset {subset}")
    if np.any(sums < min_conditioned_mass):
        raise ValueError(f'Insufficient spectator-conditioned mass for subset {subset}; '
                         f'minimum={sums.min():g}, required={min_conditioned_mass:g}.')
    normalized = matrix / sums
    if return_details:
        return normalized, {'qubits': list(subset), 'conditioned_column_mass': sums.tolist(),
                            'total_column_mass': total.tolist(),
                            'retention_fraction': (sums / total).tolist()}
    return normalized


class CTMPMitigation(BaseMitigationMethod):
    @property
    def name(self):
        return "CTMP"

    def __init__(self, backend=None, **kwargs):
        super().__init__(backend, **kwargs)
        self.qubits = None
        self.generator_terms = []
        self.fit_diagnostics = {}
        self.max_qubits = positive_integer(kwargs.get('max_qubits', 20), 'max_qubits')
        self.min_conditioned_mass = float(kwargs.get('min_conditioned_mass', 0.0))
        if not np.isfinite(self.min_conditioned_mass) or self.min_conditioned_mass < 0:
            raise ValueError('min_conditioned_mass must be finite and nonnegative.')

    def _local_log(self, matrix):
        if np.min(np.abs(np.linalg.eigvals(matrix))) < 1e-12:
            raise ValueError("CTMP calibration matrix is singular")
        generator = logm(matrix)
        if not np.isfinite(generator).all():
            raise ValueError("CTMP calibration has no finite matrix logarithm")
        imaginary_norm = float(np.linalg.norm(generator.imag))
        if imaginary_norm > 1e-6:
            raise ValueError("CTMP calibration has a complex matrix logarithm")
        generator = generator.real
        if np.linalg.norm(expm(generator) - matrix) > 1e-6:
            raise ValueError("CTMP matrix logarithm failed its reconstruction check")
        offdiagonal = ~np.eye(len(matrix), dtype=bool)
        negative = generator[offdiagonal & (generator < -1e-12)]
        self.fit_diagnostics["clipped_negative_rates"] += int(len(negative))
        self.fit_diagnostics["clipped_negative_rate_magnitude"] += float(-negative.sum())
        generator[offdiagonal] = np.maximum(generator[offdiagonal], 0.0)
        return generator

    def _validate_terms(self, terms):
        checked = []
        for term in terms:
            subset, source, target, rate = (term["qubits"], term["source"],
                                             term["target"], term["rate"])
            subset = tuple(validate_qubits(subset))
            rate = float(rate)
            if (len(subset) not in (1, 2) or max(subset) >= self.n_qubits
                    or not isinstance(source, Integral) or not isinstance(target, Integral)
                    or source < 0 or target < 0 or source >= 2**len(subset)
                    or target >= 2**len(subset) or (source ^ target) != 2**len(subset) - 1
                    or not np.isfinite(rate) or rate < 0):
                raise ValueError("invalid single/pair CTMP transition term")
            checked.append({"qubits": subset, "source": int(source),
                            "target": int(target), "rate": rate})
        return checked

    def calibrate(self, qubits, **kwargs):
        """Fit supplied counts, local matrices or generator terms; never execute."""
        started = time.perf_counter()
        self._is_calibrated = False
        self._calibration_result = None
        unknown = set(kwargs) - {'generator_terms', 'assignment_matrices',
                                 'calibration_counts'}
        if unknown:
            raise TypeError(f"unknown CTMP calibration options: {sorted(unknown)}")
        self.qubits = validate_qubits(qubits)
        self.n_qubits = len(self.qubits)
        self.generator_terms = []
        self.fit_diagnostics = {"clipped_negative_rates": 0,
                                "clipped_negative_rate_magnitude": 0.0,
                                "conditioning": "all spectator bits read correctly"}
        self.fit_diagnostics.update({'conditioned_subsets': [],
                                     'min_conditioned_mass': self.min_conditioned_mass,
                                     'response_model_error_bound': None,
                                     'calibration_uncertainty_bound': None,
                                     'mass_is_not_automatically_shots': True})
        terms = kwargs.get("generator_terms")
        matrices = kwargs.get("assignment_matrices")
        data = kwargs.get("calibration_counts")
        if sum(value is not None for value in (terms, matrices, data)) > 1:
            raise ValueError("provide only one calibration model/data argument")
        circuits = 0
        if terms is not None:
            self.generator_terms = self._validate_terms(terms)
            self.fit_diagnostics["source"] = "explicit_generator"
        elif matrices is not None:
            for q, matrix in enumerate(normalize_assignment_matrices(matrices, self.n_qubits)):
                generator = self._local_log(matrix)
                for source in (0, 1):
                    self.generator_terms.append({"qubits": (q,), "source": source,
                                                 "target": source ^ 1,
                                                 "rate": float(generator[source ^ 1, source])})
            self.fit_diagnostics["source"] = "independent_assignment_matrices"
        else:
            if data is None:
                raise ValueError('Provide calibration_counts, assignment_matrices or generator_terms; '
                                 'use diting_q.interfaces.rem for acquisition')
            # Canonicalize both prepared and observed labels; never reinterpret
            # physical labels as classical bit positions.
            normalized = {}
            for prepared, observed in data.items():
                key = next(iter(canonical_counts({prepared: 1}, self.n_qubits)))
                index = int(key, 2)
                if index in normalized:
                    raise ValueError("duplicate prepared state in calibration data")
                normalized[index] = {int(k, 2): v for k, v in
                                     canonical_counts(observed, self.n_qubits).items()}
            if self.n_qubits == 1:
                matrix, diagnostic = conditioned_assignment(
                    normalized, 1, (0,), min_conditioned_mass=self.min_conditioned_mass,
                    return_details=True)
                self.fit_diagnostics['conditioned_subsets'].append(diagnostic)
                generator = self._local_log(matrix)
                for source in (0, 1):
                    self.generator_terms.append({"qubits": (0,), "source": source,
                                                 "target": source ^ 1,
                                                 "rate": float(generator[source ^ 1, source])})
            else:
                singles = {(q, source): [] for q in range(self.n_qubits) for source in (0, 1)}
                for q, r in combinations(range(self.n_qubits), 2):
                    matrix, diagnostic = conditioned_assignment(
                        normalized, self.n_qubits, (q, r),
                        min_conditioned_mass=self.min_conditioned_mass, return_details=True)
                    self.fit_diagnostics['conditioned_subsets'].append(diagnostic)
                    generator = self._local_log(matrix)
                    for source in range(4):
                        self.generator_terms.append({"qubits": (q, r), "source": source,
                                                     "target": source ^ 3,
                                                     "rate": float(generator[source ^ 3, source])})
                        singles[q, source & 1].append(float(generator[source ^ 1, source]))
                        singles[r, source >> 1].append(float(generator[source ^ 2, source]))
                for (q, source), rates in singles.items():
                    self.generator_terms.append({"qubits": (q,), "source": source,
                                                 "target": source ^ 1, "rate": float(np.mean(rates))})
            self.fit_diagnostics["source"] = "spectator_conditioned_calibration"
            circuits = len(normalized)
        self._is_calibrated = True
        self._calibration_result = CalibrationResult(
            success=True, time_seconds=time.perf_counter() - started,
            calibration_circuits=circuits)
        return self._calibration_result

    def generator_operator(self):
        if not self.is_calibrated:
            raise RuntimeError("calibrate before constructing a generator")
        n = self.n_qubits
        self._check_output_size()
        dimension = 1 << n
        prepared_slices = []
        trace = 0.0
        for term in self.generator_terms:
            source = [slice(None)] * n
            target = [slice(None)] * n
            for bit, q in enumerate(term["qubits"]):
                source[n - 1 - q] = (term["source"] >> bit) & 1
                target[n - 1 - q] = (term["target"] >> bit) & 1
            rate = term["rate"]
            if rate:
                prepared_slices.append((tuple(source), tuple(target), rate))
                trace -= rate * (1 << (n - len(term["qubits"])))

        def action(vector, transpose=False):
            values = np.asarray(vector).reshape((2,) * n)
            output = np.zeros_like(values, dtype=np.result_type(values, float))
            for source, target, rate in prepared_slices:
                if transpose:
                    output[source] += rate * (values[target] - values[source])
                else:
                    flow = rate * values[source]
                    output[target] += flow
                    output[source] -= flow
            return output.reshape(-1)

        operator = LinearOperator((dimension, dimension), matvec=action,
                                  rmatvec=lambda v: action(v, True), dtype=float)
        return operator, trace

    def mitigate(self, counts, **kwargs):
        if not self.is_calibrated:
            raise RuntimeError("calibrate before mitigate")
        if set(kwargs) - {'include_quasi'}:
            raise TypeError('CTMP mitigate supports only include_quasi')
        self._check_output_size()
        started = time.perf_counter()
        observed = probability_vector(counts, self.n_qubits)
        generator, trace = self.generator_operator()
        quasi = expm_multiply(-generator, observed, traceA=-trace)
        probabilities = project_probability_simplex(quasi)
        metadata = {"method_used": "ctmp_full_distribution_expm",
                    "implementation_version": "full-distribution-1",
                    "generator_terms": len(self.generator_terms),
                    "quasi_sum": float(quasi.sum()),
                    "negative_mass_before_projection": float(-quasi[quasi < 0].sum()),
                    "fit": dict(self.fit_diagnostics), "output_mode": "full_distribution",
                    "projection": "euclidean_simplex", "physical_qubits": list(self.qubits)}
        metadata.update({'projection_l2_distance': float(np.linalg.norm(probabilities - quasi)),
                         'response_model': 'single_pair_ctmp', 'accuracy_certified': False})
        if kwargs.get("include_quasi", False):
            metadata["quasi_distribution"] = vector_distribution(quasi, self.n_qubits)
        return MitigationResult(
            method_name=self.name, mitigated_counts=vector_distribution(probabilities, self.n_qubits),
            raw_counts=dict(counts), execution_time=time.perf_counter() - started, metadata=metadata)

    def _check_output_size(self):
        if self.n_qubits > self.max_qubits:
            raise MemoryError(f'CTMP full-distribution output is limited to {self.max_qubits} '
                              'qubits; max_qubits may be explicitly increased. '
                              'This is not the randomized observable estimator.')

    def estimate_cost(self, n_qubits):
        return {"memory_mb": 8 * 2**n_qubits / 1024**2,
                "calibration_circuits": len(covering_states(n_qubits)),
                "scalability": "O(n^2) rates; full output vector O(2^n)",
                "estimate_kind": "single_vector_storage_lower_bound"}
