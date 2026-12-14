# SPDX-License-Identifier: GPL-3.0-only
"""Diting-owned readout kernels, using only NumPy and SciPy.

The M3 kernel independently implements the observed-subspace, column-normalized
response and Jacobi-preconditioned GMRES of Nation et al., arXiv:2108.12518.
No upstream M3 or Qiskit readout-mitigator implementation is imported/copied.
Model error, support omission and calibration uncertainty are not certified.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from diting_q.distributions import canonical_counts, infer_num_bits
from .inverse_confusion_matrix import closest_positive_distribution
from .readout_utils import positive_integer, validate_qubits
from .synthetic_calibration import normalize_assignment_matrices


class _Probabilities(dict):
    def binary_probabilities(self, num_bits=None):
        return dict(self)


class _QuasiDistribution(dict):
    """Small local result type; unknown uncertainty stays unknown."""
    mitigation_overhead = None

    def nearest_probability_distribution(self):
        keys = list(self)
        projected = closest_positive_distribution([self[k] for k in keys])
        return _Probabilities(zip(keys, map(float, projected)))

    def expval_and_stddev(self, diagonal_ops):
        value = sum(self.get(key, 0.0) * coefficient
                    for key, coefficient in diagonal_ops.items())
        return float(value), None


class NativeLocalReadout:
    """Tensor-axis inverse application, not a dense global inverse matrix."""
    def __init__(self, assignment_matrices, qubits, *, max_qubits=20):
        self.qubits = validate_qubits(qubits)
        matrices = normalize_assignment_matrices(assignment_matrices, len(self.qubits))
        self.single_qubit_cals = {q: np.array(a, copy=True)
                                  for q, a in zip(self.qubits, matrices)}
        self.max_qubits = positive_integer(max_qubits, 'max_qubits')

    def assignment_matrix(self, qubits=None):
        selected = self.qubits if qubits is None else validate_qubits(qubits)
        if not set(selected) <= set(self.qubits):
            raise ValueError('Unknown calibration qubit')
        if (1 << (2 * len(selected))) > 8_000_000:
            raise MemoryError('Requested dense assignment matrix exceeds 8,000,000 elements')
        matrix = np.ones((1, 1))
        for q in reversed(selected):
            matrix = np.kron(matrix, self.single_qubit_cals[q])
        return matrix

    def quasi_probabilities(self, counts, *, qubits=None, clbits=None):
        selected = self.qubits if qubits is None else validate_qubits(qubits)
        if not set(selected) <= set(self.qubits):
            raise ValueError('Unknown calibration qubit')
        n = len(selected)
        if n > self.max_qubits:
            raise MemoryError(f'Tensored full-distribution output exceeds max_qubits={self.max_qubits}')
        positions = list(range(n)) if clbits is None else list(clbits)
        if (len(positions) != n or len(set(positions)) != n
                or any(isinstance(c, bool) or not isinstance(c, (int, np.integer))
                       or c < 0 for c in positions)):
            raise ValueError('clbits must contain distinct nonnegative indices')
        width = n if clbits is None else max(max(positions) + 1, infer_num_bits(counts))
        clean = canonical_counts(counts, num_bits=width)
        vector = np.zeros(1 << n)
        total = sum(clean.values())
        for key, mass in clean.items():
            value = int(key, 2)
            index = sum(((value >> c) & 1) << q for q, c in enumerate(positions))
            vector[index] += mass / total
        tensor = vector.reshape((2,) * n)
        for q, physical in enumerate(selected):
            try:
                inverse = np.linalg.inv(self.single_qubit_cals[physical])
            except np.linalg.LinAlgError as error:
                raise ValueError('Singular local readout response') from error
            axis = n - 1 - q
            moved = np.moveaxis(tensor, axis, 0)
            corrected = (inverse @ moved.reshape(2, -1)).reshape(moved.shape)
            tensor = np.moveaxis(corrected, 0, axis)
        if not np.isfinite(tensor).all():
            raise ValueError('Nonfinite tensor inverse result')
        return _QuasiDistribution((format(i, f'0{n}b'), float(v))
                                  for i, v in enumerate(tensor.reshape(-1)))


class NativeM3:
    """Matrix-free reduced response; every product is built in bounded blocks.

    Storage is O(K*n + block_size*K + restart*K), not O(K**2) or O(4**n).
    Work per matvec is still O(K**2*n). No support-expansion claim is made.
    """
    def __init__(self, *, block_size=128, max_block_elements=1_000_000,
                 max_iter=100, tol=1e-10, restart=40):
        self.single_qubit_cals = {}
        self.block_size = positive_integer(block_size, 'block_size')
        self.max_block_elements = positive_integer(max_block_elements, 'max_block_elements')
        self.max_iter = positive_integer(max_iter, 'max_iter')
        self.restart = positive_integer(restart, 'restart')
        if not np.isfinite(tol) or not 0 < tol < 1:
            raise ValueError('tol must be finite and between zero and one')
        self.tol = float(tol)

    def apply_correction(self, counts, qubits, distance=None, *, details=False):
        started = time.perf_counter()
        physical = validate_qubits(qubits)
        n = len(physical)
        clean = canonical_counts(counts, num_bits=n)
        keys = tuple(sorted(clean))
        k = len(keys)
        if k > self.max_block_elements:
            raise MemoryError('M3 support exceeds the bounded response-block budget')
        if distance is None:
            distance = min(n, 3)  # Preserve the previous mthree 3.x default.
        if distance == -1:
            distance = n
        if (isinstance(distance, bool) or not isinstance(distance, (int, np.integer))
                or not 0 <= distance <= n):
            raise ValueError('distance must be None, -1 or an integer in [0,num_bits]')
        if any(q not in self.single_qubit_cals for q in physical):
            raise RuntimeError('Missing local calibration; acquisition must be explicit')
        matrices = normalize_assignment_matrices(
            [self.single_qubit_cals[q] for q in physical], n)
        bits = np.array([[int(b) for b in key[::-1]] for key in keys], dtype=np.int8)
        block = min(self.block_size, max(1, self.max_block_elements // k))

        def rows(first, last):
            response = np.ones((last - first, k))
            hamming = np.zeros(response.shape, dtype=np.int32) if distance < n else None
            for q in range(n):
                observed, prepared = bits[first:last, q, None], bits[None, :, q]
                response *= matrices[q][observed, prepared]
                if hamming is not None:
                    hamming += observed != prepared
            if hamming is not None:
                response[hamming > distance] = 0.0
            return response

        norms = np.zeros(k)
        for first in range(0, k, block):
            norms += rows(first, min(first + block, k)).sum(axis=0)
        if np.any(norms <= 0) or not np.isfinite(norms).all():
            raise ValueError('Reduced readout response has an empty or nonfinite column')
        diagonal = np.ones(k)
        for q in range(n):
            diagonal *= matrices[q][bits[:, q], bits[:, q]]
        diagonal /= norms
        if np.any(diagonal <= np.finfo(float).tiny):
            raise ValueError('M3 Jacobi diagonal is zero or numerically underflowed')

        def matvec(vector):
            scaled = np.asarray(vector).reshape(-1) / norms
            out = np.empty(k)
            for first in range(0, k, block):
                last = min(first + block, k)
                out[first:last] = rows(first, last) @ scaled
            return out

        operator = LinearOperator((k, k), matvec=matvec, dtype=float)
        preconditioner = LinearOperator((k, k), matvec=lambda v: v / diagonal, dtype=float)
        observed = np.array([clean[key] for key in keys], dtype=float)
        observed /= observed.sum()
        iterations = [0]

        def callback(_):
            iterations[0] += 1

        # SciPy 1.10/1.11 use tol; newer releases use rtol.
        import inspect
        tolerance = {'rtol': self.tol} if 'rtol' in inspect.signature(gmres).parameters else {'tol': self.tol}
        solution, info = gmres(operator, observed, M=preconditioner,
            atol=0.0, restart=min(self.restart, k), maxiter=self.max_iter,
            callback=callback, callback_type='legacy', **tolerance)
        residual = float(np.linalg.norm(matvec(solution) - observed))
        if (info != 0 or not np.isfinite(solution).all()
                or residual > max(10 * self.tol * np.linalg.norm(observed), 1e-13)):
            raise RuntimeError(f'M3 GMRES failed to converge: info={info}, residual={residual:g}')
        quasi = _QuasiDistribution(zip(keys, map(float, solution)))
        diagnostics = {
            'implementation': 'diting_native', 'method': 'matrix_free_gmres',
            'time': time.perf_counter() - started, 'dimension': k,
            'iterations': iterations[0], 'converged': True, 'residual_l2': residual,
            'distance': int(distance), 'column_normalization': norms.tolist(),
            'block_rows': block, 'max_block_elements': self.max_block_elements,
            'output_support': 'supplied_count_keys',
            'omitted_target_mass_upper_bound': None,
            'standard_error': None, 'mitigation_overhead': None,
        }
        return (quasi, diagnostics) if details else quasi
