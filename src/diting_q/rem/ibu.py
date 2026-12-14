# SPDX-License-Identifier: GPL-3.0-only
"""Offline, observed-support iterative Bayesian unfolding (REM).

Independent implementation of the EM update in Pokharel et al.,
Phys. Rev. Research 6, 013187 (2024), doi:10.1103/PhysRevResearch.6.013187.
No provider, target answer, device layout or backend execution is used here.

Assumptions: independent, stationary single-qubit readout; negligible calibration
preparation error. Keys are c[n-1]...c[0], calibrations are ordered q0 first,
with rows=observed and columns=prepared. The latent support is exactly the
positive-count observed strings: absent strings cannot be recovered.

The reduced response is column-normalized. Block construction costs O(K^2 n),
not O(4^n); sparse storage costs O(nnz). Very small elements can be truncated,
with the actual relative discarded column mass checked and reported. This is
a numerical approximation, not a claim of linear cost in shots. EM returns
nonnegative, potentially biased probabilities; stopping regularizes the fit.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import time
import warnings
import numpy as np
from scipy.sparse import csr_matrix, vstack

from ..distributions import canonical_counts


class ResponseSizeError(MemoryError):
    """The predeclared sparse response memory budget was exceeded."""


@dataclass
class ReadoutResponse:
    keys: tuple[str, ...]
    matrix: csr_matrix
    details: dict


def construct_circuits(num_qubits):
    """Return two marginal REM calibration circuits and preparation strings."""
    from .offline import generate_mthree_calibration_circuits
    return generate_mthree_calibration_circuits(num_qubits, method='marginal')


def estimate_calibration(counts_list, prep_strings, num_qubits):
    """Estimate q0-first 2x2 responses from Qiskit-ordered calibration data."""
    from .offline import _per_qubit_confusion_matrices
    if len(counts_list) != len(prep_strings) or not counts_list:
        raise ValueError('Calibration results and strings must have matching nonzero lengths')
    if any(not isinstance(s, str) or len(s) != num_qubits or set(s)-{'0','1'} for s in prep_strings):
        raise ValueError('Invalid calibration preparation string')
    checked = [canonical_counts(c, num_bits=num_qubits) for c in counts_list]
    return _per_qubit_confusion_matrices(checked, [s[::-1] for s in prep_strings], num_qubits)


def build_response(counts, single_qubit_cals, *, cutoff=1e-10,
                   max_discarded_fraction=1e-4, block_size=256,
                   max_nonzeros=20_000_000, distance=None):
    """Build a sparse, column-stochastic response on the observed support.

    cutoff truncates absolute response entries before column normalization.
    distance optionally truncates response transitions by Hamming distance;
    this is distinct from expansion of the latent support (never done here).
    Both cutoffs are explicit approximations. distance=None keeps all distances.
    The discarded-fraction guard checks numerical cutoff only, after distance.
    A finite nonzero cap rejects excessive memory rather than dropping states.
    """
    start = time.perf_counter()
    a = np.asarray(single_qubit_cals, dtype=float)
    if a.ndim != 3 or a.shape[1:] != (2,2) or len(a) < 1:
        raise ValueError('Calibration must have shape (num_bits,2,2)')
    n = len(a)
    if not np.isfinite(a).all() or (a < 0).any() or not np.allclose(a.sum(axis=1),1.,atol=1e-10):
        raise ValueError('Readout calibration must be finite, nonnegative and column-stochastic')
    for value in (block_size,max_nonzeros):
        if isinstance(value,bool) or not isinstance(value,Integral) or value < 1:
            raise ValueError('Block size and memory cap must be positive integers')
    if not np.isfinite(cutoff) or not 0 <= cutoff < 1 or not 0 <= max_discarded_fraction < 1:
        raise ValueError('Invalid numerical truncation options')
    if distance is not None and (isinstance(distance,bool) or not isinstance(distance,Integral) or not 0 <= distance <= n):
        raise ValueError('distance must be None or an integer in [0,num_bits]')
    clean = canonical_counts(counts,num_bits=n)
    keys = tuple(sorted(k for k,v in clean.items() if v > 0))
    bits = np.array([[int(x) for x in k[::-1]] for k in keys],dtype=float)
    m = len(keys)
    zero_entries = bool((a == 0).any())
    if not zero_entries:
        logs = np.log(a)
        base = (1-bits) @ logs[:,0,0] + bits @ logs[:,0,1]
        coeff = (1-bits)*(logs[:,1,0]-logs[:,0,0]) + bits*(logs[:,1,1]-logs[:,0,1])
    pieces, col_total, col_kept = [], np.zeros(m), np.zeros(m)
    retained = 0
    bit_sums = bits.sum(axis=1)
    for first in range(0,m,block_size):
        obs = bits[first:first+block_size]
        if zero_entries:
            block = np.ones((len(obs),m))
            for q in range(n):
                block *= a[q,obs[:,q].astype(int)[:,None],bits[:,q].astype(int)[None,:]]
        else:
            block = np.exp(obs @ coeff.T + base)
        if distance is not None and distance < n:
            h = bit_sums[first:first+len(obs),None]+bit_sums[None,:]-2*obs@bits.T
            block[h > distance+.1] = 0.
        col_total += block.sum(axis=0)
        keep = (block >= cutoff) & (block > 0)
        retained += int(keep.sum())
        if retained > max_nonzeros:
            raise ResponseSizeError(f'Response exceeds {max_nonzeros:,} nonzeros; support={m}, cutoff={cutoff:g}')
        block[~keep] = 0.
        col_kept += block.sum(axis=0)
        pieces.append(csr_matrix(block))
    if (col_kept <= 0).any():
        raise ValueError('Reduced response has a zero column; support/model/cutoff is incompatible')
    lost = np.maximum(col_total-col_kept,0.)/col_total
    if lost.max() > max_discarded_fraction:
        raise ValueError(f'Response truncation discards {lost.max():g} of a column, exceeding guard')
    matrix = vstack(pieces,format='csr')
    matrix.data /= col_kept[matrix.indices]
    details = {'observed_support_size':m,'response_nonzeros':matrix.nnz,
               'cutoff':float(cutoff),'distance':distance,
               'max_discarded_column_fraction':float(lost.max()),
               'min_observed_support_column_mass':float(col_total.min()),
               'max_observed_support_column_mass':float(col_total.max()),
               'build_seconds':time.perf_counter()-start,
               'support_expansion_distance':0,
               'model':'independent readout, column-normalized observed subspace'}
    return ReadoutResponse(keys,matrix,details)


def combine_results(counts, response, *, tol=1e-4, max_iter=200, return_details=False,
                    on_nonconvergence='warn'):
    """Uniform-initialized EM; no target distribution is accepted or consulted.

    Stop when the L1 distance between iterates <=tol. At max_iter without
    convergence, on_nonconvergence='warn' warns and retains the last iterate;
    'raise' refuses output; 'return' explicitly accepts the last iterate.
    forward_tvd concerns the reduced, renormalized response, not the ideal output.
    """
    if not isinstance(response,ReadoutResponse):
        raise TypeError('response must be a ReadoutResponse')
    if on_nonconvergence not in {'warn', 'raise', 'return'}:
        raise ValueError('on_nonconvergence must be warn, raise or return.')
    if not np.isfinite(tol) or tol <= 0 or isinstance(max_iter,bool) or not isinstance(max_iter,Integral) or max_iter < 1:
        raise ValueError('Positive finite tolerance and integer max_iter required')
    start = time.perf_counter()
    clean = canonical_counts(counts,num_bits=len(response.keys[0]))
    if set(k for k,v in clean.items() if v > 0) != set(response.keys):
        raise ValueError('Response support does not match positive observed counts')
    y = np.array([clean[k] for k in response.keys],float)
    y /= y.sum()
    x = np.full(len(y),1./len(y))
    matrix = response.matrix
    history = []
    for iteration in range(1,max_iter+1):
        pred = matrix @ x
        if (pred <= 0).any():
            raise ValueError('Response gives zero probability to an observed event')
        updated = x * (matrix.T @ (y/pred))
        updated /= updated.sum()
        step = float(np.abs(updated-x).sum())
        history.append({'iteration':iteration,'l1_step':step,
                        'negative_log_likelihood':float(-y@np.log(pred))})
        x = updated
        if step <= tol:
            break
    pred = matrix @ x
    details = {**response.details,'iterations':iteration,'converged':bool(step <= tol),
               'tol':tol,'max_iter':max_iter,'final_l1_step':step,
               'forward_tvd':float(np.abs(pred-y).sum()/2),
               'fit_seconds':time.perf_counter()-start,'initialization':'uniform observed support',
               'history':history}
    details.update({'termination_reason': 'tolerance' if step <= tol else 'max_iter',
                    'residual_scope': 'column_normalized_observed_support_response',
                    'forward_tvd_is_accuracy_certificate': False,
                    'accuracy_certified': False, 'omitted_target_mass_upper_bound': None,
                    'on_nonconvergence': on_nonconvergence})
    if step > tol:
        message = 'IBU reached max_iter without convergence; last iterate is not an accuracy certificate.'
        if on_nonconvergence == 'raise':
            raise RuntimeError(message)
        if on_nonconvergence == 'warn':
            warnings.warn(message, RuntimeWarning, stacklevel=2)
    result = dict(zip(response.keys,map(float,x)))
    return (result,details) if return_details else result


def execute_with_ibu(circuit,executor,*,tol=1e-4,max_iter=200,return_details=False,
                     on_nonconvergence='warn',**response_options):
    """Thin local executor wrapper; three circuits, calibration shots not free."""
    from qiskit import QuantumCircuit
    if not isinstance(circuit,QuantumCircuit) or not callable(executor):
        raise TypeError('Expected a QuantumCircuit and circuit->counts executor')
    if circuit.num_clbits != circuit.num_qubits or any(i.operation.name == 'measure' for i in circuit.remove_final_measurements(inplace=False).data):
        raise ValueError('Expected terminal measurements, one classical bit per qubit')
    mapping = [(circuit.find_bit(i.qubits[0]).index,circuit.find_bit(i.clbits[0]).index)
               for i in circuit.data if i.operation.name == 'measure']
    if sorted(mapping) != [(q,q) for q in range(circuit.num_qubits)]:
        raise ValueError('Expected terminal q[i]->c[i] measurements')
    cal,strings = construct_circuits(circuit.num_qubits)
    matrices = estimate_calibration([executor(c) for c in cal],strings,circuit.num_qubits)
    counts = executor(circuit)
    response = build_response(counts,matrices,**response_options)
    return combine_results(counts,response,tol=tol,max_iter=max_iter,
                           return_details=return_details, on_nonconvergence=on_nonconvergence)
