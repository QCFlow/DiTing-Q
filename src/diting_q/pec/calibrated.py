# SPDX-License-Identifier: GPL-3.0-only
"""Channel-based PEC representations and explicit Monte Carlo budget checks.

Channel matrices must describe implementable noisy basis circuits in the same
column-vectorized convention as qiskit.quantum_info.SuperOp. Characterization
does not automatically cover spectator idle noise or readout errors.
"""
from __future__ import annotations
import math
import numpy as np
from qiskit.quantum_info import SuperOp
from .types import OperationRepresentation


def fit_channel_representation(ideal, noisy_operations, *, tolerance=1e-8):
    """Minimize the coefficient one-norm subject to a calibrated channel fit.

    Reject an insufficient basis instead of silently fitting a depolarizing
    approximation. Nonunital relaxation can require reset/preparation circuits.
    """
    from scipy.optimize import linprog
    if not noisy_operations or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Provide a nonempty noisy basis and positive tolerance.")
    target=SuperOp(ideal).data
    channels=[o.channel_matrix for o in noisy_operations]
    if any(m.shape != target.shape or not np.isfinite(m).all() for m in channels):
        raise ValueError("Noisy channels must be finite and match the ideal dimension.")
    a=np.stack([np.r_[m.real.ravel(),m.imag.ravel()] for m in channels],axis=1)
    b=np.r_[target.real.ravel(),target.imag.ravel()]
    # Enforce trace preservation explicitly, including under numerical tolerance.
    a=np.vstack([a,np.ones(len(channels))]); b=np.r_[b,1.]
    n=len(channels)
    result=linprog(np.ones(2*n),A_eq=np.c_[a,-a],b_eq=b,
        bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,
                                              'dual_feasibility_tolerance':1e-9})
    if not result.success:
        raise ValueError("No exact channel representation in the supplied noisy basis: "+result.message)
    coeff=result.x[:n]-result.x[n:]
    residual=float(np.max(np.abs(a@coeff-b)))
    if residual>tolerance:
        raise ValueError(f"Channel representation residual {residual:g} exceeds {tolerance:g}.")
    rep=OperationRepresentation(ideal,noisy_operations,[float(v) for v in coeff],
                                source_kind='supplied_channel_matrices')
    rep.channel_residual_=residual
    return rep


def plan_sampling_budget(gamma, *, precision=0.1, max_samples=2048, min_samples=256):
    """Budget the conservative per-outcome MC standard error gamma/sqrt(N).

    Precision is not a simultaneous distribution or fidelity error guarantee.
    An over-budget plan must not be interpreted as an executed PEC estimate.
    """
    if not math.isfinite(gamma) or gamma<1-1e-8:
        raise ValueError("gamma must be finite and at least one.")
    if not math.isfinite(precision) or not 0<precision<1:
        raise ValueError("precision must lie between zero and one.")
    if (isinstance(max_samples,bool) or isinstance(min_samples,bool)
        or not isinstance(max_samples,int) or not isinstance(min_samples,int)
        or not 1<=min_samples<=max_samples):
        raise ValueError("Require integer 1 <= min_samples <= max_samples.")
    log_required=2*(math.log10(max(gamma,1.))-math.log10(precision))
    required=max(min_samples,math.ceil((gamma/precision)**2)) if log_required<300 else None
    feasible=required is not None and required<=max_samples
    samples=required if feasible else None
    return {'gamma':float(gamma),'precision':precision,'max_samples':max_samples,
            'required_samples':required,'log10_required_samples':log_required,
            'samples':samples,'feasible':feasible,
            'mc_standard_error_bound':gamma/math.sqrt(samples) if samples else None}
