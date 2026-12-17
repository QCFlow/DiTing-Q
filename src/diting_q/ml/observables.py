"""Residual regression of measured observables, without enumerating bitstrings.

The caller supplies fixed-schema circuit/device features and independent ideal
reference labels. This estimates observables, not a corrected density matrix.
"""
from __future__ import annotations

import numpy as np


def train_observable_regressor(features, observed, ideal, *, widths, sample_ids,
                               max_training_qubits=20, random_state=0):
    """Fit on reference circuits only; circuit-group splits belong to the caller."""
    from sklearn.ensemble import RandomForestRegressor
    x = np.asarray(features, dtype=float)
    measured, labels = np.asarray(observed, float), np.asarray(ideal, float)
    widths = np.asarray(widths, int)
    if (x.ndim != 2 or len(x) < 2 or measured.shape != (len(x),)
            or labels.shape != measured.shape or widths.shape != measured.shape
            or len(sample_ids) != len(x) or not np.isfinite(x).all()
            or not np.isfinite(measured).all() or not np.isfinite(labels).all()):
        raise ValueError('Finite feature rows, observed/ideal scalars and reference IDs required.')
    if np.any(widths < 1) or np.any(widths > max_training_qubits):
        raise ValueError('Reference width exceeds the declared training limit.')
    if len(set(sample_ids)) < 2:
        raise ValueError('At least two independent reference circuit IDs required.')
    model = RandomForestRegressor(n_estimators=160, max_depth=8,
        min_samples_leaf=4, random_state=random_state, n_jobs=1)
    # A zero learned residual preserves the raw estimate. No physical clipping.
    model.fit(x, labels-measured)
    model.diting_q_observable_training_widths_ = sorted(set(widths.tolist()))
    model.diting_q_observable_reference_ids_ = sorted(set(sample_ids))
    model.diting_q_observable_feature_count_ = x.shape[1]
    model.diting_q_observable_target_ = 'ideal_minus_observed'
    return model


def mitigate_observables(model, features, observed, *, num_qubits,
                         allow_width_extrapolation=False, return_details=False):
    """Predict residuals; out-of-training widths need an explicit opt-in."""
    x, observed = np.asarray(features, float), np.asarray(observed, float)
    widths = model.diting_q_observable_training_widths_
    extrapolation = num_qubits < min(widths) or num_qubits > max(widths)
    if extrapolation and not allow_width_extrapolation:
        raise ValueError('Width extrapolation must be explicitly enabled.')
    if (x.ndim != 2 or x.shape[1] != model.diting_q_observable_feature_count_
            or observed.shape != (len(x),) or not np.isfinite(x).all()
            or not np.isfinite(observed).all()):
        raise ValueError('Observable inference feature schema or values changed.')
    corrected = observed + np.asarray(model.predict(x), float)
    if not np.isfinite(corrected).all():
        raise ValueError('Nonfinite observable prediction.')
    details = dict(training_widths=widths, width_extrapolation=extrapolation,
                   estimator='random_forest_observable_residual', clipped=False,
                   full_state_fidelity=False, generalization_certified=False)
    return (corrected, details) if return_details else corrected
