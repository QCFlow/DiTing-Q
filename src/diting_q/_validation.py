# SPDX-License-Identifier: GPL-3.0-only
"""Small shared guards for estimation interfaces; no physical clipping."""
from numbers import Integral
import numpy as np


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer.')
    return int(value)


def finite_vector(values, name, *, min_size=1):
    try:
        sequence = list(values)
        if np.iscomplexobj(sequence):
            raise ValueError(f'{name} must contain finite real values.')
        vector = np.asarray(sequence, dtype=float)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f'{name} must contain finite real values.') from exc
    if vector.ndim != 1 or vector.size < min_size or not np.isfinite(vector).all():
        raise ValueError(f'{name} must be a finite real vector of at least {min_size} values.')
    return vector


def scales(values, *, min_size=1):
    vector = finite_vector(values, 'scale_factors', min_size=min_size)
    if np.any(vector < 1) or np.unique(vector).size != vector.size:
        raise ValueError('scale_factors must be distinct finite values >= 1.')
    return vector.tolist()
