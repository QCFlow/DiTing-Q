# SPDX-License-Identifier: GPL-3.0-only
"""Shared measurement-result convention, independent of any platform SDK.

Keys are ``c[n-1]...c[0]``; the rightmost character is classical bit 0.
Qubit identity is determined by the circuit's measurement mapping, not the key.
Integer and hexadecimal keys require an explicit output width when no binary
string keys are available. Invalid results are rejected, never clipped/truncated.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real
import math

__all__ = ['measurement_key', 'infer_num_bits', 'canonical_counts', 'normalize_distribution']


def _width(num_bits):
    if isinstance(num_bits, bool) or not isinstance(num_bits, Integral) or num_bits < 1:
        raise ValueError('num_bits must be a positive integer.')
    return int(num_bits)


def measurement_key(key, num_bits):
    """Canonicalize a binary/int/hex key without changing bit order."""
    num_bits = _width(num_bits)
    if isinstance(key, bool):
        raise ValueError('Boolean measurement keys are ambiguous.')
    if isinstance(key, Integral):
        number = int(key)
    elif isinstance(key, str):
        text = key.replace(' ', '').replace('_', '')
        if text.lower().startswith(('0x', '0b')):
            try:
                number = int(text, 16 if text.lower().startswith('0x') else 2)
            except ValueError as exc:
                raise ValueError(f'Invalid measurement key {key!r}.') from exc
        else:
            if not text or set(text) - {'0', '1'} or len(text) > num_bits:
                raise ValueError(f'Expected a binary key no wider than {num_bits} bits: {key!r}.')
            number = int(text, 2)
    else:
        raise TypeError('Measurement keys must be strings or integers.')
    if not 0 <= number < 2**num_bits:
        raise ValueError(f'Measurement key {key!r} is outside {num_bits} bits.')
    return format(number, f'0{num_bits}b')


def infer_num_bits(*distributions):
    """Infer classical width from binary strings, retaining their leading zeros."""
    widths = []
    for dist in distributions:
        if not isinstance(dist, Mapping):
            raise TypeError('Results must be a mapping.')
        for key in dist:
            if isinstance(key, str):
                text = key.replace(' ', '').replace('_', '')
                if text and not set(text) - {'0', '1'}:
                    widths.append(len(text))
    if not widths:
        raise ValueError('Cannot infer classical width; pass num_bits explicitly for integer/hex keys.')
    return max(widths)


def canonical_counts(counts, *, num_bits=None):
    """Validate and merge keys, preserving nonnegative integer/float mass.

    Zero-mass results and nonfinite/negative/complex values are errors. This
    function does not normalize, round, reverse bits or resample observations.
    """
    if not isinstance(counts, Mapping):
        raise TypeError('counts must be a mapping.')
    if not counts:
        raise ValueError('counts must not be empty.')
    width = infer_num_bits(counts) if num_bits is None else _width(num_bits)
    merged = {}
    for key, value in counts.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError('Counts/probabilities must be finite nonnegative real numbers.')
        if not math.isfinite(value) or value < 0:
            raise ValueError('Counts/probabilities must be finite and non-negative.')
        value = int(value) if isinstance(value, Integral) else float(value)
        bits = measurement_key(key, width)
        merged[bits] = merged.get(bits, 0) + value
    try:
        total = math.fsum(merged.values())
    except OverflowError as exc:
        raise ValueError('Total result mass must be finite.') from exc
    if not math.isfinite(total) or total <= 0:
        raise ValueError('Counts/probabilities must have positive finite total mass.')
    return merged


def normalize_distribution(counts, *, num_bits=None):
    """Return nonnegative unit-mass probabilities in classical-register order.

    Missing states have zero probability. Quasi-probabilities require an
    explicit projection before this function; normalization never clips them.
    """
    merged = canonical_counts(counts, num_bits=num_bits)
    total = math.fsum(merged.values())
    return {key: float(value / total) for key, value in merged.items()}
