# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Migrated from ctmp/synthetic_calibration.py (2026-11-18).
# Core logic, parameters, outputs and comments preserved unchanged;
# only the module path and this header were adapted.

"""Utilities for backend-independent calibration scale benchmarks."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def normalize_assignment_matrices(
    matrices: Sequence[Sequence[Sequence[float]]],
    n_qubits: int,
) -> list[np.ndarray]:
    """Validate and copy one column-stochastic 2x2 matrix per qubit."""
    if len(matrices) != n_qubits:
        raise ValueError(
            f"assignment_matrices must contain {n_qubits} matrices, "
            f"got {len(matrices)}"
        )
    normalized = []
    for matrix in matrices:
        array = np.asarray(matrix, dtype=float)
        if array.shape != (2, 2) or not np.isfinite(array).all():
            raise ValueError("each assignment matrix must be a finite 2x2 array")
        if np.any(array < 0) or not np.allclose(array.sum(axis=0), 1.0):
            raise ValueError(
                "assignment matrices must be nonnegative and column-stochastic"
            )
        normalized.append(array.copy())
    return normalized


def tensor_assignment_matrix(matrices: Sequence[np.ndarray]) -> np.ndarray:
    """Build A[n-1] tensor ... tensor A[0]; matrices[i] acts on c[i]."""
    result = np.asarray([[1.0]], dtype=float)
    for matrix in reversed(matrices):
        result = np.kron(result, matrix)
    return result
