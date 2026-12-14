# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# This package contains independent, Qiskit-native error-mitigation algorithms;
# several design/algorithm implementations follow Mitiq
# (https://github.com/unitaryfoundation/mitiq), which is licensed under the
# GPL-3.0 license. See LICENSE and THIRD_PARTY_NOTICES.md for attribution.

"""DiTing-Q: a self-contained, Qiskit-native quantum error mitigation package.

Designed so that each error-mitigation technique lives in its own subpackage,
mirroring Mitiq's module layout but operating natively on
``qiskit.QuantumCircuit`` objects (no cirq / no mitiq dependency).

Currently implemented techniques:
    * zne -- zero-noise extrapolation
    * pec -- probabilistic error cancellation
    * rem -- readout error mitigation
    * cdr -- Clifford data regression
    * dd  -- dynamical decoupling (circuit-level suppression)
    * pt  -- Pauli twirling (circuit-level suppression)
    * ml  -- fused QEMOS / mitigation_2666 training and distribution mitigation
    * sv  -- diagonal symmetry verification / fixed-weight postselection
    * vd  -- two-copy virtual distillation of local Z expectations
    * pea -- given-model Pauli-Lindblad amplification followed by ZNE
    * qse -- offline Pauli subspace expansion and metric-regularized inference
    * tem -- given-model middle-out MPO mitigation with Pauli IC measurements
    * experiment -- versioned phase-1/phase-2 manifests and result storage

Offline-first convention:
    * Use each technique's ``construct_circuits`` to generate jobs;
    * execute/convert them on any platform outside this package;
    * pass plain results to ``combine_results``.

Optional executor conventions:
    * ZNE / PEC / CDR expect ``executor(circuit) -> float`` (an expectation value);
    * REM expects ``executor(circuit) -> dict[str, int | float]`` (counts/probabilities);
    * DD  returns a *modified circuit* (feed it to the original executor);
    * PT  expects ``executor(circuit) -> float``; averages random twirl variants.
    * ML  expects ``executor(circuit) -> counts``; predicts a probability distribution.

Offline usage::

    from diting_q.zne import construct_circuits, combine_results

    scales = [1.0, 2.0, 3.0]
    circuits = construct_circuits(circuit, scales)
    results = run_on_user_platform(circuits)
    value = combine_results(scales, results)

Convenience usage::

    import diting_q

    diting_q.zne.execute_with_zne(circuit, executor, scale_factors=[1, 2, 3])
"""

from diting_q import cdr, dd, distributions, experiment, io, metrics, ml, pec, pt, rem, techniques, zne
from diting_q import pea, qse, sv, tem, vd
from diting_q import workflow
from diting_q.metrics import hellinger_distance, hellinger_fidelity
from diting_q.io import dump_qasm, dumps_qasm, load_qasm, loads_qasm

__version__ = "0.6.0"

__all__ = [
    "zne",
    "pec",
    "rem",
    "cdr",
    "dd",
    "pt",
    "ml",
    "sv",
    "vd",
    "pea",
    "qse",
    "tem",
    "experiment",
    "workflow",
    "io",
    "distributions",
    "metrics",
    "techniques",
    "hellinger_distance",
    "hellinger_fidelity",
    "load_qasm",
    "loads_qasm",
    "dump_qasm",
    "dumps_qasm",
    "__version__",
]
