# SPDX-License-Identifier: GPL-3.0-only
"""Translate a :class:`RunSpec` into the Qiskit circuit it describes."""

from __future__ import annotations

from qiskit import QuantumCircuit

from diting_q.cdr import construct_circuits as construct_cdr_circuits
from diting_q.dd import dynamical_decoupling
from diting_q.pec import (
    construct_circuits as construct_pec_circuits,
    represent_operations_in_circuit_with_local_depolarizing_noise,
)
from diting_q.pt import generate_pauli_twirl_variants
from diting_q.zne import fold_gates_at_random

from .circuits import base_circuit_for_run
from .schema import RunSpec


def materialize_pec_bundle(run: RunSpec):
    """Rebuild the deterministic PEC sample bundle and its combination metadata."""

    base = base_circuit_for_run(run)
    noise_level = float(run.parameters["noise_level"])
    num_samples = int(run.parameters["num_samples"])
    sample_index = int(run.parameters.get("sample_index", 0))
    common_seed = (run.seed or 0) - sample_index
    representations = represent_operations_in_circuit_with_local_depolarizing_noise(
        base, noise_level=noise_level
    )
    return construct_pec_circuits(
        base,
        representations,
        num_samples=num_samples,
        random_state=common_seed,
    )


def materialize_run(run: RunSpec, *, dd_target=None) -> QuantumCircuit | None:
    """Build one immutable planned run without adding measurements."""

    if run.job_kind == "config_snapshot":
        return None
    base = base_circuit_for_run(run)
    component = run.strategy_component
    if component in {"raw", "rem_calibration", "noise_probe", "sentinel"}:
        return base
    if component == "zne_scaled":
        return fold_gates_at_random(
            base,
            float(run.parameters["scale_factor"]),
            seed=run.seed,
        )
    if component == "pt_variant":
        variant = int(run.parameters["variant_index"])
        random_state = (run.seed or 0) - variant
        variants = generate_pauli_twirl_variants(
            base,
            num_circuits=variant + 1,
            random_state=random_state,
        )
        return variants[variant]
    if component == "dd":
        if dd_target is None:
            raise ValueError("DD materialization requires a target with instruction durations")
        return dynamical_decoupling(base, target=dd_target, seed_transpiler=run.seed)
    if component == "pec_sample":
        circuits, _, _ = materialize_pec_bundle(run)
        return circuits[int(run.parameters["sample_index"])]
    if component in {"cdr_training_noisy", "cdr_training_ideal"}:
        training_index = int(run.parameters["training_index"])
        common_seed = (run.seed or 0) - training_index
        execution, reference = construct_cdr_circuits(
            base,
            num_training_circuits=training_index + 1,
            fraction_non_clifford=float(run.parameters["fraction_non_clifford"]),
            random_state=common_seed,
        )
        # construct_cdr_circuits rejects unsupported Clifford-target training;
        # no ideal target is silently substituted into a reserved training slot.
        return execution[training_index + 1] if component.endswith("noisy") else reference[training_index]
    raise ValueError(f"unsupported strategy component: {component!r}")
