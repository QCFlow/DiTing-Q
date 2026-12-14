# SPDX-License-Identifier: GPL-3.0-only
"""Build an ML adapter from an already authenticated Tianyan platform.

This example performs no login or submission at import time. For CLI use, write
a site module whose factory(shots, seed) obtains platform/lab/calibration and
calls build_executor below. See 使用手册.md (ML section) for a usage example.
"""

from __future__ import annotations

from qiskit import transpile
from qiskit.transpiler import CouplingMap

from diting_q.interfaces import TianyanExecutor
from diting_q.ml import noise_profile_from_tianyan


def build_executor(platform, *, lab_id, calibration, physical_qubits,
                   qasm_to_qcis, result_decoder, units, shots=4096, seed=3407,
                   reverse_bits=False):
    """Return (executor, profile), compiling to native CZ on a selected subgraph.

    physical_qubits lists the initial physical locations of logical wires. Any
    routing wires must also be covered by calibration. The decoder must return
    the circuit's classical output bits; reverse_bits handles simple q0-first
    output only, not arbitrary reordered physical measurement lists.
    """
    profile = noise_profile_from_tianyan(calibration, units=units)
    edges = sorted({pair for (gate, pair) in profile.gate_errors if gate == "cz"})
    if not edges:
        raise ValueError("Provide the selected chip's CZ coupling calibration.")
    coupling = CouplingMap(edges)

    def prepare(circuit):
        if len(physical_qubits) != circuit.num_qubits:
            raise ValueError("Use one selected physical qubit per logical input wire.")
        return transpile(circuit, basis_gates=["rx", "ry", "rz", "cz"], coupling_map=coupling,
                         initial_layout=list(physical_qubits), optimization_level=0, seed_transpiler=seed)

    return TianyanExecutor(platform, lab_id=lab_id, qasm_to_qcis=qasm_to_qcis,
                            result_decoder=result_decoder, prepare_circuit=prepare,
                            reverse_bits=reverse_bits, shots=shots), profile
