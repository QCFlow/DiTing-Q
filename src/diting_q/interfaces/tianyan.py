# SPDX-License-Identifier: GPL-3.0-only
"""Tianyan platform adapter following mitigation_2666/module/simulator.py.

The caller supplies an authenticated platform, a lab ID, QASM->QCIS conversion,
and readout decoding. This module neither stores credentials nor logs in. SDK
objects are injected so offline users do not need cqlib installed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math

from qiskit import QuantumCircuit

from diting_q.io import dumps_qasm
from diting_q.ml.circuits import validate_circuit
from diting_q.ml.features import normalize_distribution
from .qiskit import measured_copy


class TianyanExecutor:
    """Submit prepared physical circuits, wait with a bound, decode one result.

    prepare_circuit (optional) must return the final physically indexed Qiskit
    circuit without changing its classical-output mapping. QASM->QCIS must be
    an instruction translation, not hidden routing or optimization. The injected
    result_decoder consumes the first query_experiment result, as in the source
    simulator.py. Set reverse_bits=True only when the decoder emits q0-first
    strings; no bit-order convention is guessed from values.
    """

    def __init__(self, platform, *, lab_id, qasm_to_qcis, result_decoder,
                 shots=4096, prepare_circuit=None, max_wait_time=120,
                 sleep_time=2, reverse_bits=False):
        if not all(callable(getattr(platform, name, None)) for name in ("submit_job", "query_experiment")):
            raise TypeError("platform must expose submit_job() and query_experiment().")
        if not callable(qasm_to_qcis) or not callable(result_decoder):
            raise TypeError("Supply qasm_to_qcis and result_decoder callables.")
        if prepare_circuit is not None and not callable(prepare_circuit):
            raise TypeError("prepare_circuit must be callable.")
        if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
            raise ValueError("shots must be a positive integer.")
        if not lab_id or not all(math.isfinite(float(v)) and v > 0 for v in (max_wait_time, sleep_time)):
            raise ValueError("Supply a lab ID and positive finite wait/poll intervals.")
        self.platform, self.lab_id = platform, lab_id
        self.qasm_to_qcis, self.result_decoder = qasm_to_qcis, result_decoder
        self.shots, self.prepare_circuit = shots, prepare_circuit
        self.max_wait_time, self.sleep_time = max_wait_time, sleep_time
        self.reverse_bits = bool(reverse_bits)
        self.last_job_id = None

    def prepare(self, circuit):
        prepared = measured_copy(circuit)
        if self.prepare_circuit is not None:
            prepared = self.prepare_circuit(prepared)
        if not isinstance(prepared, QuantumCircuit):
            raise TypeError("prepare_circuit must return the final QuantumCircuit.")
        validate_circuit(prepared)
        if not any(i.operation.name == "measure" for i in prepared.data):
            raise ValueError("The prepared Tianyan circuit needs terminal measurements.")
        return prepared.copy()

    def __call__(self, circuit):
        validate_circuit(circuit)
        if not any(i.operation.name == "measure" for i in circuit.data):
            raise ValueError("Call prepare() or provide explicit terminal measurements.")
        qcis = self.qasm_to_qcis(dumps_qasm(circuit))
        if not isinstance(qcis, str) or not qcis.strip():
            raise ValueError("QASM converter returned empty/non-text QCIS.")
        job_id = self.platform.submit_job(
            circuit=qcis, exp_name="diting-q-ml-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"),
            lab_id=self.lab_id, num_shots=self.shots,
        )
        if not job_id:
            raise RuntimeError("Tianyan submission returned no job ID.")
        self.last_job_id = job_id
        results = self.platform.query_experiment(query_id=job_id, max_wait_time=self.max_wait_time,
                                                  sleep_time=self.sleep_time)
        if not isinstance(results, (list, tuple)) or len(results) != 1:
            raise RuntimeError("Expected exactly one completed Tianyan experiment result.")
        decoded = self.result_decoder(results[0])
        normalized = normalize_distribution(decoded, num_bits=circuit.num_clbits)
        if self.reverse_bits:
            normalized = {key[::-1]: value for key, value in normalized.items()}
        return normalized
