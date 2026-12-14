# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in, local-only comparison against installed upstream implementations.

Reference packages are imported only by this developer tool, never by the core.
Run with OMP_NUM_THREADS=1 for reproducible small-system reference work. No QPU
jobs or provider calls are made. JSON records include differences, not just passes.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, Reset
from qiskit.circuit.library import XGate, RXGate, RYGate
from qiskit.quantum_info import SuperOp
from qiskit.transpiler import Target, InstructionProperties, PassManager
from qiskit.transpiler.passes.scheduling import ALAPScheduleAnalysis, PadDynamicalDecoupling

import mthree
try:
    from qiskit.result import LocalReadoutMitigator
except ImportError:
    from qiskit_experiments.data_processing import LocalReadoutMitigator

from diting_q import dd, rem
from diting_q.dd.dd import _dd_durations
from diting_q.metrics import hellinger_fidelity


def keyed(distribution, n):
    return {format(k, f'0{n}b') if isinstance(k, (int, np.integer)) else k.zfill(n): float(v)
            for k, v in distribution.items()}


def error(a, b):
    return max(abs(a.get(k, 0)-b.get(k, 0)) for k in a.keys() | b.keys())


def readout_comparison():
    rng = np.random.default_rng(20261126)
    m3_rows, tensor_rows = [], []
    for n in (1, 2, 3, 5, 7):
        matrices = [np.array([[1-a, b], [a, 1-b]])
                    for a, b in rng.uniform(.01, .22, size=(n, 2))]
        response = np.ones((1, 1))
        for matrix in reversed(matrices):
            response = np.kron(response, matrix)
        physical = list(range(2*n, 0, -2))
        native_m3 = rem.MThreeMitigation()
        native_m3.calibrate(physical, assignment_matrices=matrices)
        upstream = mthree.M3Mitigation(None)
        upstream.single_qubit_cals = dict(zip(physical, matrices))
        native_tensor = rem.TensoredMitigation()
        native_tensor.calibrate(physical, assignment_matrices=matrices)
        # The old wrapper also remapped physical layout to these logical axes.
        old_tensor = LocalReadoutMitigator(matrices, qubits=list(range(n)))
        for scenario in ('dense', 'sparse_ideal', 'peaked_raw', 'sparse_observed'):
            truth = rng.dirichlet(np.ones(1 << n))
            if scenario == 'sparse_ideal':
                truth = np.zeros(1 << n)
                truth[0], truth[-1] = .7, .3
            if scenario == 'peaked_raw':
                vector = np.zeros(1 << n, dtype=int)
                vector[0] = 4096  # Keep zero keys to exercise negative quasi projection.
            else:
                vector = rng.multinomial(4096, response @ truth)
            counts = {format(i, f'0{n}b'): int(v) for i, v in enumerate(vector)
                      if v or scenario == 'peaked_raw'}
            if scenario == 'sparse_observed':
                support = rng.choice(list(counts), size=min(9, len(counts)), replace=False)
                counts = {key: counts[key] for key in support}
            for distance in (None, -1, 1, 0):
                current = native_m3.mitigate(counts, distance=distance, include_quasi=True)
                old_quasi = upstream.apply_correction(counts, physical, distance=distance)
                old_p = keyed(old_quasi.nearest_probability_distribution(), n)
                old_q = keyed(old_quasi, n)
                new_p, new_q = current.mitigated_probabilities, current.metadata['quasi_distribution']
                row = {'n': n, 'scenario': scenario, 'distance': distance,
                       'support': len(counts), 'quasi_max_abs': error(old_q, new_q),
                       'prob_max_abs': error(old_p, new_p)}
                if scenario in ('dense', 'sparse_ideal'):
                    ideal = {format(i, f'0{n}b'): float(v) for i, v in enumerate(truth)}
                    row.update(raw_fidelity=hellinger_fidelity(counts, ideal),
                               upstream_fidelity=hellinger_fidelity(old_p, ideal),
                               native_fidelity=hellinger_fidelity(new_p, ideal))
                m3_rows.append(row)
            current = native_tensor.mitigate(counts, include_quasi=True)
            old_quasi = old_tensor.quasi_probabilities(counts, qubits=list(range(n)))
            old_p = keyed(old_quasi.nearest_probability_distribution(), n)
            tensor_rows.append({'n': n, 'scenario': scenario,
                'quasi_max_abs': error(keyed(old_quasi, n), current.metadata['quasi_distribution']),
                'prob_max_abs': error(old_p, current.mitigated_probabilities)})
    return m3_rows, tensor_rows


def classical_mapping_comparison():
    matrices = [np.array([[.9, .15], [.1, .85]]), np.array([[.94, .07], [.06, .93]])]
    ideal = np.array([.1, .2, .3, .4])
    noisy = np.kron(matrices[1], matrices[0]) @ ideal
    counts = {format(((i & 1) << 2) | 2 | ((i >> 1) & 1), '03b'): float(v)
              for i, v in enumerate(noisy)}
    old = LocalReadoutMitigator(matrices, qubits=[0, 1])
    native = rem.TensoredMitigation()
    native.calibrate([5, 2], assignment_matrices=matrices)
    old_p = keyed(old.quasi_probabilities(counts, qubits=[0, 1], clbits=[2, 0])
                      .nearest_probability_distribution(), 2)
    new_p = native.mitigate(counts, clbits=[2, 0]).mitigated_probabilities
    expected = {format(i, '02b'): float(v) for i, v in enumerate(ideal)}
    return {'clbits': [2, 0], 'expected': expected, 'upstream': old_p, 'native': new_p,
            'upstream_error': error(old_p, expected), 'native_error': error(new_p, expected)}


def dd_comparison():
    rows = []
    for x_dt, alignment, reset in ((20, 1, False), (21, 1, False), (21, 4, False),
                                    (20, 1, True)):
        target = Target(num_qubits=2, dt=1e-9, pulse_alignment=alignment)
        for gate, duration in ((XGate(), x_dt), (RXGate(Parameter('a')), 20),
                               (RYGate(Parameter('b')), 20), (Reset(), 20)):
            target.add_instruction(gate, {(q,): InstructionProperties(duration=duration*1e-9)
                                         for q in range(2)})
        circuit = QuantumCircuit(2)
        circuit.x(0)
        circuit.reset(1) if reset else circuit.x(1)
        circuit.barrier()
        for _ in range(14):
            circuit.x(0)
        circuit.barrier()
        sequence = dd.xy4_sequence()
        durations, _ = _dd_durations(target, target.durations(), sequence, qubits=[1])
        # Match the old wrapper: pulse_alignment was not forwarded (default 1).
        old = PassManager([ALAPScheduleAnalysis(target=target),
                           PadDynamicalDecoupling(durations, dd.xy4_sequence(), qubits=[1])]).run(circuit)
        current, details = dd.pad_dynamical_decoupling(circuit, target=target, qubits=[1], return_details=True)

        def describe(output):
            clock = [0, 0]
            pulses = []
            channel = QuantumCircuit(2)
            channel.global_phase = output.global_phase
            for item in output.data:
                gate = item.operation
                if gate.name == 'barrier':
                    continue
                q = output.find_bit(item.qubits[0]).index
                if gate.name == 'delay':
                    clock[q] += int(gate.duration)
                else:
                    if gate.name in ('rx', 'ry'):
                        pulses.append(int(clock[q]))
                    channel.append(gate, [q])
                    clock[q] += x_dt if gate.name == 'x' else 20
            return {'duration_per_wire_dt': clock, 'pulse_starts_dt': pulses}, SuperOp(channel).data

        old_t, old_u = describe(old)
        new_t, new_u = describe(current)
        rows.append({'x_duration_dt': x_dt, 'target_alignment': alignment, 'reset_before_barrier': reset,
                     'upstream': old_t, 'native': new_t, 'same_timing': old_t == new_t,
                     'ideal_channel_max_abs': float(np.max(np.abs(old_u-new_u))),
                     'native_inserted_sequences': details['inserted_sequences']})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    m3_rows, tensor_rows = readout_comparison()
    report = {'seed': 20261126, 'python': platform.python_version(),
              'versions': {name: importlib.metadata.version(name)
                           for name in ('DiTing-Q', 'qiskit', 'mthree', 'qiskit-experiments', 'numpy', 'scipy')},
              'M3': m3_rows, 'Tensored': tensor_rows,
              'classical_mapping': classical_mapping_comparison(), 'DD': dd_comparison()}
    summary = {}
    for name in ('M3', 'Tensored'):
        rows = report[name]
        summary[name] = {'cases': len(rows),
            'quasi_max_abs': max(r['quasi_max_abs'] for r in rows),
            'prob_max_abs': max(r['prob_max_abs'] for r in rows)}
    summary['M3']['fidelity_max_abs'] = max(abs(r['upstream_fidelity']-r['native_fidelity'])
                                           for r in m3_rows if 'upstream_fidelity' in r)
    report['summary'] = summary
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(json.dumps(report['classical_mapping'], indent=2))
    print(json.dumps(report['DD'], indent=2))


if __name__ == '__main__':
    main()
