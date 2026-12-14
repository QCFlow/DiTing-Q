# SPDX-License-Identifier: GPL-3.0-only
"""CZ-aware covariates from LogicalQubit snapshots, without fidelity-to-error conversion."""
from __future__ import annotations

import numpy as np
from diting_q.distributions import normalize_distribution

GATES = ('rz', 'sx', 'sxdg', 'x', 'cz')
RAW_FIELDS = ('xeb_mean', 'xeb_min', 'cz_present', 'cz_mean', 'cz_min',
              'readout_f0_mean', 'readout_f0_min', 'readout_f1_mean', 'readout_f1_min',
              't1_mean', 't2_mean')
FEATURE_NAMES = (*(f'gate_count_{gate}' for gate in GATES),
                 *(f'rotation_bin_{i}' for i in range(8)),
                 'circuit_depth', 'circuit_qubits', *RAW_FIELDS,
                 'noisy_probability', 'state_decimal', 'num_bits')


def encode(circuit, counts, profile, *, include_all_states=True):
    from .circuits import validate_circuit
    validate_circuit(circuit)
    data = profile.provider_data
    if not isinstance(data, dict) or data.get('provider') != 'logicalqubit':
        raise ValueError('logicalqubit_native_v1 requires a LogicalQubit snapshot and explicit physical_layout.')
    layout = data['physical_layout']
    if len(layout) != circuit.num_qubits or len(set(layout)) != len(layout):
        raise ValueError('physical_layout must map every compact circuit qubit once.')
    props = data['snapshot']['properties']
    qubits = {int(q['id']): q for q in props['qubit_metrics']}
    couplers = {tuple(sorted(q['qubits'])): q for q in props['coupler_metrics']}
    active, cz = set(), []
    for ins in circuit.data:
        args = [layout[circuit.find_bit(q).index] for q in ins.qubits]
        if ins.operation.name != 'barrier':
            active.update(args)
        if ins.operation.name == 'cz':
            metric = couplers[tuple(sorted(args))]
            fidelity = float(metric['cz_fidelity'])
            if not np.isfinite(fidelity) or not 0 <= fidelity <= 1:
                raise ValueError('Invalid raw provider CZ fidelity.')
            cz.append(fidelity)
    metrics = [qubits[q] for q in sorted(active)]
    def values(name):
        output = np.asarray([float(q[name]) for q in metrics])
        if not len(output) or not np.all(np.isfinite(output)):
            raise ValueError(f'Missing/invalid raw provider covariate {name}.')
        return output
    xeb, f0, f1, t1, t2 = [values(n) for n in ('xeb_fidelity', 'measure_f0', 'measure_f1', 't1', 't2')]
    if any(np.any((x < 0) | (x > 1)) for x in (xeb, f0, f1)) or np.any(t1 <= 0) or np.any(t2 <= 0):
        raise ValueError('Invalid raw provider fidelity or coherence time.')
    raw = [xeb.mean(), xeb.min(), float(bool(cz)), np.mean(cz) if cz else 0., min(cz) if cz else 0.,
           f0.mean(), f0.min(), f1.mean(), f1.min(), t1.mean(), t2.mean()]
    ops = circuit.count_ops()
    angles = [float(ins.operation.params[0]) for ins in circuit.data if ins.operation.name == 'rz']
    common = [*(float(ops.get(g, 0))*.01 for g in GATES),
              *(np.histogram(angles, bins=np.linspace(-2*np.pi, 2*np.pi, 9))[0]*.01),
              float(circuit.depth())*.01, circuit.num_qubits*.01, *raw]
    width = circuit.num_clbits
    probabilities = normalize_distribution(counts, num_bits=width)
    states = ([format(i, f'0{width}b') for i in range(2**width)] if include_all_states
              else sorted(probabilities, key=lambda s: int(s, 2)))
    matrix = np.asarray([[*common, probabilities.get(s, 0.), int(s, 2)*.01, width*.01] for s in states], dtype=float)
    if matrix.shape[1] != len(FEATURE_NAMES) or not np.all(np.isfinite(matrix)):
        raise ValueError('Invalid LogicalQubit feature matrix.')
    return matrix, states
