# SPDX-License-Identifier: GPL-3.0-only
"""Seeded local PEA self-check under a known one-qubit Pauli noise model."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Statevector

from diting_q import pea


def main():
    circuit = QuantumCircuit(1)
    circuit.x(0)
    model = pea.PauliLindbladNoise(('X',), (.1,))
    scales = [1, 2, 3]
    samples = 2048
    circuits = pea.construct_circuits(circuit, {0: model}, scale_factors=scales,
                                      num_samples=samples, random_state=3407)
    # An exact native X-error channel after the original X gate; inserted
    # random X gates are ideal. There is no hardware data or shot sampling.
    def executor(item):
        return float(np.exp(-.2) * Statevector(item).expectation_value(Pauli('Z')).real)
    result = pea.combine_results(scales, [executor(c) for c in circuits],
                                 num_samples=samples, return_details=True)
    raw = -np.exp(-.2)
    assert abs(result['expectation'] + 1) < abs(raw + 1)
    print(f"PEA seeded matching-model check: raw={raw:.6f}, estimate={result['expectation']:.6f}, ideal=-1.")
    print(f'{len(circuits)} local circuit variants; supplied model, ideal insertions; no noise-learning claim.')


if __name__ == '__main__':
    main()
