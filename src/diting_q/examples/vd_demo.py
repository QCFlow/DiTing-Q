# SPDX-License-Identifier: GPL-3.0-only
"""Exact two-copy density-matrix VD self-check; no backend or jobs."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix

from diting_q import vd


def main():
    rho = np.diag([.9, .1]).astype(complex)
    measurement = vd.construct_circuits(QuantumCircuit(1))[0]
    probabilities = DensityMatrix(np.kron(rho, rho)).evolve(
        measurement.remove_final_measurements(inplace=False)).probabilities_dict()
    result = vd.combine_results([probabilities], num_qubits=1, return_details=True)
    expected = (.9**2 - .1**2) / (.9**2 + .1**2)
    assert abs(result['expectations']['Z0'] - expected) < 1e-14
    assert abs(result['denominator'] - .82) < 1e-14
    print(f"VD exact matching-model check: Z0 0.8 -> {expected:.8f}; purity 0.82.")
    print('Synthetic independent copies and ideal diagonalizer; not a finite-shot or hardware claim.')


if __name__ == '__main__':
    main()
