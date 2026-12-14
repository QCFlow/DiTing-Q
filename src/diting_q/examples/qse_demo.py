# SPDX-License-Identifier: GPL-3.0-only
"""QSE exact mixed-state self-check, with an independent filtered-state reference."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Pauli

from diting_q import qse


def main():
    checks, hamiltonian, observable = ['I', 'Z'], {'Z': -1.0}, {'Z': 1.0}
    # Synthetic noisy output, supplied only to this local test executor.
    # The QSE algorithm receives measured probabilities, not rho or an ideal label.
    rho = np.diag([.9, .1]).astype(complex)
    circuits = qse.construct_circuits(QuantumCircuit(1), checks, hamiltonian, observable)

    def executor(readout):
        return DensityMatrix(rho).evolve(
            readout.remove_final_measurements(inplace=False)).probabilities_dict()

    results = [executor(item) for item in circuits]
    details = qse.combine_results(results, checks, hamiltonian, observable, return_details=True)
    filter_matrix = sum(c * Pauli(p).to_matrix() for c, p in zip(details['coefficients'], checks))
    filtered = filter_matrix @ rho @ filter_matrix.conj().T
    reference = (np.trace(Pauli('Z').to_matrix() @ filtered) / np.trace(filtered)).real
    assert abs(details['expectation'] - reference) < 1e-13
    assert abs(reference - 1.0) < 1e-13
    assert abs(qse.execute_with_qse(QuantumCircuit(1), executor, checks, hamiltonian,
                                  observable) - reference) < 1e-13
    print(f"QSE exact matching-subspace check: Z 0.8 -> {reference:.8f}; "
          f"rank {details['retained_rank']}; {len(circuits)} measurement circuit.")
    print('Synthetic bit-flip mixture, known target sector and exact moments; no hardware or general recovery claim.')


if __name__ == '__main__':
    main()
