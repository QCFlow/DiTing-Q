# SPDX-License-Identifier: GPL-3.0-only
"""Exact one-qubit TEM/IC reference; no backend, cloud service or jobs."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix

from diting_q import tem


def main():
    circuit = QuantumCircuit(1)
    circuit.id(0)
    rate = .15
    noise_models = {0: tem.PauliLindbladNoise(('X',), (rate,))}
    probability = (1 - np.exp(-2*rate)) / 2
    rho = DensityMatrix(np.diag([1-probability, probability]))
    bases = ['X', 'Y', 'Z']
    circuits = tem.construct_circuits(circuit, measurement_bases=bases)

    def executor(readout):
        return rho.evolve(readout.remove_final_measurements(inplace=False)).probabilities_dict()

    mitigation_map = tem.build_mitigation_map(circuit, noise_models)
    details = tem.combine_results([executor(item) for item in circuits], bases,
                                   mitigation_map, {'Z': 1.0}, return_details=True)
    assert abs(details['unmitigated_expectation'] - np.exp(-2*rate)) < 1e-13
    assert abs(details['expectation'] - 1.0) < 1e-13
    assert abs(tem.execute_with_tem(circuit, executor, noise_models, {'Z': 1.0},
                                   measurement_bases=bases) - 1.0) < 1e-13
    print(f"TEM exact matching-model IC check: Z {details['unmitigated_expectation']:.8f} "
          f"-> {details['expectation']:.8f}; {len(circuits)} settings.")
    print('Independent implementation; synthetic bit-flip noise and exact IC probabilities, '
          'not a finite-shot or hardware claim.')


if __name__ == '__main__':
    main()
