# SPDX-License-Identifier: GPL-3.0-only
"""Local synthetic SV self-check; no provider, Aer or hardware required."""
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from diting_q import sv
from diting_q.metrics import hellinger_fidelity


def main():
    preparation = QuantumCircuit(2)
    preparation.x(0)
    measurement = sv.construct_circuits(preparation)[0]
    assert Statevector(measurement.remove_final_measurements(inplace=False)).probabilities_dict() == {'01': 1.0}
    # Synthetic detectable bit flips from the known one-excitation sector.
    raw = {'01': 800, '00': 100, '11': 100}
    result = sv.combine_results([raw], hamming_weight=1, return_details=True)
    assert result['probabilities'] == {'01': 1.0}
    assert abs(result['acceptance_rate'] - .8) < 1e-14
    assert hellinger_fidelity({'01': 1}, result['probabilities']) > hellinger_fidelity({'01': 1}, raw)
    print('SV synthetic check: fidelity 0.8 -> 1.0; acceptance 0.8 (not hardware data).')


if __name__ == '__main__':
    main()
