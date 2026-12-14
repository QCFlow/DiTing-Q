# SPDX-License-Identifier: GPL-3.0-only
"""Exact offline CTMP self-check: python -m diting_q.examples.ctmp_demo.

Synthetic readout data, not a hardware performance benchmark. No Aer, provider
SDK, external jobs, credentials or ideal target values are passed to fitting.
"""
import numpy as np
from scipy.linalg import expm
from diting_q.rem import (generate_ctmp_calibration_circuits,
                            ctmp_from_calibration, ctmp_mitigate)


def main():
    _, labels = generate_ctmp_calibration_circuits(2)
    generator = np.zeros((4, 4))
    for source in range(4):
        for mask, rate in [(1, .08), (2, .12), (3, .04)]:
            generator[source ^ mask, source] += rate
            generator[source, source] -= rate
    assignment = expm(generator)
    calibration = [{format(i, '02b'): assignment[i, label] * 10000
                    for i in range(4)} for label in labels]
    model = ctmp_from_calibration([0, 1], calibration, labels, 2)
    # The reference is only used to generate this self-check and score its output.
    reference = np.array([.08, .19, .31, .42])
    counts = dict(zip(['00', '01', '10', '11'], assignment @ reference))
    probabilities, details = ctmp_mitigate(counts, model, return_details=True)
    error = np.max(np.abs(np.array(list(probabilities.values())) - reference))
    assert error < 1e-10
    print(f'CTMP offline self-check passed; max absolute error={error:.3g}')
    print(f'Output: {probabilities}; mode={details["output_mode"]}')


if __name__ == '__main__':
    main()
