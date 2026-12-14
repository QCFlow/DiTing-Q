# SPDX-License-Identifier: GPL-3.0-only
"""Base installation supports offline APIs and CLI help without optional extras."""
import subprocess
import sys


def test_offline_apis_without_optional_dependencies():
    script = r'''
import importlib.abc
import runpy
import sys

optional = {"sklearn", "qiskit_aer", "qiskit_ibm_runtime", "qiskit_experiments", "mthree", "mitiq", "cirq"}

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split(".")[0] in optional
                or fullname == "diting_q.interfaces"
                or fullname.startswith("diting_q.interfaces.")):
            raise ModuleNotFoundError("simulated missing optional dependency", name=fullname)

sys.meta_path.insert(0, BlockOptional())
import diting_q
from qiskit import QuantumCircuit
from diting_q.experiment.local import _noise_backend

circuit = QuantumCircuit(2)
circuit.h(0)
circuit.cx(0, 1)
assert len(diting_q.zne.construct_circuits(circuit, [1, 2, 3], random_state=7)) == 3
assert abs(diting_q.zne.combine_results([1, 2, 3], [.90, .81, .73]) - 1.) < 1e-12
assert diting_q.loads_qasm(diting_q.dumps_qasm(circuit)) == circuit
from diting_q.rem import ctmp_from_calibration, ctmp_mitigate
model = ctmp_from_calibration([0], [{'0': 90, '1': 10}, {'0': 5, '1': 95}], [0, 1], 1)
probs = ctmp_mitigate({'0': 47.5, '1': 52.5}, model)
assert abs(probs['0'] - .5) < 1e-12
assert diting_q.sv.combine_results([{'01': .8, '00': .2}], hamming_weight=1) == {'01': 1.0}
assert diting_q.vd.combine_results([{'00': 1}], num_qubits=1) == {'Z0': 1.0}
assert len(diting_q.vd.construct_circuits(circuit)) == 1
assert diting_q.qse.combine_results({'Z': .8}, ['I', 'Z'], {'Z': -1}, {'Z': 1}) > .999999
assert len(diting_q.qse.construct_circuits(circuit, ['II', 'ZZ'], {'ZZ': -1})) == 1
tem_map = diting_q.tem.build_mitigation_map(circuit, {})
assert len(diting_q.tem.construct_circuits(circuit, num_samples=3, random_state=7)) == 3
assert abs(diting_q.tem.combine_results([{'00': 1}] * 9,
           ['XX', 'XY', 'XZ', 'YX', 'YY', 'YZ', 'ZX', 'ZY', 'ZZ'], tem_map, {'ZZ': 1}) - 1) < 1e-12
noise = diting_q.pea.PauliLindbladNoise(('X',), (.1,))
assert len(diting_q.pea.construct_circuits(circuit, {0: noise},
           scale_factors=[1, 2], num_samples=2, random_state=7)) == 4
assert not optional.intersection(sys.modules)
assert "diting_q.interfaces" not in sys.modules
try:
    _noise_backend("good")
except ImportError as error:
    assert "DiTing-Q[simulation]" in str(error)
else:
    raise AssertionError("Simulation must explain its missing optional dependency")
for module in ("diting_q.ml.__main__", "diting_q.experiment.__main__"):
    sys.argv = [module, "--help"]
    try:
        runpy.run_module(module, run_name="__main__")
    except SystemExit as result:
        assert result.code == 0
    else:
        raise AssertionError("--help must exit before executing any work")
'''
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
