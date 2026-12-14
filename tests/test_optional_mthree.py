# SPDX-License-Identifier: GPL-3.0-only
"""All REM kernels must work with external QEM packages explicitly blocked."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize("stdout_encoding", ["utf-8", "cp1252", "ascii"])
def test_all_rem_without_external_qem_packages(stdout_encoding):
    script = r'''
import importlib.abc
import sys

# -I ignores PYTHONIOENCODING/PYTHONUTF8. Exercise strict legacy console
# encodings in the isolated interpreter, even on a UTF-8 CI runner.
sys.stdout.reconfigure(encoding=sys.argv[1], errors='strict')
sys.stderr.reconfigure(encoding=sys.argv[1], errors='strict')

blocked = {'mthree', 'mitiq', 'cirq', 'qiskit_experiments', 'qermit', 'pytket'}
class BlockQEM(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Forbidden external QEM import: ' + fullname)

sys.meta_path.insert(0, BlockQEM())
import diting_q
from diting_q import rem
observed = {'0': 4500, '1': 5500}
matrices = [[[.9, .15], [.1, .85]]]
for cls in (rem.InverseConfusionMatrixMitigation, rem.MThreeMitigation,
            rem.TensoredMitigation, rem.IBUMitigation):
    model = cls()
    model.calibrate([5], assignment_matrices=matrices)
    result = model.mitigate(observed)
    assert abs(result.mitigated_counts['0'] - .4) < .001, (cls, result)
calibration = [{'0': 9000, '1': 1000}, {'0': 1500, '1': 8500}]
for cls in (rem.CompleteMatrixMitigation, rem.BayesianMitigation):
    model = cls()
    model.calibrate([5], counts_list=calibration, labels=['0', '1'])
    result = model.mitigate(observed)
    assert abs(result.mitigated_counts['0'] - .4) < .001, (cls, result)
    skipped = model.mitigate(observed, max_condition=0)
    assert skipped.metadata['method_used'] == 'skipped'
    assert abs(skipped.mitigated_counts['0'] - .45) < .001
circuits, labels = rem.generate_mthree_calibration_circuits(3)
assert len(circuits) == len(labels) == 4
model = rem.CTMPMitigation()
model.calibrate([5], calibration_counts=dict(zip(['0', '1'], calibration)))
result = model.mitigate(observed)
assert abs(result.mitigated_counts['0'] - .4) < .001, result
assert not blocked.intersection(sys.modules)
'''
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script, stdout_encoding],
                            capture_output=True, encoding="utf-8",
                            errors="backslashreplace", timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
