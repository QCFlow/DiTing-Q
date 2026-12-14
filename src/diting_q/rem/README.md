# diting_q.rem — Readout Error Mitigation (REM)

English | [简体中文](README.zh-CN.md)

Readout error mitigation corrects measurement-device errors: a noisy measurement
misreports the true state `|b>` as some other bitstring. REM pulls the noisy
counts back via the inverse confusion matrix, `p_true ≈ A^{-1} p_observed`
(columns = prepared/true, rows = observed). The executor contract throughout
this subpackage is `circuit -> counts`. The shared workflow accepts counts for
all techniques; native ZNE/PEC/CDR APIs use `circuit -> float`; see the native and ZNE composition seam below.

## File organization

Files follow one naming convention: **`*_mitigation.py` is the class-based
interface of a technique** (subclass of `BaseMitigationMethod`), everything
else is pure/offline logic or shared infrastructure.

### Native matrix pipeline (function-based, Mitiq-style)

| File | Role |
|---|---|
| [rem.py](rem.py) | High-level native API: `execute_with_rem`, `expectation_from_counts`, and `mitigate_executor` — the unified composition seam into ZNE (native `inverse_confusion_matrix=` path and `method=` path for the method library). |
| [inverse_confusion_matrix.py](inverse_confusion_matrix.py) | Math layer (pure numpy/scipy, no Qiskit): inverse confusion matrix generation, simplex projection, `mitigate_measurements` / `mitigate_probabilities` (both support `return_details=True`, mirroring IBU's `combine_results`). |
| [calibration.py](calibration.py) | Local calibration: all-0/all-1 or balanced Hadamard calibration circuits, per-qubit flip-rate estimation, Kronecker-product inverse matrix. |

### Iterative Bayesian unfolding (function-based, offline-first)

| File | Role |
|---|---|
| [ibu.py](ibu.py) | IBU algorithm (EM on a sparse observed-support response, Phys. Rev. Research 6, 013187): `construct_circuits`, `estimate_calibration`, `build_response`, `combine_results`, `execute_with_ibu`. No backend execution. |

### Class-based methods (`BaseMitigationMethod` contract)

All seven classes share `Method().calibrate(qubits, **calibration_data) -> CalibrationResult`
and `mitigate(counts) -> MitigationResult`. Core calibration fits supplied counts
or matrices only. Acquisition is an explicit choice in `diting_q.interfaces.rem`:

| File | Class | Notes |
|---|---|---|
| [base_mitigation.py](base_mitigation.py) | `BaseMitigationMethod`, `MitigationResult`, `CalibrationResult` | Shared ABC and result dataclasses (metadata channel). |
| [complete_matrix_mitigation.py](complete_matrix_mitigation.py) | `CompleteMatrixMitigation` | Full 2ⁿ×2ⁿ matrix from all basis-state calibration circuits. |
| [mthree_mitigation.py](mthree_mitigation.py) | `MThreeMitigation` | Local bounded-block, matrix-free GMRES solver; no external M3 package. |
| [bayesian_mitigation.py](bayesian_mitigation.py) | `BayesianMitigation` | MAP / MCMC inference with `random_state` support. |
| [ctmp_mitigation.py](ctmp_mitigation.py) | `CTMPMitigation` | Continuous-time Markov process; also `covering_states`, `conditioned_assignment`. |
| [tensored_mitigation.py](tensored_mitigation.py) | `TensoredMitigation` | Local tensor-axis inverse and probability projection. Old class/factory names remain local compatibility aliases. |
| [inverse_confusion_matrix_mitigation.py](inverse_confusion_matrix_mitigation.py) | `InverseConfusionMatrixMitigation` | Thin class wrapper over the native pipeline above. |
| [ibu_mitigation.py](ibu_mitigation.py) | `IBUMitigation` | Thin class wrapper over `ibu.py` (algorithm lives there; nothing duplicated). |

The five migrated classes carry their algorithm inside the class file itself;
the two wrappers exist because their logic modules predate the class contract
and are kept backend-free by design.

### Offline function layer and shared utilities

| File | Role |
|---|---|
| [offline.py](offline.py) | Offline function layer (ADDING_A_TECHNIQUE.md): `generate_*_calibration_circuits` → (run your own executor) → `*_from_calibration` → `*_mitigate` → `execute_with_*` thin wrappers for complete_matrix / mthree / bayesian / tensored / ctmp / ibu. The private `_EXECUTE_WITH` table powers `mitigate_executor(method=...)`. |
| [readout_utils.py](readout_utils.py) | Shared conventions: canonical counts, probability vectors, assignment-matrix validation and pure-data response fitting. |
| [synthetic_calibration.py](synthetic_calibration.py) | Synthetic calibration helpers: per-qubit assignment-matrix validation and Kronecker tensor products. |

## Unified entry points

Everything is importable from `diting_q.rem`:

```python
# 1. Native matrix method (returns an expectation value)
value = execute_with_rem(circuit, counts_executor, inverse_confusion_matrix=A, pauli="ZZ")

# 2. Method library, offline one-liners (return normalized probability distributions)
dist = execute_with_mthree(circuit, counts_executor)     # or complete_matrix / bayesian
dist = execute_with_tensored(circuit, counts_executor)   # / ctmp / ibu

# 3. Class-based interface (seven classes, one contract)
inst = CompleteMatrixMitigation()
inst.calibrate(qubits=[0, 1], counts_list=cal_counts, labels=prep_labels)
result = inst.mitigate(counts)            # result.mitigated_counts, result.metadata

# 4. Composition with ZNE (float executor in, float out)
float_exec = mitigate_executor(counts_executor, pauli="ZZ", method="mthree")
mitigated = execute_with_zne(circuit, float_exec)
```

Conventions: counts keys are `c[n-1]...c[0]` (rightmost character = classical
bit 0); `pauli` is an `I`/`Z` string aligned to the classical output positions.
`mitigate_measurements` preserves the input mass (float counts);
`mitigate_probabilities` and all method-library outputs are unit-mass
probability distributions. Neither resamples.

For opt-in backend acquisition, use `calibrate_with_backend(model, backend, qubits, ...)`
or `calibrate_with_executor(model, qubits, executor)` from `diting_q.interfaces.rem`.
They reuse core generation/fitting; credentials, layout and job settings remain
caller-owned. Old `Method(backend)` calls raise a migration error.

CTMP follows the upstream public signature:
`ctmp_from_calibration(qubits, counts_list, prepared_states, num_qubits, ...)`;
`generate_ctmp_calibration_circuits` returns integer prepared states. The local
audit's optional quasi-distribution diagnostics and size guard are retained.

See the package docstring of [__init__.py](__init__.py), the
[user guide](../../../USER_GUIDE.md), and the
[REM examples](../../../USER_GUIDE.md#rem).
