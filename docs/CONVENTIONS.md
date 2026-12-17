# Data and interface conventions

English | [简体中文](CONVENTIONS.zh-CN.md)

Use the [workflow contract](WORKFLOW.md) across techniques. Display-label order
is separate from execution order. Record preprocessing, experiment design,
acquisition and estimation separately. Recheck noise models and calibration
data whenever preprocessing changes the circuit or its timing.

## Names and responsibilities

| Label | Meaning | Native offline result | Main conditions |
|---|---|---|---|
| raw | Unmitigated baseline | Declare counts, probabilities or expectation | Same execution configuration and comparable acquisition period |
| REM | Readout error mitigation | Probabilities or unprojected linear expectation; `mitigate_measurements` preserves mass | Calibration matches bit order, layout and period |
| ZNE | Zero-noise extrapolation | Unclipped expectation | At least two distinct finite scales ≥1 |
| PT | Pauli twirling | Circuit variants and mean expectation | Native CX/CZ; retain random frames through compilation |
| DD | Dynamical decoupling | Scheduled circuit | Actual durations, idle windows and executable pulses |
| PEC | Calibrated-channel cancellation | Signed, unclipped expectation | Executable representations cover actual channels; adequate budget |
| PEC-model | Depolarizing approximation to PEC | Signed expectation with model bias | State parameter source and approximation |
| CDR | Clifford data regression; vnCDR at multiple scales | Unclipped expectation | Independent training labels and sufficiently varied full-rank design |
| ML | Per-output-state regression in `diting_q.ml` | Nonnegative unit-mass probabilities | Actual circuit, matching feature schema, independent train/validation/test groups |
| SV | Diagonal postselection or commuting-Pauli syndrome verification | Conditional data probabilities or Pauli expectation | Known ideal sector; report acceptance; zero acceptance is an error |
| VD | Two-copy virtual distillation | Local Z dictionary or specified Pauli expectation | Independent identical copies; accurate joint measurements; ratio bias and small-purity risk |
| PEA | Given nonnegative Pauli-Lindblad amplification plus ZNE | Extrapolated expectation | Model matches actual gate noise; account for inserted-gate error |
| QSE | Single-state Pauli subspace energy filtering | Expectation, optional matrices, coefficients, rank/condition/gap | Appropriate Hamiltonian and subspace; stable positive metric support |
| TEM | Given-model MPO inverse with IC readout | Expectation, optional raw estimate and compression diagnostics | Matched model, instruction indices, IC design, MPO precision and measurement budget |

`CORE`, `ALL-7` and `ALL-minus-*` are historical experiment aliases.
`techniques.technique_label` expands their actual members and retains PEC-model.
Display ordering does not imply commutation or execution order. Preset members
must be specified in the experiment manifest. PEA already performs extrapolation.
SV reports sector acceptance; VD normalizes by purity. QSE uses a separate
normalization factor and rank/PSD tolerances for numerical stability.
TEM weights IC settings equally even when shot counts differ. Check discarded
norms and inverse gain to assess compression error and noise amplification.

CDR and ML are supervised methods; ML names this package's distribution regressor,
not all learning-based mitigation. Neither may train on a test target's ideal
answer. CDR rejects a target-identical training circuit and requires independent
training data even for Clifford targets. Audit ideal-equivalent leakage separately.

## Counts, bit order and matrices

All kernels live in this repository. M3 uses local-response subspace solves,
Tensored uses tensor-axis inverses and probability projection, and DD uses
local pulse placement. Public normalization is in `diting_q.distributions`.

- Keys display `c[n-1]...c[0]`; the rightmost bit is classical bit 0 and vector
  indices are `int(key, 2)`. Quantum interpretation depends on measurement mapping.
  With q0→c1, q1→c0, `"10"` means q0=1, q1=0.
- Accept binary strings, integer keys, hex and `0b` forms; remove register spaces
  and underscores, zero-pad to explicit width, and sum aliases. Integer/hex-only
  keys need explicit width. Reject over-width keys; never truncate low bits.
- Counts are finite nonnegative real mass, not necessarily integers. Preserve
  fractional counts. Reject empty, zero-total, negative, NaN or infinite data.
  Probability mass does not reveal acquisition shots.
- Probabilities are nonnegative and sum to 1; absent states have zero mass.
  `normalize_distribution` validates and normalizes without clipping, bit reversal
  or resampling.
- Quasi-probabilities and ZNE/PEC/CDR estimates may be negative or outside the
  physical interval. They are not probabilities. Declare any constraint before
  using `rem.closest_positive_distribution` for L2 simplex projection. Projection
  changes the estimator and generally introduces bias.
- Reject nonfinite expectations, but do not silently clip finite estimates.
  A single expectation cannot determine full-circuit Hellinger fidelity.
- Prefer `rem.mitigate_probabilities`. The historical class field
  `MitigationResult.mitigated_counts` denotes probabilities; its explicit alias is
  `mitigated_probabilities`. A skipped ill-conditioned correction still returns
  normalized probabilities and keeps original `raw_counts` separately.
- Assignment matrices use `A[i,j]=P(observed i | prepared j)`, normalized columns,
  with `p_observed=A@p_true`. Full calibration columns follow integer preparation
  labels; labels may be reordered but must be complete and unique.
- `generate_tensored_inverse_confusion_matrix` takes subsystems from highest to
  lowest classical index: `[A_c1,A_c0]` means `kron(A_c1,A_c0)`. Aer ReadoutError
  uses prepared rows and observed columns, so transpose assignment matrices there.
- Historical `rem.calibration.prep_states` and `balanced_calibration_states`
  use qubit-index pattern order (character i is qi), not counts-key order.
  Full-matrix/M3 preparation labels use classical display order. Convert with
  `state[::-1]` at that boundary; the M3 offline adapter does so explicitly.
- `rem.expectation_from_counts` aligns I/Z labels with classical positions.
  Reorder quantum observables explicitly when readout mapping is not identity.
- Workflow Pauli labels use q[n-1]...q[0]. X readout uses H; Y uses S† then H.
  SV ancillas occupy q[n:n+k]; VD copies occupy q[0:n], q[n:2n], and general
  Pauli VD's ancilla is q[2n]. Supply complete generated readout records.

## Metrics

Use `diting_q.metrics`; `diting_q.ml.hellinger_distance` exports the same function.
Normalize each valid input separately and compare on the union of supports.

\[
F_H(p,q)=(\sum_i\sqrt{p_iq_i})^2,\quad
H(p,q)=\sqrt{\tfrac12\sum_i(\sqrt{p_i}-\sqrt{q_i})^2}.
\]

Both lie in [0,1]; larger F_H and smaller H are better. F_H=(1-H²)²,
not 1-H or 1-H². Measurement-distribution fidelity is not full quantum-state
fidelity. Report `gain_pp=100*(F_mitigated-F_raw)` in percentage points:
0.80→0.90 is +10 points. ML's `hld_noisy/hld_mitigated` remain distances;
`hellinger_fidelity_noisy/hellinger_fidelity_mitigated/gain_pp` are fidelity fields.

Compute fidelity separately per repeat, then average; distinguish SD, SE and CI.
Shot repetitions at fixed model and random variants only quantify conditional
sampling fluctuation, not training or calibration drift. Summarize per circuit
before averaging equally across circuits. Never convert a mean distance into
a mean fidelity. `ml.select_model` maximizes validation mean circuit fidelity by
default; `selection_metric="hellinger_distance"` selects the old distance objective
explicitly. Do not use test data for selection or automatically refit old models.

## Noise parameters and ML schemas

Keep an undefined platform fidelity as its reported quantity; do not silently
interpret `1-fidelity` as a physical error probability. Qiskit Target gate error
is a reported average infidelity feature, not a PEC parameter. Save source,
units, physical gate direction and snapshot time.

For global depolarization only, d=2**n:

| Parameter | Definition | Conversion |
|---|---|---|
| lambda | Aer D(rho)=(1-lambda)rho+lambda I/d | p=(d²-1)lambda/d² |
| p / PEC noise_level | Total nonidentity Pauli probability | lambda=d²p/(d²-1) |
| r | Average gate infidelity 1-F_avg | p=r(d+1)/d |

Use `pec.depolarizing_probability_from_aer`,
`pec.depolarizing_probability_from_infidelity` and
`pec.aer_parameter_from_depolarizing_probability`; these do not calibrate noise.
In a local two-qubit model, noise_level is the per-qubit p. Stay on the
nonsingular branch: p<3/4 for single/local depolarization, p<15/16 for global
two-qubit depolarization. See [Aer channel definition](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.depolarizing_error.html).

Legacy 18/22-dimensional missing-error features contribute zero by their schema;
this does not confirm absence of noise. Run `calibration_coverage` and retain
missing/omitted channels. CZ-aware mode rejects missing calibration for used CZs.
Do not silently change feature columns, order or constraints. Python and CLI
default to `qemos18`; select `mitigation2666` or `qemos_cz_v1` explicitly.
Loaded models use their saved feature schema.

MQ02's `logicalqubit_native_v1` records physical-layout XEB/CZ fidelity, readout,
T1/T2 and CZ counts. These are platform covariates, not converted physical error
probabilities. Missing used-qubit/edge data is an error. Persist names/order;
this is not an old QEMOS model. Preserve snapshot T1/T2 units and align units
explicitly across platforms. `cz_present=0` distinguishes no CZ from missing data.

## Costs, randomness and reproducibility

Count actual target, calibration, training and confirmation shots separately.
Fixed total target shots differs from fixed shots per variant and neither by
itself equalizes all costs. State amortization denominators. Deduplicate actual
jobs globally rather than repeatedly adding a shared calibration per result.

PEC's automatic count `ceil((gamma/precision)**2)` is a bounded-scalar sampling
estimate. If it exceeds the budget, adjust the precision target or increase the
budget. Evaluate distribution fidelity separately. `pec_error=std(ddof=1)/sqrt(N)` requires
at least two independent executions; it is None for insufficient samples or
correlated reused executions with `force_run_all=False`.

Random APIs accept None, int or `numpy.random.Generator` through `_rng.as_rng`.
ZNE `seed` is a legacy alias, mutually exclusive with random_state. ZNE and CDR
builtin folds share the same Generator flow and scale-major order. Custom
scalers own their randomness. Built-in ZNE records requested scales and realized
folding weight ratios. `execute_with_zne` and `workflow.prepare` fit with the mean
ratio in each scale group and reject collapsed groups before execution. In custom
offline workflows, pass `zne.fold_weight_scales(circuits, num_to_average=...)` to
`zne.combine_results`. The default request is 1, 3, 5 to avoid rounding collisions
on short circuits. The ratios describe the pre-compilation folding design.
The hardware adapter must verify that compiler optimizations preserve the folds.
Equal seeds across versions need not give identical
circuits: save circuits, seeds, version, compilation, layout, calibration snapshot
and raw records. Split training/validation/test by complete circuit and source
lineage, keeping compiled and derived variants in one partition. Audit structural
duplicates and ideal-equivalent or common-parent leakage.
