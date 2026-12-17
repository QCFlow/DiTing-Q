# Workflow and execution stages

English | [简体中文](WORKFLOW.zh-CN.md)

`diting_q.workflow.prepare` builds a measured-counts plan for all 13 technique
labels. The plan owns circuit snapshots, job IDs, result validation and planned
resource accounting.

```python
from diting_q.workflow import prepare, Technique

plan = prepare(circuit, "ZNE", observable="IZ", shots=1024,
    options={"scale_factors": [1., 3.], "num_to_average": 3, "random_state": 7},
    preprocess=[Technique("PT", {"num_circuits": 4, "random_state": 8})])

# Option A: synchronous acquisition; configure this executor for 1024 shots.
result = plan.run(counts_executor)
print(result.value, result.output_kind, result.resources)

# Option B: submit asynchronously and return records by job ID instead.
records = {job.id: run_on_platform(job.circuit, shots=job.shots) for job in plan.jobs}
result = plan.combine_results(records)
```

Choose one acquisition path. `prepare` builds the plan locally. Supply the fitted
models, calibration data and executor for your platform. `combine_results`
accepts an exact ID-to-counts mapping or a sequence in `plan.jobs` order. Repeated
settings have distinct IDs. Missing and foreign IDs are errors.

Input is a bound, static unitary preparation, optionally with complete terminal
`q[i] -> c[i]` readout. Partial, swapped or mid-circuit input measurements, reset,
dynamic control and unbound parameters are rejected by this shared entry point.
Native modules may support other inputs under their own contracts.

The result is `WorkflowResult(value, output_kind, metadata, resources)`.
`output_kind="expectation"` estimates the specified I/X/Y/Z Pauli string;
the default is Z on qubit 0. All 13 labels support computational-basis distributions.

## Preflight and distribution reconstruction

```python
from diting_q.workflow import preflight

check = preflight(circuit, "ZNE", output_kind="distribution",
                  distribution_max_states=64, shots=1024,
                  options={"scale_factors": [1., 3.], "random_state": 7},
                  access={"execute": True}, budget={"shots": 2048})
if check.can_run:
    result = check.plan.run(counts_executor)
else:
    print(check.reasons, check.resources)
```

`preflight` accepts the same arguments as `prepare`. Omit `access` for local
planning only; explicit capabilities require `execute` and, for DD, `scheduled_execution`.
Omitted budgets are unbounded. Shots, gate_shots and settings add declared
evidence costs; peak_qubits and max_depth take maxima. Reuse the plan to keep
random settings fixed. The platform confirms job acceptance at submission.
Once counts arrive, the estimators check VD purity, SV accepted mass and CDR
design rank. Use independent references to evaluate mitigation accuracy.

Raw/REM/PT/DD/ML/SV provide direct distributions. ZNE, PEC, PEC-model, CDR,
VD, PEA, QSE and TEM require explicit `distribution_max_states` (at most 4096
reconstructed states). Query `technique_contract(name)["distribution_strategy"]`.
All nonidentity I/Z strings are estimated, with identity fixed at one.
Inverse Walsh transformation and a single simplex projection after averaging
give probabilities in q[n-1]…q[0] order. Inspect `metadata["reconstruction"]`
for negative mass and L1 displacement. Projection may bias the result.
Shared shots do not provide independent observations. VD uses one purity
experiment plus one numerator per string; QSE reuses common Pauli settings.
CDR requires `ideal_distributions` aligned with independent training circuits
instead of scalar `ideal_results`. PEC must match at least one gate and reports
`representation_coverage` per branch. TEM random bases can have high variance;
use `pauli_diagonal` when the supplied map permits it.

## Techniques and required artifacts

| Technique | Before acquisition | After acquisition | Required `artifacts` |
|---|---|---|---|
| PT | Ideal-equivalent random frames | Equal branch average | None; options select num_circuits/random_state |
| DD | Schedule final native jobs, fill idle windows | Requested readout | `target` with supported gates and durations |
| REM | Observable-basis readout | Response correction | Calibrated `mitigator` or `assignment_matrices` |
| ZNE | Folded circuits at several scales | Within-scale average, extrapolation | None; options include scales, averaging, extrapolator |
| PEC | Sample executable channel representations | Signed weighted estimate | `representations` |
| PEC-model | Rebuild depolarizing representation for each branch | Signed weighted estimate | `noise_level`; retains the approximation label |
| CDR | Independent training and target experiments | CDR/vnCDR regression | `training_circuits` with matching `ideal_results` (expectation) or `ideal_distributions` (distribution) |
| ML | Experiments matching training context | Final-circuit features, distribution prediction | `model`, `noise_profile` |
| SV | Diagonal or ancilla Pauli checks, observable readout | Sector selection, marginalization, estimation | `selection`, e.g. {"symmetries": ["XX", "ZZ"], "sectors": [1, 1]} |
| VD | Local Z: one 2n-qubit job; general Pauli: two 2n+1-qubit jobs; distribution: 2ⁿ jobs on 2n+1 qubits | Numerator/purity ratio | None; optional `min_denominator` |
| PEA | Gate-indexed model amplification | Scale average and extrapolation | `noise_models` indexed on the actual preparation |
| QSE | Pauli moments for subspace matrices | Metric solver, observable estimate | `check_operators`, `hamiltonian` |
| TEM | IC or target-specific Pauli settings and model inverse | MPO contraction | `noise_models` |

`techniques.technique_contract(name)` describes execution roles. SV, VD, QSE
and TEM can require dedicated measurements; ordinary Z counts cannot replace
those experiments. PEA already extrapolates: do not extrapolate twice simply
because a display label contains ZNE. For TEM, use independent uniform random
settings or explicit balanced XYZ settings. With
`options={"measurement_design": "pauli_diagonal"}`, TEM can instead select
only the settings needed by the observable. It checks an upper bound on
omitted Pauli transfer entries of the supplied MPO before planning acquisition.
Use IC settings if that check fails. To share a set of bases across Pauli
terms, call `tem.pauli_measurement_bases(mapping, observable)` with a mapping
of term labels to coefficients. Fewer settings can increase sampling uncertainty;
validate the supplied noise model separately.

PT returns a copy when the circuit has no CX or CZ gates. DD uses the Target's
pulse support and durations to select idle windows. It lists settings without
pulses in `dd_settings_without_insertions`. Set `require_insertions=True`
in the DD technique options to stop planning if any setting has no insertion.
Check platform logs to confirm pulse execution.

## Measurement layouts

Pauli strings and counts use highest index on the left. Local X measurement
applies H, and local Y applies S† followed by H, before Z readout.

SV uses computational-basis postselection when both symmetries and observable
are I/Z. For X/Y symmetry or observable, it allocates k syndrome ancillas:
data q[0:n], syndrome j at q[n+j], and complete q[i] -> c[i] readout. Each
ancilla measures a controlled Pauli generator. Generators must commute pairwise;
sectors are integer ±1. The reducer selects syndrome bits and marginalizes
ancillas before evaluating data parity. Fixed Hamming weight requires diagonal
readout. A zero accepted mass raises `NoAcceptedResultsError`.

VD's local-Z path uses copies at q[0:n] and q[n:2n] and a joint diagonalizer.
General Pauli VD adds ancilla q[2n] and returns denominator then numerator jobs.
Hadamard tests of controlled SWAP and controlled Pauli estimate Tr(rho²) and
Tr(P rho²). Each record must contain all 2n+1 bits. Copies must be independent
and identically prepared. `min_denominator` rejects unstable purity estimates;
it is a numerical guard. Estimates are not clipped to [-1,1].

See the [user guide](../USER_GUIDE.md#sv) for direct APIs and examples.

## Composition order

```text
preparation → PT branches → refresh branch artifacts → experiment/measurement design
            → optional native compilation → final DD scheduling → external acquisition
            → readout callback → native estimator → equal PT branch average
```

`preprocess` accepts only PT and DD. DD follows final experiment construction
and compilation; requesting DD then PT is an error. To translate native gates:

```python
from qiskit import transpile

def compile_native(job):
    return transpile(job, target=target,
        initial_layout=list(range(job.num_qubits)), optimization_level=0, seed_transpiler=7)

plan = prepare(circuit, "ZNE", observable="IZ",
    options={"scale_factors": [1., 3.], "random_state": 7},
    preprocess=[Technique("PT", {"num_circuits": 3, "random_state": 8}),
                Technique("DD", {"target": target})], compile_circuit=compile_native)
```

The Target must cover the explicit physical width. The compiler must preserve
job width, full one-to-one readout, logical measurement meaning, folds and twirl
frames. The shared layer checks width and terminal readout. For built-in ZNE
folding it also rejects identical compiled instruction sequences at different
scales and records compiled gate counts. Inspect these counts for partial
cancellation and check the actual noise scaling on the device.
Compile X/Y rotations and auxiliary gates before DD using target gate durations.
For main DD, put its Target in `artifacts`; for preprocessing DD, put it in that
`Technique.options`. Both use the same final scheduling path.

## Model and calibration transfer

PT changes instructions and indices; compilation can change gates and layout;
DD changes pulses and idle noise. Ideal equivalence does not justify reusing
old PEC/CDR/ML/PEA/TEM models or training context.

1. PT with these estimators needs `artifact_factory(branch_circuit) -> dict`
   on the actual PT branch. Relocate PEA/TEM instruction indices, cover PEC
   operations, and match CDR training and ML feature/noise context. PEC-model
   can rebuild from an explicitly supplied approximation parameter.
2. Final compilation or DD with a circuit-dependent estimator needs
   `final_artifact_validator(branch, final_measured_circuits, artifacts) -> True`.
   The validator receives the compiled and scheduled jobs. Return `True` when
   the model and training conditions apply to these jobs. On `ArtifactContextError`,
   refresh the model or calibration and rebuild the plan.
3. ML extracts features from the actual final circuit.

```python
def models_for_branch(branch):
    return {"noise_models": fitted_models_for_actual_instruction_indices(branch)}

plan = prepare(circuit, "PEA", observable="IZ",
    options={"scale_factors": [1., 3.], "num_samples": 20, "random_state": 7},
    preprocess=[Technique("PT", {"num_circuits": 3, "random_state": 8})],
    artifact_factory=models_for_branch)
```

Provide the factory and validator. Train on independent reference circuits and
reserve the target's ideal output for evaluation. Fitted models, calibrations and
callbacks must stay frozen between preparation and reduction. Circuit snapshots
and SV/QSE rule containers are copied.

## Readout and resources

`readout(job, counts) -> nonnegative mapping` runs before each native reduction.
It can apply a per-job REM model before SV, for example. Use actual widths and
measurement settings: VD requires 2n or 2n+1 calibration, SV's ancilla path n+k,
and QSE/TEM their own settings. Main REM plus a readout callback is rejected to
avoid accidental double correction. Job snapshots expose shots, branch and setting.

Projecting quasi-probabilities to nonnegative probabilities changes the estimator.
Main REM expectation mode uses unprojected estimates when supported. For M3
this evaluates the Pauli parity on the observed support, without enumerating
all possible bitstrings. Distribution mode retains the model's probability
projection.

For supported methods, `metadata["matched_baseline"]` pairs the estimate with
the counts from the same jobs before the readout callback and native reduction.
For built-in ZNE this is the scale-1 data. Any PT/DD circuit preprocessing is
still part of those jobs; use a separate untreated acquisition to measure its
effect. A same-count comparison does not equalize acquisition costs.

Pauli VD's `plan.run(executor)` checks the purity estimate before acquiring the
numerator. Asynchronous runners should submit the first setting of each branch
and call `plan.check_first_result(job.id, counts)` before submitting the
numerator settings. This avoids spending shots on an unstable ratio.

`resources` reports planned acquisition shots, gate_shots, settings, peak_qubits
and max_depth. `evidence_cost` explicitly declares calibration, training or
model-learning resources once per plan. `metadata["resource_breakdown"]` lists
job resources and declared costs separately. Totals include only reported costs.
Offline replay shows the original acquisition plan. Verify actual shots and
time in platform logs.

## Repeated sampling and examples

```python
jobs = zne.construct_circuits(circuit, [1, 3], num_to_average=4, random_state=7)
value = zne.combine_results([1, 3], values_in_scale_major_order, num_to_average=4)
```

Results are scale-major; average within each scale before extrapolation.
Run `python -m diting_q.examples.workflow_demo` for a local exact-probability
interface check.
