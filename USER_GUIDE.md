# DiTing-Q user guide

English | [简体中文](使用手册.md)

Version: 0.6.0 · [Repository](https://github.com/QCFlow/DiTing-Q) · GPL-3.0-only

This guide covers installation, platform integration, every mitigation family,
evaluation and extension. The shared entry point is `diting_q.workflow.prepare`.
Detailed native APIs are exported by their corresponding subpackages.

## Contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Quick start](#quickstart)
4. [Platforms and execution](#integration)
5. [Techniques](#techniques): [REM](#rem), [ZNE](#zne), [PEC](#pec), [CDR](#cdr),
   [PT](#pt), [DD](#dd), [ML](#ml), [SV](#sv), [VD](#vd), [PEA](#pea),
   [QSE](#qse), [TEM](#tem)
6. [Metrics](#metrics)
7. [API reference](#api)
8. [Contributing](#contributing)

<a id="overview"></a>

## 1. Overview

DiTing-Q works directly with `qiskit.QuantumCircuit`. It prepares experiments and
reduces acquired data locally; callers own compilation, hardware mapping,
authentication and execution. Core dependencies are NumPy, SciPy and Qiskit.
Mitigation kernels are implemented in this repository without external QEM
packages. Adapted code retains its notices; see [source provenance](THIRD_PARTY_NOTICES.md).

| Family | Purpose | Required information |
|---|---|---|
| REM | Invert or infer a measurement response | Matching calibration counts or matrices |
| ZNE | Estimate zero-noise expectations | Several valid noise scales |
| PEC / PEC-model | Signed sampling of a channel inverse | Calibrated representations or explicit depolarizing approximation |
| CDR / vnCDR | Regress noisy to ideal training expectations | Independent training circuits and ideal labels |
| PT | Randomize native CX/CZ error frames | Preserved Pauli frames |
| DD | Suppress idle noise by pulse sequences | Target, durations and idle windows |
| ML | Predict output probabilities | Fitted model, noise profile and matching features |
| SV | Select a known symmetry sector | Commuting Pauli generators/sectors or fixed Hamming weight |
| VD | Estimate observables of rho²/Tr(rho²) | Two independent identical copies and joint measurement |
| PEA | Amplify modeled gate noise then extrapolate | Nonnegative Pauli-Lindblad gate-noise models |
| QSE | Filter a Pauli subspace with an energy objective | Check operators and Hamiltonian |
| TEM | Invert modeled noise through an MPO estimator | Gate-indexed noise model and informationally complete readout |

There are 13 workflow labels because calibrated PEC and PEC-model are distinct.
PT/DD act before acquisition; other methods can need both experiment design
and estimation. Names in a combined label do not specify execution order.

<a id="installation"></a>

## 2. Installation and environment

Requires Python 3.10+, Qiskit >=1.4,<3, NumPy >=1.24 and SciPy >=1.10.
Create a virtual environment, then install from the checkout:

```bash
git clone https://github.com/QCFlow/DiTing-Q.git
cd DiTing-Q
python -m pip install -e .
python -m pip install -e ".[ml,simulation]"
python -c "import diting_q; print(diting_q.__version__, diting_q.__file__)"
```

The distribution is DiTing-Q and Python import is `diting_q`. Editable installs
use live source under `src/diting_q`. Select extras as needed:

| Extra | Purpose |
|---|---|
| ml | Scikit-learn training and inference |
| simulation | Qiskit Aer |
| ibm | IBM Runtime and fake backend integration |
| qasm3 | OpenQASM 3 import |
| test / dev | Tests / tests plus build and release tools |

Offline use requires no provider account. CLI entry points are `diting-q-ml`
and `diting-q-experiment`; equivalent modules are `python -m diting_q.ml`
and `python -m diting_q.experiment`. Start with `--help`.

<a id="quickstart"></a>

## 3. Quick start: acquire, retain, mitigate

The following local readout example uses an optional Aer simulator. It separates
calibration construction, acquisition and fitting, keeping the raw counts.

```python
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError
from diting_q import rem
from diting_q.workflow import prepare

target = QuantumCircuit(2)
target.h(0)
target.cx(0, 1)

noise = NoiseModel()
# Aer: prepared rows, observed columns.
noise.add_all_qubit_readout_error(ReadoutError([[.95, .05], [.12, .88]]))
backend = AerSimulator(noise_model=noise)
shots = 8192

def counts_executor(circuit):
    native = transpile(circuit, backend, optimization_level=0, seed_transpiler=7)
    return backend.run(native, shots=shots, seed_simulator=7).result().get_counts()

labels = ['00', '01', '10', '11']
calibration_circuits = []
for label in labels:
    circuit = QuantumCircuit(2)
    for q, bit in enumerate(reversed(label)):
        if bit == '1':
            circuit.x(q)
    circuit.measure_all()
    calibration_circuits.append(circuit)

calibration_counts = [counts_executor(c) for c in calibration_circuits]
model = rem.CompleteMatrixMitigation()
model.calibrate([0, 1], counts_list=calibration_counts, labels=labels)
plan = prepare(target, 'REM', artifacts={'mitigator': model},
               output_kind='distribution', shots=shots,
               evidence_cost={'shots': len(labels)*shots, 'settings': len(labels)})
raw = {job.id: counts_executor(job.circuit) for job in plan.jobs}
result = plan.combine_results(raw)
print(result.value, result.resources)
```

Save circuits, preparation labels, raw results, layout, compilation settings,
noise/calibration snapshot, package version and seeds. Do not overwrite raw data
with mitigation output. Ideal target probabilities are evaluation references,
not input to response fitting. Fixed seeds here make local checks reproducible;
they are not independent repeated experiments.

<a id="integration"></a>

## 4. Platforms and the execution workflow

### 4.1 Circuit exchange and QLLVM

```python
from diting_q.io import loads_qasm, dumps_qasm, load_qasm, dump_qasm

source = dumps_qasm(target, version=2)
restored = loads_qasm(source, version=2)
```

Use file-based `load_qasm`/`dump_qasm` for stored circuits. Version 3 import needs
the qasm3 extra. Import QLLVM-compiled OpenQASM before preparing mitigation
experiments. Keep its physical mapping explicit and compile any inserted gates,
folds or measurement circuits in the same hardware context. QCIS/QLisp conversion
and provider-specific bit ordering belong in the caller's adapter.

### 4.2 One shared counts contract

```python
from diting_q.workflow import prepare, Technique

plan = prepare(target, 'ZNE', observable='XX', shots=1024,
    options={'scale_factors': [1., 3.], 'random_state': 7},
    preprocess=[Technique('PT', {'num_circuits': 4, 'random_state': 8})])
# This executor must use job.shots and preserve the complete measurement layout.
records = {job.id: run_on_platform(job.circuit, shots=job.shots) for job in plan.jobs}
result = plan.combine_results(records)
```

`run_on_platform` is supplied by your platform integration. For synchronous
execution with a uniformly configured counts executor, use `plan.run(executor)`.
All 13 labels use this same interface, with method-specific options and artifacts.
For reproducible asynchronous execution prefer result IDs over ordered lists.

The output envelope contains `value`, `output_kind`, `metadata` and `resources`.
Expectation mode accepts circuit-width I/X/Y/Z labels. Raw/REM/PT/DD/ML/SV also
return computational-basis distributions. Native scalar methods retain their
direct APIs: ZNE/PEC/CDR/PT/PEA convenience executors return floats; native
REM/ML/SV/VD/QSE/TEM acquisitions use counts. The workflow converts measured
counts to the correct statistic internally. See [execution stages](docs/WORKFLOW.md).

### 4.3 Backend execution and measurement mapping

Use `diting_q.interfaces.qiskit` for explicit Qiskit adapters, or retain your
own executor. Core calibration fits supplied data; acquisition helpers are in
`diting_q.interfaces.rem`. No implicit login, machine selection or calibration
occurs. Platform integration includes Qiskit, Tianyan, Origin, SpinQ and
LogicalQubit experiments in caller-owned projects; a local test does not imply
all methods have been validated on every physical device.

Counts display c[n-1]...c[0]. X readout applies H and Y applies S† then H.
Generated jobs measure q[i] to c[i], including all auxiliary qubits. Preserve
this meaning through physical compilation. A REM model must match the actual
job width and readout setting. A compiler must not cancel folds or twirls.

<a id="techniques"></a>

## 5. Mitigation techniques

The following exact executor makes small local interface examples runnable
without a provider. It returns probabilities rather than finite-shot counts;
these examples check interfaces and are not claims of noise reduction.

```python
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from diting_q.workflow import prepare

def exact_counts(circuit):
    bare = circuit.remove_final_measurements(inplace=False)
    unitary = QuantumCircuit(bare.num_qubits)
    unitary.global_phase = bare.global_phase
    for item in bare.data:
        if item.operation.name not in {'barrier', 'delay'}:
            unitary.append(item.operation, [bare.find_bit(q).index for q in item.qubits])
    return Statevector(unitary).probabilities_dict()

bell = QuantumCircuit(2)
bell.h(0)
bell.cx(0, 1)
```

<a id="rem"></a>

### 5.1 REM: seven readout estimators

Readout models use A[i,j]=P(observed i | prepared j), so p_observed=A@p_true.
Columns are normalized. Aer uses the transpose convention. Fit calibration
offline, then use a shared plan:

```python
import numpy as np
from diting_q import rem

model = rem.InverseConfusionMatrixMitigation()
model.calibrate([0, 1], assignment_matrices=[np.eye(2), np.eye(2)])
plan = prepare(bell, 'REM', artifacts={'mitigator': model},
               output_kind='distribution')
probabilities = plan.run(exact_counts).value
```

| Class | Calibration / estimator |
|---|---|
| InverseConfusionMatrixMitigation | Independent assignment matrices, native inverse |
| CompleteMatrixMitigation | Full basis-state calibration counts and labels |
| MThreeMitigation | Local bounded-block response, matrix-free GMRES |
| TensoredMitigation | Local tensor-axis inverse and probability projection |
| IBUMitigation | Observed-support EM unfolding with convergence diagnostics |
| BayesianMitigation | Full calibration and MAP/MCMC inference |
| CTMPMitigation | Correlated continuous-time Markov response |

All classes use `Method().calibrate(qubits, **data)` and `mitigate(counts)`.
`result.mitigated_probabilities` is the normalized distribution; `raw_counts`
retains the input. Linear `mitigate_expectation` can preserve unprojected
estimates, whereas probability projection changes them. Full matrices scale
exponentially; observed-support/independence assumptions must be stated.
Acquisition is explicit through `calibrate_with_executor`/`calibrate_with_backend`
in `diting_q.interfaces.rem`.

Native function alternatives include `mitigate_probabilities`,
`generate_*_calibration_circuits`, `*_from_calibration`, `*_mitigate` and
`execute_with_*`. CTMP's fitting signature is
`ctmp_from_calibration(qubits, counts_list, prepared_states, num_qubits, ...)`;
its preparation states are integers. See the [REM guide](src/diting_q/rem/README.md).

<a id="zne"></a>

### 5.2 ZNE: noise scaling and extrapolation

```python
plan = prepare(bell, 'ZNE', observable='XX',
    options={'scale_factors': [1., 3.], 'num_to_average': 4, 'random_state': 7})
estimate = plan.run(exact_counts).value
```

Native `zne.construct_circuits(circuit, scales, ...)` produces scale-major
variants. `zne.combine_results(scales, values, num_to_average=4)` averages the
four scalar estimates within each scale before extrapolation. At least two
distinct finite scales ≥1 are required. Extrapolation may amplify noise or
produce estimates outside [-1,1]. `seed` and `random_state` are mutually exclusive.

<a id="pec"></a>

### 5.3 PEC and PEC-model: signed sampling

```python
plan = prepare(bell, 'PEC-model', observable='XX',
    artifacts={'noise_level': .001},
    options={'num_samples': 128, 'random_state': 7})
estimate = plan.run(exact_counts).value
```

This example specifies a depolarizing approximation, not a calibrated hardware
channel. Calibrated PEC instead uses `artifacts={'representations': reps}`,
with executable noisy operations and fitted channel representations from
`pec.fit_channel_representation`. Labels retain that distinction.
Native construction returns `(circuits, signs, norm)`; native combination is
`pec.combine_results(values, norm, signs)`. Keep signed estimates unprojected.
Sampling cost grows with the quasiprobability norm. Automatic sample counts
are scalar-precision estimates; budgets and model bias remain separate.
Use the named noise-parameter conversion helpers instead of interpreting
reported gate fidelity directly as PEC noise_level.

<a id="cdr"></a>

### 5.4 CDR and vnCDR: independent training regression

```python
import numpy as np

target = QuantumCircuit(1)
target.ry(.7, 0)
training = []
for angle in (0., np.pi/2, np.pi):
    circuit = QuantumCircuit(1)
    circuit.ry(angle, 0)
    training.append(circuit)
plan = prepare(target, 'CDR', observable='Z',
    artifacts={'training_circuits': training, 'ideal_results': [1., 0., -1.]},
    options={'scale_factors': [1.]})
estimate = plan.run(exact_counts).value
```

Multiple distinct noise scales enable vnCDR. Noisy experiments are ordered
circuit-major, then scale-major, with the target first. Ideal labels match only
the independent training circuits. Native construction returns execution and
reference circuits; combine with `cdr.combine_results(noisy, ideal, ...)`.
Use enough varied training states for a full-rank design. Condition and rank
guards reject unstable fits. Constant identity data need an appropriate model,
such as the no-intercept fit, rather than a rank-deficient intercept design.
For non-Clifford targets the native generator can create near-Clifford references;
do not use the target's ideal answer to repair a missing training set.

<a id="pt"></a>

### 5.5 PT: Pauli frame randomization

```python
plan = prepare(bell, 'PT', observable='XX',
    options={'num_circuits': 16, 'random_state': 7})
estimate = plan.run(exact_counts).value
```

PT samples equivalent Pauli frames around CX/CZ and averages the measured
estimates equally. `pt.construct_circuits` and `pt.combine_results` expose the
native steps. No CX/CZ is a valid no-op. Do not optimize inserted frames away.
PT changes instruction indices and noise context; refresh dependent models
when composing it with PEC/CDR/ML/PEA/TEM.

<a id="dd"></a>

### 5.6 DD: scheduled decoupling

```python
from qiskit import transpile
from qiskit.circuit import Measure
from qiskit.circuit.library import HGate, XGate, CXGate
from qiskit.transpiler import Target, InstructionProperties

timing = Target(num_qubits=2, dt=1e-9)
for gate in (HGate(), XGate(), Measure()):
    timing.add_instruction(gate, {
        (q,): InstructionProperties(duration=20e-9) for q in range(2)})
timing.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=100e-9)})

def compile_timing(job):
    return transpile(job, target=timing, initial_layout=[0, 1],
                     optimization_level=0, seed_transpiler=7)

plan = prepare(bell, 'DD', observable='ZZ', artifacts={'target': timing},
               options={'dd_sequence': [XGate(), XGate()]},
               compile_circuit=compile_timing)
scheduled_jobs = plan.circuits
```

This synthetic timing Target demonstrates API wiring, not device timing.
For hardware use its actual supported pulses, durations and dt. Native
`dd.pad_dynamical_decoupling` supports even identity sequences and reports
placement diagnostics. No suitable idle window is a valid no-op. Never invent
durations for unknown gates. Compile final measurement experiments before DD;
compiling or twirling afterwards can invalidate timing and model context.

<a id="ml"></a>

### 5.7 ML: output-probability regression

A fitted model and noise profile are explicit artifacts:

```python
plan = prepare(bell, 'ML', artifacts={'model': fitted_model,
                                    'noise_profile': noise_profile},
               output_kind='distribution')
result = plan.run(counts_executor)
```

Here `fitted_model`, `noise_profile` and `counts_executor` are caller-provided.
Prepare independent training circuits, acquire noisy distributions and create
paired ideal training labels. Use `ml.split_samples`, `train_and_evaluate`,
`select_model` and `evaluate_model` to keep whole-circuit/source groups separate.
Validation chooses configurations; test targets never train or select models.
ML inference needs no target ideal answer.

Feature modes include qemos18 (default), mitigation2666, qemos_cz_v1 and
logicalqubit_native_v1. Preserve saved column order, noise units and probability
constraint. Run calibration coverage audits; missing historical features are
not evidence of zero error. `max_states` bounds full-state enumeration and
support-limited inference must report its restriction. Trusted model loading
retains format/version checks. See `diting-q-ml --help` and the runnable local
`python -m diting_q.examples.ml_fake_workflow` for data creation, training and
evaluation. Install the ml extra first.

<a id="sv"></a>

### 5.8 SV: diagonal selection and Pauli syndrome measurements

For a known one-excitation sector, use diagonal counts directly:

```python
from diting_q import sv

details = sv.combine_results([{'01': 800, '00': 100, '11': 100}],
                             hamming_weight=1, return_details=True)
assert details['probabilities'] == {'01': 1.0}
assert details['acceptance_rate'] == .8
```

These are synthetic records. SV cannot detect errors that remain within the
selected sector. Known ideal sector information must come from the problem.

For commuting X/Y/Z generators, construct the required syndrome measurements:

```python
selection = {'symmetries': ['XX', 'ZZ'], 'sectors': [1, 1]}
jobs = sv.construct_circuits(bell, **selection, observable='YY')
records = [exact_counts(c) for c in jobs]
details = sv.combine_results(records, **selection, observable='YY',
                             num_qubits=2, return_details=True)
assert abs(details['expectation'] + 1) < 1e-12

plan = prepare(bell, 'SV', observable='YY', artifacts={'selection': selection})
assert abs(plan.run(exact_counts).value + 1) < 1e-12
```

Data occupy q[0:n]; generator j's ancilla is q[n+j]. Each ancilla receives H,
controlled Pauli, H, then full q[i]→c[i] readout together with the rotated data.
The reducer selects syndrome bits by ±1 sectors and marginalizes them. Pauli
generators must commute pairwise. Data measurement may be in a different Pauli
basis; it follows projection. Distribution mode uses Z data readout. Hamming
weight is restricted to computational-basis data with I/Z symmetries.

Native `execute_with_sv` is the construct/execute/combine wrapper. Match all
selection and observable arguments when reducing offline. Diagnostics include
acceptance rate, retained/input/discarded mass and data probabilities. No accepted
mass raises `NoAcceptedResultsError`. Calibrate all n+k measured bits and account
for syndrome-gate/ancilla noise.

<a id="vd"></a>

### 5.9 VD: two-copy measurements

VD estimates Tr(P rho²)/Tr(rho²). Without an observable, the native API returns
local Z expectations from one 2n-qubit diagonalizer:

```python
from diting_q import vd

jobs = vd.construct_circuits(bell)
details = vd.combine_results([exact_counts(jobs[0])], num_qubits=2,
                             return_details=True)
print(details['expectations'], details['denominator'])
```

For any Pauli string, use two Hadamard-test experiments:

```python
jobs = vd.construct_circuits(bell, observable='YY')
records = [exact_counts(c) for c in jobs]
details = vd.combine_results(records, observable='YY', return_details=True)
assert abs(details['expectation'] + 1) < 1e-12

plan = prepare(bell, 'VD', observable='YY')
assert abs(plan.run(exact_counts).value + 1) < 1e-12
```

Copy 0 is q[0:n], copy 1 is q[n:2n], ancilla q[2n]. The first record is purity
(controlled SWAP); the second is the Pauli numerator (controlled SWAP then
controlled P on copy 0). Read the ancilla in X through a final H; retain full
2n+1-bit records, including data. Copies must be independent and identically
noisy. General-path details contain expectation, numerator, denominator and input
masses. Local details contain expectations and numerators keyed Z0, Z1, etc.

The workflow automatically uses the one-job 2n path for a single local Z and
the two-job 2n+1 path for other Pauli strings, including identity and correlations.
`execute_with_vd` shares these steps. `min_denominator` rejects nonpositive or
too-small estimated purity with `UnstableNormalizationError`; finite estimates
remain unclipped. Additional joint gates, ancilla errors and finite-shot ratio
bias can reduce the benefit. VD does not reconstruct a full ideal distribution.
See [Huggins et al.](https://arxiv.org/abs/2011.07064).

<a id="pea"></a>

### 5.10 PEA: modeled noise amplification

```python
from diting_q import pea

circuit = QuantumCircuit(1)
circuit.x(0)
models = {0: pea.PauliLindbladNoise(('X',), (.1,))}
plan = prepare(circuit, 'PEA', observable='Z', artifacts={'noise_models': models},
    options={'scale_factors': [1., 2., 3.], 'num_samples': 128, 'random_state': 7})
jobs = plan.circuits
```

Keys address the actual preparation's instruction indices. Rates are nonnegative
integrated Pauli-Lindblad rates, not arbitrary gate infidelities. Construction
samples extra Pauli noise for each scale, in scale-major order. Native
`pea.combine_results(scales, values, num_samples=128)` averages and extrapolates
once. Supply or learn models separately; PEA does not perform hidden calibration.
Refresh indices after PT and justify model transfer after compilation/DD.

<a id="qse"></a>

### 5.11 QSE: Pauli subspace filtering

```python
plan = prepare(bell, 'QSE', observable='XX', artifacts={
    'check_operators': ['II', 'ZZ'], 'hamiltonian': {'XX': -1., 'ZZ': -1.}})
estimate = plan.run(exact_counts).value
```

QSE builds overlap, Hamiltonian and observable matrices from Pauli moments,
including complex Pauli-product phases, then whitens/truncates the positive
metric support and solves an energy objective. Rank, condition, gap and PSD
guards diagnose numerical stability, not physical accuracy. The Hamiltonian
and subspace must match the target problem.

For a confirmatory estimate, use the native `qse.fit_filter` on a fitting batch,
freeze its output, acquire a separate confirmation batch and call
`qse.evaluate_filter`. Do not select a filter and claim independent
confirmation on the same data. The shared one-batch plan is an in-sample QSE
estimate; the native frozen-filter workflow handles held-out evaluation.
Run `python -m diting_q.examples.qse_demo` for a complete local check.

<a id="tem"></a>

### 5.12 TEM: model inverse and IC readout

```python
from itertools import product

plan = prepare(bell, 'TEM', observable='YY', artifacts={'noise_models': {}},
    options={'measurement_bases': [''.join(p) for p in product('XYZ', repeat=2)]})
estimate = plan.run(exact_counts).value
```

An empty model is an explicit noiseless reference. With supplied gate noise,
`tem.build_mitigation_map` constructs a middle-out PTM MPO inverse. Native
`construct_circuits` and `combine_results` use matching XYZ settings and the
map. Explicit workflow settings must cover all 3**n bases equally often; random
uniform settings use their own statistical design. Ordinary Z counts are not
informationally complete. Settings remain equally weighted even with different
shot counts. Bond, inverse-gain, memory and propagated compression diagnostics
are important resource/approximation limits, not guaranteed hardware accuracy.
The implementation is independent and is not an official hosted TEM service.
Run `python -m diting_q.examples.tem_demo` for the local model check.

<a id="metrics"></a>

## 6. Evaluation metrics

Use `diting_q.metrics.hellinger_fidelity`, `hellinger_distance` and
`total_variation_distance` for distributions. For expectation estimates,
compute MSE or absolute errors against independent evaluation references.
For distributions, F_H=(sum sqrt(p_i q_i))² and
H=sqrt(sum (sqrt(p_i)-sqrt(q_i))²/2), so F_H=(1-H²)². Fidelity is not 1-H.
An expectation estimate alone does not define a distribution or full-state fidelity.

Compute per-repeat fidelity, then summarize each circuit and average circuits
equally. State whether bars use SD, SE or CI and which random/model/calibration
sources vary. Gain in percentage points is 100*(F_mitigated-F_raw).
Training/validation/test separation is by whole circuit and lineage. Save
calibration, training and confirmation costs separately from target shots.
See [conventions](docs/CONVENTIONS.md) for noise conversions and reporting rules.

<a id="api"></a>

## 7. API reference

| Task | Entry points |
|---|---|
| Uniform execution | `workflow.prepare`, `Technique`, `MitigationPlan.jobs`, `run`, `combine_results` |
| Result envelope | `WorkflowResult.value`, `output_kind`, `metadata`, `resources` |
| Native offline method steps | Subpackage `construct_circuits`, `combine_results`, `execute_with_*` |
| Counts validation | `distributions.canonical_counts`, `normalize_distribution` |
| Technique labels and roles | `techniques.technique_label`, `technique_contract`, `TECHNIQUE_ORDER` |
| Readout classes | Seven REM classes and `CalibrationResult`/`MitigationResult` |
| Readout acquisition | `interfaces.rem.calibrate_with_executor`, `calibrate_with_backend` |
| QASM exchange | `io.load_qasm`, `loads_qasm`, `dump_qasm`, `dumps_qasm` |
| Data and models | `ml.split_samples`, `train_and_evaluate`, `select_model`, `evaluate_model` |
| Experiment records | `experiment` schemas, manifests, materialization, storage and reports |

Inspect `help(function)` for full native signatures; argument order differs by
method because the native APIs accept method-specific sufficient statistics.
Use the workflow when the same counts interface is required across techniques.
All native examples are available as `python -m diting_q.examples.<name>`.

<a id="contributing"></a>

## 8. Contributing

Follow [Contributing](CONTRIBUTING.md) and the [extension guide](docs/ADDING_A_TECHNIQUE.md).
Provide offline interfaces, explicit measurement mapping, bilingual documentation,
provenance and meaningful independent tests. Bug reports should include package,
Python and Qiskit versions, a minimal circuit, synthetic counts and the expected
behavior. Keep credentials, hardware jobs and private records out of public reports.
