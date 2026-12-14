New: [unified offline workflow and execution stages](docs/WORKFLOW.md) (Chinese).
All 13 technique labels share a counts-based plan/result contract; existing APIs remain compatible.

<div align="center">

<a href="fig/diting.png">
  <img src="fig/diting-banner.png" width="800" alt="DiTing-Q — listening beyond quantum noise">
</a>

<h1>Listen beyond the noise.</h1>

<p><strong>Qiskit-native quantum error mitigation.</strong><br>
Prepare circuit variants. Run them on your backend. Bring the results back.</p>

<p>
  <a href="https://github.com/QCFlow/DiTing-Q/actions/workflows/ci.yml"><img src="https://github.com/QCFlow/DiTing-Q/actions/workflows/ci.yml/badge.svg" alt="CI workflow status"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.6.0-0891b2?style=flat-square&amp;labelColor=1e293b" alt="Version 0.6.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-2563eb?style=flat-square&amp;labelColor=1e293b" alt="Python 3.10 and newer"></a>
  <a href="docs/RELEASE_CHECKLIST.md"><img src="https://img.shields.io/badge/Qiskit-1.4%20%7C%202.x-7c3aed?style=flat-square&amp;labelColor=1e293b" alt="Validated with Qiskit 1.4 and 2.x"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-0f766e?style=flat-square&amp;labelColor=1e293b" alt="License: GPL-3.0-only"></a>
</p>

<p>
  <a href="#quick-start">Quick start</a> ·
  <a href="#toolbox">The toolbox</a> ·
  <a href="#workflow">How it works</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="README.zh-CN.md">简体中文 / 完整 API</a>
</p>

</div>

---

**DiTing-Q** is a toolkit for building quantum error mitigation workflows
directly with `qiskit.QuantumCircuit`. Generate circuit variants, execute them
through your chosen platform, and combine ordinary measurement results into
mitigated expectations or probability distributions.

| Work natively | Keep execution in your hands | Make studies traceable |
|:---|:---|:---|
| Local mitigation kernels on Qiskit circuits, without external QEM packages. | Use your own compiler, simulator, hardware client and job submission. | Store experiment manifests, noise profiles and results under explicit contracts. |

<a id="quick-start"></a>

## Quick start

### 1. Install from source

Requires **Python 3.10+**. Run inside your preferred virtual environment:

```bash
git clone https://github.com/QCFlow/DiTing-Q.git
cd DiTing-Q
python -m pip install -e .
```

Already have a checkout? Run the last command from the repository root.
The distribution is named `DiTing-Q`; the import is `diting_q`.
All mitigation kernels, including M3, Tensored REM and DD pulse placement, live
in this repository. Core numerical/circuit dependencies are NumPy, SciPy and
Qiskit. See [implementation and data conventions](docs/CONVENTIONS.md).

<details>
<summary><strong>Choose optional integrations</strong> — ML, simulation, hardware adapters and development</summary>

| Extra | Adds | Install from the checkout |
|:---|:---|:---|
| `ml` | Scikit-learn models and training | `python -m pip install -e ".[ml]"` |
| `simulation` | Local Qiskit Aer execution | `python -m pip install -e ".[simulation]"` |
| `ibm` | IBM Quantum Runtime adapters and fake backends | `python -m pip install -e ".[ibm]"` |
| `qasm3` | QASM 3 import support | `python -m pip install -e ".[qasm3]"` |
| `test` / `dev` | Regression tests / tests and packaging tools | `python -m pip install -e ".[dev]"` |

Combine extras as needed, for example:

```bash
python -m pip install -e ".[ml,simulation]"
```

Core offline use requires no IBM Runtime account or platform credentials.

</details>

### 2. Prepare variants and combine results

This example uses **zero-noise extrapolation (ZNE)**. Circuit preparation and
post-processing run locally; you supply the execution step.

```python
from qiskit import QuantumCircuit
from diting_q.zne import construct_circuits, combine_results

circuit = QuantumCircuit(2)
circuit.h(0)
circuit.cx(0, 1)

scales = [1.0, 2.0, 3.0]
jobs = construct_circuits(circuit, scales, random_state=7)
print(f"Prepared {len(jobs)} circuit variants")

# Execute jobs on your platform, measuring the same observable in job order.
# Below are illustrative synthetic values, not measured or hardware results.
expectations = [0.90, 0.81, 0.73]
mitigated = combine_results(scales, expectations)
print(f"Illustrative extrapolated expectation: {mitigated:.3f}")
```

```text
Prepared 3 circuit variants
Illustrative extrapolated expectation: 1.000
```

For a ready-to-run offline demonstration, see
[`offline_workflow_demo.py`](src/diting_q/examples/offline_workflow_demo.py).
For full function signatures, open the [Chinese API guide](README.zh-CN.md).

<a id="toolbox"></a>

## The toolbox

Choose an estimator for your measured results, then add circuit-level
suppression where it fits your execution workflow.

| Technique | Module | What it provides |
|:---|:---|:---|
| **ZNE** · Zero-noise extrapolation | [`zne`](src/diting_q/zne) | Noise-scaled circuit variants and extrapolated expectation values |
| **PEC** · Probabilistic error cancellation | [`pec`](src/diting_q/pec) | Sampling and result combination using an explicit noise representation |
| **REM** · Readout error mitigation | [`rem`](src/diting_q/rem) | Calibration and corrected distributions or expectations |
| **CDR** · Clifford data regression | [`cdr`](src/diting_q/cdr) | Expectation estimates from independent training circuits |
| **ML** · Distribution regression | [`ml`](src/diting_q/ml) | Probability predictions from noisy results, circuit features and noise profiles |
| **PT** · Pauli twirling | [`pt`](src/diting_q/pt) | Randomized circuit variants and optional result averaging |
| **DD** · Dynamical decoupling | [`dd`](src/diting_q/dd) | Scheduled circuits with decoupling pulses in suitable idle windows |
| **SV** · Symmetry verification | [`sv`](src/diting_q/sv) | I/Z-sector or fixed-Hamming-weight postselection with acceptance diagnostics |
| **VD** · Virtual distillation | [`vd`](src/diting_q/vd) | Two-copy circuits and local Z expectations, with a purity-denominator guard |
| **PEA + ZNE** · Model-based amplification | [`pea`](src/diting_q/pea) | Given-model Pauli-Lindblad sampling, per-scale averaging and ZNE extrapolation |
| **QSE** · Quantum subspace expansion | [`qse`](src/diting_q/qse) | Offline Pauli moments and a complex, metric-regularized subspace estimator |
| **TEM** · Tensor-network error mitigation | [`tem`](src/diting_q/tem) | Given-model middle-out MPO inversion and local Pauli IC measurement post-processing |

**PT and DD suppress noise at the circuit level.** They can be combined with
the estimation methods above. Read the [shared conventions](docs/CONVENTIONS.md)
for result types, metrics and noise parameter definitions.

SV, VD and PEA have offline APIs and runnable self-checks. Their current
scope, public-source provenance, examples and limits are documented in
[SV / VD / PEA](使用手册.md#techniques). PEA requires a supplied
noise model; VD currently estimates local Z values using two copies, rather
than returning an ideal distribution. Existing experiment presets keep their
original membership and do not automatically execute the new methods.

[QSE](使用手册.md#qse) adds offline measurement construction, result combination,
rank/conditioning diagnostics and a runnable dense-reference self-check:
`python -m diting_q.examples.qse_demo`. It estimates observables using a
supplied Hamiltonian and Pauli subspace; recovery is conditional on that choice.
The [source and license notices](THIRD_PARTY_NOTICES.md) distinguishes
the official service from open-source PNA and tensor-compression components.
An independent [experimental TEM module](使用手册.md#tem) now implements the paper's
MPO recurrence and IC estimator, with explicit bond, compression and memory
limits. It needs a supplied gate-noise model and IC readout data. Run
`python -m diting_q.examples.tem_demo` for an exact local self-check.

<a id="workflow"></a>

## Your backend. One offline workflow.

```mermaid
flowchart LR
    A["Qiskit circuit / QASM"] --> B["1 · Construct variants"]
    B --> C["2 · Execute on your backend"]
    C --> D["3 · Combine results"]
```

The toolkit prepares circuits and processes results. You own compilation,
execution and authenticated platform access. Use the `interfaces` adapters
where helpful, or keep your existing executor.

| Input or task | Interface |
|:---|:---|
| ZNE / PEC / CDR / PT / PEA result combination | Scalar expectation values |
| REM / ML / SV result combination | Counts or probabilities |
| Two-copy VD result combination | Full joint counts/probabilities, returning local Z expectations |
| QSE result combination | Ordered Pauli readout counts or labeled Pauli expectations; returns a scalar expectation |
| TEM result combination | Counts plus matching XYZ basis labels and a given-model MPO; returns a scalar expectation |
| Circuit exchange | `loads_qasm`, `dumps_qasm`, `load_qasm`, `dump_qasm` |
| Repeated workflows | Optional `execute_with_*` functions with your executor |
| Experiment records | Versioned manifests and result storage in `experiment` |

<details>
<summary><strong>Command-line entry points</strong></summary>

```bash
diting-q-ml --help
diting-q-experiment --help

# Equivalent module entry points:
python -m diting_q.ml --help
python -m diting_q.experiment --help
```

Inspect the options before collecting data. Creating an experiment manifest
and executing its circuits are separate operations.

</details>

<a id="documentation"></a>

## Find your next step

| I want to… | Start here |
|:---|:---|
| Read the full API in Chinese | [中文使用与 API 指南](README.zh-CN.md) |
| Browse the documentation | [Documentation index](docs/README.md) |
| Read the Chinese usage manual | [中文使用手册](使用手册.md) |
| Understand result types and noise assumptions | [Conventions](docs/CONVENTIONS.md) |
| Add a mitigation technique | [Extension guide](docs/ADDING_A_TECHNIQUE.md) |
| Work with ML datasets and models | [ML workflow](使用手册.md#ml) |
| Check tests and packaging | [Release checklist](docs/RELEASE_CHECKLIST.md) |
| Report a bug or suggest a feature | [GitHub issues](https://github.com/QCFlow/DiTing-Q/issues) |

## Develop and contribute

The repository uses a `src` layout. Install once in editable mode; source
changes then take effect without reinstalling.

```text
DiTing-Q/
├── src/diting_q/   # Algorithms, adapters, examples and CLIs
├── tests/           # Software regression fixtures
├── docs/            # API contracts and workflow guides
├── fig/             # Project artwork
└── pyproject.toml   # Dependencies, extras and entry points
```

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m build
python -m twine check dist/*
python tools/check_distribution.py
```

CI covers Qiskit 1.4 and 2.x configurations, source/wheel packaging and installed
entry points. See [Contributing](CONTRIBUTING.md) and the
[release checklist](docs/RELEASE_CHECKLIST.md) for the workflow. Small fixtures
validate software behavior; they are separate from paper results and hardware
benchmarks. Keep research outputs, trained models and credentials outside Git.

<details>
<summary><strong>Research scope and assumptions</strong></summary>

- Mitigation can increase variance and execution cost. Improvement depends on
  the task, noise model, calibration and available operations.
- Folding and several other transforms require unitary gates and terminal
  measurements. Unsupported circuits are rejected.
- Analytic depolarizing PEC representations are model assumptions. Average
  gate infidelity and Pauli error probability are different parameters.
- DD requires meaningful scheduling durations. Synthetic example targets do
  not represent measured device calibration.
- ML training, validation and testing must use independent circuit groups.
  Serialized models are loaded only with an explicit trust decision.

Historical research outputs, trained models and unrelated platform projects
remain outside this repository.

</details>

## Observed-support IBU readout mitigation

`from diting_q.rem import ibu` exposes marginal calibration construction,
`estimate_calibration`, `build_response`, and `combine_results`; the optional
`execute_with_ibu` wrapper delegates to the same offline steps. Calibration
arrays are qubit-0 first, with measured rows and prepared columns. Counts follow
Qiskit bit order. See `python -m diting_q.examples.ibu_demo`.

The uniform-initialized EM estimator follows [Pokharel et al. (2024)](https://doi.org/10.1103/PhysRevResearch.6.013187).
It assumes independent, stationary readout and returns nonnegative probabilities
on observed strings only. It cannot restore absent support or gate coherence.
Block construction costs O(K² n) for K observed strings; sparse storage uses an
explicit nonzero cap and reports/guards discarded response mass. Numerical
truncation and early stopping can introduce bias. Two marginal calibration
circuits and a target acquisition are required; save their shots, mapping and
compilation configuration. This is an independent implementation, not migrated
code or the existing full-matrix Bayesian MAP method.

## CTMP correlated readout mitigation

CTMP models stationary classical readout errors using single- and two-qubit
transition rates. Its offline workflow is
`generate_ctmp_calibration_circuits` → `ctmp_from_calibration` → `ctmp_mitigate`,
with an optional `execute_with_ctmp` wrapper. Fit and combination never submit jobs.
Try `python -m diting_q.examples.ctmp_demo`; see the [CTMP guide](使用手册.md#rem).

This implementation returns a full distribution and still needs O(2ⁿ) vector
storage, with a configurable default limit of 20 qubits. It is distinct from
the paper's randomized observable estimator. Simplex projection can introduce
bias; optional details expose the unprojected quasi distribution. Save calibration
shots, layout and compilation settings. See the [result and input conventions](docs/CONVENTIONS.md). All REM classes now fit
supplied data only: use `Method().calibrate(..., counts_list=..., labels=...)`
(CTMP uses `calibration_counts`). Explicit acquisition helpers live in
`diting_q.interfaces.rem`; see the [REM examples](使用手册.md#rem).

## Credit, citation and license

If DiTing-Q supports your research, cite the software using
[`CITATION.cff`](CITATION.cff), along with the relevant method papers.

Distributed under **GPL-3.0-only**. Portions are translated or adapted from
Mitiq; their original source attributions are retained. Read the
[license](LICENSE), [notice](NOTICE) and
[source provenance](THIRD_PARTY_NOTICES.md) for details.

---

<p align="center">
  <strong>DiTing-Q</strong> · Your circuits. Your backend. A shared mitigation workflow.<br>
  <a href="#quick-start">Get started</a> · <a href="CONTRIBUTING.md">Contribute</a> · <a href="README.zh-CN.md">简体中文</a>
</p>
