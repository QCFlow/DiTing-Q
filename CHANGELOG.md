# Changelog

English | [简体中文](CHANGELOG.zh-CN.md)

## 0.7.0 — 2026-12-17

- Add workflow preflight, five resource limits and scoped failure reasons.
  Support opt-in joint distribution reconstruction for eight scalar estimators;
  report projection diagnostics. Reject unmatched PEC banks before acquisition.

- Cover I/X/Y/Z readout across all 13 shared counts-workflow labels. Add commuting
  Pauli syndrome circuits for SV and arbitrary-Pauli two-copy Hadamard tests for
  VD, retaining the local-Z fast path and offline APIs.
- Provide Chinese/English documentation pairs and language navigation; remove
  homepage update announcements and check documentation/distribution coverage.

- Fix REM console output on Windows legacy encodings: keep Bayesian progress
  messages and CompleteMatrix condition warnings ASCII-compatible. Exercise
  UTF-8, CP1252 and ASCII in isolated, external-QEM-blocked subprocess tests,
  including the condition-number skip paths; numerical estimators are unchanged.
- Add an eight-section Chinese user manual with staged mitigation examples,
  evaluation metrics, an API reference and contribution guidance. Consolidate
  documentation into the manual and essential developer guides, remove obsolete
  topic-specific and historical documents, and update links and provenance notices.
- Replace external M3/Tensored readout and Qiskit DD-padding delegation with
  Diting-owned numerical kernels; retain legacy Tensored aliases and cached
  calibration format. Remove mthree/experiments extras, update CI and the Chinese
  manual, and add dense-reference and blocked-external-import regression tests.
  Report unknown M3 uncertainty as None and fail explicitly on solver failure.
  Correct balanced M3 calibration cost to the smallest power of two greater
  than n. Native DD supports even identity sequences, without single-pulse absorption.
- Harden offline selection contracts: vnCDR condition diagnostics and guards,
  bounded ML feature enumeration and support metadata, unprojected REM observable
  evaluation, explicit M3/CTMP response assumptions and CTMP conditioned mass,
  IBU nonconvergence policies, caller-supplied DD targets and strict pulse timings,
  frozen QSE filter confirmation, TEM cluster SE and propagated compression bounds,
  and PEC representation provenance. DD timing estimates require simulation opt-in.
- Add an independent experimental offline TEM module: given-model Pauli-Lindblad
  inverse noise, middle-out PTM MPO updates, SVD compression, local Pauli IC
  measurement circuits and unclipped observable estimates. Support reversed and
  nonadjacent two-qubit gates through internal MPO routing, with bond/gain/memory
  guards, local compression diagnostics, dense-channel references and a demo.
  No hosted TEM service code or new third-party dependency is included.
- Add offline Pauli QSE with explicit measurement plans, complex matrix elements,
  a truncated Hermitian-metric solver, rank/condition/gap diagnostics and an
  independent dense-reference demo and tests. Document the Hamiltonian/subspace
  assumptions and keep GSE and ideal-state sampling outside the module scope.
  Record the TEM public-source/license audit, distinguishing the official service,
  open-source PNA, and Algorithmiq tensor/propagation components.
- Add offline I/Z-sector and fixed-weight symmetry verification, two-copy
  virtual distillation of local Z expectations, and given-model nonnegative
  Pauli-Lindblad amplification followed by ZNE. Add explicit acceptance/purity
  diagnostics, no-result/small-denominator failures, deterministic sampling,
  independent density-matrix/semigroup references, optional public-source
  parity checks, runnable demos and pinned source/license documentation.
  Existing experiment presets and legacy ALL-7 membership are unchanged.
- Integrate upstream REM flattening and unified seven-class interfaces, including
  native inverse-matrix/IBU wrappers, matrix diagnostics and the REM-to-ZNE
  composition seam. Apply offline-only calibration to all seven classes; keep
  upstream's four-argument CTMP fitting API and integer preparation states,
  with local size limits, validation, inference fixes and quasi diagnostics.
  Reject obsolete `rem/methods/` files in distribution checks after flattening.
- Breaking REM migration: core classes accept supplied calibration counts or
  matrices only. Remove implicit backend execution, system calibration and
  backend-name policies. Replace `Method(backend).calibrate(..., shots=...)`
  with offline fitting or explicit `diting_q.interfaces.rem` acquisition helpers.
  Share response fitting, preserve M3 independent one-clbit calibration, and
  add platform-boundary regressions and a migration guide.
- Add offline CTMP calibration construction, fitting, combination and executor
  APIs, documentation and a self-check. Bound exponential full-distribution
  output before allocation and expose projection/physical-layout diagnostics.
- Correct REM class count validation, duplicate-key aggregation, stale calibration
  flags and executor measurement mapping checks. Correct the Bayesian log-prior
  gradient, transformed MCMC target and posterior interval construction.
- Correct M3 layout ordering, independent calibration costs and resource/error
  descriptions; add an optional Qiskit Experiments extra and REM audit regressions.
  M3's compatibility fallback now returns `None` when estimator error is unavailable.
- Add observed-support iterative Bayesian unfolding (IBU) for independent,
  stationary readout noise, with offline calibration and inference APIs,
  sparse response limits, convergence diagnostics, a demo and regression tests.
  Document observed-support restrictions, approximation bias and calibration costs.
- Adopt a `src/diting_q/` layout, keeping the import name and public entry
  points unchanged. Development and tests now require an installed package.
- Delay the optional Aer import until local simulation is requested, so the base
  installation supports offline APIs and command-line help without simulation extras.

- Prepare an independent DiTing-Q repository while retaining the 0.6.0 API.
- Add GPL-3.0-only license text, source notices and package metadata.
- Move developer tests and documentation outside the import package.
- Make the external ML source-parity check an explicit opt-in.
- Add CI, distribution checks and portable installation instructions.
- Exclude local research records, model binaries and build caches.

## 0.6.0

This section records the existing implementation snapshot; it is not an
announcement of a PyPI or GitHub release.

- Native Qiskit ZNE, PEC, REM, CDR, PT and DD workflows.
- ML distribution regression, dataset/model persistence and holdout checks.
- Versioned experiment manifests and optional platform adapters.
- Unified random-source, distribution, noise-parameter and metric conventions.
- Corrections to floating REM counts, calibration ordering, matrix fallback
  output and CDR training-reference handling.
- Rename the import package from `myQEM` to `diting_q`, with legacy saved
  model and dataset compatibility.
