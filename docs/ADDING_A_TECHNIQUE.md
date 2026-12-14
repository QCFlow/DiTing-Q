# Adding a mitigation technique

English | [简体中文](ADDING_A_TECHNIQUE.zh-CN.md)

These rules keep algorithms usable across simulators and hardware without coupling
the core to a vendor SDK. Reuse [data conventions](CONVENTIONS.md),
`distributions`, `metrics` and `techniques.technique_label`. Never use a test
target's ideal answer as a mitigation output or training label.

## 1. Identify execution roles

A method may transform circuits (PT/DD), generate sampling/estimation experiments
(ZNE/PEC/CDR, or single-target ML), fit calibration (REM), or require dedicated
measurements (SV/VD/QSE/TEM). Roles can overlap; state them in the module docs.

## 2. Platform boundary

- Implement mitigation kernels here. Do not wrap Mitiq, M3/mthree, Cirq, Qiskit
  Experiments, Qermit, ready-made Qiskit readout mitigation or DD padding.
  NumPy/SciPy, Qiskit circuits and general compiler/scheduler infrastructure are
  allowed, as are separate ML, simulator and explicitly invoked platform adapters.
  Preserve source/license/modification notices for adaptations.
- Core inputs/outputs are QuantumCircuit, Python numbers, NumPy arrays and
  dictionaries of string keys to real mass.
- Do not import vendor SDKs, authenticate, choose machines, submit or poll jobs
  in core algorithms. Keep credentials, device names, physical mappings and
  platform instructions caller-owned.
- `calibrate()` fits supplied data. Explicit acquisition belongs in
  `diting_q.interfaces`; the core never imports the adapter layer.
- Use `diting_q.io` for OpenQASM 2/3. QCIS/QLisp conversion belongs to the caller.
- Document classical bit order and measurement layout. Normalize provider
  formats before they enter the core.

## 3. Offline interface and workflow registration

Register each technique's roles and implement a [workflow adapter](WORKFLOW.md)
with measured, ID-keyed counts jobs, one result envelope and resource ledger.
Do not alter old positional parameters. Declare when transforms invalidate model
context and generate every experiment an estimator actually needs.

```python
def construct_circuits(circuit: QuantumCircuit, **options):
    """Generate required experiments without external acquisition."""

def combine_results(results, **metadata):
    """Reduce acquired data without accessing a platform."""
```

If ideal references are required, return `(execution_circuits, reference_circuits)`
and document their stable ordering. Random APIs use
`random_state=None | int | numpy.random.Generator` and `_rng.as_rng`.
Optional `execute_with_xxx` functions must be thin construct/execute/combine
wrappers; do not duplicate the algorithm. Pure single-circuit transforms may
expose only a clearly named transformation function.

## 4. Source layout

```text
src/diting_q/xxx/
├── __init__.py       # stable exports
├── xxx.py            # construct/combine/execute
├── transforms.py     # optional circuit transforms
├── inference.py      # optional numerical inference
└── types.py          # optional method-specific structures
```

Update top-level exports, both READMEs, the [English manual](../USER_GUIDE.md)
and [Chinese manual](../使用手册.md), and an installed runnable example under
`src/diting_q/examples`. Every public Markdown document must have a linked
Chinese/English counterpart, with the same functional contract.

## 5. Validation and errors

Validate public circuit types and never mutate caller circuits. Reject empty
results, wrong counts lengths, invalid sample counts and noise parameters early.
Use TypeError for wrong types, ValueError for invalid values and method-specific
exceptions for unstable estimators. Reject unsupported gates or measurements
instead of silently dropping them. Specify support for terminal/mid-circuit
readout, reset, dynamic control and parameterized circuits.

## 6. Physics and statistics

Document noise assumptions, settings/shots overhead, bias and allowed range,
random seeds, training/calibration/scale meaning, possible failure modes and
required physical layouts, compilation settings and result metadata. Dedicated
measurement adapters must describe basis rotations, ancillas, classical ordering
and calibration widths. A matching-model demo does not prove general hardware
benefit.

## 7. Minimum tests

Cover public imports, invalid parameters and record counts, immutable input,
seed reproducibility, ideal unitary or statistic equivalence, offline
construct/simulate/combine, convenience-wrapper equivalence and QASM2 round-trip
(or an explicit alternative for unsupported QASM2 features). Validate nontrivial
measurement adapters against independent mixed-state or operator algebra, including
Y phases and bit ordering. Tests must need no cloud account or real API key.

## 8. Provenance and licensing

Record papers, reference implementations, licenses and changes in module headers
and source notices. Check compatibility before adapting code. Removing an import
does not remove source-license obligations. Paper-derived formulas need citations.

## 9. Merge checklist

- [ ] Roles and physical assumptions documented
- [ ] Offline core and shared workflow adapter present
- [ ] No vendor SDKs or credentials in the core
- [ ] Circuit/result ordering, measurements and resource contract specified
- [ ] RNG and input immutability verified
- [ ] Public exports, bilingual documents and examples complete
- [ ] Minimum functional tests pass
- [ ] References, source notices and licensing checked
