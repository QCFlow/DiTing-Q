# Source provenance and third-party notices

English | [简体中文](THIRD_PARTY_NOTICES.zh-CN.md)

DiTing-Q is distributed under **GPL-3.0-only**. The package works on Qiskit
circuits and does not import Mitiq or Cirq. That dependency choice does not
remove the licensing requirements of translated or adapted implementation code.

## Mitiq

- Project: [Mitiq](https://github.com/unitaryfoundation/mitiq)
- Copyright: Unitary Foundation
- License: GNU GPL, version 3; the complete text is included in [LICENSE](LICENSE).

Module-level notices identify the referenced implementation paths:

| DiTing-Q area | Referenced Mitiq area | Adaptation |
|---|---|---|
| `zne` | `mitiq/zne`, including scaling/folding and inference | Qiskit circuit folding and NumPy/SciPy extrapolation |
| `pec` | PEC types, sampling, depolarizing representations and execution | Qiskit-native operations, matching, and offline results |
| `rem` | Readout correction and inverse confusion matrices | Counts/probability interfaces and additional calibration methods |
| `cdr` | Clifford training generation and data regression | Qiskit circuits and closed-form linear least squares |
| `pt` | `mitiq/pt/pt.py` | Adapted Pauli frame tables and Qiskit transforms |
| `vd` | `mitiq/experimental/vd/vd.py`, `vd_utils.py` | Two-copy diagonalizer and local-Z estimator adapted to Qiskit and aggregated counts |
| `pea` | `mitiq/experimental/pea/pea.py` workflow | Offline sampling/averaging structure; independent Pauli-Lindblad semigroup specialization |

The source comments also identify changes to behavior. Reference paths name
the source implementation; the original import namespace is not a runtime
dependency. The historical development snapshot did not record a reliable
upstream commit hash, so this repository does not invent one.

The VD diagonalizer and PEA workflow were reviewed against Mitiq commit
`325e00f99ba43864e767ecd4e22c52917b78f59f`, acquired 2026-11-20.
The VD adaptation retains Unitary Foundation copyright and is modified to use
native CX/CH gates, classical-bit-indexed aggregation, input validation and
normalization diagnostics. The general-Pauli VD Hadamard-test path is independently
implemented from the controlled-permutation identity in [Huggins et al.](https://arxiv.org/abs/2011.07064).
PEA does not copy Mitiq's general coefficient
rescaling helpers: it implements a nonnegative Pauli-Lindblad semigroup with
caller-supplied integrated rates. No Mitiq or Cirq package is imported.
This hash does not retroactively pin the older adaptations listed above.

## Independent symmetry verification

`src/diting_q/sv` independently implements diagonal postselection and commuting-Pauli
ancilla syndrome verification following [Bonet-Monroig et al., PRA 98, 062339 (2018)](https://arxiv.org/abs/1807.10050).
Qermit's Apache-2.0 `qermit/postselection/postselect_manager.py`, commit
`d8624051e713608ba01f30095ce72a2843876b22`, was reviewed and its isolated
zero-bit selection predicate was used for optional behavioral comparison.
**No Qermit implementation code is copied or bundled.** This is an independent
GPL-3.0-only implementation with parity/weight conditions and full-width outputs,
not a translation of the pytket class. See the [SV examples](使用手册.md#sv).

## Independent QSE and TEM source audit

`src/diting_q/qse` independently implements Pauli-basis subspace expansion
following [McClean et al., arXiv:1603.05681](https://arxiv.org/abs/1603.05681).
Mitiq's `mitiq/qse/{qse.py,qse_utils.py}`, GPL v3, commit
`325e00f99ba43864e767ecd4e22c52917b78f59f`, was reviewed for its check-operator
and code-Hamiltonian workflow. No implementation code is copied. Diting's
implementation uses complex Pauli products and metric whitening with explicit
rank truncation, and is distributed under GPL-3.0-only. See the [QSE examples](使用手册.md#qse).

The following Apache-2.0 snapshots were reviewed separately on 2026-11-20:

| Project | Reviewed commit | License |
|---|---|---|
| [Qiskit PNA](https://github.com/Qiskit/qiskit-addon-pna) | `9fc9b7fb9c6342fa1e10a7f02b8f8f83d5209fe2` | [Apache-2.0](https://github.com/Qiskit/qiskit-addon-pna/blob/9fc9b7fb9c6342fa1e10a7f02b8f8f83d5209fe2/LICENSE.txt) |
| [Algorithmiq SRC / portc](https://github.com/Algorithmiq/src-method) | `6d39db353a3a9947c0775805c233a3e92c4c7d1b` | [License](https://github.com/Algorithmiq/src-method/blob/6d39db353a3a9947c0775805c233a3e92c4c7d1b/LICENSE), [Notice](https://github.com/Algorithmiq/src-method/blob/6d39db353a3a9947c0775805c233a3e92c4c7d1b/NOTICE) |
| [Algorithmiq monoprop](https://github.com/Algorithmiq/monoprop) | `fc2f6fdd0f6c4810c8b0913f4f32b7e3e1567e81` | [License](https://github.com/Algorithmiq/monoprop/blob/fc2f6fdd0f6c4810c8b0913f4f32b7e3e1567e81/LICENSE), [Notice](https://github.com/Algorithmiq/monoprop/blob/fc2f6fdd0f6c4810c8b0913f4f32b7e3e1567e81/NOTICE) |

These projects are not vendored, runtime
dependencies or TEM implementations in this distribution; no code from those
snapshots was copied. Public cloud TEM usage documentation is not treated as
an open-source grant for the service implementation.

`src/diting_q/tem` subsequently implements the middle-out MPO recurrence and
local-Pauli informationally complete dual estimator described by
[Filippov et al., arXiv:2307.11740v2](https://arxiv.org/html/2307.11740v2),
Eq. (1), Appendices A and G. This is an independent GPL-3.0-only implementation
using NumPy and Qiskit. No implementation code is copied from Algorithmiq,
PNA, quimb, portc or monoprop. It supports caller-supplied local Pauli-Lindblad
noise and one/two-qubit gates; it is not the official hosted TEM service.
See the [TEM examples](使用手册.md#tem).

## User-supplied research implementations

The DD workflow references `repository/DDPT.py` and `fullstackqem.py` from the
user-supplied local research project. The ML implementation references the
user-supplied QEMOS / `mitigation_2666` feature and training workflows.
These source trees are not vendored. Their historical paths describe origin,
not files that users must have to install or use DiTing-Q.

The original ML provenance notice is retained in
[`src/diting_q/ml/NOTICE`](src/diting_q/ml/NOTICE). The maintainers selected GPL-3.0
for this DiTing-Q distribution. That choice does not assign a license to
separate external repositories or to separately obtained experimental data.

## Independent IBU implementation

`src/diting_q/rem/ibu.py` independently implements the iterative EM update
described by [Pokharel et al., Physical Review Research 6, 013187 (2024)](https://doi.org/10.1103/PhysRevResearch.6.013187).
No implementation code from that work is included or migrated. This DiTing-Q
implementation is distributed under GPL-3.0-only and is separate from the
existing full-matrix Bayesian MAP adapter.

## CTMP and migrated readout methods

The class-based readout methods originated in the user-supplied local
`qrem_project/src/methods`; CTMP and its helpers originated in the local `ctmp/`
project (2026-11-18 migration). Their module notices retain this provenance.
The CTMP model follows [Bravyi et al., PRA 103, 042605 (2021)](https://doi.org/10.1103/PhysRevA.103.042605).
The 2026-11-19 audit compared its fitting equations with the paper and Qiskit
Ignis; no reference-project code was copied during that audit. Numerical and
interface corrections are now recorded in the modified modules, so these
files should no longer be described as unchanged migrations.
The subsequent offline-core migration removes job acquisition from these classes
and adds explicit acquisition adapters in `diting_q.interfaces.rem`; shared
response fitting reuses native DiTing-Q estimators, without copying upstream code.

## Dependencies

The 2026-11-26 M3 reduced-response/GMRES and tensor-axis readout kernels in
`rem/_native_readout.py`, and identity-sequence DD placement in `dd/_padding.py`,
are independent DiTing-Q implementations under GPL-3.0-only. The M3 algorithm
references [Nation et al., PRX Quantum 2, 040326 (2021)](https://arxiv.org/abs/2108.12518).
No upstream M3 or Qiskit mitigation/padding implementation code was copied for
these replacements. Historical class names retain compatibility, not delegation.
These changes do not remove the source attributions or licensing obligations
of the other translated/adapted modules.

NumPy, SciPy and Qiskit are declared dependencies. Scikit-learn, Qiskit Aer,
IBM Runtime and the QASM 3 importer are optional integrations. Their code
is installed separately and remains subject to the respective upstream
licenses. Platform adapters accept caller-provided authenticated clients;
vendor SDK source and platform credentials are not part of this repository.
