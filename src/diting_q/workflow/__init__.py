# SPDX-License-Identifier: GPL-3.0-only
"""Uniform offline plans and explicit preprocessing / acquisition / estimation.

``prepare`` never submits jobs. ``plan.run(executor)`` calls only the explicitly
supplied ``executor(fully_measured_circuit) -> counts``. Module-level legacy
APIs keep their existing contracts. See docs/WORKFLOW.md for artifact transfer.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import math
from uuid import uuid4

from qiskit import QuantumCircuit

from diting_q import dd, pt
from diting_q._stateprep import state_preparation
from diting_q._validation import positive_int
from diting_q.distributions import canonical_counts
from diting_q.techniques import TECHNIQUE_ORDER, technique_contract, technique_label
from ._adapters import MissingArtifactError, average, checked_options, native_plan

__all__ = ['Technique', 'ExecutionJob', 'WorkflowResult', 'MitigationPlan',
           'MissingArtifactError', 'ArtifactContextError', 'prepare']


class ArtifactContextError(ValueError):
    """This plan needs refreshed context; not proof that a technique cannot run."""


@dataclass(frozen=True)
class Technique:
    name: str
    options: Mapping = field(default_factory=dict)

    def __post_init__(self):
        name = technique_label(self.name)
        if name != 'raw' and name not in TECHNIQUE_ORDER:
            raise ValueError('A Technique describes exactly one technique.')
        if not isinstance(self.options, Mapping):
            raise TypeError('Technique options must be a mapping.')
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'options', deepcopy(dict(self.options)))


@dataclass(frozen=True)
class ExecutionJob:
    id: str
    circuit: QuantumCircuit
    shots: int
    branch: int
    setting: int


@dataclass(frozen=True)
class WorkflowResult:
    value: object
    output_kind: str
    metadata: dict
    resources: dict


class MitigationPlan:
    """Frozen circuit snapshots, one result per job, and a captured reducer.

    Prefer ID-keyed records to detect missing/foreign jobs. Ordered sequences
    are also accepted for offline platforms; their order is the caller's duty.
    Resources describe planned acquisition, never infer shots from probability
    mass and never claim actual resource usage on offline replay.
    """

    def __init__(self, jobs, branches, method, output_kind, metadata, evidence_cost, readout):
        self._jobs = tuple(jobs)
        self._branches = branches
        self._method = method
        self.output_kind = output_kind
        self._metadata = metadata
        self._evidence_cost = evidence_cost
        self._readout = readout

    @property
    def jobs(self):
        return tuple(ExecutionJob(j.id, j.circuit.copy(), j.shots, j.branch, j.setting) for j in self._jobs)

    @property
    def circuits(self):
        return [j.circuit.copy() for j in self._jobs]

    @property
    def metadata(self):
        return deepcopy(self._metadata)

    @property
    def resources(self):
        resources = {'shots': sum(j.shots for j in self._jobs), 'settings': len(self._jobs),
            'gate_shots': sum(j.shots * sum(i.operation.name not in {'measure', 'barrier', 'delay'}
                                          for i in j.circuit.data) for j in self._jobs),
            'peak_qubits': max((j.circuit.num_qubits for j in self._jobs), default=0),
            'max_depth': max((j.circuit.depth() for j in self._jobs), default=0)}
        for key, value in self._evidence_cost.items():
            resources[key] = (max(resources[key], value) if key in {'peak_qubits', 'max_depth'}
                              else resources[key] + value)
        return resources

    def combine_results(self, results):
        if isinstance(results, Mapping):
            expected = {j.id for j in self._jobs}
            if set(results) != expected:
                raise ValueError('Result IDs must match this plan exactly, including duplicate settings.')
            data = [results[j.id] for j in self._jobs]
        else:
            data = list(results)
            if len(data) != len(self._jobs):
                raise ValueError(f'Expected {len(self._jobs)} ordered counts records, got {len(data)}.')
        validated = []
        for job, item in zip(self._jobs, data):
            counts = canonical_counts(item, num_bits=job.circuit.num_clbits)
            if self._readout is not None:
                # Separate mapping/model for every actual job, including VD's 2n width.
                public_job = ExecutionJob(job.id, job.circuit.copy(), job.shots, job.branch, job.setting)
                counts = canonical_counts(self._readout(public_job, dict(counts)),
                                          num_bits=job.circuit.num_clbits)
            validated.append(counts)
        values, offset = [], 0
        for native, final in self._branches:
            count = len(final)
            values.append(native.reduce(validated[offset:offset+count], [c.copy() for c in final]))
            offset += count
        value = average(values, self.output_kind)
        numbers = value.values() if isinstance(value, Mapping) else (value,)
        if any(not math.isfinite(float(v)) for v in numbers):
            raise ValueError('Mitigation returned a nonfinite estimate.')
        metadata = self.metadata
        metadata.update(accuracy_certified=False, quantum_execution_performed_by_combine=False,
                        resource_scope='planned_acquisition_including_declared_evidence_cost')
        return WorkflowResult(value, self.output_kind, metadata, self.resources)

    def run(self, executor):
        """Call executor(circuit)->counts; executor must honor each job's shots.

        Use ``jobs`` and ``combine_results`` when a platform needs per-job options,
        asynchronous submission or serialized records. No backend is inferred.
        """
        if not callable(executor):
            raise TypeError('executor must be callable and return counts/probabilities.')
        data = {j.id: executor(j.circuit.copy()) for j in self._jobs}
        result = self.combine_results(data)
        result.metadata['quantum_execution_performed_by_run'] = True
        return result


def prepare(circuit, technique, *, options=None, artifacts=None, artifact_factory=None,
            preprocess=(), observable=None, output_kind='expectation', shots=1024,
            readout=None, evidence_cost=None, compile_circuit=None, final_artifact_validator=None):
    """Build a uniform counts plan for every current coarse technique.

    ``artifact_factory(branch_circuit) -> mapping`` refreshes circuit-dependent
    materials after PT, before the estimator's experiment design. DD always runs
    on final measured jobs. With DD and a circuit-dependent model, caller must
    supply ``final_artifact_validator(branch, final_circuits, artifacts)->True``
    confirming transfer to those actual jobs. This declaration is recorded, not
    interpreted as a scientific accuracy certificate. A failed declaration is a
    context error, never a coarse family nonexecution certificate.

    ``readout(job, counts)->nonnegative mapping`` is an optional explicit ordered
    postprocessing seam (e.g. REM, then SV). It runs before native estimation.
    Its normalization/projection semantics and calibration costs are caller
    supplied. Applying a preprocessor needs no mitigation-effect boundary.
    ``compile_circuit(measured_circuit)->circuit`` optionally translates final
    experiments to native gates BEFORE DD. It must preserve width, logical
    measurement outcomes, folds and twirl frames; do not use optimizations that
    cancel the experiment design. Its noise-context transfer also needs an
    explicit final_artifact_validator for circuit-dependent estimators.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError('circuit must be a QuantumCircuit.')
    source = state_preparation(circuit)
    positive_int(shots, 'shots')
    if output_kind not in {'expectation', 'distribution'}:
        raise ValueError('output_kind must be expectation or distribution.')
    observable = 'I'*(source.num_qubits-1)+'Z' if observable is None else observable
    if not isinstance(observable, str) or len(observable) != source.num_qubits or set(observable)-set('IXYZ'):
        raise ValueError('observable must be a circuit-width I/X/Y/Z Pauli label.')
    spec = technique if isinstance(technique, Technique) else Technique(technique, options or {})
    if isinstance(technique, Technique) and options is not None:
        raise ValueError('Put options either in Technique or options, not both.')
    pre = [p if isinstance(p, Technique) else Technique(p) for p in preprocess]
    if any(p.name not in {'PT', 'DD'} for p in pre):
        raise ValueError('preprocess accepts PT and DD; estimators require their experiment/data contract.')
    names = [p.name for p in pre]
    if len(set(names)) != len(names) or spec.name in names:
        raise ValueError('Duplicate preprocessing is ambiguous; specify each technique once.')
    if names == ['DD', 'PT']:
        raise ValueError('DD must be last: request preprocess=[PT, DD]. PT after DD invalidates timing.')
    for callback, name in ((artifact_factory, 'artifact_factory'), (readout, 'readout'),
                           (compile_circuit, 'compile_circuit'),
                           (final_artifact_validator, 'final_artifact_validator')):
        if callback is not None and not callable(callback):
            raise TypeError(f'{name} must be callable.')
    if artifacts is not None and not isinstance(artifacts, Mapping):
        raise TypeError('artifacts must be a mapping.')
    if artifact_factory is not None and artifacts is not None:
        raise ValueError('Supply artifacts or artifact_factory, not both.')
    if readout is not None and spec.name == 'REM':
        raise ValueError('Main REM plus readout callback would ambiguously apply readout correction twice.')
    evidence_cost = {} if evidence_cost is None else dict(evidence_cost)
    for key, value in evidence_cost.items():
        if (key not in {'shots', 'gate_shots', 'settings', 'peak_qubits', 'max_depth'}
                or isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError('evidence_cost requires nonnegative integer resource ledger units.')
    dependent = spec.name != 'raw' and technique_contract(spec.name)['circuit_dependent_artifacts']
    if 'PT' in names and dependent and spec.name != 'PEC-model' and artifact_factory is None:
        raise ArtifactContextError('PT requires artifact_factory for circuit-dependent models/training; '
                                   'old instruction indices/features/representations cannot be reused silently.')
    with_dd = 'DD' in names or spec.name == 'DD'
    if (with_dd or compile_circuit is not None) and dependent and final_artifact_validator is None:
        raise ArtifactContextError('Compilation/DD changes final noise context: provide final_artifact_validator '
                                   'for the actual scheduled jobs and supplied effective model/training context.')
    branches = [source]
    for p in pre:
        if p.name == 'PT':
            opts = checked_options(pt.construct_circuits, p.options, excluded={'circuit'})
            branches = [v for c in branches for v in pt.construct_circuits(c, **opts)]
    dd_spec = next((p for p in pre if p.name == 'DD'), None)
    jobs, captured, branch_meta = [], [], []
    plan_id = uuid4().hex
    for b, branch in enumerate(branches):
        supplied = artifact_factory(branch.copy()) if artifact_factory is not None else (artifacts or {})
        if not isinstance(supplied, Mapping):
            raise TypeError('artifact_factory must return a mapping.')
        # Copy containers/circuits without cloning opaque models/Targets or fitted estimators.
        supplied = dict(supplied)
        # Main DD and preprocessing DD share the same final scheduling path,
        # including optional compilation before scheduling.
        native = native_plan(branch.copy(), 'raw' if spec.name == 'DD' else spec.name,
                             {} if spec.name == 'DD' else spec.options,
                             supplied, observable, output_kind)
        final = [c.copy() for c in native.circuits]
        if compile_circuit is not None:
            compiled = []
            for c in final:
                transformed = compile_circuit(c.copy())
                if (not isinstance(transformed, QuantumCircuit) or transformed.parameters
                        or transformed.num_qubits != c.num_qubits or transformed.num_clbits != c.num_clbits):
                    raise ArtifactContextError('Compiler must preserve job width and bind all parameters; '
                                               'use an explicit physical-width preparation/Target.')
                readout_pairs = [(transformed.find_bit(i.qubits[0]).index,
                                  transformed.find_bit(i.clbits[0]).index)
                                 for i in transformed.data if i.operation.name == 'measure']
                if (len(readout_pairs) != c.num_qubits
                        or {q for q, bit in readout_pairs} != set(range(c.num_qubits))
                        or {bit for q, bit in readout_pairs} != set(range(c.num_clbits))):
                    raise ArtifactContextError('Compiler must retain full one-to-one terminal readout.')
                compiled.append(transformed.copy())
            final = compiled
        if with_dd:
            dd_options = dict(dd_spec.options if dd_spec is not None else spec.options)
            if spec.name == 'DD':
                if 'target' in dd_options:
                    raise ValueError('Main DD target belongs in artifacts, not options.')
                if 'target' not in supplied:
                    raise MissingArtifactError('DD requires caller-supplied target.')
                dd_options['target'] = supplied['target']
            if 'target' not in dd_options:
                raise MissingArtifactError('DD preprocessing requires target in its Technique options.')
            checked_options(dd.pad_dynamical_decoupling, dd_options, excluded={'circuit', 'return_details'})
            scheduled = [dd.pad_dynamical_decoupling(c, return_details=True, **dd_options) for c in final]
            final = [c for c, details in scheduled]
            native.metadata['dd_diagnostics'] = [details for c, details in scheduled]
        if dependent and (with_dd or compile_circuit is not None):
            accepted = final_artifact_validator(branch.copy(), [c.copy() for c in final], dict(supplied))
            if accepted is not True:
                raise ArtifactContextError('Final scheduled artifact context was not explicitly accepted.')
            native.metadata['final_artifact_transfer'] = 'caller_declared_not_accuracy_certified'
        for setting, c in enumerate(final):
            jobs.append(ExecutionJob(f'{plan_id}:{len(jobs):06d}', c.copy(), int(shots), b, setting))
        captured.append((native, final))
        branch_meta.append(deepcopy(native.metadata))
    metadata = {'technique': spec.name, 'preprocess': names, 'observable': observable,
                'branches': branch_meta, 'num_branches': len(branches),
                'input_kind': 'counts', 'output_kind': output_kind,
                'stages': ['PT_branches' if 'PT' in names else 'input_preparation',
                           'artifact_refresh', 'experiment_design_and_measurement',
                           'native_compilation' if compile_circuit else 'caller_native_gate_context',
                           'DD_final_scheduling' if with_dd or spec.name == 'DD' else 'ready_for_execution',
                           'external_acquisition', 'readout_callback' if readout else 'counts_validation',
                           'native_estimation', 'PT_branch_average' if 'PT' in names else 'result'],
                'preprocessing_accuracy_gate': False,
                'evidence_cost_declared': bool(evidence_cost),
                'artifact_refresh': 'caller_factory' if artifact_factory else 'caller_supplied',
                'artifact_objects_must_remain_frozen': True,
                'executor_must_preserve_final_circuits_and_measurement_mapping': True}
    return MitigationPlan(jobs, captured, spec.name, output_kind, metadata, evidence_cost, readout)
