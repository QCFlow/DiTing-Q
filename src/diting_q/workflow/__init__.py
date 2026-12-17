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
from ._moments import StateLimitError, UnsupportedOutputError, diagonal_labels, project

__all__ = ['Technique', 'ExecutionJob', 'WorkflowResult', 'MitigationPlan',
           'MissingArtifactError', 'ArtifactContextError', 'UnsupportedOutputError',
           'StateLimitError', 'prepare', 'preflight', 'Preflight']


class ArtifactContextError(ValueError):
    """Refresh the model or calibration for the transformed circuits."""


def _validate_terminal_readout(circuit):
    measured, classical = set(), set()
    for inst in circuit.data:
        if inst.operation.name == 'measure':
            qubit, bit = inst.qubits[0], inst.clbits[0]
            if qubit in measured or bit in classical:
                break
            measured.add(qubit)
            classical.add(bit)
        elif inst.operation.name not in {'barrier', 'delay'}:
            if measured.intersection(inst.qubits) or inst.clbits:
                break
    else:
        if len(measured) == circuit.num_qubits == len(classical) == circuit.num_clbits:
            return
    raise ArtifactContextError('Compiler must retain full one-to-one terminal readout.')


def _fold_structure(circuit):
    # Compare actual instruction sequences, not filenames, fold metadata or
    # classical/register names. Barriers themselves do not amplify gate noise.
    return tuple((inst.operation, tuple(circuit.find_bit(q).index for q in inst.qubits),
                  tuple(circuit.find_bit(b).index for b in inst.clbits))
                 for inst in circuit.data if inst.operation.name != 'barrier')


def _validate_zne_folds(native, compiled):
    scales = native.metadata['fit_scale_factors']
    repeats = native.metadata['repeats_per_scale']
    previous = []
    for i, circuit in enumerate(compiled):
        scale = scales[i // repeats]
        structure = _fold_structure(circuit)
        if any(other != scale and shape == structure for other, shape in previous):
            raise ArtifactContextError(f'Compiler made ZNE setting {i} identical to a different '
                                       'noise scale; preserve the folded instructions.')
        previous.append((scale, structure))
    native.metadata['compiled_fold_check'] = 'distinct_instruction_sequences_across_scales'
    native.metadata['compiled_gate_counts'] = [
        sum(i.operation.name not in {'barrier', 'delay', 'measure'} for i in c.data)
        for c in compiled]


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
    Resources describe the planned acquisition, including during offline replay.
    Use platform logs for actual shot counts.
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

    def _execution_resources(self):
        return {'shots': sum(j.shots for j in self._jobs), 'settings': len(self._jobs),
            'gate_shots': sum(j.shots * sum(i.operation.name not in {'measure', 'barrier', 'delay'}
                                          for i in j.circuit.data) for j in self._jobs),
            'peak_qubits': max((j.circuit.num_qubits for j in self._jobs), default=0),
            'max_depth': max((j.circuit.depth() for j in self._jobs), default=0)}

    @property
    def resources(self):
        resources = self._execution_resources()
        for key, value in self._evidence_cost.items():
            resources[key] = (max(resources[key], value) if key in {'peak_qubits', 'max_depth'}
                              else resources[key] + value)
        return resources

    def _validate_result(self, job, item):
        raw = canonical_counts(item, num_bits=job.circuit.num_clbits)
        if self._readout is None:
            return raw, raw
        public_job = ExecutionJob(job.id, job.circuit.copy(), job.shots, job.branch, job.setting)
        corrected = canonical_counts(self._readout(public_job, dict(raw)),
                                     num_bits=job.circuit.num_clbits)
        return raw, corrected

    def check_first_result(self, job_id, counts):
        """Run the acquisition guard for a first setting, using its readout callback.

        Asynchronous callers can check a Pauli VD purity job before submitting
        its numerator. The guard returns the estimated purity or raises.
        """
        job = next((j for j in self._jobs if j.id == job_id), None)
        if job is None or job.setting != 0:
            raise ValueError('Expected the ID of a first setting in this plan.')
        guard = self._branches[job.branch][0].first_result_guard
        if guard is None:
            raise ValueError('This setting has no acquisition guard.')
        return guard(self._validate_result(job, counts)[1])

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
        return self._reduce([self._validate_result(job, item) for job, item in zip(self._jobs, data)])

    def _reduce(self, records):
        values, offset = [], 0
        baseline_values = []
        for native, final in self._branches:
            count = len(final)
            branch_records = records[offset:offset+count]
            raw = [r[0] for r in branch_records]
            corrected = [r[1] for r in branch_records]
            values.append(native.reduce(corrected, [c.copy() for c in final]))
            if native.baseline is not None:
                baseline_values.append(native.baseline(raw))
            offset += count
        value = average(values, self.output_kind)
        numbers = value.values() if isinstance(value, Mapping) else (value,)
        if any(not math.isfinite(float(v)) for v in numbers):
            raise ValueError('Mitigation returned a nonfinite estimate.')
        metadata = self.metadata
        if metadata['distribution_strategy'] == 'diagonal_moments':
            value, metadata['reconstruction'] = project(value)
        metadata.update(accuracy_certified=False, quantum_execution_performed_by_combine=False,
                        resource_scope='planned_acquisition_including_declared_evidence_cost',
                        resource_breakdown={'execution': self._execution_resources(),
                                            'declared_evidence': dict(self._evidence_cost)})
        if len(baseline_values) == len(self._branches):
            metadata['matched_baseline'] = {
                'value': average(baseline_values, self.output_kind),
                'scope': 'same_jobs_before_readout_callback_and_estimation',
                'includes_circuit_preprocessing': bool(metadata['preprocess']
                                                       or self._method in {'PT', 'DD'}),
            }
        return WorkflowResult(value, self.output_kind, metadata, self.resources)

    def run(self, executor):
        """Call executor(circuit)->counts; executor must honor each job's shots.

        Use ``jobs`` and ``combine_results`` when a platform needs per-job options,
        asynchronous submission or serialized records. No backend is inferred.
        """
        if not callable(executor):
            raise TypeError('executor must be callable and return counts/probabilities.')
        records = []
        for job in self._jobs:
            item = self._validate_result(job, executor(job.circuit.copy()))
            guard = self._branches[job.branch][0].first_result_guard
            if job.setting == 0 and guard is not None:
                guard(item[1])
            records.append(item)
        result = self._reduce(records)
        result.metadata['quantum_execution_performed_by_run'] = True
        return result


def prepare(circuit, technique, *, options=None, artifacts=None, artifact_factory=None,
            preprocess=(), observable=None, output_kind='expectation', shots=1024,
            readout=None, evidence_cost=None, compile_circuit=None, final_artifact_validator=None,
            distribution_max_states=None):
    """Build a measured-circuit plan for any supported technique.

    For computational-basis distributions from scalar estimators set
    distribution_max_states explicitly. This opts into all diagonal moments,
    with an upper limit of 4096 states. Native distributions need no opt-in.

    ``artifact_factory(branch_circuit) -> mapping`` refreshes circuit-dependent
    materials after PT, before the estimator's experiment design. DD always runs
    on final measured jobs. With DD and a circuit-dependent model, caller must
    supply ``final_artifact_validator(branch, final_circuits, artifacts)->True``
    confirming that the model applies to the scheduled jobs. If validation
    fails, refresh the artifacts and rebuild the plan.

    ``readout(job, counts)->nonnegative mapping`` is an optional explicit ordered
    postprocessing seam (e.g. REM, then SV). It runs before native estimation.
    Its normalization/projection semantics and calibration costs are caller
    supplied.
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
    spec = technique if isinstance(technique, Technique) else Technique(technique, {} if options is None else options)
    strategy = diagonal = None
    if output_kind == 'distribution':
        strategy = ('native' if spec.name == 'raw'
                    else technique_contract(spec.name)['distribution_strategy'])
        if strategy == 'diagonal_moments':
            diagonal = diagonal_labels(source.num_qubits, distribution_max_states, spec.name)
        elif distribution_max_states is not None:
            positive_int(distribution_max_states, 'distribution_max_states')
            if 2**source.num_qubits > distribution_max_states:
                raise StateLimitError('Distribution exceeds distribution_max_states.')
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
                             supplied, observable, output_kind, diagonal)
        final = [c.copy() for c in native.circuits]
        if compile_circuit is not None:
            compiled = []
            for c in final:
                transformed = compile_circuit(c.copy())
                if (not isinstance(transformed, QuantumCircuit) or transformed.parameters
                        or transformed.num_qubits != c.num_qubits or transformed.num_clbits != c.num_clbits):
                    raise ArtifactContextError('Compiler must preserve job width and bind all parameters; '
                                               'use an explicit physical-width preparation/Target.')
                _validate_terminal_readout(transformed)
                compiled.append(transformed.copy())
            final = compiled
            if spec.name == 'ZNE' and native.metadata['scale_source'] == 'fold_weight_ratio':
                _validate_zne_folds(native, final)
        if with_dd:
            dd_options = dict(dd_spec.options if dd_spec is not None else spec.options)
            if spec.name == 'DD':
                if 'target' in dd_options:
                    raise ValueError('Main DD target belongs in artifacts, not options.')
                if supplied.get('target') is None:
                    raise MissingArtifactError('DD requires caller-supplied target.')
                dd_options['target'] = supplied['target']
            if dd_options.get('target') is None:
                raise MissingArtifactError('DD preprocessing requires target in its Technique options.')
            require_insertions = dd_options.pop('require_insertions', False)
            if not isinstance(require_insertions, bool):
                raise TypeError('DD require_insertions must be a bool.')
            checked_options(dd.pad_dynamical_decoupling, dd_options, excluded={'circuit', 'return_details'})
            scheduled = [dd.pad_dynamical_decoupling(c, return_details=True, **dd_options) for c in final]
            final = [c for c, details in scheduled]
            native.metadata['dd_diagnostics'] = [details for c, details in scheduled]
            no_insertions = [i for i, (_, d) in enumerate(scheduled) if not d['inserted_sequences']]
            native.metadata['dd_settings_without_insertions'] = no_insertions
            if require_insertions and no_insertions:
                raise ArtifactContextError(f'DD inserted no sequences in settings {no_insertions}.')
        if dependent and (with_dd or compile_circuit is not None):
            accepted = final_artifact_validator(branch.copy(), [c.copy() for c in final], dict(supplied))
            if accepted is not True:
                raise ArtifactContextError('Final scheduled artifact context was not explicitly accepted.')
            native.metadata['final_artifact_transfer'] = 'caller_declared_not_accuracy_certified'
        for setting, c in enumerate(final):
            jobs.append(ExecutionJob(f'{plan_id}:{len(jobs):06d}', c.copy(), int(shots), b, setting))
        captured.append((native, final))
        branch_meta.append(deepcopy(native.metadata))
    metadata = {'technique': spec.name, 'preprocess': names,
                'observable': observable if output_kind == 'expectation' else None,
                'distribution_strategy': strategy, 'distribution_max_states': distribution_max_states,
                'diagonal_moments': len(diagonal) if diagonal else 0,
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


@dataclass(frozen=True)
class Preflight:
    """Decision for this allocation only; reuse plan to preserve random settings."""
    can_run: bool
    reasons: tuple
    resources: dict | None = None
    plan: MitigationPlan | None = None


def preflight(circuit, technique, *, budget=None, access=None, **kwargs):
    """Check offline planning and declared constraints, never submit jobs.

    With no access argument check local planning only. Explicit access requires
    execute and (for DD) scheduled_execution. Missing limits are unbounded.
    """
    from qiskit.exceptions import QiskitError
    limits = {} if budget is None else budget
    if not isinstance(limits, Mapping) or any(
            k not in {'shots', 'gate_shots', 'settings', 'peak_qubits', 'max_depth'}
            or isinstance(v, bool) or not isinstance(v, int) or v < 0 for k, v in limits.items()):
        raise ValueError('budget requires nonnegative integers in known resource units.')
    if access is not None and (not isinstance(access, Mapping) or any(
            k not in {'execute', 'scheduled_execution'} or not isinstance(v, bool)
            for k, v in access.items())):
        raise ValueError('access requires boolean execution capabilities.')
    try:
        plan = prepare(circuit, technique, **kwargs)
    except (ValueError, TypeError, QiskitError) as exc:
        code = {UnsupportedOutputError: 'unsupported_output', StateLimitError: 'state_limit',
                MissingArtifactError: 'missing_artifact', ArtifactContextError: 'artifact_context'
                }.get(type(exc), 'invalid_configuration')
        return Preflight(False, ({'code': code, 'detail': str(exc)},))
    reasons = []
    resources = plan.resources
    if access is not None and resources['settings']:
        if not access.get('execute'):
            reasons.append({'code': 'execution_unavailable'})
        if 'DD_final_scheduling' in plan.metadata['stages'] and not access.get('scheduled_execution'):
            reasons.append({'code': 'schedule_unavailable'})
    for key, limit in limits.items():
        if resources[key] > limit:
            reasons.append({'code': 'resource_exceeded', 'unit': key,
                            'required': resources[key], 'available': limit})
    return Preflight(not reasons, tuple(reasons), resources, None if reasons else plan)
