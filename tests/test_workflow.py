# SPDX-License-Identifier: GPL-3.0-only
"""Functional cross-family contracts and causally ordered composition tests."""
from itertools import product
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Measure, Parameter
from qiskit.circuit.library import XGate, HGate, RXGate, RYGate, CXGate
from qiskit.quantum_info import Pauli, Statevector, SuperOp
from qiskit.transpiler import InstructionProperties, Target

from diting_q import cdr, ml, pea, pec, rem, techniques, vd, zne
from diting_q.workflow import (ArtifactContextError, MissingArtifactError, Technique, prepare)


def exact_counts(circuit):
    bare = circuit.remove_final_measurements(inplace=False)
    unitary = QuantumCircuit(bare.num_qubits)
    unitary.global_phase = bare.global_phase
    for item in bare.data:
        if item.operation.name not in {'barrier', 'delay'}:
            unitary.append(item.operation, [bare.find_bit(q).index for q in item.qubits])
    return Statevector(unitary).probabilities_dict()


def timing_target(n):
    target = Target(num_qubits=n, dt=1e-9)
    for gate in (XGate(), HGate(), RXGate(Parameter('a')), RYGate(Parameter('b')), Measure()):
        target.add_instruction(gate, {(q,): InstructionProperties(duration=20e-9) for q in range(n)})
    if n > 1:
        target.add_instruction(CXGate(), {(a, b): InstructionProperties(duration=100e-9)
                                        for a in range(n) for b in range(n) if a != b})
    return target


def native_compiler(circuit):
    return transpile(circuit, target=timing_target(circuit.num_qubits),
                     initial_layout=list(range(circuit.num_qubits)),
                     optimization_level=0, seed_transpiler=4)


class IdentityPredictor:
    def predict(self, features):
        return features[:, -3]


def materials(circuit):
    n = circuit.num_qubits
    reps, seen = [], set()
    for item in circuit.data:
        if item.operation.name in {'barrier', 'measure'}:
            continue
        key = (item.operation.name, tuple(item.operation.params))
        if key in seen:
            continue
        seen.add(key)
        gate = QuantumCircuit(len(item.qubits))
        gate.append(item.operation, range(len(item.qubits)))
        reps.append(pec.fit_channel_representation(gate, [pec.NoisyOperation(gate, SuperOp(gate).data)]))
    training = []
    for a in (.2, 1., 2.3):
        c = QuantumCircuit(n)
        c.ry(a, 0)
        training.append(c)
    iz = 'I'*(n-1)+'Z'
    return {
        'REM': {'assignment_matrices': [np.eye(2)]*n},
        'DD': {'target': timing_target(n)}, 'PEC': {'representations': reps},
        'PEC-model': {'noise_level': 0.},
        'CDR': {'training_circuits': training, 'ideal_results': list(np.cos([.2, 1., 2.3]))},
        'ML': {'model': IdentityPredictor(), 'noise_profile': ml.NoiseProfile({})},
        'SV': {'selection': {'symmetries': [iz], 'sectors': [1]}},
        'PEA': {'noise_models': {0: pea.PauliLindbladNoise(('X',), (0.,))}},
        'TEM': {'noise_models': {}},
        'QSE': {'check_operators': ['I'*n, iz], 'hamiltonian': {iz: -1.}},
    }


@pytest.fixture
def circuit():
    c = QuantumCircuit(2)
    c.x([0, 1])
    c.ry(.7, 0)
    c.cx(0, 1)
    c.barrier()
    for _ in range(10):
        c.x(0)
    return c


@pytest.mark.parametrize('method', techniques.TECHNIQUE_ORDER)
def test_all_thirteen_with_one_counts_executor(method, circuit):
    options = {
        'ZNE': {'scale_factors': [1., 3.], 'num_to_average': 3, 'random_state': 4},
        'PT': {'num_circuits': 3, 'random_state': 3},
        'PEC': {'num_samples': 4, 'random_state': 3},
        'PEC-model': {'num_samples': 4, 'random_state': 3},
        'PEA': {'scale_factors': [1., 3.], 'num_samples': 4, 'random_state': 3},
        'TEM': {'measurement_bases': [''.join(p) for p in product('XYZ', repeat=2)]},
    }.get(method, {})
    before = circuit.copy()
    plan = prepare(circuit, method, options=options, artifacts=materials(circuit).get(method, {}), shots=37)
    assert circuit == before
    assert plan.metadata['input_kind'] == 'counts'
    expected = (1. if method in {'QSE', 'SV'} else
                float(Statevector(circuit).expectation_value(Pauli('IZ')).real))
    result = plan.run(exact_counts)
    assert result.value == pytest.approx(expected, abs=1e-7)
    assert result.output_kind == 'expectation'
    assert not result.metadata['accuracy_certified']
    assert result.resources['shots'] == 37*len(plan.jobs)
    assert result.resources['peak_qubits'] == (4 if method == 'VD' else 2)


def test_raw_distribution_preserves_bit_order(circuit):
    result = prepare(circuit, 'raw', output_kind='distribution').run(exact_counts)
    assert result.value == pytest.approx(exact_counts(circuit))


@pytest.mark.parametrize('axis,angle,gate', [('X', .8, 'ry'), ('Y', .8, 'rx'), ('Z', .8, 'ry')])
def test_measurement_conversion_xyz(axis, angle, gate):
    c = QuantumCircuit(1)
    getattr(c, gate)(angle, 0)
    for method in ('raw', 'REM', 'PT', 'ZNE', 'ML'):
        plan = prepare(c, method, observable=axis, artifacts=materials(c).get(method, {}))
        assert plan.run(exact_counts).value == pytest.approx(float(Statevector(c).expectation_value(Pauli(axis)).real))


@pytest.mark.parametrize('method', techniques.TECHNIQUE_ORDER)
@pytest.mark.parametrize('observable', ['X', 'Y', 'Z', 'I'])
def test_every_technique_pauli_counts_contract(method, observable):
    c = QuantumCircuit(1)
    c.ry(.7, 0)
    c.rz(.4, 0)
    supplied = materials(c).get(method, {})
    if method == 'SV':
        supplied = {'selection': {'symmetries': ['I']}}
    elif method == 'QSE':
        supplied = {'check_operators': ['I'], 'hamiltonian': {'I': 1.}}
    elif method == 'CDR':
        # Independent training states with observable-specific labels; never
        # borrow the target's ideal value as a regression training label.
        training = []
        for a, b in ((.1, .2), (1.4, 1.), (2.3, 2.)):
            t = QuantumCircuit(1)
            t.ry(a, 0)
            t.rz(b, 0)
            training.append(t)
        supplied = {'training_circuits': training, 'ideal_results': [
            float(Statevector(t).expectation_value(Pauli(observable)).real) for t in training]}
    options = {
        'ZNE': {'scale_factors': [1., 3.]},
        'PEC': {'num_samples': 2, 'random_state': 7},
        'PEC-model': {'num_samples': 2, 'random_state': 7},
        'PEA': {'scale_factors': [1., 3.], 'num_samples': 2, 'random_state': 7},
        'TEM': {'measurement_bases': ['X', 'Y', 'Z']},
        'CDR': {'fit_function': cdr.linear_fit_function_no_intercept} if observable == 'I' else {},
    }.get(method, {})
    result = prepare(c, method, observable=observable, options=options, artifacts=supplied,
                     compile_circuit=native_compiler if method == 'DD' else None).run(exact_counts)
    assert result.value == pytest.approx(float(Statevector(c).expectation_value(Pauli(observable)).real), abs=1e-7)


def test_zne_multisample_offline_matches_convenience_and_validates_raw_data():
    c = QuantumCircuit(1)
    c.ry(.6, 0)
    args = {'scale_factors': [1., 3.], 'num_to_average': 3, 'random_state': 7}
    values = [.8, .7, .9, .6, .5, .7]
    it = iter(values)
    direct = zne.execute_with_zne(c, lambda c: next(it), **args)
    assert zne.combine_results([1., 3.], values, num_to_average=3) == pytest.approx(direct)
    with pytest.raises(ValueError):
        zne.combine_results([1., 3.], values, num_to_average=2)
    with pytest.raises(ValueError):
        zne.combine_results([1., 3.], [1., float('nan'), 2., 3.], num_to_average=2)


def test_zne_uses_realized_folding_scales_and_rejects_collapsed_scales():
    c = QuantumCircuit(1)
    c.x(0)

    def unused_executor(_):
        pytest.fail('Duplicate folding scales must be rejected before execution.')

    with pytest.raises(ValueError, match='duplicate fold weights'):
        zne.execute_with_zne(c, unused_executor, scale_factors=[1, 2, 3])
    with pytest.raises(ValueError, match='duplicate fold weights'):
        prepare(c, 'ZNE', observable='Z', options={'scale_factors': [1, 2, 3]})
    with pytest.raises(ValueError, match='distinct scales'):
        zne.richardson_extrapolate([1, 1, 3], [.9, .9, .7])

    factors = [1, 2.5, 5]
    circuits = zne.construct_circuits(c, factors)
    assert zne.fold_weight_scales(circuits) == pytest.approx([1, 3, 5])
    assert zne.execute_with_zne(c, lambda job: 1 - .1 * job.size(),
                                scale_factors=factors) == pytest.approx(1.)
    plan = prepare(c, 'ZNE', observable='Z', options={'scale_factors': factors})

    def counts(job):
        expectation = 1 - .1 * job.count_ops()['x']
        return {'0': (1 + expectation) / 2, '1': (1 - expectation) / 2}

    assert plan.run(counts).value == pytest.approx(1.)


def test_pt_zne_dd_readout_order_and_resources(circuit):
    seen = []
    def readout(job, counts):
        assert job.circuit.num_clbits == 2
        assert 'diting_q_dd' in job.circuit.metadata
        seen.append(job.id)
        return counts
    pre = [Technique('PT', {'num_circuits': 3, 'random_state': 3}),
           Technique('DD', {'target': timing_target(2)})]
    plan = prepare(circuit, 'ZNE', options={'scale_factors': [1., 3.], 'num_to_average': 2},
                   preprocess=pre, readout=readout, shots=100, compile_circuit=native_compiler,
                   evidence_cost={'shots': 200, 'settings': 2})
    assert plan.metadata['num_branches'] == 3
    assert len(plan.jobs) == 12
    assert plan.resources['shots'] == 1400
    assert plan.resources['settings'] == 14
    assert plan.run(exact_counts).value == pytest.approx(float(Statevector(circuit).expectation_value(Pauli('IZ')).real))
    assert len(seen) == 12
    stages = plan.metadata['stages']
    assert stages.index('DD_final_scheduling') < stages.index('external_acquisition')
    assert stages.index('readout_callback') < stages.index('native_estimation')


def test_preprocessing_has_no_accuracy_gate_and_no_twirl_is_valid():
    c = QuantumCircuit(1)
    c.x(0)
    plan = prepare(c, 'PT', output_kind='distribution', options={'num_circuits': 12})
    assert len(plan.jobs) == 1
    assert plan.run(exact_counts).value['1'] == pytest.approx(1.)
    assert plan.metadata['preprocessing_accuracy_gate'] is False
    for name in ('PT', 'DD'):
        assert techniques.technique_contract(name)['accuracy_boundary_required_for_application'] is False


def test_main_dd_compiles_before_scheduling():
    c = QuantumCircuit(2)
    c.y(0)  # Not directly supported by the timing Target.
    c.cx(0, 1)
    plan = prepare(c, 'DD', artifacts={'target': timing_target(2)},
                   compile_circuit=native_compiler)
    assert plan.metadata['stages'].index('native_compilation') < plan.metadata['stages'].index('DD_final_scheduling')
    assert plan.run(exact_counts).value == pytest.approx(-1.)


def test_compilation_checks_real_folded_jobs_and_terminal_readout():
    prep = QuantumCircuit(1)
    prep.x(0)
    clean = prepare(prep, 'raw').circuits[0]
    with pytest.raises(ArtifactContextError, match='identical to a different noise scale'):
        prepare(prep, 'ZNE', compile_circuit=lambda c: clean)
    plan = prepare(prep, 'ZNE', compile_circuit=native_compiler)
    assert plan.metadata['branches'][0]['compiled_gate_counts'] == [1, 3, 5]

    def move_gate_after_measurement(circuit):
        circuit.x(0)
        return circuit

    with pytest.raises(ArtifactContextError, match='terminal readout'):
        prepare(prep, 'raw', compile_circuit=move_gate_after_measurement)


def test_matched_baseline_uses_unmodified_scale_one_samples_and_reports_cost_separately():
    prep = QuantumCircuit(1)
    prep.x(0)
    plan = prepare(prep, 'ZNE', options={'scale_factors': (3, 1), 'num_to_average': 2},
                   readout=lambda job, counts: {'0': 1.}, shots=20,
                   evidence_cost={'shots': 50, 'settings': 2})
    result = plan.combine_results([{'0': 20}, {'0': 20}, {'0': 4, '1': 16}, {'0': 6, '1': 14}])
    assert result.value == pytest.approx(1.)
    assert result.metadata['matched_baseline']['value'] == pytest.approx(-.5)
    assert result.metadata['resource_breakdown']['execution']['shots'] == 80
    assert result.metadata['resource_breakdown']['declared_evidence']['shots'] == 50
    assert result.resources['shots'] == 130


def test_m3_workflow_uses_sparse_unprojected_pauli_expectation():
    width = 100
    assignment = np.array([[.9, .1], [.1, .9]])
    model = rem.MThreeMitigation()
    model.calibrate(range(width), assignment_matrices=[assignment] + [np.eye(2)]*(width-1))
    prep = QuantumCircuit(width)
    counts = {'0'*width: 98, '0'*(width-1)+'1': 2}
    result = prepare(prep, 'REM', observable='I'*(width-1)+'X',
                     artifacts={'mitigator': model}).combine_results([counts])
    assert result.value == pytest.approx(.96/.8)
    assert result.metadata['matched_baseline']['value'] == pytest.approx(.96)
    assert result.metadata['branches'][0]['readout_estimator'] == 'native_unprojected_expectation'


def test_pauli_vd_guard_stops_before_numerator_in_both_interfaces():
    prep = QuantumCircuit(1)
    prep.h(0)
    plan = prepare(prep, 'VD', observable='X', options={'min_denominator': .2})
    seen = []

    def executor(job):
        seen.append(job.metadata['diting_q_vd']['role'])
        return {'000': 51, '100': 49}

    with pytest.raises(vd.UnstableNormalizationError):
        plan.run(executor)
    with pytest.raises(vd.UnstableNormalizationError):
        vd.execute_with_vd(prep, executor, observable='X', min_denominator=.2)
    assert seen == ['denominator', 'denominator']
    assert plan.check_first_result(plan.jobs[0].id, {'000': 80, '100': 20}) == pytest.approx(.6)


def test_workflow_diagonal_tem_and_required_dd_insertions():
    prep = QuantumCircuit(1)
    prep.h(0)
    plan = prepare(prep, 'TEM', observable='X', options={'measurement_design': 'pauli_diagonal'},
                   artifacts={'noise_models': {}})
    assert len(plan.jobs) == 1
    result = plan.run(exact_counts)
    assert result.value == pytest.approx(1.)
    assert result.metadata['matched_baseline']['value'] == pytest.approx(1.)
    with pytest.raises(ArtifactContextError, match='DD inserted no sequences'):
        prepare(prep, 'DD', artifacts={'target': timing_target(1)},
                options={'require_insertions': True})


def test_model_indices_refreshed_after_pt(circuit):
    with pytest.raises(ArtifactContextError, match='artifact_factory'):
        prepare(circuit, 'PEA', preprocess=['PT'], artifacts=materials(circuit)['PEA'])
    branches = []
    def factory(branch):
        branches.append(branch.copy())
        # Locate a gate on the actual transformed circuit, not an old instruction index.
        index = next(i for i, item in enumerate(branch.data) if item.operation.name == 'cx')
        return {'noise_models': {index: pea.PauliLindbladNoise(('XX',), (0.,))}}
    plan = prepare(circuit, 'PEA', preprocess=[Technique('PT', {'num_circuits': 3, 'random_state': 2})],
                   artifact_factory=factory, options={'scale_factors': [1., 3.], 'num_samples': 2})
    assert len(branches) == 3
    assert plan.run(exact_counts).value == pytest.approx(float(Statevector(circuit).expectation_value(Pauli('IZ')).real))


def test_dd_requires_explicit_model_transfer_and_receives_actual_jobs(circuit):
    dd = Technique('DD', {'target': timing_target(2)})
    with pytest.raises(ArtifactContextError, match='final_artifact_validator'):
        prepare(circuit, 'TEM', preprocess=[dd], artifacts={'noise_models': {}})
    accepted = []
    def validate(branch, final, artifacts):
        assert len(final) == 9
        assert all(c.metadata.get('diting_q_dd') for c in final)
        accepted.extend(final)
        return True
    plan = prepare(circuit, 'TEM', preprocess=[dd], artifacts={'noise_models': {}},
                   options={'measurement_bases': [''.join(p) for p in product('XYZ', repeat=2)]},
                   final_artifact_validator=validate, compile_circuit=native_compiler)
    assert len(accepted) == 9
    assert plan.run(exact_counts).value == pytest.approx(float(Statevector(circuit).expectation_value(Pauli('IZ')).real))
    assert plan.metadata['branches'][0]['final_artifact_transfer'] == 'caller_declared_not_accuracy_certified'
    with pytest.raises(ArtifactContextError):
        prepare(circuit, 'ML', preprocess=[dd], artifacts=materials(circuit)['ML'],
                final_artifact_validator=lambda *args: False)


def test_readout_uses_vd_actual_two_copy_width_before_ratio(circuit):
    widths = []
    def callback(job, counts):
        widths.append(job.circuit.num_qubits)
        return counts
    result = prepare(circuit, 'VD', readout=callback).run(exact_counts)
    assert widths == [4]
    assert result.value == pytest.approx(float(Statevector(circuit).expectation_value(Pauli('IZ')).real))


def test_job_ids_and_snapshot_isolation(circuit):
    plan = prepare(circuit, 'ZNE')
    data = {j.id: exact_counts(j.circuit) for j in plan.jobs}
    expected = plan.combine_results(data).value
    circuit.x(0)
    job = plan.jobs[0]
    job.circuit.x(0)
    plan.metadata['technique'] = 'corrupted'
    assert plan.combine_results(data).value == expected
    other = prepare(circuit, 'ZNE')
    with pytest.raises(ValueError, match='IDs'):
        other.combine_results(data)
    with pytest.raises(ValueError):
        plan.combine_results(list(data.values())[:-1])
    with pytest.raises(TypeError):
        plan.combine_results([1.]*len(plan.jobs))


def test_invalid_compositions_fail_before_executor_and_missing_is_not_impossibility(circuit):
    with pytest.raises(ValueError, match='DD must be last'):
        prepare(circuit, 'ZNE', preprocess=['DD', 'PT'])
    with pytest.raises(MissingArtifactError):
        prepare(circuit, 'ML')
    with pytest.raises(ValueError, match='Unknown ZNE options'):
        prepare(circuit, 'ZNE', options={'unsupported_option': 1})
    with pytest.raises(ValueError, match='twice'):
        prepare(circuit, 'REM', readout=lambda job, counts: counts)
    with pytest.raises(ValueError, match='XYZ'):
        prepare(circuit, 'TEM', artifacts={'noise_models': {}}, options={'measurement_bases': ['ZZ']})


def test_rem_unprojected_expectation_preserved():
    c = QuantumCircuit(1)
    plan = prepare(c, 'REM', artifacts={'assignment_matrices': [[[.9, .1], [.1, .9]]]})
    assert plan.combine_results([{'0': 100}]).value == pytest.approx(1.25)


@pytest.mark.parametrize('name', ['InverseConfusionMatrixMitigation', 'MThreeMitigation',
    'TensoredMitigation', 'IBUMitigation', 'CompleteMatrixMitigation', 'BayesianMitigation', 'CTMPMitigation'])
def test_every_native_readout_class_uses_same_plan(name):
    model = getattr(rem, name)()
    calibration = [{'0': 9000, '1': 1000}, {'0': 1500, '1': 8500}]
    if name in {'CompleteMatrixMitigation', 'BayesianMitigation'}:
        model.calibrate([0], counts_list=calibration, labels=['0', '1'])
    elif name == 'CTMPMitigation':
        model.calibrate([0], calibration_counts=dict(zip(['0', '1'], calibration)))
    else:
        model.calibrate([0], assignment_matrices=[[[.9, .15], [.1, .85]]])
    plan = prepare(QuantumCircuit(1), 'REM', artifacts={'mitigator': model}, output_kind='distribution')
    value = plan.combine_results([{'0': 4500, '1': 5500}]).value
    assert value['0'] == pytest.approx(.4, abs=.001)


def test_ml_encodes_actual_final_scheduled_circuit(circuit, monkeypatch):
    from diting_q.ml import ml as implementation
    original = implementation.encode_features
    seen = []
    def capture(actual, *args, **kwargs):
        seen.append(actual.copy())
        return original(actual, *args, **kwargs)
    monkeypatch.setattr(implementation, 'encode_features', capture)
    plan = prepare(circuit, 'ML', artifacts=materials(circuit)['ML'],
        preprocess=[Technique('DD', {'target': timing_target(2)})],
        final_artifact_validator=lambda branch, final, artifacts: True)
    plan.run(exact_counts)
    assert len(seen) == 1
    assert seen[0] == plan.jobs[0].circuit
    assert seen[0].metadata['diting_q_dd']['inserted_sequences'] > 0


def test_qse_and_sv_rules_are_frozen_after_preparation(circuit):
    artifacts = materials(circuit)
    plans = {m: prepare(circuit, m, artifacts=artifacts[m]) for m in ('QSE', 'SV')}
    expected = {m: p.run(exact_counts).value for m, p in plans.items()}
    artifacts['QSE']['check_operators'].clear()
    artifacts['QSE']['hamiltonian'].clear()
    artifacts['SV']['selection']['symmetries'].clear()
    artifacts['SV']['selection']['sectors'].clear()
    for m, p in plans.items():
        assert p.run(exact_counts).value == expected[m]


def test_pec_model_provenance_and_phase_roles(circuit):
    plan = prepare(circuit, 'PEC-model', artifacts={'noise_level': .001},
                   options={'num_samples': 3, 'random_state': 1})
    assert plan.metadata['branches'][0]['representation_sources'] == ['depolarizing_model']
    reps = pec.represent_operations_in_circuit_with_global_depolarizing_noise(circuit, .001)
    with pytest.raises(ValueError, match='PEC-model'):
        prepare(circuit, 'PEC', artifacts={'representations': reps}, options={'num_samples': 3})
    for name in techniques.TECHNIQUE_ORDER:
        contract = techniques.technique_contract(name)
        assert contract['application_does_not_certify_accuracy']
    for name in ('VD', 'QSE', 'TEM'):
        assert techniques.technique_contract(name)['dedicated_measurements']
        assert 'experiment_design' in techniques.technique_contract(name)['roles']
