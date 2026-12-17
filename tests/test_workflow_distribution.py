# SPDX-License-Identifier: GPL-3.0-only
import pytest
from qiskit import QuantumCircuit
from diting_q.techniques import TECHNIQUE_ORDER, technique_contract
from diting_q.workflow import preflight
from test_workflow import materials, exact_counts


@pytest.mark.parametrize('method', TECHNIQUE_ORDER)
def test_joint_correlations(method):
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    art = materials(circuit).get(method, {})
    if method == 'SV':
        art = {'selection': {'symmetries': ['ZZ'], 'sectors': [1]}}
    if method == 'QSE':
        art = {'check_operators': ['II'], 'hamiltonian': {'IZ': -1.}}
    if method == 'CDR':
        training = [QuantumCircuit(2) for _ in range(4)]
        for i, qc in enumerate(training):
            for q in range(2):
                if i >> q & 1:
                    qc.x(q)
        art = {'training_circuits': training,
               'ideal_distributions': [exact_counts(c) for c in training]}
    options = {'num_samples': 3, 'random_state': 9} if method in {'PEC', 'PEC-model', 'PEA'} else {}
    if method == 'TEM':
        options = {'measurement_design': 'pauli_diagonal'}
    if method == 'PT':
        options = {'num_circuits': 3, 'random_state': 9}
    check = preflight(circuit, method, output_kind='distribution', artifacts=art,
                      options=options, distribution_max_states=4)
    assert check.can_run, check.reasons
    result = check.plan.run(exact_counts)
    assert sum(result.value.values()) == pytest.approx(1.)
    assert all(v >= 0 for v in result.value.values())
    assert result.resources == check.resources
    assert result.metadata['distribution_strategy'] == technique_contract(method)['distribution_strategy']
    assert [result.value.get(k, 0.) for k in ('00', '01', '10', '11')] == pytest.approx(
        [.5, 0., 0., .5], abs=1e-7)


def test_preflight_and_projection():
    circuit = QuantumCircuit(2)
    circuit.x(0)
    kwargs = dict(output_kind='distribution', options={'scale_factors': [1., 3.]},
                  evidence_cost={'shots': 7}, shots=10)
    assert preflight(circuit, 'ZNE', **kwargs).reasons[0]['code'] == 'unsupported_output'
    assert preflight(circuit, 'ZNE', distribution_max_states=3, **kwargs).reasons[0]['code'] == 'state_limit'
    kwargs['distribution_max_states'] = 4
    check = preflight(circuit, 'ZNE', budget={'shots': 26}, **kwargs)
    assert not check.can_run and check.plan is None and check.resources['shots'] == 27
    result = preflight(circuit, 'ZNE', budget={'shots': 27}, **kwargs).plan.combine_results(
        [{'01': 10}, {'10': 10}])
    assert result.value['01'] == pytest.approx(1.)
    assert result.metadata['reconstruction']['negative_mass'] == pytest.approx(.5)
    assert result.metadata['reconstruction']['projection_l1'] == pytest.approx(1.)


def test_pec_rejects_irrelevant_or_empty_bank_and_reports_partial_coverage():
    circuit = QuantumCircuit(2)
    circuit.x(1)
    circuit.cx(1, 0)
    unrelated = QuantumCircuit(2)
    unrelated.h(0)
    for bank in ([], materials(unrelated)['PEC']['representations'], [object()]):
        status = preflight(circuit, 'PEC', artifacts={'representations': bank})
        assert not status.can_run and status.reasons[0]['code'] == 'invalid_configuration'
    rep = materials(circuit)['PEC']['representations'][0]
    status = preflight(circuit, 'PEC', artifacts={'representations': [rep]}, options={'num_samples': 1})
    assert status.plan.metadata['branches'][0]['representation_coverage'] == {'matched': 1, 'total': 2}


def test_context_and_permission_are_separate_from_accuracy():
    circuit = QuantumCircuit(2)
    circuit.x(0)
    failed = preflight(circuit, 'ML', preprocess=['PT'])
    assert failed.reasons[0]['code'] == 'artifact_context'
    failed = preflight(circuit, 'DD', artifacts=materials(circuit)['DD'], access={'execute': True})
    assert failed.reasons == ({'code': 'schedule_unavailable'},)
    with pytest.raises(ValueError, match='budget'):
        preflight(circuit, 'PT', budget={'shots': True})
