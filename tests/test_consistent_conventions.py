# SPDX-License-Identifier: GPL-3.0-only
"""Cross-technique regressions for result, noise and evaluation conventions.

No hardware, credentials, cloud SDK or external jobs. Non-symmetric fixtures
are intentional: Bell/GHZ distributions alone do not detect swapped bit order.
"""
import unittest
from unittest.mock import patch
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector, SuperOp, average_gate_fidelity
from qiskit.quantum_info import hellinger_fidelity as qiskit_fidelity
from qiskit_aer.noise import depolarizing_error

import diting_q
from diting_q import cdr, pec, pt, rem, zne
from diting_q.distributions import canonical_counts, measurement_key, normalize_distribution
from diting_q.metrics import hellinger_distance, hellinger_fidelity, total_variation_distance
from diting_q.techniques import technique_label
from diting_q.experiment.schema import RunSpec, ResultRecord, AnalysisResultRecord


class ResultConventions(unittest.TestCase):
    def test_experiment_shots_and_attempts_require_actual_integers(self):
        for bad in (True, 1.5, float('nan'), float('inf'), -1):
            with self.assertRaises(ValueError):
                RunSpec('run', 'strategy_screening', 'block', shots=bad)
            with self.assertRaises(ValueError):
                ResultRecord('run', 'succeeded', shots_completed=bad)
            with self.assertRaises(ValueError):
                AnalysisResultRecord('analysis', 'succeeded', attempt=bad)
        record=ResultRecord('run','succeeded',shots_completed=np.int64(10))
        self.assertIsInstance(record.shots_completed,int)

    def test_fractional_values_and_alias_keys_are_preserved_everywhere(self):
        counts = {'0 1': .2, '01': .3, 1: .1, '0x2': .4}
        self.assertEqual(canonical_counts(counts, num_bits=2), {'01': .6, '10': .4})
        np.testing.assert_allclose(rem.counts_to_probability_vector(counts, 2), [0, .6, .4, 0])
        self.assertAlmostEqual(rem.expectation_from_counts(counts, 'IZ'), -.2)
        self.assertIs(diting_q.ml.normalize_distribution, normalize_distribution)

    def test_identity_rem_accepts_probabilities_without_integer_truncation(self):
        counts = {'00': .05, '01': .15, '10': .3, '11': .5}
        np.testing.assert_allclose(list(rem.mitigate_probabilities(counts, np.eye(4)).values()),list(counts.values()),atol=1e-15)
        corrected = rem.mitigate_measurements({k:v*37.5 for k,v in counts.items()}, np.eye(4))
        self.assertAlmostEqual(sum(corrected.values()), 37.5)
        np.testing.assert_allclose(list(normalize_distribution(corrected).values()), list(counts.values()))
        cm = rem.complete_matrix_mitigate(counts, np.eye(4))
        np.testing.assert_allclose(list(cm.values()), list(counts.values()))

    def test_invalid_results_rejected_consistently(self):
        bad = [{}, {'0': -1}, {'0': float('nan')}, {'0': float('inf')},
               {'2': 1}, {'100': 1}, {-1: 1}, {4: 1}, {'0': 1j}, {'0': 0}]
        for counts in bad:
            with self.subTest(counts=counts):
                for call in (lambda: normalize_distribution(counts, num_bits=2),
                             lambda: rem.counts_to_probability_vector(counts, 2),
                             lambda: rem.expectation_from_counts(counts, 'IZ')):
                    with self.assertRaises(ValueError): call()

    def test_width_inference_ignores_register_spaces_and_never_truncates(self):
        corrected = rem.mitigate_measurements({'0 1': .4, '1 0': .6}, np.eye(4))
        self.assertAlmostEqual(corrected['01'], .4)
        with self.assertRaises(ValueError): normalize_distribution({0: 10, 1: 2})
        with self.assertRaises(ValueError): measurement_key('100', 2)
        self.assertEqual(measurement_key(np.int64(1), 3), '001')
        self.assertEqual(measurement_key('0x2', 3), '010')
        with self.assertRaises(ValueError): measurement_key('1', True)

    def test_native_rem_details_contract(self):
        # 原生缓解的 return_details 与 IBU 的 combine_results 同型,且默认关闭。
        a1=np.array([[.8,.1],[.2,.9]])
        a0=np.array([[.95,.3],[.05,.7]])
        matrix=np.kron(a1,a0)
        inverse=rem.generate_tensored_inverse_confusion_matrix(2,[a1,a0])
        true=np.array([.07,.19,.31,.43])
        noisy=matrix@true
        counts={format(i,'02b'):v*1000 for i,v in enumerate(noisy)}

        # 默认路径(不传 return_details)行为不变:返回保质量 dict。
        out=rem.mitigate_measurements(counts,inverse)
        self.assertIsInstance(out,dict)
        self.assertAlmostEqual(sum(out.values()),1000.0)
        # 概率口径默认路径同样不变。
        dist=rem.mitigate_probabilities(counts,inverse)
        self.assertIsInstance(dist,dict)
        self.assertAlmostEqual(sum(dist.values()),1.0)

        # return_details=True:二元组,诊断量纲与 input_mass 一致。
        corrected,details=rem.mitigate_measurements(counts,inverse,return_details=True)
        self.assertAlmostEqual(details['input_mass'],1000.0)
        self.assertAlmostEqual(details['quasi_sum'],1000.0,places=9)
        self.assertGreaterEqual(details['negative_mass_before_projection'],0.0)
        self.assertGreaterEqual(details['projection_l2_distance'],0.0)
        self.assertGreater(details['inverse_matrix_condition'],1.0)
        self.assertEqual(details['num_qubits'],2)
        self.assertAlmostEqual(sum(corrected.values()),1000.0)

        dist2,details2=rem.mitigate_probabilities(counts,inverse,return_details=True)
        self.assertAlmostEqual(sum(dist2.values()),1.0)
        self.assertIn('inverse_matrix_condition',details2)
        np.testing.assert_allclose(list(dist2.values()),true,atol=1e-14)

    def test_asymmetric_confusion_and_tensor_order(self):
        # Tensor arguments are high classical subsystem first, low last.
        a1=np.array([[.8,.1],[.2,.9]])
        a0=np.array([[.95,.3],[.05,.7]])
        matrix=np.kron(a1,a0)
        true=np.array([.07,.19,.31,.43])
        noisy=matrix@true
        counts={format(i,'02b'):v for i,v in enumerate(noisy)}
        inverse=rem.generate_tensored_inverse_confusion_matrix(2,[a1,a0])
        np.testing.assert_allclose(list(rem.mitigate_probabilities(counts,inverse).values()),true,atol=1e-14)
        np.testing.assert_allclose(rem.counts_to_probability_vector({'01':1},2),[0,1,0,0])

    def test_full_calibration_uses_labels_even_when_shuffled(self):
        labels=['10','00','11','01']
        counts=[{label:.75} for label in labels]
        np.testing.assert_array_equal(rem.complete_matrix_from_calibration(counts,labels,2),np.eye(4))
        with self.assertRaises(ValueError):
            rem.complete_matrix_from_calibration(counts,['00']*4,2)
        with self.assertRaises(ValueError):
            rem.complete_matrix_from_calibration([{'00':0}]*4,labels,2)

    def test_fractional_local_calibration_is_not_rounded(self):
        inverse=rem.inverse_confusion_matrix_from_calibration({'0':.9,'1':.1},{'0':.2,'1':.8},1)
        np.testing.assert_allclose(inverse@np.array([[.9,.2],[.1,.8]]),np.eye(2),atol=1e-14)

    def test_skipped_rem_still_returns_probabilities(self):
        singular=np.full((2,2),.5)
        for method in (rem.complete_matrix_mitigate,
                       lambda c,m:rem.bayesian_mitigate(c,m,num_qubits=1)):
            result=method({'0':80,'1':20},singular)
            self.assertEqual(result,{'0':.8,'1':.2})

    def test_classical_mapping_is_not_assumed_to_equal_qubit_mapping(self):
        from diting_q.ml import ideal_probabilities
        qc=QuantumCircuit(2,2)
        qc.x(0); qc.measure(0,1); qc.measure(1,0)
        result=ideal_probabilities(qc)
        self.assertAlmostEqual(result['10'],1)
        self.assertEqual(rem.expectation_from_counts(result,'IZ'),1)
        self.assertEqual(rem.expectation_from_counts(result,'ZI'),-1)

    def test_experiment_records_reject_nonfinite_or_unnormalized_results(self):
        with self.assertRaises(ValueError): ResultRecord('r','succeeded',expectation=float('nan'))
        with self.assertRaises(ValueError): ResultRecord('r','succeeded',counts={'0':float('inf')})
        with self.assertRaises(ValueError): AnalysisResultRecord('a','succeeded',distribution={'0':8,'1':2})
        with self.assertRaises(ValueError): AnalysisResultRecord('a','succeeded',standard_error=-1)
        self.assertEqual(ResultRecord('r','succeeded',counts={'0 1':2}).counts,{'01':2})
        # Unconstrained estimates can exceed physical bounds; never clip silently.
        self.assertEqual(AnalysisResultRecord('a','succeeded',expectation=1.2).expectation,1.2)

    def test_experiment_helpers_use_shared_result_convention(self):
        from diting_q.experiment.local import _normalise, _clean_counts, _measure
        with self.assertRaises(ValueError): _normalise({'100':1},2)
        self.assertEqual(_clean_counts({'0 1':.4,'01':.6},2),{'01':1.})
        qc=QuantumCircuit(2,2); qc.x(0)
        measured=_measure(qc,'IZ')
        self.assertEqual(measured.num_clbits,2)
        self.assertEqual(qc.num_clbits,2)


class MetricConventions(unittest.TestCase):
    def test_model_selection_uses_mean_fidelity_not_mean_distance(self):
        from diting_q.ml import NoiseProfile, TrainingSample, select_model
        qc=QuantumCircuit(1); qc.ry(.2,0)
        other=QuantumCircuit(1); other.ry(.7,0)
        train=[TrainingSample(qc,{'0':1},{'0':1},NoiseProfile())]
        val=[TrainingSample(other,{'0':1},{'0':1},NoiseProfile())]
        candidates=[]
        for distances in ([0,.6],[.32,.32]):
            candidates.append({'summary':{'hld_noisy':.5,'hld_mitigated':float(np.mean(distances)),
                'hellinger_fidelity_noisy':.6,
                'hellinger_fidelity_mitigated':float(np.mean([(1-h*h)**2 for h in distances]))}})
        for metric,expected in [('hellinger_fidelity',1),('hellinger_distance',0)]:
            with patch('diting_q.ml.evaluation.train_random_forest',side_effect=[object(),object()]), \
                 patch('diting_q.ml.evaluation.evaluate_model',side_effect=candidates):
                _,report=select_model(train,val,candidates=[{},{}],refit=False,selection_metric=metric)
                self.assertEqual(report['selected_candidate'],expected)
                self.assertEqual(report['metric'],'mean_circuit_'+metric)

    def test_fidelity_matches_qiskit_and_distance_relationship(self):
        rng=np.random.default_rng(41)
        for _ in range(10):
            p={format(i,'04b'):v for i,v in enumerate(rng.random(16))}
            q={format(i,'04b'):v for i,v in enumerate(rng.random(16))}
            f=hellinger_fidelity(p,q)
            self.assertAlmostEqual(f,qiskit_fidelity(p,q),places=13)
            self.assertAlmostEqual(f,(1-hellinger_distance(p,q)**2)**2,places=13)
        self.assertIs(diting_q.ml.hellinger_distance,hellinger_distance)
        self.assertIs(diting_q.ml.hellinger_fidelity,hellinger_fidelity)

    def test_sparse_support_endpoints_and_integer_keys(self):
        self.assertEqual(hellinger_fidelity({'000':1},{'111':1}),0)
        self.assertEqual(hellinger_distance({'000':1},{'111':1}),1)
        self.assertEqual(total_variation_distance({'000':1},{'111':1}),1)
        self.assertEqual(hellinger_fidelity({1:30},{'01':1}),1)
        self.assertAlmostEqual(hellinger_fidelity({0:3,1:1},{'0x0':.5,'0x1':.5},num_bits=1),.9330127018922193)

    def test_metrics_do_not_silently_project_negative_estimates(self):
        for metric in (hellinger_fidelity,hellinger_distance,total_variation_distance):
            with self.assertRaises(ValueError): metric({'0':-.1,'1':1.1},{'0':1})


class EstimatorConventions(unittest.TestCase):
    def test_combiners_reject_nonfinite_results_and_duplicate_scales(self):
        for values in ([np.nan,0],[np.inf,0],[[1],[2]],[1j,0]):
            for call in (lambda:pt.combine_results(values),
                         lambda:zne.combine_results([1,3],values),
                         lambda:pec.combine_results(values,1,[1,1])):
                with self.assertRaises(ValueError): call()
        with self.assertRaises(ValueError): zne.combine_results([1,1],[.5,.6])
        with self.assertRaises(ValueError): zne.construct_circuits(QuantumCircuit(1),[1,np.nan])
        with self.assertRaises(ValueError): cdr.combine_results([.1,.2],[.3],scale_factors=[])
        with self.assertRaises(ValueError): pec.combine_results([.5],1,[0])

    def test_out_of_range_estimates_remain_unclipped(self):
        self.assertAlmostEqual(zne.combine_results([1,3],[1,.6]),1.2)
        self.assertAlmostEqual(pec.combine_results([.9],2,[1]),1.8)

    def test_clifford_cdr_never_uses_ideal_target_as_mitigation(self):
        target=QuantumCircuit(1); target.x(0)
        forbidden=lambda _:self.fail('No execution or ideal target lookup before validation')
        with self.assertRaises(ValueError):
            cdr.execute_with_cdr(target,forbidden,simulator=forbidden)
        training=[]
        for theta in (.2,.7,1.3):
            qc=QuantumCircuit(1); qc.ry(theta,0); training.append(qc)
        def ideal(qc):
            self.assertNotEqual(qc,target)
            return float(np.real(Statevector(qc).expectation_value(np.diag([1,-1]))))
        def noisy(qc):
            value=float(np.real(Statevector(qc).expectation_value(np.diag([1,-1]))))
            return .7*value+.1
        executions,references=cdr.construct_circuits(target,training_circuits=training)
        expected=cdr.combine_results([noisy(q) for q in executions],[ideal(q) for q in references])
        actual=cdr.execute_with_cdr(target,noisy,simulator=ideal,training_circuits=training)
        self.assertAlmostEqual(actual,-1)
        self.assertAlmostEqual(actual,expected)
        with self.assertRaises(ValueError): cdr.construct_circuits(target,training_circuits=[target.copy()])

    def test_sampling_counts_reject_bool_and_fractional_values(self):
        qc=QuantumCircuit(1)
        for bad in (True,1.5,0):
            with self.assertRaises(ValueError): pt.construct_circuits(qc,num_circuits=bad)
            with self.assertRaises(ValueError): zne.execute_with_zne(qc,lambda _:0,num_to_average=bad)
            with self.assertRaises(ValueError): pec.construct_circuits(qc,[],num_samples=bad)

    def test_pec_ceil_sample_plan_and_honest_standard_error(self):
        qc=QuantumCircuit(1)
        with patch('diting_q.pec.pec.circuit_one_norm',return_value=1), patch('diting_q.pec.pec.sample_circuit',return_value=([],[],1)) as sample:
            pec.construct_circuits(qc,[],precision=.6)
            self.assertEqual(sample.call_args.kwargs['num_samples'],3)
        with patch('diting_q.pec.pec.construct_circuits',return_value=([qc,qc],[1,1],1)):
            vals=iter([.2,.8])
            _,info=pec.execute_with_pec(qc,lambda _:next(vals),representations=[],full_output=True)
            self.assertAlmostEqual(info['pec_error'],.3)
            _,info=pec.execute_with_pec(qc,lambda _:.2,representations=[],force_run_all=False,full_output=True)
            self.assertIsNone(info['pec_error'])

    def test_zne_rng_and_offline_execution_share_one_recipe(self):
        qc=QuantumCircuit(3); qc.h(0); qc.ry(.4,1); qc.cx(0,2); qc.x(1); qc.rz(.6,2)
        original=qc.copy()
        a=zne.fold_gates_at_random(qc,2,random_state=19)
        b=zne.fold_gates_at_random(qc,2,seed=19)
        self.assertEqual(a,b)
        self.assertTrue(Operator(a).equiv(Operator(qc)))
        self.assertEqual(qc,original)
        with self.assertRaises(ValueError): zne.fold_gates_at_random(qc,2,seed=1,random_state=1)
        circuits=zne.construct_circuits(qc,[1,2,3],num_to_average=2,random_state=19)
        values=np.array([.9-.02*c.size() for c in circuits]).reshape(3,2).mean(axis=1)
        expected=zne.combine_results(zne.fold_weight_scales(circuits, num_to_average=2),values)
        actual=zne.execute_with_zne(qc,lambda c:.9-.02*c.size(),scale_factors=[1,2,3],num_to_average=2,random_state=19)
        self.assertAlmostEqual(actual,expected)

    def test_cdr_insufficient_or_rank_deficient_training_is_not_a_fit(self):
        with self.assertRaises(ValueError): cdr.combine_results([.4,.2],[.3])
        with self.assertRaises(ValueError): cdr.combine_results([.4,.2,.2],[.3,.7])


class NoiseAndNamingConventions(unittest.TestCase):
    def test_ml_cli_and_python_use_the_same_default_features(self):
        import inspect
        from types import SimpleNamespace
        from diting_q.ml import __main__ as cli, train_random_forest
        default=inspect.signature(train_random_forest).parameters['feature_set'].default
        with patch.object(cli,'load_samples',return_value=[]), \
             patch.object(cli,'train_random_forest',return_value=SimpleNamespace(diting_q_feature_set_=default)) as train, \
             patch.object(cli,'save_model'), patch('builtins.print'):
            cli.main(['train','--data','unused.json','--model','unused.pkl'])
        self.assertEqual(train.call_args.kwargs['feature_set'],default)

    def test_depolarizing_parameter_conversions_match_aer_channel(self):
        for width in (1,2):
            parameter=.12
            channel=depolarizing_error(parameter,width)
            r=1-average_gate_fidelity(channel)
            p=pec.depolarizing_probability_from_aer(parameter,width)
            self.assertAlmostEqual(p,pec.depolarizing_probability_from_infidelity(r,width))
            self.assertAlmostEqual(pec.aer_parameter_from_depolarizing_probability(p,width),parameter)
            ideal=QuantumCircuit(width)
            if width==1: ideal.ry(.7,0)
            else: ideal.cx(1,0)
            rep=pec.represent_operation_with_global_depolarizing_noise(ideal,p)
            fitted=sum(c*(SuperOp(channel).data@SuperOp(op.circuit).data)
                       for c,op in zip(rep.coeffs,rep.noisy_operations))
            np.testing.assert_allclose(fitted,SuperOp(ideal).data,atol=1e-14)
        for bad in (np.nan,np.inf,-.1):
            with self.assertRaises(ValueError): pec.depolarizing_probability_from_aer(bad,1)
            with self.assertRaises(ValueError): pec.represent_operation_with_global_depolarizing_noise(QuantumCircuit(1),bad)

    def test_multi_gate_pec_keeps_qubit_operands_and_global_phase(self):
        ideal=QuantumCircuit(2); ideal.global_phase=.3
        ideal.h(1); ideal.cx(1,0); ideal.rz(.2,1)
        rep=pec.represent_operation_with_global_depolarizing_noise(ideal,.02)
        self.assertTrue(Operator(rep.ideal).equiv(Operator(ideal)))

    def test_legacy_names_expand_without_promoting_approximate_pec(self):
        self.assertEqual(technique_label('CORE'),'REM+ZNE+PT+DD')
        self.assertEqual(technique_label('CORE+CDR'),'REM+ZNE+PT+DD+CDR')
        self.assertEqual(technique_label('ALL-7'),'REM+ZNE+PT+DD+PEC-model+CDR+ML')
        self.assertEqual(technique_label('ALL-minus-PEC'),'REM+ZNE+PT+DD+CDR+ML')
        self.assertEqual(technique_label('zne_rem'),'REM+ZNE')
        for invalid in ('core-ish','REM+REM','PEC+PEC-model','raw+REM'):
            with self.assertRaises(ValueError): technique_label(invalid)


if __name__=='__main__':
    unittest.main()
