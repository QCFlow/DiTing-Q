# SPDX-License-Identifier: GPL-3.0-only
"""Scientific invariants for the optional replacement settings."""
import unittest
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, SuperOp
from qiskit_aer.noise import amplitude_damping_error, depolarizing_error
from diting_q import ml, pec, pt


class Predictor:
    def __init__(self,values): self.values=np.asarray(values)
    def predict(self,x): return self.values


class DiagnosticSettings(unittest.TestCase):
    def test_ml_small_mass_does_not_amplify_peak(self):
        c=QuantumCircuit(2); c.h([0,1])
        model=Predictor([.001,.001,.001,.025])
        old=ml.combine_results({'00':1},circuit=c,model=model,noise_profile=ml.NoiseProfile({}))
        new=ml.combine_results({'00':1},circuit=c,model=model,noise_profile=ml.NoiseProfile({}),probability_constraint='simplex')
        self.assertGreater(old['11'],.85)
        self.assertLess(new['11'],.27)
        self.assertAlmostEqual(sum(new.values()),1.)
        # The returned distribution is closer in Euclidean distance to raw RF outputs.
        self.assertLess(np.linalg.norm(np.array(list(new.values()))-model.values),
                        np.linalg.norm(np.array(list(old.values()))-model.values))

    def test_ml_all_negative_is_projectable(self):
        c=QuantumCircuit(1)
        p=ml.combine_results({'0':1},circuit=c,model=Predictor([-.2,-.4]),noise_profile=ml.NoiseProfile({}),probability_constraint='simplex')
        np.testing.assert_allclose(list(p.values()),[.6,.4])

    def test_pt_fusion_preserves_operator_and_cx(self):
        c=QuantumCircuit(2); c.ry(.3,0); c.cx(0,1); c.rz(.7,1); c.cx(1,0); c.rx(.4,1)
        basis=['id','rz','sx','x','cx']
        raw=pt.construct_circuits(c,num_circuits=16,random_state=27)
        fused=pt.construct_circuits(c,num_circuits=16,random_state=27,fusion_basis_gates=basis)
        for a,b in zip(raw,fused):
            self.assertTrue(Operator(c).equiv(Operator(b)))
            self.assertEqual(b.count_ops().get('cx'),2)
            lowered=transpile(a,basis_gates=basis,optimization_level=0)
            self.assertLessEqual(sum(b.count_ops().get(g,0) for g in ['sx','x']),
                                 sum(lowered.count_ops().get(g,0) for g in ['sx','x']))

    def test_calibrated_depolarizing_representation(self):
        c=QuantumCircuit(1); c.x(0)
        noise=SuperOp(depolarizing_error(.1,1)).data
        ops=[]
        for p in ['id','x','y','z']:
            v=c.copy(); getattr(v,p)(0)
            ops.append(pec.NoisyOperation(v,SuperOp(v).data@noise))
        r=pec.fit_channel_representation(c,ops)
        np.testing.assert_allclose(sum(co*op.channel_matrix for co,op in r.basis_expansion),SuperOp(c).data,atol=1e-9)
        self.assertGreater(r.norm,1)

    def test_nonunital_noise_requires_richer_basis(self):
        c=QuantumCircuit(1)
        damp=SuperOp(amplitude_damping_error(.15)).data
        ops=[]
        for p in ['id','x','y','z']:
            v=QuantumCircuit(1); getattr(v,p)(0)
            ops.append(pec.NoisyOperation(v,SuperOp(v).data@damp))
        with self.assertRaises(ValueError): pec.fit_channel_representation(c,ops)
        for one in [False,True]:
            v=QuantumCircuit(1); v.reset(0)
            if one: v.x(0)
            ops.append(pec.NoisyOperation(v,SuperOp(v).data@damp))
        r=pec.fit_channel_representation(c,ops)
        self.assertLess(r.channel_residual_,1e-8)

    def test_budget_does_not_silently_run_underpowered_pec(self):
        small=pec.plan_sampling_budget(2.,precision=.1,max_samples=2048)
        self.assertTrue(small['feasible']); self.assertEqual(small['samples'],400)
        large=pec.plan_sampling_budget(1e24,precision=.1,max_samples=2048)
        self.assertFalse(large['feasible']); self.assertIsNone(large['samples'])
        self.assertAlmostEqual(large['log10_required_samples'],50)


if __name__=='__main__': unittest.main()
