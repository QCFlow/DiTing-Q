"""Independent full-response and public offline API checks (unittest)."""
import unittest
import numpy as np
from qiskit import QuantumCircuit,qasm2
from qiskit.quantum_info import Statevector
from diting_q.rem import ibu


class IBUTests(unittest.TestCase):
    def test_dense_response_and_em(self):
        a=np.array([[[.95,.12],[.05,.88]],[[.91,.08],[.09,.92]],[[.97,.15],[.03,.85]]])
        full=np.kron(a[2],np.kron(a[1],a[0]))
        p=np.arange(1,9,dtype=float);p/=p.sum()
        counts={format(i,'03b'):v*1e6 for i,v in enumerate(full@p)}
        response=ibu.build_response(counts,a,cutoff=0)
        np.testing.assert_allclose(response.matrix.toarray(),full,atol=2e-15)
        result,details=ibu.combine_results(counts,response,tol=1e-11,max_iter=500,return_details=True)
        np.testing.assert_allclose(list(result.values()),p,atol=1e-10)
        self.assertTrue(details['converged'])
        self.assertLessEqual(max(np.diff([x['negative_log_likelihood'] for x in details['history']])),1e-12)

    def test_missing_support_not_invented(self):
        response=ibu.build_response({'01':5,'10':5},np.array([[[.9,.1],[.1,.9]]]*2))
        self.assertEqual(set(ibu.combine_results({'01':5,'10':5},response)),{'01','10'})
        np.testing.assert_allclose(response.matrix.sum(axis=0),1)

    def test_asymmetric_calibration_bit_order(self):
        a=np.array([[[.91,.17],[.09,.83]],[[.96,.07],[.04,.93]]])
        full=np.kron(a[1],a[0]);strings=['01','10']
        counts=[{format(i,'02b'):float(full[i,int(s,2)]*1e6) for i in range(4)} for s in strings]
        np.testing.assert_allclose(ibu.estimate_calibration(counts,strings,2),a,atol=1e-14)

    def test_hundred_bit_response_against_scalar_product(self):
        a=np.array([[[.97,.08],[.03,.92]]]*100)
        a[64]=[[.89,.12],[.11,.88]]
        strings=['0'*100]
        for bit in [31,32,63,64,99]:
            s=['0']*100;s[99-bit]='1';strings.append(''.join(s))
        counts={s:1 for s in strings}
        response=ibu.build_response(counts,a,cutoff=0)
        reference=np.array([[np.prod([a[q,int(obs[99-q]),int(true[99-q])] for q in range(100)])
                             for true in response.keys] for obs in response.keys])
        reference/=reference.sum(axis=0)
        np.testing.assert_allclose(response.matrix.toarray(),reference,atol=1e-13)

    def test_invalid_input_and_memory_guard(self):
        a=np.array([[[.9,.1],[.1,.9]]])
        for counts in ({},{'0':-1},{'0':float('nan')}):
            with self.assertRaises(ValueError):ibu.build_response(counts,a)
        with self.assertRaises(ValueError):ibu.build_response({'0':1},a*2)
        with self.assertRaises(ValueError):ibu.build_response({'0':1},a,distance=2)
        with self.assertRaises(ibu.ResponseSizeError):ibu.build_response({'0':1,'1':1},a,max_nonzeros=1)
        r=ibu.build_response({'0':1},a)
        with self.assertRaises(ValueError):ibu.combine_results({'1':1},r)
        with self.assertRaises(ValueError):ibu.combine_results({'0':1},r,max_iter=True)
        with self.assertRaises(ValueError):ibu.build_response({'0':1,'1':1},a,cutoff=.2,max_discarded_fraction=.01)

    def test_offline_pipeline_wrapper_and_immutability(self):
        circuit=QuantumCircuit(2,2);circuit.h(0);circuit.cx(0,1);circuit.measure(range(2),range(2))
        saved=qasm2.dumps(circuit)
        def executor(c):
            probabilities=Statevector.from_instruction(c.remove_final_measurements(inplace=False)).probabilities_dict()
            return {k:round(v*1024) for k,v in probabilities.items() if v>1e-10}
        cal,strings=ibu.construct_circuits(2)
        for c in cal:qasm2.loads(qasm2.dumps(c))
        matrices=ibu.estimate_calibration([executor(c) for c in cal],strings,2)
        counts=executor(circuit)
        r=ibu.build_response(counts,matrices)
        offline=ibu.combine_results(counts,r)
        self.assertEqual(offline,ibu.execute_with_ibu(circuit,executor))
        self.assertEqual(saved,qasm2.dumps(circuit))
        self.assertEqual(offline,ibu.combine_results(counts,r))
        self.assertEqual(offline,{'00':.5,'11':.5})


if __name__=='__main__':unittest.main()
