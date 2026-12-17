"""Observable regression: width limits, residual semantics and schema guards."""
import unittest
import numpy as np

from diting_q.ml import train_observable_regressor,mitigate_observables


class ObservableMLTests(unittest.TestCase):
    def bank(self):
        raw=np.linspace(-.8,.8,160)
        x=np.column_stack([raw,np.full(len(raw),5.)])
        return x,raw,raw/.8

    def test_independent_residual_recovery(self):
        x,raw,truth=self.bank()
        model=train_observable_regressor(x,raw,truth,widths=[5]*len(raw),
            sample_ids=[f'reference-{i//4}' for i in range(len(raw))],random_state=42)
        held=np.linspace(-.75,.75,39)
        corrected=mitigate_observables(model,np.column_stack([held,np.full(len(held),5.)]),
                                      held,num_qubits=5)
        self.assertLess(np.mean((corrected-held/.8)**2),.1*np.mean((held-held/.8)**2))

    def test_training_limit_and_explicit_extrapolation(self):
        x,raw,truth=self.bank()
        with self.assertRaises(ValueError):
            train_observable_regressor(x,raw,truth,widths=[25]*len(raw),sample_ids=list(range(len(raw))))
        model=train_observable_regressor(x,raw,truth,widths=[20]*len(raw),sample_ids=list(range(len(raw))))
        with self.assertRaises(ValueError):mitigate_observables(model,x,raw,num_qubits=25)
        _,info=mitigate_observables(model,x,raw,num_qubits=25,
            allow_width_extrapolation=True,return_details=True)
        self.assertTrue(info['width_extrapolation'])
        self.assertFalse(info['clipped'])
        with self.assertRaises(ValueError):mitigate_observables(model,x[:,:1],raw,num_qubits=20)

    def test_zero_residual_preserves_raw_and_does_not_clip(self):
        x,raw,_=self.bank()
        model=train_observable_regressor(x,raw,raw,widths=[5]*len(raw),sample_ids=list(range(len(raw))))
        np.testing.assert_allclose(mitigate_observables(model,x,np.full(len(raw),1.2),num_qubits=5),1.2)


if __name__=='__main__':unittest.main()
