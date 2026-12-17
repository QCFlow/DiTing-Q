# Observable ML adapter

English | [简体中文](observable_ml.zh-CN.md)

`diting_q.ml.train_observable_regressor` learns residual corrections to measured
Pauli expectations. It does not enumerate output states or return a density
matrix. The existing probability ML API is unchanged.

```python
from diting_q.ml import train_observable_regressor, mitigate_observables

model = train_observable_regressor(
    reference_features, reference_observed, reference_ideal,
    widths=reference_widths, sample_ids=reference_circuit_ids,
    max_training_qubits=20, random_state=42,
)
corrected, diagnostics = mitigate_observables(
    model, target_features, target_observed, num_qubits=25,
    allow_width_extrapolation=True, return_details=True,
)
```

Each row describes one observable. Split training/validation/blind sets by
**circuit ID**, before generating rows. Never put target ideal values, ideal
probabilities, reference labels or model-selection outcomes into features.
Feature construction and hardware/calibration conventions belong to the
platform adapter. Use a fixed column order at training and inference.

The fixed random forest learns `reference_ideal - reference_observed`. Inference
adds its prediction to the raw expectation without clipping or probability
normalization. Estimates outside the physical range remain visible. Enable width
extrapolation explicitly and inspect the diagnostics. For example, a model trained
on 5, 10, 15 and 20 qubits extrapolates at 25 qubits. Evaluate each new width on
independent circuits against raw measurements and a constant predictor.
