# 可观测量机器学习适配器

[English](observable_ml.md) | 简体中文

`diting_q.ml.train_observable_regressor` 学习 Pauli 期望值的残差修正，不枚举输出状态，
也不返回密度矩阵。原有概率分布 ML 接口独立使用。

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

每行表示一个可观测量。先按**线路 ID** 划分训练、验证与盲测集，再生成各行。
特征不得包含目标理想值、理想概率、参考标签或模型选择结果。平台适配器负责
特征构造、硬件与校准约定。训练和推理必须使用相同列序。

固定的随机森林学习 `参考理想值 - 参考观测值`。推理时将预测残差加回原始期望值，
不截断、不做概率归一化，超出物理范围的估计仍可见。向更宽、更深线路迁移的
效果需独立验证。宽度外推必须显式开启，诊断中会保留记录。建议与未缓解结果和
常数预测器比较。

例如，在 5、10、15、20 比特上训练的模型用于上例的 25 比特线路时，诊断会标记为宽度外推。
