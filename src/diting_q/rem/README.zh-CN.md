# diting_q.rem：读出误差缓解

[English](README.md) | 简体中文

REM 修正测量设备将真实位串误报为其他位串的响应。混淆矩阵约定为行=观测、列=制备，
即 p_observed=A@p_true，逆估计为 p_true≈A⁻¹p_observed。本模块的执行器返回 counts。
统一 workflow 的所有技术都接收 counts；原生 ZNE／PEC／CDR 接口接收标量期望值。

## 文件组织

`*_mitigation.py` 是继承 BaseMitigationMethod 的类接口，其余为离线算法或共享设施。

| 文件 | 职责 |
|---|---|
| [rem.py](rem.py) | execute_with_rem、expectation_from_counts、mitigate_executor；原生矩阵与方法库的 ZNE 组合入口 |
| [inverse_confusion_matrix.py](inverse_confusion_matrix.py) | NumPy/SciPy 混淆矩阵、单纯形投影、mitigate_measurements／mitigate_probabilities；支持 return_details |
| [calibration.py](calibration.py) | 全 0／全 1 或均衡 Hadamard 校准线路、逐比特翻转率与 Kronecker 逆矩阵 |
| [ibu.py](ibu.py) | 观测支撑上的稀疏响应 EM 展开；构造、拟合、响应、合并和薄执行封装，无后端提交 |
| [offline.py](offline.py) | generate_*_calibration_circuits → 调用方采集 → *_from_calibration → *_mitigate；execute_with_* 串联步骤 |
| [readout_utils.py](readout_utils.py) | counts 规范化、概率向量、矩阵校验与纯数据响应拟合 |
| [synthetic_calibration.py](synthetic_calibration.py) | 逐比特矩阵校验与 Kronecker 乘积 |

## 七种类接口

所有类均使用 `Method().calibrate(qubits, **calibration_data)` 返回 CalibrationResult，
以及 `mitigate(counts)` 返回 MitigationResult。核心校准仅拟合调用方提供的数据。

| 文件 | 类 | 方法 |
|---|---|---|
| [base_mitigation.py](base_mitigation.py) | BaseMitigationMethod、CalibrationResult、MitigationResult | 公共抽象类与含元数据的结果结构 |
| [complete_matrix_mitigation.py](complete_matrix_mitigation.py) | CompleteMatrixMitigation | 全部计算基校准的 2ⁿ×2ⁿ 响应 |
| [mthree_mitigation.py](mthree_mitigation.py) | MThreeMitigation | 局部有界分块、无矩阵 GMRES；无外部 M3 依赖 |
| [bayesian_mitigation.py](bayesian_mitigation.py) | BayesianMitigation | MAP／MCMC，支持 random_state |
| [ctmp_mitigation.py](ctmp_mitigation.py) | CTMPMitigation | 连续时间 Markov；含 covering_states、conditioned_assignment |
| [tensored_mitigation.py](tensored_mitigation.py) | TensoredMitigation | 本地逐轴逆及概率投影；旧类名是本地别名 |
| [inverse_confusion_matrix_mitigation.py](inverse_confusion_matrix_mitigation.py) | InverseConfusionMatrixMitigation | 原生矩阵算法的薄封装 |
| [ibu_mitigation.py](ibu_mitigation.py) | IBUMitigation | ibu.py 的薄封装，不重复算法 |

五种迁移类的算法位于各自类文件；另两种包装已有离线算法模块。offline.py 中
私有 _EXECUTE_WITH 表为 mitigate_executor(method=...) 选择执行封装。

## 统一调用与原生组合

```python
from diting_q.workflow import prepare
from diting_q import rem

model = rem.CompleteMatrixMitigation()
model.calibrate(qubits=[0, 1], counts_list=cal_counts, labels=prep_labels)
plan = prepare(circuit, 'REM', artifacts={'mitigator': model},
               output_kind='distribution')
result = plan.run(counts_executor)
```

上述 circuit、cal_counts、prep_labels、counts_executor 由调用方提供。
原生函数支持以下入口：

```python
value = rem.execute_with_rem(circuit, counts_executor,
                             inverse_confusion_matrix=A_inverse, pauli='ZZ')
dist = rem.execute_with_mthree(circuit, counts_executor)
dist = rem.execute_with_tensored(circuit, counts_executor)
float_executor = rem.mitigate_executor(counts_executor, pauli='ZZ', method='mthree')
```

float_executor 可用于 zne.execute_with_zne；方法库另含 complete_matrix、bayesian、
ctmp、ibu。counts 键是 c[n-1]…c[0]，原生 pauli 是与经典位置对齐的 I/Z 串。
mitigate_measurements 保留输入质量，mitigate_probabilities 和方法库输出为归一化概率，
均不重采样。历史 mitigated_counts 字段及其别名 mitigated_probabilities 均表示概率。

显式采集使用 diting_q.interfaces.rem 的 calibrate_with_backend 或 calibrate_with_executor，
复用核心构造／拟合。凭据、layout、作业设置由调用方控制；旧 Method(backend) 调用报迁移错误。
CTMP 保留签名 `ctmp_from_calibration(qubits, counts_list, prepared_states, num_qubits, ...)`；
generate_ctmp_calibration_circuits 返回整数制备标签，并保留准分布诊断与规模限制。

完整示例见[中文手册](../../../使用手册.md#rem)，数据定义见[约定](../../../docs/CONVENTIONS.zh-CN.md)。
