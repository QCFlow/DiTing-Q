新增：[统一接口与执行阶段](docs/WORKFLOW.md)，全部 13 类共用 `workflow.prepare`
与 counts 结果契约，明确 PT/DD、实验设计及后处理顺序，保留原生 API。

<div align="center">

<a href="fig/diting.png">
  <img src="fig/diting-banner.png" width="800" alt="DiTing-Q 项目标识">
</a>

<h1>量子误差缓解，从线路到结果。</h1>

<p><strong>Qiskit 原生工具包，衔接你自己的执行平台。</strong><br>
生成线路变体 · 自主执行 · 汇总缓解结果</p>

<p>
  <a href="https://github.com/QCFlow/DiTing-Q/actions/workflows/ci.yml"><img src="https://github.com/QCFlow/DiTing-Q/actions/workflows/ci.yml/badge.svg" alt="CI 工作流状态"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.6.0-0891b2?style=flat-square&amp;labelColor=1e293b" alt="版本 0.6.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-2563eb?style=flat-square&amp;labelColor=1e293b" alt="Python 3.10 及以上"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-0f766e?style=flat-square&amp;labelColor=1e293b" alt="许可证 GPL-3.0-only"></a>
</p>

<p>
  <a href="README.md">English</a> ·
  <a href="#quick-start">快速开始</a> ·
  <a href="#api-reference">技术 API</a> ·
  <a href="#repository-layout">目录结构</a> ·
  <a href="docs/README.md">文档导航</a>
</p>

</div>

---

## 认识 DiTing-Q

自包含、Qiskit 原生的量子误差缓解(quantum error mitigation)包。

| 原生线路 | 自主执行 | 统一工作流 |
|:---|:---|:---|
| 直接处理 `QuantumCircuit`，支持 QASM 交换。 | 用户选择模拟器或真机，掌握编译、校准与任务提交。 | ZNE、PEC、REM、CDR、ML，以及可组合的 PT / DD 电路级抑制。 |

新增离线接口：**SV 对称性后选择、两副本 VD、给定 Pauli-Lindblad 模型的 PEA＋ZNE**。
使用示例见[使用手册第五节](使用手册.md#techniques)，来源见[第三方声明](THIRD_PARTY_NOTICES.md)。
PEA 需要调用方提供噪声模型；VD 当前返回各比特 Z 期望，不返回理想分布。

新增 [QSE 离线模块](使用手册.md#qse)：构造 Pauli 测量线路、合并复数矩阵元、截断白化求解，
并返回有效秩和条件数等诊断。QSE 的效果取决于 Hamiltonian 与扩展基是否匹配目标。
另见 [代码来源与许可声明](THIRD_PARTY_NOTICES.md)。
现已补充自主实现的 [TEM 离线模块](使用手册.md#tem)：给定门后噪声模型，构建／压缩 MPO
缓解映射，并合并信息完备 Pauli 测量数据。该首版为实验性 API，含显式资源与逆增益限制。

当前版本 **0.6.0**。各技术统一采用[结果、指标、噪声参数与实验口径](docs/CONVENTIONS.md)。

工具包名称为 **DiTing-Q**，Python 包名为 **`diting_q`**。
在本独立仓库根目录安装可编辑包：

```bash
python -m pip install -e .
# 如需安装 ML 与本地模拟器的可选依赖：
python -m pip install -e ".[ml,simulation]"
```

原 `myQEM` 导入统一改为 `diting_q`，模块调用改为 `python -m diting_q.ml`
或 `python -m diting_q.experiment`。安装后也可使用 `diting-q-ml` 和
`diting-q-experiment` 命令。已有模型和训练数据无需重新采集；加载器兼容旧格式，
不会改写原始文件。

```python
from diting_q.metrics import hellinger_fidelity
from diting_q.rem import mitigate_probabilities

mitigated = mitigate_probabilities(noisy_counts, inverse_confusion_matrix, num_qubits=2)
fidelity = hellinger_fidelity(ideal_distribution, mitigated, num_bits=2)
```

0.6.0 修正 REM 浮点计数截断、完整校准标签顺序、病态矩阵回退输出，以及 CDR
借用目标理想值的问题。Clifford 目标的 CDR 现在需要独立 `training_circuits`；
不能提供时明确报错。ZNE 的随机源统一为 Generator，历史种子产生的折叠序列
可能改变；重现实验应使用当时保存的线路、快照和版本，勿覆盖历史原始数据。

> 设计/算法逻辑参考并翻译自 [Mitiq](https://github.com/unitaryfoundation/mitiq)
> (GPL-3.0, Unitary Foundation)。本包不 import mitiq、不依赖 cirq,所有电路
> 操作都以 `qiskit.QuantumCircuit` 原生实现。各模块头部保留 Mitiq 出处标注。

<a id="quick-start"></a>

## 快速开始

源码采用 `src/diting_q/` 布局；先在仓库根目录执行上述可编辑安装，
再使用 `import diting_q`，后续修改源码无需重新安装。推荐使用离线三步流：
工具包生成线路，用户在任意平台执行，再把普通数值结果交回工具包。

```python
from diting_q.zne import construct_circuits, combine_results
from qiskit import QuantumCircuit

circuit = QuantumCircuit(2)
circuit.h(0)
circuit.cx(0, 1)

scale_factors = [1.0, 2.0, 3.0]
circuits = construct_circuits(circuit, scale_factors)

# 用户自行转译、提交任意模拟器/真机，并取得与 circuits 同序的期望值。
results = [0.90, 0.81, 0.73]
mitigated = combine_results(scale_factors, results)
```

OpenQASM 作为跨平台交换格式：

```python
import diting_q

circuit = diting_q.loads_qasm(qasm_source, version=2)
qasm_jobs = [diting_q.dumps_qasm(c) for c in circuits]

# QCIS / QLisp / 其他厂商线路语言由项目自己的适配层转换：
# native_jobs = [qasm_to_qcis(text) for text in qasm_jobs]
```

本地实验也可使用保留的便捷 executor 入口：

```python
from diting_q.zne import execute_with_zne

mitigated = execute_with_zne(circuit, executor)   # 默认 Richardson + sf=[1,2,3]
```

端到端示例:

```bash
# 先安装所需可选依赖，再运行示例(各 demo 自检断言通过即退出码 0):
python -m diting_q.examples.zne_demo   # ZNE
python -m diting_q.examples.pec_demo   # PEC
python -m diting_q.examples.rem_demo   # REM
python -m diting_q.examples.cdr_demo   # CDR
python -m diting_q.examples.dd_demo    # DD(动态解耦,电路变换)
python -m diting_q.examples.pt_demo    # PT(Pauli 随机化,免 mitiq 原生实现)
python -m diting_q.examples.compare_mitigations_demo  # 同一电路:四技术对比 + REM 叠加(Fake 含噪后端,约 20 秒)
python -m diting_q.examples.interface_swap_demo       # 换接口演示:同一代码跑 AerSimulator 与 SamplerV2
python -m diting_q.examples.offline_workflow_demo     # QASM + construct/run/combine 离线流程
python -m diting_q.examples.fake_backend_effectiveness_test  # FakeManilaV2 上评估非ML技术效果
python -m diting_q.examples.ml_demo    # FakeManilaV2:训练/独立测试 ML-QEM

# 创建天衍第一、二阶段的统一实验清单与结果目录
python -m diting_q.experiment experiments/phase12-pilot --shots 4096 --seed 3407
```

<a id="repository-layout"></a>

## 目录结构

每个误差缓解技术是一个子包。ZNE/PEC/REM/CDR/ML 属**估计类**：根据实验结果
估计缓解后的期望或分布；DD/PT 属**电路级抑制类**：先改电路再跑原样后端，
通常与估计类叠加使用：

```
src/diting_q/
├── __init__.py          # 公共模块及 QASM I/O
├── io.py                # QuantumCircuit ↔ OpenQASM 2/3；不含厂商 SDK
├── _rng.py              # as_rng:统一随机种子契约(None / int / Generator)
├── zne/                 # 零噪声外推 Zero-Noise Extrapolation
│   ├── __init__.py
│   ├── zne.py           # execute_with_zne / 一条龙与分步接口
│   ├── scaling.py       # fold_gates_at_random(随机局域折叠)
│   └── inference.py     # richardson / linear / poly / exp / poly_exp 外推
├── pec/                 # 概率误差消除 Probabilistic Error Cancellation
│   ├── __init__.py
│   ├── types.py         # NoisyOperation / OperationRepresentation
│   ├── depolarizing.py  # 全局/局域去极化解析表示
│   ├── sampling.py      # sample_sequence / sample_circuit(逐门采样)
│   └── pec.py           # execute_with_pec(一条龙)
├── rem/                 # 读出误差缓解 Readout Error Mitigation
│   ├── __init__.py      # 统一门面:七种类式方法 + 六条离线路径顶层导出
│   ├── rem.py           # execute_with_rem / mitigate_executor(method=... 统一组合缝)
│   ├── inverse_confusion_matrix.py  # 纯 numpy/scipy:逆混淆矩阵 + 概率缓解(return_details)
│   ├── calibration.py   # 自建局域校准(支持物理 layout/平衡 prep 集)
│   ├── ibu.py           # IBU 算法:观测支撑稀疏响应 + EM(离线优先)
│   ├── base_mitigation.py      # BaseMitigationMethod 统一基类 + 结果数据类
│   ├── *_mitigation.py         # 七种类式接口(complete_matrix / mthree /
│   │                           #   bayesian / ctmp / tensored /
│   │                           #   ibu / inverse_confusion_matrix)
│   ├── offline.py       # 离线函数层:generate / from_calibration / mitigate /
│   │                    #   execute_with_*(六条路径 + _EXECUTE_WITH 方法表)
│   ├── readout_utils.py / synthetic_calibration.py  # 共享读出约定与合成校准工具
│   └── README.md        # 英文文件组织说明
├── cdr/                 # Clifford 数据回归 Clifford Data Regression
│   ├── __init__.py
│   ├── clifford_utils.py         # Clifford 判定 / 转角吸附
│   ├── clifford_training_data.py # 生成近 Clifford 训练电路
│   ├── data_regression.py        # 线性回归(闭式 lstsq)
│   └── cdr.py           # execute_with_cdr(一条龙)
├── dd/                  # 动态解耦 Dynamical Decoupling(移植 repository/DDPT.py)
│   ├── __init__.py
│   └── dd.py            # dynamical_decoupling / pad_dynamical_decoupling /
│                        #   xy4_sequence(仓库 get_dd_circuit 的 qiskit 调度路径)
├── pt/                  # Pauli 随机化 Pauli Twirling(原生,qiskit-only)
│   ├── __init__.py
│   ├── twirling.py      # generate_pauli_twirl_variants(CX/CZ 16 元静态共轭表,同 mitiq)
│   └── pt.py            # construct/combine 离线接口 + execute_with_pt 便捷层
├── sv/                  # I/Z 对称性扇区／固定 Hamming weight 后选择
├── vd/                  # 两副本虚拟蒸馏，各逻辑比特 Z 期望
├── pea/                 # 给定 Pauli-Lindblad 模型的随机放大＋ZNE
├── ml/                  # QEMOS 风格机器学习误差缓解（概率分布回归）
│   ├── types.py         # NoiseProfile / TrainingSample
│   ├── properties.py    # BackendV2 / 旧属性 JSON → NoiseProfile
│   ├── features.py      # QEMOS 兼容 18 维特征编码
│   └── ml.py            # 训练、construct/combine、推理与评估
└── examples/
    ├── _common.py                     # 共享 helper:电路 / <Z0Z1> / run_counts /
    │                                  #   噪声后端 / build_dd_target(合成 target)/ 冒烟
    ├── zne_demo.py
    ├── pec_demo.py
    ├── rem_demo.py
    ├── cdr_demo.py
    ├── dd_demo.py
    ├── pt_demo.py
    ├── compare_mitigations_demo.py   # 同一电路横向对比 + 组合(Fake 含噪后端)
    ├── interface_swap_demo.py        # 快速换后端/接口的适配模板
    ├── offline_workflow_demo.py      # QASM + 离线 construct/combine
    ├── fake_backend_effectiveness_test.py
    └── ml_demo.py                    # ML-QEM 训练与独立测试
```

## 快速换后端 / 接真机(interface_swap_demo)

包内所有方法只接受 **executor**(`QuantumCircuit -> float`,REM 为 `-> counts`),
内部从不自己建模拟器或连真机。因此**换后端 = 换 executor 这一个函数**,包代码
零改动。executor 之内做 ①转译到目标(`transpile`)、②提交运行、③取 counts;
之外(校准、REM、ZNE/PEC/CDR、回归)全部原样复用。

`examples/interface_swap_demo.py` 在同一电路上用**两种完全不同接口**跑同一条
流水线(raw → REM → CDR+REM),证明可即插即拔:

```python
# 接口 1:模拟器(Fake 器件噪声)
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
sim = AerSimulator.from_backend(FakeManilaV2())
executor = counts_from_backend_run(sim, initial_layout=[0, 1, 2])  # 委托 run_counts

# 接口 2:IBM Runtime SamplerV2 原语(离线挂 Fake;把 mode 换成真机即连真机)
from qiskit_ibm_runtime import SamplerV2, QiskitRuntimeService
sampler = SamplerV2(mode=FakeManilaV2())          # 真机: mode=service.backend("ibm_...")
executor = counts_from_sampler(sampler)
```

接真机备忘:
- **REM**:校准电路(全0/全1)直接在这台"设备"上跑,`generate_calibration_circuits`
  + `inverse_confusion_matrix_from_calibration` 不变;
- **CDR**:`simulator`(无噪精确值)在本地算,不需要设备;
- **PEC**：需要可执行噪声信道的表示；若只有平均门失真率，须明确采用去极化
  近似并换算参数，结果标为 `PEC-model`，不能直接将校准错误率传入 `noise_level`。
- **每次调用的开销**:ZNE/REM 只需几次调用,真机可直接用;PEC/CDR 会请求几十到
  上千次执行——真机上应把 executor 实现为"一次提交整批采样电路"或加缓存
  (PEC 的 `force_run_all=False` 已按结构去重,但仍是逐电路提交)。需要的话可为
  包加一个 batch executor 层。

## 横向对比 / 组合(compare_mitigations_demo)

`compare_mitigations_demo` 固定一个算法电路，在
`AerSimulator.from_backend(FakeManilaV2())` 构造的校准快照噪声模型上比较技术和组合。
这是本地含噪模拟，不是真机运行；它展示的是一个 Pauli 期望值的绝对误差，
不是整线路海林格保真度，也不是跨线路性能排名。

REM 的收益依赖读出校准是否匹配；CDR 依赖训练数据覆盖；`PEC-model` 依赖其
去极化近似，不能据单次改善声称信道模型准确。组合可能改善也可能退化；只看结果
变差不能把原因确定为“重复消偏”。需要单独检查模型失配、方差和非线性投影。
DD/PT 的作用取决于实际噪声频谱及实现开销，不能据 Fake 快照下的一次无改善推断
它们在真机上的效果。Aer 也可以显式模拟相干误差，见 `pt_demo`。

不同版本和参数下的数字以各次运行保存的输出为准。完整分布实验应保存原始
counts，使用 `diting_q.metrics.hellinger_fidelity`，并按统一预算和独立重复评价。

## 离线优先与可选 executor

核心流程不要求工具包连接真机：

```text
QuantumCircuit/QASM → construct_circuits → 用户平台执行 → combine_results
```

平台登录、物理布局、编译、QCIS/QLisp 转换、作业提交和查询都属于调用方。
`diting_q` 核心代码不依赖任何厂商 SDK。新增技术应遵守
[`docs/ADDING_A_TECHNIQUE.md`](docs/ADDING_A_TECHNIQUE.md)。

`execute_with_*` 是便于本地模拟和简单后端使用的薄封装，其 executor 约定如下：

| 子包 | executor 返回 | 说明 |
|---|---|---|
| `diting_q.zne` | `float` | 期望值。缩放电路由内部完成 |
| `diting_q.pec` | `float` | 期望值。采样电路由内部完成(测量被丢弃) |
| `diting_q.rem` | `dict[str, int \| float]` | 测量 counts/概率。缓解后可直接取期望值 |
| `diting_q.cdr` | `float` | 期望值。另需必填无噪 `simulator`(也返回 `float`) |
| `diting_q.dd` | `QuantumCircuit` | **电路变换**(非估计器):返回填好 DD 脉冲的电路,原 executor 再跑它 |
| `diting_q.pt` | `float` | 期望值。对 `num_circuits` 个随机 twirl 变体平均 |
| `diting_q.ml` | `dict[str, int \| float]` | 一次线路的 counts/概率；输出缓解后的归一化概率 |

`diting_q.rem.mitigate_executor` 把 counts executor 包成缓解后的 `float` executor,
这正是 `diting_q.zne.execute_with_zne` 需要的形态 —— 所以读出误差(REM)与门噪声
(ZNE/PEC/CDR)可以叠加。`dd` 与 `pt` 是"先在电路层面做文章"的抑制类工具:
`diting_q.dd.dynamical_decoupling(circuit, ...)` 返回改后电路直接喂回原 executor;
PT 可用 `construct_circuits` / `combine_results` 分步运行，也可用
`execute_with_pt(circuit, executor)` 一次完成。两者都只提供电路/executor 变换,天然可垫在
ZNE/PEC/CDR/REM 之下自由组合(见 compare demo 的 PT+REM / DD+REM 行)。

<a id="api-reference"></a>

## 各技术 API 一览

### 新增 SV／VD／PEA

| 模块 | 离线接口与输出 |
|---|---|
| `diting_q.sv` | `construct_circuits(circuit)` 返回一条全量 Z 测量线路；`combine_results([counts], symmetries=['ZZ'], sectors=[-1])` 或 `hamming_weight=1` 返回后选择概率；`return_details=True` 包含接受率 |
| `diting_q.vd` | `construct_circuits(circuit)` 返回一条 2n 比特联合测量线路；`combine_results([joint_counts], num_qubits=n)` 返回 `{'Z0': ..., ...}`；小／非正分母报错 |
| `diting_q.pea` | `PauliLindbladNoise(paulis, rates)` 定义给定模型；`construct_circuits(circuit, {原始指令索引: model}, ...)` 按 scale-major 生成变体；`combine_results(scales, scalar_results, num_samples=...)` 返回外推期望 |

各模块均提供同名 `execute_with_sv`／`execute_with_vd`／`execute_with_pea` 薄封装。
SV／VD executor 返回 counts／概率，PEA executor 返回同一目标的标量期望。
新增方法未自动加入旧实验预设；`ALL-7` 保持历史七项含义。
使用示例见 [技术章节](使用手册.md#techniques)。

```bash
python -m diting_q.examples.sv_demo
python -m diting_q.examples.vd_demo
python -m diting_q.examples.pea_demo
```

### `diting_q.qse`（量子子空间扩展）

```python
from qiskit import QuantumCircuit
from diting_q import qse

circuit = QuantumCircuit(1)
checks, h, o = ['I', 'Z'], {'Z': -1.0}, {'Z': 1.0}
paulis = qse.measurement_paulis(checks, h, o)  # ['Z']
circuits = qse.construct_circuits(circuit, checks, h, o)
# 在自己的平台执行 circuits，再按相同顺序传入已有数据：
details = qse.combine_results([{'0': 90, '1': 10}], checks, h, o,
                              return_details=True)
```

也可向 `combine_results` 传入 `{'Z': 0.8}` 这样的 Pauli 期望字典。
输出为未裁剪期望；支持复数矩阵元、奇异重叠矩阵截断，明显非正定时明确报错。
`execute_with_qse` 是可选 executor 薄封装，不内置 backend；不自动加入历史实验预设。
自检：`python -m diting_q.examples.qse_demo`。
使用示例见 [QSE 章节](使用手册.md#qse)。

### `diting_q.tem`（张量网络误差缓解）

```python
from qiskit import QuantumCircuit
from diting_q import tem

circuit = QuantumCircuit(1)
circuit.id(0)
models = {0: tem.PauliLindbladNoise(('X',), (.15,))}
mapping = tem.build_mitigation_map(circuit, models, max_bond_dimension=16)
circuits = tem.construct_circuits(circuit, num_samples=100, random_state=7)
bases = [c.metadata['diting_q_tem']['basis'] for c in circuits]
# results = 在自己的平台执行 circuits 取得的 counts／概率序列
# value = tem.combine_results(results, bases, mapping, {'Z': 1.0})
```

`execute_with_tem` 提供可选 executor 薄封装。当前支持单／双比特酉门及其 qargs 上的
给定 Pauli-Lindblad 门后噪声；普通固定 Z counts 通常不满足所需 IC 测量设计。
输出不裁剪，压缩和模型失配可能产生偏差；不包含自动噪声学习和官方云服务。
自检：`python -m diting_q.examples.tem_demo`。详见 [TEM 指南](使用手册.md#tem)。

### `diting_q.zne`(零噪声外推)

| 函数 | 说明 |
|---|---|
| `execute_with_zne(circuit, executor, *, scale_factors=(1,2,3), scale_noise=fold_gates_at_random, extrapolate=richardson_extrapolate, num_to_average=1)` | 一条龙 ZNE,返回缓解后的期望值 |
| `construct_circuits(circuit, scale_factors, scale_method)` / `combine_results(...)` | 分步接口 |
| `scaling.fold_gates_at_random(circuit, scale_factor, seed=None, fidelities=None)` | 随机局域折叠 G→G·G†·G |
| `inference.*_extrapolate(scale_factors, exp_values, ...)` | Richardson/Linear/Poly/Exp/PolyExp |
| `UnfoldableCircuitError` / `ExtrapolationError` / `ExtrapolationWarning` | 折叠不可行 / 外推失败 / 警告异常(顶层可 import 捕获) |

> zne 早期版本的 `mitigate_executor` / `zne_decorator`(纯闭包包装)已删除:一条龙
> 入口就是 `execute_with_zne`,需要"把某方法垫到另一方法下面"时用
> `rem.mitigate_executor` 包装 executor 即可(见 "executor 约定")。

### `diting_q.pec`(概率误差消除)

| 函数 | 说明 |
|---|---|
| `represent_operations_in_circuit_with_{global,local}_depolarizing_noise(circuit, noise_level)` | 对电路中每个不同门生成去极化表示列表 |
| `represent_operation_with_{global,local}_depolarizing_noise(ideal_op, noise_level)` | 单个 1/2 比特门的表示 |
| `execute_with_pec(circuit, executor, *, representations, precision=0.03, num_samples=None, force_run_all=True, random_state=None, full_output=False)` | 一条龙 PEC,返回缓解后的期望值 |
| `construct_circuits(circuit, representations, precision, ...)` / `combine_results(results, norm, signs)` | 分步接口 |
| `types.NoisyOperation` / `OperationRepresentation` | 数据结构(采样分布/范数/sample) |

注意：`noise_level` 是非恒等 Pauli 总概率 `p`，**不是** Aer `depolarizing_error`
的混合参数 `lambda`，也不是平均门失真率 `r`。令 `d=2**n`，则
`p=(d*d-1)/(d*d)*lambda=r*(d+1)/d`；只在明确的去极化模型假设下换算。
可用 `pec.depolarizing_probability_from_aer`、`pec.depolarizing_probability_from_infidelity`
和 `pec.aer_parameter_from_depolarizing_probability` 显式转换。
PEC 采样中电路的测量被丢弃,executor 负责测量。pec 的 `mitigate_executor` /
`pec_decorator` 已删除(冗余包装,见 zne 表后注释)。

### `diting_q.rem`(读出误差缓解)

| 函数 | 说明 |
|---|---|
| `generate_inverse_confusion_matrix(num_qubits, p0=0.01, p1=0.01)` | 假设每比特独立读出错误,张量出整体逆混淆矩阵 |
| `generate_tensored_inverse_confusion_matrix(num_qubits, confusion_matrices)` | 由(子系统)混淆矩阵张量出逆矩阵 |
| `mitigate_measurements(noisy_counts, inverse_confusion_matrix, *, num_qubits=None, return_details=False)` | 概率缓解:返回精确缓解分布 × 总 shots(不重采样);`return_details=True` 返回 `(结果, 诊断)` 二元组 |
| `counts_to_probability_vector(counts, num_qubits)` / `closest_positive_distribution(quasi)` | 数学层工具 |
| `execute_with_rem(circuit, counts_executor, inverse_confusion_matrix, *, pauli, num_qubits=None)` | 缓解并返回对角 Pauli 期望值 |
| `expectation_from_counts(counts, pauli, *, num_qubits=None)` | 从(缓解后的)counts 直接算对角 Pauli 期望 |
| `mitigate_executor(counts_executor, *, inverse_confusion_matrix=None, method=None, pauli, num_qubits=None, **method_options)` | 把 counts executor 包成缓解后的 `float` executor(可喂给 ZNE):给 `inverse_confusion_matrix` 走原生矩阵路径,或 `method="complete_matrix"/"mthree"/"bayesian"/"tensored"/"ctmp"/"ibu"` 走方法库离线层(二选一,其余参数透传) |
| `generate_calibration_circuits(num_qubits, *, prep_states='01', layout=None)` | 局域校准电路:默认全0/全1;**`prep_states='balanced'`** = 平衡 Hadamard prep 集;`layout=[q0,q1,...]` 把逻辑比特映射到物理比特 |
| `inverse_confusion_matrix_from_calibration(counts_0, counts_1, num_qubits)` | 由全0/全1 校准 counts 估每比特读出错误 → 逆矩阵(纯 numpy) |
| `balanced_calibration_states(num_qubits)` | 平衡 prep 位串集:每比特在恰好一半状态中被制备为 1(Sylvester–Hadamard 行) |
| `inverse_confusion_matrix_from_calibration_set(counts_list, prep_states, num_qubits)` | 由**多状态校准集**(含平衡集)估逆矩阵 |

> REM 校准与 repository `fullstackqem.py` / `rem.py`(mthree 版)对齐:除了全0/全1,
> 还支持把校准电路铺到**物理 layout** 上、用**平衡(Hadamard)prep 位串集**
> (`balanced_calibration_states` 的位串与 mthree `HadamardGenerator` 算法逐比特
> 一致,见 rem_demo 的自检)。"校准基无关、不做 X 基校准"的完整推理见
> `diting_q.rem.calibration` 模块 docstring。逆矩阵使用“逐比特独立 →
> 每个 2×2 矩阵求逆 → 从最高经典位张量”的局域模型。

约定：counts 键固定写作 `c[n-1]...c[0]`，最右字符是经典位0；量子比特身份由
测量映射决定。`pauli` 是与经典输出位置对齐的 `I`/`Z` 串；测量映射不是
`q[i]→c[i]` 时，调用方须先重排可观测量。原生 `mitigate_measurements` 保留输入
总质量并返回浮点 counts；`mitigate_probabilities` 明确返回和为1的概率。均不重采样。
两者支持 `return_details=True` 返回 `(结果, 诊断)` 二元组（与 IBU 的
`combine_results(return_details=True)` 同型）：输入质量、准分布质量、负质量、
L2 投影距离、逆矩阵条件数。

#### `diting_q.rem` 方法库(迁移的统一接口方法库 + 离线函数层)

`diting_q.rem` 提供**七种类式方法**(2026-11-19 起与原 `rem/methods/` 子包
平铺合并,统一从 `diting_q.rem` 顶层导入),共用基类
`BaseMitigationMethod`,类式统一接口
`Method().calibrate(qubits, **calibration_data) -> CalibrationResult` /
`mitigate(counts) -> MitigationResult`(含诊断元数据):
`CompleteMatrixMitigation`(完整 2^n×2^n 校准矩阵)、`MThreeMitigation`(本地矩阵自由
GMRES 求解)、`BayesianMitigation`(MAP/MCMC 贝叶斯推断)、`CTMPMitigation`
(连续时间马尔可夫过程)、`TensoredMitigation`(本地逐比特张量逆与概率投影；
旧类名 `QiskitExperimentsTensored` 与工厂 `get_qiskit_experiments_tensored()`
仅保留兼容，无外部依赖)、`InverseConfusionMatrixMitigation`(原生
逆混淆矩阵法的类式包装)、`IBUMitigation`(迭代贝叶斯展开的类式包装,
算法逻辑委托 `diting_q.rem.ibu`)。

`diting_q.rem.offline` 是六条离线路径(五方法 + IBU)按
ADDING_A_TECHNIQUE.md 规范的**离线函数层**(已在 `diting_q.rem` 顶层重导出),
与原生 rem 同构。方法库与原生矩阵法共用同一组合缝:
`mitigate_executor(executor, pauli=..., method="mthree")` 输出
`circuit -> float`,可直接喂给 `execute_with_zne` 叠加(`method` 可取
complete_matrix / mthree / bayesian / tensored / ctmp / ibu,或给
`inverse_confusion_matrix=` 走原生路径)。

平台边界(规范第 2 节):七种类式 `calibrate()` 仅拟合已取得的校准 counts 或模型，
不持有 backend、不提交或查询作业。需要采集时，显式调用 `diting_q.interfaces.rem`
中的 `calibrate_with_backend` / `calibrate_with_executor`，共用核心线路生成和拟合。
数据校验(规范第 5 节):类式与离线入口
均经 `diting_q.distributions` 规范化 counts,超宽/非法键抛 `ValueError`
(不静默丢弃)。便利执行入口要求末尾 `q[i] -> c[i]` 测量；执行前拒绝中途测量、
动态控制流及未绑定参数，末尾测量前 reset 允许。校准线路均为静态 X/measure：

| 函数 | 说明 |
|---|---|
| `generate_complete_matrix_calibration_circuits(num_qubits)` | 2^n 基态校准电路 + 制备标签(CM/Bayesian 共用) |
| `complete_matrix_from_calibration(counts_list, labels, num_qubits)` | 列归一化完整混淆矩阵(列=真实、行=观测) |
| `complete_matrix_mitigate(counts, calibration_matrix, *, method='least_squares', max_condition=1e10)` | 完整矩阵缓解(超条件数阈值时返回未缓解概率) |
| `bayesian_mitigate(counts, calibration_matrix, *, num_qubits, method='MAP', ...)` | 贝叶斯 MAP(确定)/MCMC(`random_state=None\|int\|Generator`)缓解 |
| `generate_mthree_calibration_circuits(num_qubits, *, method='balanced')` | 本地校准线路：balanced 为 `1 << n.bit_length()` 条 / marginal 2 条 / independent 单比特测量 2n 条 |
| `mthree_from_calibration(qubits, counts_list, cal_strings, num_qubits)` | 注入每比特 2×2 混淆矩阵的本地 `NativeM3`，不加载 mthree 包 |
| `mthree_mitigate(counts, mit, qubits, *, distance=None)` | mthree 缓解(准概率 → 最近合法分布) |
| `generate_tensored_calibration_circuits(physical_qubits)` / `tensored_mitigator_from_calibration(...)` / `tensored_mitigate(...)` | 独立读出校准线路 / 拟合并构造本地张量模型 / 本地缓解 |
| `generate_ctmp_calibration_circuits(num_qubits)` | covering states(O(log n) 条 X/measure 校准电路,覆盖每对比特四种输入模式) |
| `ctmp_from_calibration(qubits, counts_list, prepared_states, num_qubits)` | spectator-conditioned 成对拟合,估计单/双比特转移率生成元(离线,不触 backend) |
| `ctmp_mitigate(counts, ctmp_calibrated)` | `exp(-G)` 全分布缓解 + 单纯形投影 |
| `ibu.construct_circuits` / `ibu.estimate_calibration` / `ibu.build_response` / `ibu.combine_results` | IBU 离线管线:marginal 校准(全0/全1)→ 每比特 2×2 响应 → 观测支撑稀疏响应 → EM 迭代(`combine_results(return_details=True)` 返回收敛诊断) |
| `execute_with_complete_matrix(circuit, executor, *, ...)` / `execute_with_bayesian` / `execute_with_mthree` / `execute_with_tensored` / `execute_with_ctmp` / `execute_with_ibu` | 一条龙薄封装(executor 契约 = 原生 rem 的 `circuit -> counts`) |

噪声假设与开销:CM/Bayesian 用全部 2^n 基态校准,可捕获比特间相关读出误差,
矩阵内存 O(4^n)(CM 类默认 n≤12);M3/Tensored 假设逐比特独立，M3 balanced
为严格大于 n 的最小 2 的幂条、independent 为 2n 条、marginal 为 2 条，Tensored 为 2 条；校准存储 O(n)，求解/输出另受支持集
或完整分布大小限制。CTMP 用 O(log n) 条校准电路拟合单/双比特转移率生成元，具有
O(n^2) 个速率参数,但输出仍为全分布向量 O(2^n)(论文的可扩展随机估计器不在
本实现范围内)。六条离线路径输出均为归一化非负概率分布(`dict[str, float]`)。
确定性:CM/M3/Tensored/CTMP/IBU 与 Bayesian MAP 完全确定;Bayesian MCMC 接受
`random_state=None | int | numpy.random.Generator`,经 `diting_q._rng.as_rng` 统一转换。
何时可能无改善或变差(规范第 6 节):校准数据陈旧(读出错误漂移);逐比特独立
假设不成立(M3/Tensored/原生矩阵法/IBU 面对相关读出误差);校准样本过少;
CM/Bayesian 条件数超阈值时返回未缓解的归一化概率(metadata 标注 `method_used='skipped'`)。
验证:`examples/rem_methods_demo.py`(类式 + 离线两段自检)。
文件组织与统一入口见 [REM 模块说明](src/diting_q/rem/README.md)；
使用示例见[手册 REM 章节](使用手册.md#rem)。

### `diting_q.cdr`(Clifford 数据回归)

| 函数 | 说明 |
|---|---|
| `execute_with_cdr(circuit, executor, *, simulator, num_training_circuits=10, fraction_non_clifford=0.1, fit_function=linear_fit_function, num_fit_parameters=None, scale_factors=(1.0,), scale_noise=fold_gates_at_random, random_state=None)` | 一条龙 CDR(vnCDR 只需给多个 `scale_factors`) |
| `construct_circuits(...)` | 返回 `(execution_circuits, reference_circuits)`；前者交带噪平台，后者交无噪模拟器 |
| `combine_results(noisy_results, ideal_results, *, scale_factors=(1.0,), ...)` | 对离线取得的真机/参考结果完成回归 |
| `generate_training_circuits(circuit, num_training_circuits, fraction_non_clifford, random_state=None)` | 生成近 Clifford 训练电路 |
| `linear_fit_function` / `linear_fit_function_no_intercept` | 回归模型 |
| `clifford_utils.is_clifford(circuit)` / `count_non_cliffords(circuit)` | Clifford 判定/计数(按模块引用,与 Mitiq 一样不作为子包顶层 API) |

注意:`simulator` 是必填关键字(无噪精确 executor);`fraction_non_clifford` 是
每条训练电路中**保留**的非 Clifford 门比例(语义与 Mitiq 内部一致,尽管其变量名
`num_to_replace` 有误导性);转角吸附保持门型(RZ→RZ)。cdr 的 `mitigate_executor` /
`cdr_decorator` 已删除(冗余包装,见 zne 表后注释)。

Clifford 目标必须给 `construct_circuits` / `execute_with_cdr` 传独立
`training_circuits=[...]`；不再直接返回目标的理想模拟值。训练线路与目标不得
重合，回归训练数应足够且设计矩阵满秩。理想 executor 只为训练线路提供标签。

### `diting_q.dd`(动态解耦,Dynamical Decoupling)

| 函数 | 说明 |
|---|---|
| `dynamical_decoupling(circuit, *, target=None, coupling_map=None, basis_gates=None, layout=None, dd_sequence=None, optimization_level=1, seed_transpiler=3)` | 一条龙 DD(镜像 repository `get_dd_circuit`):转译 → target preset 优化 → ALAP 调度 → 空闲窗口填 XY4,返回**改后电路** |
| `pad_dynamical_decoupling(circuit, *, target=None, dd_sequence=None, qubits=None)` | 只做"调度 + 填 DD"(电路须已转译到 target);`qubits` 可限定只对某些物理比特解耦 |
| `xy4_sequence()` | 默认 DD 脉冲序列 `[RX(π), RY(π), RX(π), RY(π)]`(与仓库一致) |

注意:
- `target` 需带**门时长/错误率**(调度要用),传 `backend` 或 `backend.target` 均可;
  本地演示用 `examples/_common.build_dd_target(...)`(原 `diting_q.dd` 里的合成 target
  脚手架已移入 examples;真机请传它自己的 `backend.target`)。
- 仅当空闲窗口大得足以放下整组 XY4 时才会插入;布局紧凑的电路可能零插入(正常)。
- 它**不改电路幺正**(理想情形):返回电路的 `qasm2.dumps` 可交给真机后端,
  `delay` 指令在真机转换层转成 QCIS 空闲(cqlib `QasmToQcis` / 仓库
  `openqasm_to_qcis` 都做同样的逐行文本翻译)。
- 已知坑:qiskit 的填充 pass 遇到不含 `delay` 指令的 Target 会**静默跳过**所有
  空闲;本包已把 ALAP(target) 与 PadDD(durations=target.durations()) 分开传,
  避免该坑。

### `diting_q.pt`(Pauli 随机化,Pauli Twirling)

| 函数 | 说明 |
|---|---|
| `execute_with_pt(circuit, executor, *, num_circuits=10, random_state=None)` | 生成随机 twirl 变体并平均其期望;电路无可 twirl 门时退化为 `executor(circuit)` |
| `construct_circuits(circuit, *, num_circuits=10, random_state=None)` | 离线生成待执行变体；无 CX/CZ 时只返回一个副本 |
| `combine_results(results)` | 合并外部平台返回的同序期望值 |
| `generate_pauli_twirl_variants(circuit, num_circuits=10, random_state=None)` | 批量生成随机 twirl 变体;无 CX/CZ 时返回原电路拷贝 |
| `TWIRLABLE_2Q_GATES` | 可 twirl 的两比特门名 `('cx','cz')` |

注意:
- 本实现**免 mitiq/cirq**,qiskit 原生:两比特门共轭用 mitiq 同款的**两张静态
  16 元表**(control-first,每行 `(P,Q,R,S)` 预帧/后帧 Pauli 标签,mitiq/pt 语义,
  arXiv 2301.02690),逐门从表行采样。`random_state` 是 DiTing-Q 为可复现加的扩展
  (mitiq 只给生成、用全局 RNG)。
- **mitiq 的 `pt` 只有电路变换**(`generate_pauli_twirl_variants`),平均留给调用
  方;本包的 `execute_with_pt` 是把"生成 + 逐条跑 + 平均"包成一个 executor 层的
  标注扩展(repository `DDPT.py` 也只在采样后取 `[0]`,不做平均——勿照抄)。早期
  的 `pt.mitigate_executor` / `pt_decorator` 已删除;公开 `pauli_twirl_circuit`
  降为私有 `_pauli_twirl_circuit`(单变体用 `generate_pauli_twirl_variants(...,
  num_circuits=1)[0]`)。
- 理想情形每个 twirl 变体的幺正都不变,平均不引入系统偏差;建议对**转译到
  物理布局/原生基门后**的电路做 twirl(帧贴住器件上的原生两比特门)。
- 与 DD 一样属抑制类:用 `execute_with_pt` 包 executor 后可垫在 ZNE/REM/CDR 之下
  组合(见 compare demo)。注意 **mitiq 的 `ddd` 是 moment 制数字 DD、repository
  与 DiTing-Q 走 qiskit ALAP+PadDD 脉冲调度**,是两种 DD,`diting_q.dd` 对应后者。

### `diting_q.ml`（QEMOS 风格机器学习误差缓解）

该模块融合了同源的 `QEM_ml` 与 `mitigation_2666`：为编译后的线路中每个输出位串建立
18 维（原接口）或 22 维（`feature_set="mitigation2666"`）特征，使用随机森林预测理想概率或残差，再施加概率约束。原默认行为仍为直接预测、裁剪并归一化。核心实现只依赖 NumPy；
训练默认使用可选依赖 scikit-learn，不依赖 PyTorch、Pandas 或厂商 SDK。

| 函数/类型 | 说明 |
|---|---|
| `NoiseProfile` / `TrainingSample` | 平台无关噪声快照与监督训练样本 |
| `noise_profile_from_backend(backend)` | 从 Qiskit BackendV2 `target` 提取门/读出错误率 |
| `noise_profile_from_legacy_properties(properties)` | 读取原 `QEM_ml/data/properties.json` 风格字典 |
| `encode_features(circuit, noisy_counts, noise_profile)` | 生成每个输出位串的 QEMOS 兼容 18 维特征 |
| `train_random_forest(samples, ...)` | 训练随机森林回归器 |
| `select_model(training, validation, candidates=...)` | 仅按独立验证集选择配置，再在训练＋验证集重新拟合；另留测试集 |
| `calibration_coverage(circuit, profile, error_gates=...)` | 检查实际物理门的校准缺失和错误通道漏记 |
| `construct_circuits(circuit)` | 返回唯一待执行线路，不连接后端 |
| `combine_results(counts, *, circuit, model, noise_profile)` | 将外部平台结果缓解为归一化概率分布 |
| `execute_with_ml(circuit, counts_executor, ...)` | 单次执行便利封装 |
| `hellinger_distance(p, q)` / `hellinger_fidelity(p, q)` | 共用 `diting_q.metrics`，分别越低/越高越好 |
| `generate_training_circuits(...)` / `collect_training_samples(...)` | 有界随机线路生成、编译后带噪／理想数据采集 |
| `split_samples(...)` / `train_and_evaluate(...)` / `evaluate_model(...)` | 按整线路划分、独立测试及 Hellinger／MSE／TVD 报告 |
| `save_samples` / `load_samples` / `load_legacy_samples` | JSON 数据集与 mitigation_2666 旧数据导入 |
| `save_model` / `load_model` / `load_legacy_model` | 显式可信模型加载、特征顺序／版本／训练线路身份记录 |

最小训练/推理流程：

```python
from diting_q.ml import TrainingSample, train_random_forest, combine_results

samples = [
    TrainingSample(compiled_circuit, noisy_counts, ideal_counts, noise_profile),
    # 更多与目标平台、layout、编译设置一致的训练线路……
]
model = train_random_forest(samples, random_state=3407)

mitigated = combine_results(
    target_noisy_counts,
    circuit=target_compiled_circuit,
    model=model,
    noise_profile=noise_profile,
)
```

限制与使用要求：

- 必须用**实际执行的编译后线路**编码特征；训练和推理应保持后端、layout、基门、
  编译策略及 counts 位序一致。
- 这是一种监督学习方法，需要代表性的“带噪分布 → 理想分布”训练对；跨后端或校准
  漂移后不能假定仍然有效，应在独立测试集重新验证。
- 原 `QEM_ml` 的 `.pk` 模型由 scikit-learn 1.3.1 pickle 生成。pickle 可执行代码且
  跨版本不可靠，故本包不自动加载或捆绑该模型；推荐用本模块重新训练。
- 模型逐状态回归，状态空间随比特数指数增长，当前实现面向小规模线路。

0.5.0 融合版提供训练与测试命令行：`python -m diting_q.ml collect/train/test`。
`diting_q.interfaces.QiskitExecutor` 与 `TianyanExecutor` 位于可选接口层，先
`prepare` 再执行同一线路；算法层保持平台无关。天衍接收调用方已登录的平台对象、
QASM→QCIS 转换器、读出解码器和真实噪声快照。

训练与推理示例见[手册 ML 章节](使用手册.md#ml)，特征模式见[数据约定](docs/CONVENTIONS.md)。本地完整训练／保存／加载／独立测试示例：

```bash
python -m diting_q.examples.ml_workflow_demo --output-dir outputs/my-ml-run
python -m diting_q.examples.ml_fake_workflow --output-dir outputs/my-fake-run --seeds 3407 3408 3409
python -m unittest discover -s tests -v
```

`ml_fake_workflow` 使用 FakeJakartaV2（可改为 FakeManilaV2）的真实快照构造 Aer
噪声，使用相同目标编译、校准和原生门错误通道；保留训练、验证、测试三份数据，
比较原方法与残差／概率投影候选。`training_target="residual"` 学习 ideal−noisy；
`probability_constraint="simplex"` 投影回概率单纯形。两项设置均随模型保存，推理
自动读取。`TrainingSample.group_id` 可让同一母线路的不同编译版本／变体留在
同一分区。

## 与 Mitiq 的差异摘要

- 全部电路操作 qiskit 原生;无 `Executor`/`Observable`/`MeasurementResult` 类型,
  统一为 `float`/counts 约定。
- 只有电路变换(transform-only)、没有估计层的方法(mitiq 的 `pt`)或冗余闭包
  (`*_decorator`、非 rem 的 `mitigate_executor`)一律不收进公共 API:各子包保留
  `execute_with_<t>` + 技术核心,组合缝统一用 `rem.mitigate_executor`(见
  "各技术 API 一览")。
- REM 自建局域校准电路(全0/全1;并支持物理 layout / 平衡 prep 集);缓解不做
  重采样。逆矩阵数学与 repository/mthree 的逐比特独立模型一致。
- DD/PT 由 repository 的 `DDPT.py`/`fullstackqem.py` 移植(DD:qiskit ALAP+PadDD
  填 XY4;PT:随机 twirl + 平均),qiskit 原生、免 mitiq/cirq,并修掉 qiskit 填充
  pass 对无 delay 指令 Target 的静默跳过。mitiq 的 `ddd` 是 moment 制数字 DD,
  与本包的 qiskit 调度路径是两种 DD。
- **ZNE 折叠默认权重**:mitiq 把"显式保真度 `fidelities`→权重 `1-f`(≈0.02)"与
  "无保真度时的默认 `0.99**n`(≈0.98)"混用(folding.py:174-176 与 364),更噪的
  2Q 门默认权重反而低于 1Q 门、与其 docstring 相悖;DiTing-Q 统一取
  `1 - 0.99**num_qubits`(zne/scaling.py `_default_weight`,每层一视同仁的"默认
  每门 ~1% 错"语义),是标注的修正。
- CDR 用闭式 `lstsq` 拟合线性模型(替代 Mitiq 对线性模型用 `curve_fit`)。
- PEC 表示匹配做成 O(1) 结构键查找;只迁移全局/局域去极化解析表示。
- ZNE/PEC/CDR/PT 的 executor 是 `circuit -> float`;REM 是 `circuit -> counts`;
  DD 返回改后的电路。

## 约定与限制(当前 v1)

- executor 约定见上表。
- folding 要求电路测量只出现在末尾;含 `reset` / 中途测量 / 不可逆门的电路会抛
  `UnfoldableCircuitError`。PEC 采样同样要求测量在末尾(整体丢弃)。
- PEC 仅提供 1/2 比特门的去极化表示(全局/局域);`noise_level` 必须远离系数奇点
  (1Q/局域 `p<3/4`,2Q 全局 `p<15/16`)。
- CDR 假定所有非 Clifford 内容位于 RZ/RX/RY/P 转角(先编译进该基底);v1 只实现
  uniform 选择 + closest 吸附,白名单外的门保守判为非 Clifford。
- REM `pauli` 仅支持对角(Z 基)可观测;非对角可观测(需基变换)留待后续。

## 开发与测试

```bash
python -m pip install -e ".[test]"
python -m pytest
```

测试中的小型模型拟合和本地信道检查用于软件回归验证，不是论文实验结果。
可选的外部来源一致性检查默认跳过；详见 [CONTRIBUTING.md](CONTRIBUTING.md)。
发布前检查见[发布检查](docs/RELEASE_CHECKLIST.md)。

## 可扩展观测子空间 IBU

`from diting_q.rem import ibu` 提供 `construct_circuits`（两条边际校准线路）、
`estimate_calibration`、`build_response`、`combine_results`，以及委托同一离线步骤的
`execute_with_ibu`（同时有类式包装 `IBUMitigation`，并经
`mitigate_executor(method="ibu")` 接入 ZNE 组合缝）。校准数组按 q0 起排列，
行=测得、列=制备；计数使用 Qiskit 位序。自检：`python -m diting_q.examples.ibu_demo`。

该独立实现依据 [Pokharel 等，2024](https://doi.org/10.1103/PhysRevResearch.6.013187)
的 EM 更新，假设独立、稳定的读出噪声，均匀初始化，只在观测位串上输出非负概率；
不能恢复未观测支持集或量子相干性，也不同于现有全矩阵 Bayesian MAP。
对 K 个观测位串，分块响应构造成本为 O(K² n)，不构造 2^n 维空间。
稀疏存储有显式非零元上限，并检查、报告数值截断质量；截断和提前停止可能引入偏差。
调用方需记录两条校准与目标线路的 shots、映射和编译配置，不能将校准视为免费。

## CTMP 相关读出误差缓解

CTMP 用单/双比特跃迁速率描述平稳的经典相关读出误差，不能纠正线路门噪声。
离线流程为 `generate_ctmp_calibration_circuits` → `ctmp_from_calibration` →
`ctmp_mitigate`，也可用 `execute_with_ctmp` 薄封装；拟合与结果组合不提交作业。
完整用法见 [CTMP 文档](使用手册.md#rem)，自检：
`python -m diting_q.examples.ctmp_demo`。

当前实现计算完整分布，向量存储仍为 O(2ⁿ)，默认规模上限为 20 比特，可显式调整。
它不同于原论文的随机观测量估计器；投影会引入偏差，可选诊断保留投影前准概率。
请记录校准 shots、布局和编译配置。历史类中的 backend 执行路径已移除；需要采集时
显式调用 `diting_q.interfaces.rem.calibrate_with_backend` 或 `calibrate_with_executor`。
类式接口与校准示例见[手册 REM 章节](使用手册.md#rem)。
全部缓解内核均在本仓库实现，M3／Tensored 无需额外安装缓解包，DD 脉冲填充也使用本地算法。
基础依赖为 Qiskit、NumPy 和 SciPy；结果格式与噪声参数见[数据约定](docs/CONVENTIONS.md)。

## 许可与来源

本项目采用 **GPL-3.0-only**，见 [LICENSE](LICENSE)。保留 Mitiq 翻译/改编来源，
详见 [NOTICE](NOTICE) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
不依赖或导入 Mitiq/Cirq，不改变已改编代码的许可要求。
