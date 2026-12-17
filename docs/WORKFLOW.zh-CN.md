[English](WORKFLOW.md) | 简体中文

# 统一接口与执行阶段

`diting_q.workflow.prepare` 为 13 类技术生成测量计划。计划保存线路快照和作业 ID，
核算所需资源，并在回收 counts 后校验数据、计算结果。

```python
from diting_q.workflow import prepare, Technique

plan = prepare(circuit, "ZNE", observable="IZ", shots=1024,
    options={"scale_factors": [1., 3.], "num_to_average": 3, "random_state": 7},
    preprocess=[Technique("PT", {"num_circuits": 4, "random_state": 8})])

# 同步便利方式：唯一执行器约定 circuit -> counts/probabilities。
# executor 必须保持最终线路、经典读出映射及计划 shots。
result = plan.run(counts_executor)
print(result.value, result.output_kind, result.resources)

# 或在调用方平台异步执行，再按 ID 离线回填：
records = {job.id: run_on_platform(job.circuit, shots=job.shots) for job in plan.jobs}
result = plan.combine_results(records)
```

同步和异步方式择一。`prepare` 在本地构建计划，调用方提供模型、校准数据和执行器。
`combine_results` 接受完整的 ID→counts 映射，或与 `plan.jobs` 同序的列表。
建议按 ID 回填，以区分同一线路的多次采集。

统一入口接受已绑定的静态酉制备，可带完整 `q[i]→c[i]` 末端测量。原生模块拥有的
其他输入域继续通过原有接口使用。结果为
`WorkflowResult(value, output_kind, metadata, resources)`。默认输出指定 Pauli 的
`expectation`；13 类技术均可输出计算基联合分布。默认 observable
为最低编号比特的 Z。X/Y 观测自动构造测量基；SV 支持对易 Pauli 校验，VD 支持任意 Pauli 观测量。

## 统一预检与联合分布重建

```python
from diting_q.workflow import preflight

check = preflight(circuit, "ZNE", output_kind="distribution",
                  distribution_max_states=64, shots=1024,
                  options={"scale_factors": [1., 3.], "random_state": 7},
                  access={"execute": True}, budget={"shots": 2048})
if check.can_run:
    result = check.plan.run(counts_executor)
else:
    print(check.reasons, check.resources)
```

`preflight` 接受 `prepare` 的参数。省略 `access` 仅检查本地计划；传入时要求
`execute`，DD 另需 `scheduled_execution`。未填限额视为未限制。`shots`、
`gate_shots`、`settings` 加上已声明的材料成本，`peak_qubits`、`max_depth` 取峰值。
复用 `check.plan` 可保留预检时生成的随机设置。提交时由平台确认作业是否受理。
取得数据后，估计器再检查 VD 纯度分母、SV 接受样本量或 CDR 设计矩阵的秩。
用独立参考值评估缓解精度。

Raw/REM/PT/DD/ML/SV 可直接返回分布。ZNE、PEC、PEC-model、CDR、VD、PEA、
QSE、TEM 需要显式设置 `distribution_max_states`，重建上限为 4096 个状态。
用 `technique_contract(name)["distribution_strategy"]` 查询路径。
估计全部非恒等 I/Z 串，将恒等矩固定为 1，做 Walsh 逆变换，在分支平均后统一投影到概率
单纯形，顺序为 q[n-1]…q[0]。`metadata["reconstruction"]` 记录负质量与投影
L1 改变量。投影可能引入偏差，共享测量得到的各矩也不独立。
VD 共享纯度实验，另为每个串测一次分子；QSE 复用共同的 Pauli 设置。
CDR 需提供与独立训练线路一一对应的 `ideal_distributions`，不能复用标量
`ideal_results`。PEC 至少要匹配一个门，每个分支报告 `representation_coverage`。
TEM 随机基测量可能方差很大，模型允许时可使用 `pauli_diagonal`。

## 执行角色与材料

| 技术 | 执行前 | 执行后 | 必要 `artifacts` |
|---|---|---|---|
| PT | 理想等价随机分支 | 分支等权平均 | 无；options 给 num_circuits/random_state |
| DD | 最终原生线路调度、填脉冲 | 使用指定读出 | target，真实支持与时长 |
| REM | 指定基读出 | 响应校正 | 已校准 mitigator（七种 REM 类均可）或 assignment_matrices |
| ZNE | 多尺度折叠实验 | 尺度内平均、外推 | 无；options 对应构造器，另可给 extrapolate |
| PEC | 按信道表示采样 | 有符号加权 | representations |
| PEC-model | 针对当前分支重建去极化表示、采样 | 有符号加权 | noise_level，保留模型近似标签 |
| CDR | 独立训练及目标多尺度实验 | 回归估计 | training_circuits 及同序的 ideal_results（期望值）或 ideal_distributions（分布） |
| ML | 匹配训练上下文的实验 | 最终线路特征、分布预测 | model/noise_profile |
| SV | Z 基或辅助 Pauli 校验及观测量基测量 | 选择扇区并合并数据 | selection，例如 {"symmetries": ["ZZ"], "sectors": [1]} |
| VD | 局部 Z：2n 比特、1 个设置；一般 Pauli：2n+1 比特、2 个设置；分布：2n+1 比特、2ⁿ 个设置 | 分子/纯度比值 | 无；options 可给 min_denominator |
| PEA | 门后模型放大实验 | 尺度平均及外推 | noise_models，键为当前制备指令索引 |
| QSE | Pauli 矩的专用测量 | 子空间矩阵及估计 | check_operators/hamiltonian，目标取 observable |
| TEM | 信息完备或针对目标的 Pauli 测量、模型逆映射 | MPO 收缩 | noise_models |

`techniques.technique_contract(name)` 返回各技术的执行阶段和输出方式。
SV、VD、QSE、TEM 按目标设计测量，回填时需使用对应设置的 counts。PEA 合并结果时已完成外推。
TEM 的信息完备测量可用均匀随机采样，或显式提供均衡覆盖所有 XYZ 组合的测量基。
若模型通过对角近似检查，`measurement_design="pauli_diagonal"` 可只测目标所需的基。

PT 在线路没有 CX/CZ 时返回原线路的副本。DD 根据 Target 中的脉冲支持和时长选择空闲窗口，
在 `dd_settings_without_insertions` 中列出未插入脉冲的设置。若每个设置都需要插入脉冲，
请设置 `require_insertions=True`，并通过平台日志核对实际执行情况。

## 组合顺序

```text
制备 → PT 分支 → 分支材料刷新 → 估计技术的实验设计/测量基
     → 可选原生编译 → DD 最终调度 → 外部采样
     → 读出处理 → 原生估计 → PT 分支等权平均
```

`preprocess` 只接受 PT/DD。DD 在每个最终测量设置的编译之后运行，DD→PT 的显式
逆序会报错。需要翻译原生门时提供 `compile_circuit(measured_circuit)`：

```python
from qiskit import transpile

def compile_native(job):
    return transpile(job, target=target,
        initial_layout=list(range(job.num_qubits)), optimization_level=0, seed_transpiler=7)

plan = prepare(circuit, "ZNE", observable="IZ",
    options={"scale_factors": [1., 3.], "random_state": 7},
    preprocess=[Technique("PT", {"num_circuits": 3, "random_state": 8}),
                Technique("DD", {"target": target})], compile_circuit=compile_native)
```

此例的 Target 需覆盖指定物理宽度。编译器应保持逻辑测量含义、折叠与 twirl 帧。
工作流检查编译后宽度和一对一读出。对内置 ZNE 折叠，若不同尺度编译成相同指令序列，
工作流会报错。可根据记录的门数进一步检查部分抵消。先编译 PT 的 Pauli 门和 X/Y 测量旋转，
再根据目标设备的门时长做 DD。
主技术 DD 与前处理 DD 共用同一最终编译/调度路径；主技术 DD 的 Target 放 artifacts，
前处理 DD 的 Target 放对应 Technique.options。

## 模型与校准的传递

PT 改变门列表和指令索引，编译改变门或布局，DD 改变脉冲和空闲噪声。PEC、CDR、ML、
PEA、TEM 依赖线路/模型/训练上下文，不能因为理想幺正等价就静默复用旧模型。

1. PT 与这些估计器组合须提供 `artifact_factory(branch_circuit)->dict`，在实际
   PT 分支上选择/生成材料。PEA/TEM 重定位指令索引；PEC 表示覆盖真实操作；CDR 的
   独立训练线路也须匹配预处理上下文且标签仍正确；ML 冻结模型须匹配特征及噪声。
   PEC-model 可由明确给定近似参数直接对各分支重建，始终保留近似标签。
2. 最终编译/DD 又改变上下文时须给
   `final_artifact_validator(branch, final_measured_circuits, artifacts)->True`，
   回调接收编译、调度后的线路。确认模型和训练条件适用于这些线路后返回 `True`。
   若触发 `ArtifactContextError`，请更新模型或校准数据，再重新构建计划。
3. ML 直接从实际最终线路提取特征，避免 DD 后仍使用旧线路特征。

```python
def models_for_branch(branch):
    return {"noise_models": fitted_models_for_actual_instruction_indices(branch)}

plan = prepare(circuit, "PEA", observable="IZ",
    options={"scale_factors": [1., 3.], "num_samples": 20, "random_state": 7},
    preprocess=[Technique("PT", {"num_circuits": 3, "random_state": 8})],
    artifact_factory=models_for_branch)
```

调用方实现材料工厂和验证回调。训练标签来自独立参考线路，目标线路的理想输出留作评估。
模型、校准器和回调属于调用方持有的对象，从准备到合并期间必须保持冻结，不得重新
拟合或原地修改；普通线路快照及 SV/QSE 的规则容器由计划复制保存。

## 后处理与资源

`readout(job, counts)->非负映射` 在每个实际实验的原生估计之前运行，可显式组合
REM→SV。job 提供实际宽度、测量线路、分支、设置、计划 shots。VD 需 2n 或 2n+1 联合读出
校准，SV 辅助路径需 n+k 位校准，QSE/TEM 需匹配各自设置。回调可以按 job 选择校准，不能把所有数据送同一宽度
或同一错误基的模型。主技术 REM 再设置 readout 会报错，避免无意重复校正。

对准概率先投影成非负分布会改变估计器。需要有符号线性分数时使用原生 REM
`mitigate_expectation` 并另给组合契约。主技术 REM 的期望输出在模型提供该接口时
保留未投影估计，不裁剪超范围值。

`resources` 记录实际生成设置的计划 shots、gate_shots、设置数、峰值宽度和深度。
用 `evidence_cost` 填入本次分摊的校准和训练成本，每个计划计入一次。
`metadata["resource_breakdown"]` 分列实验与材料成本，未填报的部分不计入合计。
离线回放显示原采集计划的用量，实际 shots 和硬件耗时以平台日志为准。

## 多次采样与示例

```python
jobs = zne.construct_circuits(circuit, [1, 3], num_to_average=4, random_state=7)
value = zne.combine_results([1, 3], values_in_scale_major_order, num_to_average=4)
```

结果按尺度优先排列，尺度内做等权平均，再执行外推。可运行示例为
`python -m diting_q.examples.workflow_demo`。SV／VD 的辅助比特布局、直接调用方法
和完整测量例子见[使用手册](../使用手册.md#sv)。
