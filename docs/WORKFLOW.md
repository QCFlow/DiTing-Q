# 统一接口与执行阶段

统一入口 `diting_q.workflow.prepare` 覆盖全部 13 个技术标签。现有各技术接口保持
兼容；统一层负责线路、counts、结果、元数据和资源契约，不引入边界分类器，也不把
执行成功当作保真度保证。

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

两种执行方式择一。`prepare` 不执行量子作业，不取得目标理想值，不自动训练、校准或
登录。`combine_results` 接受完整 ID→counts 映射，或与 `plan.jobs` 严格同序的列表；
推荐使用 ID。重复线路有独立 ID，不会静默合并实验设置。

统一入口接受已绑定的静态酉制备，可带完整 `q[i]→c[i]` 末端测量。原生模块拥有的
其他输入域继续通过原有接口使用。结果为
`WorkflowResult(value, output_kind, metadata, resources)`。默认输出指定 Pauli 的
`expectation`；REM/PT/DD/ML/SV 还支持 `output_kind="distribution"`。默认 observable
为最低编号比特的 Z。X/Y 观测自动构造基旋转；SV 限 Z 扇区，VD 限单个局部 Z。

## 执行角色与材料

| 技术 | 执行前 | 执行后 | 必要 `artifacts` |
|---|---|---|---|
| PT | 理想等价随机分支 | 分支等权平均 | 无；options 给 num_circuits/random_state |
| DD | 最终原生线路调度、填脉冲 | 使用指定读出 | target，真实支持与时长 |
| REM | 指定基读出 | 响应校正 | 已校准 mitigator（七种 REM 类均可）或 assignment_matrices |
| ZNE | 多尺度折叠实验 | 尺度内平均、外推 | 无；options 对应构造器，另可给 extrapolate |
| PEC | 按信道表示采样 | 有符号加权 | representations |
| PEC-model | 针对当前分支重建去极化表示、采样 | 有符号加权 | noise_level，保留模型近似标签 |
| CDR | 独立训练及目标多尺度实验 | 回归估计 | training_circuits/ideal_results，顺序一致 |
| ML | 匹配训练上下文的实验 | 最终线路特征、分布预测 | model/noise_profile |
| SV | Z 基采样 | 固定扇区/权重后选择 | selection，例如 {"symmetries": ["ZZ"], "sectors": [1]} |
| VD | 2n 宽度的两副本联合测量 | 局部 Z 分子/分母比值 | 无；options 可给 min_denominator |
| PEA | 门后模型放大实验 | 尺度平均及外推 | noise_models，键为当前制备指令索引 |
| QSE | Pauli 矩的专用测量 | 子空间矩阵及估计 | check_operators/hamiltonian，目标取 observable |
| TEM | IC Pauli 测量、模型逆映射 | MPO 收缩 | noise_models |

`techniques.technique_contract(name)` 返回机器可读角色。角色不互斥：VD/QSE/TEM
虽然在执行后估计，仍需要专用实验，不能直接拿普通 Z counts 代替；PEA 的原生合并
已经外推，不因组合标签出现 ZNE 再外推一次。显式 TEM measurement_bases 必须完整
均衡覆盖 XYZ 设置，否则使用构造器的独立均匀随机采样，不接受有偏固定设置假冒 IC。

PT/DD 应用没有保真度收益门槛。无 CX/CZ 的 PT 返回合法副本，DD 无足够空闲窗口
允许空操作。实际 Target、脉冲和时长仍须可用。缺材料或模型上下文是具体计划问题，
不等同于整类技术无法运行。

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

此例 target 须对应显式物理宽度。统一层检查编译后宽度和完整一对一读出，不隐式增加
物理比特。调用方负责保持逻辑测量含义、折叠与 twirl 帧；统一层不证明任意自定义
编译器的幺正等价。先翻译 PT 的 Pauli 门和 X/Y 测量旋转，再做 DD；不会虚构时长。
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
   明确确认有效模型/训练条件覆盖这些实际实验。它收到编译、调度后的线路。
   **True 是调用者适用域声明，工具不把它当作噪声/保真度认证**。无法声明时补建
   模型或校准；错误为 ArtifactContextError，不生成粗粒度不可运行证书。
3. ML 直接从实际最终线路提取特征，避免 DD 后仍使用旧线路特征。

```python
def models_for_branch(branch):
    return {"noise_models": fitted_models_for_actual_instruction_indices(branch)}

plan = prepare(circuit, "PEA", observable="IZ",
    options={"scale_factors": [1., 3.], "num_samples": 20, "random_state": 7},
    preprocess=[Technique("PT", {"num_circuits": 3, "random_state": 8})],
    artifact_factory=models_for_branch)
```

工厂/适用域检查由调用方实现，不能用测试目标的理想输出作标签。本模块没有承诺
任意技术的任意排列都能运行；新增组合需要明确实验与数据契约。
模型、校准器和回调属于调用方持有的对象，从准备到合并期间必须保持冻结，不得重新
拟合或原地修改；普通线路快照及 SV/QSE 的规则容器由计划复制保存。

## 后处理与资源

`readout(job, counts)->非负映射` 在每个实际实验的原生估计之前运行，可显式组合
REM→SV。job 提供实际宽度、测量线路、分支、设置、计划 shots。VD 需 2n 联合读出
校准，QSE/TEM 需匹配各自设置。回调可以按 job 选择校准，不能把所有数据送同一宽度
或同一错误基的模型。主技术 REM 再设置 readout 会报错，避免无意重复校正。

对准概率先投影成非负分布会改变估计器。需要有符号线性分数时使用原生 REM
`mitigate_expectation` 并另给组合契约。主技术 REM 的期望输出在模型提供该接口时
保留未投影估计，不裁剪超范围值。

`resources` 记录实际生成设置的计划 shots、gate_shots、设置数、峰值宽度和深度。
`evidence_cost` 声明本次负责的校准、训练、模型学习成本，每计划只计一次；未声明
不构成证据零成本证明。离线重放保留**获取数据的计划账本**，不宣称合并函数实际
消耗量子资源。executor 实际执行 shots 与硬件耗时由平台日志核实。

## ZNE 兼容性修复

```python
jobs = zne.construct_circuits(circuit, [1, 3], num_to_average=4, random_state=7)
value = zne.combine_results([1, 3], values_in_scale_major_order, num_to_average=4)
```

离线合并新增 num_to_average，默认 1 保持旧行为；便利执行共用同一分组及有限值
验证逻辑。测试 `tests/test_workflow.py` 覆盖 13 类 counts、六类分布、XYZ 读出、
多次采样、组合顺序、模型刷新、VD 宽度、ID 隔离及资源。精确模拟/已知信道/恒等 ML
是接口夹具，不代表真实硬件的缓解效果。

可运行示例：`python -m diting_q.examples.workflow_demo`，只用精确概率验证线路与
结果衔接，不提交真机任务。

本机验证：42 项新增 workflow 功能测试；完整回归 402 项通过、3 项外部源码对照因
未配置参考路径跳过。记录见 `outputs/workflow_regression.xml` 与
`outputs/workflow_verification.json`（包含环境及源文件哈希）。
