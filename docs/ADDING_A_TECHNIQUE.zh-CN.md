[English](ADDING_A_TECHNIQUE.md) | 简体中文

# 新增误差缓解技术规范

本文规定向 `diting_q` 增加新技术时必须遵守的接口、目录、平台边界、测试和文档规则。
目标是让算法能被任意模拟器或真机平台使用，而不把 IBM、天衍、量旋等厂商 SDK
耦合进核心包。

结果类型、位序、海林格保真度、噪声参数、开销和不确定性的共同定义以
[CONVENTIONS.md](CONVENTIONS.zh-CN.md) 为准。数据校验复用 `diting_q.distributions`，
评价复用 `diting_q.metrics`，展示名称复用 `diting_q.techniques.technique_label`。
禁止在算法中借用测试目标理想值当作缓解结果。

## 1. 先判断技术类型

新增技术必须归入以下一种或多种类型，并在模块文档中写明：

1. **线路变换型**：输入 `QuantumCircuit`，输出一条或多条理想等价线路，例如
   DD、Pauli Twirling。
2. **采样/估计型**：生成多条实验线路，根据实验数值合并出缓解估计，例如
   ZNE、PEC、CDR；ML-QEM 属于只需要一条实验线路的特殊估计型技术。
3. **校准型**：生成校准线路，再用校准结果修正目标结果，例如 REM。

## 2. 平台边界（强制）

- 误差缓解算法内核必须在本仓库实现。不得包装 Mitiq、M3/mthree、Cirq、
  Qiskit Experiments、Qermit 等外部缓解包，也不得调用 Qiskit 的现成读出缓解器
  或 DD 填充算法。允许 NumPy/SciPy 数值运算、Qiskit 线路与通用编译/调度基础设施，
  以及独立的 ML、模拟器、平台 SDK 依赖。参考实现仅用于测试对照；移植代码必须
  保留来源、许可证与修改说明，不能以取消 import 代替许可审查。
- 核心包只接受和返回 `qiskit.QuantumCircuit`、Python 数值、NumPy 数组及
  `dict[str, int | float]`。
- 核心模块不得 import 厂商 SDK，不得登录、选机器、提交作业或轮询结果。
- 校准类的 `calibrate()` 只拟合调用方提供的数据。需要 backend 采集时，放到
  `diting_q.interfaces` 并由调用方显式导入/调用；核心不得反向导入适配层。
- 核心模块不得内置 API key、backend 名称、物理比特映射或平台专属指令。
- OpenQASM 2/3 通过 `diting_q.io` 导入导出；QCIS、QLisp 等转换由调用方完成。
- 位序必须按 Qiskit counts 约定说明：最左位对应最高编号经典位。平台返回格式
  不同的，调用方在结果进入 `diting_q` 前转换。

## 3. 必须提供的离线接口

跨技术的调用统一使用 [workflow 计划契约](WORKFLOW.zh-CN.md)：准备后返回有 ID 的 measured
counts 任务、单一结果信封及资源账本。新增技术须注册其执行角色并补齐统一层适配与
功能测试；不要通过修改旧 API 参数顺序破坏既有调用。涉及线路变换须声明其模型上下文
失效条件，执行后估计器若依赖专用实验，必须显式生成这些实验。

估计型或批量线路变换型技术至少提供：

```python
def construct_circuits(circuit: QuantumCircuit, **options):
    """只生成实验所需线路，不执行外部作业。"""

def combine_results(results, **metadata) -> float | dict:
    """只根据已取得的实验结果计算缓解值，不访问外部平台。"""
```

若算法还需要理想参考线路，可返回二元组：

```python
execution_circuits, reference_circuits = construct_circuits(...)
```

返回顺序必须稳定，并在 docstring 中精确定义结果与线路的对应关系。需要随机性的
接口统一接受 `random_state=None | int | numpy.random.Generator`，并使用
`diting_q._rng.as_rng`。

可选提供便利入口：

```python
def execute_with_xxx(circuit, executor, **options):
    circuits = construct_circuits(circuit, **options)
    results = [executor(item) for item in circuits]
    return combine_results(results, **metadata)
```

`execute_with_xxx` 必须是离线核心的薄封装，不能维护另一套算法逻辑。纯单线路变换
技术可以只提供语义明确的变换函数。

## 4. 推荐目录

```text
src/diting_q/xxx/
├── __init__.py       # 只导出稳定公共 API
├── xxx.py            # construct/combine/execute 高层流程
├── transforms.py     # 可选：线路变换
├── inference.py      # 可选：拟合、回归或统计推断
└── types.py          # 可选：算法专属数据结构
```

同时更新：

- `src/diting_q/__init__.py`（新增顶层技术模块）；
- `使用手册.md` / `USER_GUIDE.md`、`README.md` / `README.zh-CN.md`（原理、API、限制和示例）；
- `src/diting_q/examples/xxx_demo.py`（安装后以模块方式运行的自检）。

所有公开 Markdown 文档须有完整中英文版本与相互链接。测量适配须说明旋转、辅助位、经典位序与校准宽度，并用独立混态或算符计算检验 Y 相位及位序。

## 5. 输入验证和错误规则

- 公开线路参数必须检查为 `QuantumCircuit`，不得原地修改用户输入。
- 空结果、结果长度不匹配、非法采样数和非法噪声参数应尽早抛出 `ValueError`。
- 类型错误抛 `TypeError`；算法无法应用时使用技术专属异常。
- 不得静默丢弃未知门、测量或平台结果字段。
- 明确是否支持末尾测量、中途测量、reset、动态控制流和参数化线路。

## 6. 物理和统计说明

每项技术的 README/docstring 至少说明：

- 目标噪声类型及关键假设；
- 线路数或 shots 开销；
- 结果是否无偏、是否可能超出物理区间；
- 随机种子、缩放因子、训练集或校准集的含义；
- 哪些噪声下可能无改善或变差；
- 真机使用时需要调用方保存的 layout、编译配置和结果元数据。

不得用单个匹配噪声模型的 demo 宣称技术对所有真机都有效。

## 7. 最低测试要求

每个新技术至少覆盖：

1. 公共 API 可从子包导入；
2. 非法参数和结果长度检查；
3. 输入线路没有被原地修改；
4. 固定随机种子可复现；
5. 理想情况下线路变换保持目标幺正或统计量；
6. `construct → 模拟执行 → combine` 离线流程；
7. `execute_with_xxx` 与同一组离线步骤数值一致；
8. QASM2 导出后可由 Qiskit 重新读入（若线路包含 QASM2 不支持的特性，需明确
   测试 QASM3 或说明限制）。

测试默认使用本地模拟器，不需要云账号、网络或真实 API key。

## 8. 来源和许可

若算法或代码参考论文、Mitiq 或其他仓库，必须在模块头、README 和许可文件中记录
来源及许可证。移植代码前先确认许可证兼容性；论文公式也应给出可追溯引用。

## 9. 合入检查清单

- [ ] 已分类技术类型并写清物理假设
- [ ] 已提供离线核心接口
- [ ] 核心代码不含平台 SDK 和凭据
- [ ] 已定义线路与结果的顺序/形状
- [ ] 已处理随机种子和输入不变性
- [ ] 已补公开导出、README 和示例
- [ ] 已完成最低测试要求
- [ ] 已核对来源、引用和许可证
