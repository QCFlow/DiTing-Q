[English](CONVENTIONS.md) | 简体中文

# 数据与接口约定

跨技术调用见[统一接口与执行阶段](WORKFLOW.zh-CN.md)。下表列出各原生模块的输出。
请按实际顺序记录 PT/DD 前处理、实验设计、采样和后处理。前处理改变线路或时序后，
重新核对噪声模型与校准数据。

## 技术名称与接口职责

| 名称 | 含义 | 离线接口结果 | 主要条件 |
|---|---|---|---|
| raw | 同一执行配置下的未缓解基线 | counts / 概率 / 期望值，须标明 | 不能换成另一编译或另一时段的基线 |
| REM | 读出误差缓解 | 概率；旧 `mitigate_measurements` 返回浮点计数 | 有匹配读出顺序、布局和时段的校准 |
| ZNE | 零噪声外推 | 未裁剪的期望值估计 | 至少两个不同、有限且不小于1的缩放因子 |
| PT | Pauli twirling，电路级抑制 | 变体列表；`combine_results` 平均期望值 | 原生 CX/CZ；变换不能被后续优化消掉 |
| DD | 动态解耦，电路级抑制 | 修改后的线路 | 真实门时长、调度、空闲窗口和可执行脉冲 |
| PEC | 基于已标定可执行噪声信道的概率误差消除 | 有符号、未裁剪的期望估计 | 表示覆盖实际信道；抽样预算足够 |
| PEC-model | 使用去极化近似的 PEC 对照 | 同样的合并公式，但有模型偏差 | 明确近似参数来源，不能写成严格 PEC 验证 |
| CDR | Clifford 数据回归；多个噪声标度称 vnCDR | 未裁剪的期望估计 | 独立训练线路、理想训练标签、足够且满秩的设计 |
| ML | `diting_q.ml` 的逐输出状态概率回归 | 非负、和为1的概率 | 实际执行线路、匹配特征模式、独立训练/验证/测试 |
| SV | 对角扇区／固定 Hamming weight 后选择，或对易 Pauli 辅助测量 | 数据寄存器条件概率或指定 Pauli 期望值 | 理想态已知处于指定扇区；记录接受率，零接受报错 |
| VD | 两副本虚拟蒸馏 | 默认局部 Z 期望字典；指定 observable 时为任意 Pauli 标量期望 | 独立同分布副本、准确联合测量；有限采样比值偏差与小分母风险 |
| PEA | 给定非负 Pauli-Lindblad 模型的放大程序＋ZNE | 外推后的未裁剪标量期望 | 学到／给定模型与真实门后噪声匹配，插入门误差可忽略或另计 |
| QSE | 单态 Pauli 子空间最低能量滤波 | 未裁剪标量期望，可附复数矩阵／系数及秩、条件数、能隙 | 先验 Hamiltonian 与目标一致；扩展空间有用；重叠矩阵有稳定正支撑 |
| TEM | 给定噪声模型的 MPO 逆映射与 IC 测量后处理 | 未裁剪标量期望；可附同数据 raw、逐设置结果和压缩诊断 | 噪声模型、门后位置与位序匹配；合法 IC 采样设计；MPO 精度和测量预算足够 |

`CORE` 不是技术名。新结果用完整名称 `REM+ZNE+PT+DD`；`ALL-7` 及
`ALL-minus-*` 也展开实际技术。`diting_q.techniques.technique_label` 可读取这些旧别名，
保留 `PEC-model`，生成统一名称。标签中技术的排列顺序仅为展示顺序，**不表示
算法可交换，也不表示执行顺序**；每个实验必须另记变换/后处理的实际顺序。

`ALL-7` 与 phase-1/phase-2 预设的成员以显式实验清单为准。PEA 的高层接口已经执行外推；不能仅因标签还包含 ZNE 就重复外推。
SV 报告扇区接受率，VD 使用纯度归一化。QSE 的归一化分母与 SV 接受率含义不同。
QSE 的截断与 PSD 容差控制数值稳定性，详见[使用手册 QSE 示例](../使用手册.md#qse)。
TEM 的信息完备测量对各设置等权平均，即使各设置 shots 数不同。用压缩丢弃范数
和局部逆增益评估近似误差与放大风险，详见[使用手册 TEM 示例](../使用手册.md#tem)。
若给定 MPO 在目标 Pauli 项上满足对角近似检查，可用 `pauli_diagonal` 只测兼容基；
每个 Pauli 项独立在其兼容基中等权平均。测量基减少后须重新评估有限采样误差。

CDR 与 ML 都使用监督数据；这里的 `ML` 专指 `diting_q.ml`，不是对所有学习方法的统称。
CDR 与 ML 不能使用测试目标的理想结果作为自己的训练标签。Clifford 目标没有
独立训练数据时，CDR 明确报错，不再返回目标理想值作为“缓解结果”。

## 结果、位序与矩阵

缓解算法均在本仓库实现。M3 使用局部响应与子空间求解，Tensored 使用逐轴逆与概率投影，DD 使用本地脉冲填充；使用示例见[使用手册第五节](../使用手册.md#techniques)。

公共规范化器位于 `diting_q.distributions`，ML、REM、实验存储/处理均使用同一实现。

- **键**：`c[n-1]...c[0]`，右端是经典位0；向量索引为 `int(key, 2)`。
  不再单用“大端/小端”指代显示形式。量子比特到经典位由实际测量映射确定。
  例：`q0→c1, q1→c0` 时，`"10"` 表示 q0=1、q1=0。
- **格式**：接受二进制字符串、整数键、`0x`/`0b` 字符串；去除寄存器空格或
  下划线，按显式输出宽度补零，同一状态的别名计数相加。纯整数/hex 键必须给
  宽度，避免丢失前导零；超宽键报错，绝不截取低位。
- **counts**：非负、有限实数，总质量可不是整数，保留浮点值，不做 `int()` 截断。
  空结果或总质量0、负值、NaN、Inf 均报错。归一化输入已经是概率时，不推测其 shots。
- **probabilities**：每项非负、有限，总和1；缺失态代表0。
  `normalize_distribution` 只验证、合并、归一化，不裁负数，不反转位序，不重采样。
- **quasi-probabilities**：ZNE/PEC 等线性估计可能有负值或超范围值，不能当概率评分。
  必须显式记录概率约束，再调用 `rem.closest_positive_distribution` 做 L2 单纯形投影，
  或使用该方法已声明的其他约束。投影会改变估计器，一般引入偏差。
- **expectation**：ZNE/PEC/CDR 的标量估计允许超出物理区间，避免静默裁剪掩盖估计方差；
  非有限估计拒绝。它不是完整概率分布，不能仅凭单一期望计算整线路海林格保真度。
- **REM 输出**：推荐 `rem.mitigate_probabilities`；旧 `mitigate_measurements` 保持输入
  总质量。迁移类的历史字段 `MitigationResult.mitigated_counts` 实际一直表示概率，
  现在另有清楚的别名 `mitigated_probabilities`；病态校准跳过缓解时也返回归一化概率，
  原始数据另保留在 `raw_counts`。
- **混淆矩阵**：`A[i,j]=P(观测i|制备j)`，列归一化，`p_observed=A@p_true`。
  完整校准按制备标签的整数索引定位列，输入顺序可打乱，但必须完整且不重复。
  `generate_tensored_inverse_confusion_matrix` 参数按最高经典子系统到最低子系统排列；
  两比特为 `[A_c1,A_c0]`，整体矩阵 `kron(A_c1,A_c0)`。Aer `ReadoutError` 的输入
  则是行=制备、列=观测，注入 Aer 时需要转置，不能直接混用。
- **历史制备模式的兼容接口**：`rem.calibration` 的 `prep_states` 和
  `balanced_calibration_states` 表示按比特索引排列的模式（第i字符给 qi），
  不是 counts 键。完整矩阵及 mthree 的制备标签则使用经典显示顺序。旧接口的
  含义保留，进入原生校准估计器前用 `state[::-1]` 显式转换标准显示顺序；
  mthree 离线适配器已执行此转换。不得把同一字符串跨角色直接复用。
- **可观测量**：`rem.expectation_from_counts` 的 I/Z 串与经典输出位置对齐；若测量
  映射不是恒等映射，先把量子可观测量重排到对应经典位置。

## 评价指标

所有模块共用 `diting_q.metrics`；旧 `diting_q.ml.hellinger_distance` 保留为同一函数的导出。
输入 counts 或合法概率均先各自归一化，在两个分布的并集上评价。

\[
F_H(p,q)=\left(\sum_i\sqrt{p_iq_i}\right)^2,\qquad
H(p,q)=\sqrt{\frac12\sum_i(\sqrt{p_i}-\sqrt{q_i})^2}.
\]

`F_H` 越高越好，`H` 越低越好，二者范围均为0到1；`F_H=(1-H^2)^2`。
这里的海林格保真度比较指定测量基下的两组概率分布。完整量子态保真度还涉及相位等信息。
公式与 [Qiskit 的定义](https://quantum.cloud.ibm.com/docs/en/api/qiskit/quantum_info) 一致。

提升统一记录为 `gain_pp=100*(F_mitigated-F_raw)`，单位**百分点**，不是相对提升百分比。
例：0.80→0.90 为 +10 个百分点。ML 的 `hld_noisy/hld_mitigated` 旧字段继续表示距离；
保真度字段为 `hellinger_fidelity_noisy/hellinger_fidelity_mitigated/gain_pp`，避免把旧距离列改名为保真度。

同一线路的重复先逐次计算 F，再求均值；误差棒说明是 SD、SE 还是置信区间。
固定模型/固定随机变体下的 shots 重复，其 SD 只反映条件采样波动，不覆盖模型训练、
校准漂移和随机变体选择的不确定性。跨线路先每线路汇总，再等权平均；重复文件
和不同线路的均值分开报告，禁止先平均距离再转换成平均保真度。

`ml.select_model` 默认按验证集每线路保真度的均值最大化，测试集仍不参与选模。
需要复现旧距离选模时必须显式传 `selection_metric="hellinger_distance"`，并在报告
标明；平均距离最小与平均保真度最大不是同一个聚合目标。旧模型不自动重新训练。

## 噪声参数

不明定义的平台“保真度”保留为原始指标，不自动用 `1-fidelity` 冒充物理门错误概率。
Qiskit target 的 gate error 用作其报告的平均门失真率特征，不能直接当 PEC 参数。
百分数与概率由适配器显式转换，并保存来源、单位、物理门方向及快照时间。

令 `d=2**n`，只在全局去极化假设下：

| 参数 | 精确定义 | 换算 |
|---|---|---|
| `lambda` | Aer：`D(rho)=(1-lambda)*rho+lambda*I/d` | `p=(d²-1)/d²*lambda` |
| `p` / PEC `noise_level` | 非恒等 Pauli 项的总概率 | `lambda=d²/(d²-1)*p` |
| `r` | 平均门失真率 `1-F_avg` | `p=r*(d+1)/d` |

使用 `pec.depolarizing_probability_from_aer`、`pec.depolarizing_probability_from_infidelity`、
`pec.aer_parameter_from_depolarizing_probability` 换算；它们不是噪声信道标定工具。
局域2比特噪声中的 `noise_level` 是每个比特的 p，不能把整体2比特 r 直接当它。
去极化表示仅在远离奇点的一侧使用：1比特/局域 p<3/4、全局2比特 p<15/16。
[Aer 的通道定义](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.depolarizing_error.html)。

原18/22维 ML 模式的缺失错误量仍按旧兼容规则贡献0，不能把它解释为“已确认无噪声”。
新实验须运行 `calibration_coverage`，保存缺失校准和遗漏错误通道；CZ-aware 模式
对实际使用但缺失校准的 CZ 继续报错。模型的特征模式/列顺序/约束不能无声明更换。

Python API 与 CLI 的默认特征统一为 `qemos18`；需要2666的22维特征或CZ-aware
特征时显式选择 `mitigation2666` / `qemos_cz_v1`。模型载入后按自身记录的模式推理，
不因新默认值改变旧模型的输入列。

LogicalQubit MQ02 使用独立可选模式 `logicalqubit_native_v1`：按显式物理布局查找
原始 XEB/CZ 保真度、读出指标及 T1/T2，并加入 CZ 次数。它们是平台报告的协变量，
不转换成物理门错误概率；实际使用的比特或 CZ 边缺少指标时拒绝编码。特征名称和
顺序由模型保存，不能套用旧 qemos 模型。T1/T2 保留快照的原始单位，跨平台或
跨单位数据必须在适配器中先明确对齐；没有 CZ 时以 `cz_present=0` 区分缺少门与缺少校准。

## 开销、随机性与复现

shots 按真实执行线路累计，区分目标、校准、训练及验证。固定目标总 shots 与固定每条
变体 shots 是不同预算，必须声明；前者不代表总成本相同。一条校准/训练可由多个结果
共享，摊销必须注明分母为多少条不同目标线路、多少次重复；全局成本按实际 job 去重，
不将每个结果“消耗过的共享校准”重复相加。概率字典本身不能恢复实际 shots。

PEC 按 `ceil((gamma/precision)**2)` 规划有界标量的样本数。预算不足时，
请调整精度要求或增加预算。分布保真度需单独评估。
`pec_error` 采用 `std(ddof=1)/sqrt(N)`；少于两次独立执行，或
`force_run_all=False` 复用相关测量时返回 `None`。

随机算法统一支持 `random_state=None|int|numpy.random.Generator`，使用 `_rng.as_rng`。
ZNE `seed` 保留为旧参数别名，但不再使用 RandomState；与 `random_state` 不能同时传。
内置 ZNE 的高层和离线接口共享 scale-major 排序及 RNG，CDR 的内置折叠也使用同一随机流。
内置折叠在每条线路上记录请求尺度和折叠前后的门噪声权重比。`execute_with_zne` 和
`workflow.prepare` 按组平均权重比进行外推，遇到相同权重比会在执行前报错。
离线调用可用 `zne.fold_weight_scales(circuits, num_to_average=...)` 读取拟合尺度，
再传给 `zne.combine_results`。默认使用 1、3、5，避免短线路因折叠次数取整而尺度重合。
权重比只描述编译前的折叠设计，真机适配器还需核对编译后的折叠门是否保留。
自定义缩放函数的随机性由调用方管理。升级前后相同整数种子不保证生成同样线路；
必须保存实际线路、种子、包版本、编译设置、layout、快照和原始测量。

训练集、验证集与测试集按整条线路/来源组分开。相同线路的编译变体和同源变体
归入同一分区；检查结构重复，还要审计理想等价线路或母线路泄漏。当前 CDR 入口
拒绝与目标结构相同的训练线路，但不同写法的理想等价识别仍由实验划分审计承担。
