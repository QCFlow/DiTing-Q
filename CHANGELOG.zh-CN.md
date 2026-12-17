# 变更记录

[English](CHANGELOG.md) | 简体中文

## 0.7.0 — 2026-12-17

- 增加统一预检、五类资源限额和不可运行原因。八类标量估计器可显式启用联合分布
  重建并记录投影改变量。PEC 表示与目标门零匹配时在采集前拦截。

- 统一 counts 工作流覆盖所有 13 个标签的 I/X/Y/Z 测量；SV 支持对易 Pauli 辅助位校验，
  VD 支持任意 Pauli 两副本 Hadamard test；保留局部 Z 快速路径与离线接口。
- 补全中英文文档及语言导航，移除首页公告式段落，校验文档配对与分发内容。
- 修正 Windows 旧编码下 REM 输出，Bayesian 进度及 CompleteMatrix 警告使用 ASCII；
  用 UTF-8／CP1252／ASCII 及隔离、屏蔽外部 QEM 的子进程检查，包括病态矩阵跳过分支。
- 提供八部分使用手册、分阶段示例、指标、API 与贡献指导，整合文档并更新来源链接。
- 以本地 M3／Tensored 与 DD 内核替代外部委托，保留 Tensored 别名和校准缓存格式；
  移除 mthree／experiments 扩展。未知 M3 不确定性返回 None，求解失败明确报错。
  均衡 M3 校准成本为严格大于 n 的最小 2 次幂；DD 支持偶数恒等序列，不做单脉冲吸收。
- 强化选择契约：vnCDR 条件数、ML 枚举限制与支撑元数据、REM 未投影期望、
  M3／CTMP 响应假设、CTMP 条件质量、IBU 未收敛策略、显式 DD Target 与真实时长、
  冻结 QSE 确认、TEM 聚类 SE／压缩界、PEC 来源。DD 模拟时长需显式选择。
- 独立实现给定 Pauli-Lindblad 噪声的 TEM：middle-out PTM MPO、SVD 压缩、Pauli IC
  测量、未裁剪估计；内部路由支持反向／非相邻双比特门，带 bond／gain／memory 护栏、
  局部压缩诊断、稠密信道测试与示例，无托管服务代码或额外第三方依赖。
- 实现 Pauli QSE 测量、复矩阵、截断 Hermitian 度量求解及秩／条件数／能隙诊断；
  说明 Hamiltonian／子空间假设，范围不含 GSE 或理想态采样。记录 TEM 公开来源许可审计。
- 实现对角 SV、两副本局部 Z VD、给定非负 Pauli-Lindblad PEA＋ZNE，含接受／纯度诊断、
  零结果／小分母错误、确定性采样、独立密度矩阵／半群对照、可选来源对照、示例与许可。
- 将 REM 扁平化并统一七种类接口，含原生逆矩阵／IBU 包装、诊断、REM→ZNE 组合；
  七类核心均为离线校准，保留 CTMP 四参数拟合与整数制备标签，修正规模、校验、推断与准分布。
  分发检查拒绝残留 rem/methods/ 嵌套源码。
- REM 核心只拟合调用方校准 counts／矩阵，移除隐式采集、系统校准与后端名称策略；
  旧 Method(backend).calibrate(..., shots=...) 改为离线拟合或 interfaces.rem 显式采集。
- 提供 CTMP 离线构造、拟合、合并和执行封装；在分配前限制指数规模输出并报告布局诊断。
- 修正 REM counts 校验、别名聚合、旧校准标志及测量映射检查；修正 Bayesian 先验梯度、
  变换后 MCMC 目标和后验区间。
- 修正 M3 layout、独立校准成本和误差说明；历史可选 Qiskit Experiments 扩展随后由原生内核替换。
  缺少估计误差时返回 None。
- 实现独立平稳读出模型下的观测支撑 IBU，含稀疏响应限制、收敛诊断、示例、测试及成本说明。
- 采用 src/diting_q/ 布局，测试通过已安装包运行；Aer 延迟导入，基础安装可离线使用及显示 CLI 帮助。
- 建立独立 DiTing-Q 仓库、GPL-3.0-only 许可、来源与包元数据；开发测试和文档移出导入包；
  外部 ML 对照显式启用；增加 CI、分发检查、便携安装，排除研究记录、模型二进制与缓存。

## 0.6.0

此处记录既有实现快照，不表示已经发布到 PyPI 或 GitHub Release。

- Qiskit 原生 ZNE、PEC、REM、CDR、PT、DD。
- ML 分布回归、数据／模型持久化与留出检查。
- 版本化实验清单和可选平台适配。
- 随机源、分布、噪声参数和指标统一约定。
- 修正 REM 浮点 counts、校准顺序、矩阵回退与 CDR 训练参考处理。
- 导入名统一为 diting_q，并兼容历史模型与数据格式。
