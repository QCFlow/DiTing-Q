# 代码来源与第三方声明

[English](THIRD_PARTY_NOTICES.md) | 简体中文

DiTing-Q 按 GPL-3.0-only 分发，以 Qiskit 线路为核心，不 import Mitiq／Cirq。
取消运行依赖并不免除移植、改写代码的许可义务。正式许可见 [LICENSE](LICENSE)。

## Mitiq 来源

[Mitiq](https://github.com/unitaryfoundation/mitiq) 版权所有者为 Unitary Foundation，
适用 GNU GPL 第 3 版。模块头保留参考路径、版权与修改说明。

| DiTing-Q 模块 | 参考实现 | 本地适配 |
|---|---|---|
| zne | mitiq/zne 的缩放、折叠、外推 | Qiskit 折叠与 NumPy/SciPy 外推 |
| pec | 类型、采样、去极化表示、执行流程 | Qiskit 操作、匹配与离线结果 |
| rem | 读出修正与混淆逆矩阵 | counts／概率接口及校准方法 |
| cdr | Clifford 训练生成、数据回归 | Qiskit 与闭式最小二乘 |
| pt | mitiq/pt/pt.py | Pauli 帧表与 Qiskit 变换 |
| vd | experimental/vd/vd.py、vd_utils.py | 两副本对角化、局部 Z 与聚合 counts |
| pea | experimental/pea/pea.py 流程 | 离线采样／平均；独立 Pauli-Lindblad 半群特化 |

历史早期改写没有可靠的上游 commit 记录，不虚构来源哈希。VD 对角化与 PEA 流程
核对过 2026-11-20 获取的 Mitiq commit `325e00f99ba43864e767ecd4e22c52917b78f59f`；
该哈希不追溯绑定其他早期模块。VD 保留 Unitary Foundation 版权，改用 CX／CH、经典位
索引聚合、输入校验与归一化诊断。任意 Pauli 的 VD Hadamard test 根据
[Huggins 等](https://arxiv.org/abs/2011.07064)的受控置换恒等式独立实现。
PEA 未复制 Mitiq 通用系数重缩放助手，而是用调用方非负积分速率实现 Pauli-Lindblad 半群。

## 独立 SV

sv 模块根据 [Bonet-Monroig 等，PRA 98, 062339 (2018)](https://arxiv.org/abs/1807.10050)
独立实现对角后选择及对易 Pauli 辅助比特校验。曾核对 Apache-2.0 项目 Qermit 的
qermit/postselection/postselect_manager.py，commit
`d8624051e713608ba01f30095ce72a2843876b22`，可选对照仅比较零位选择判据。
未复制或分发 Qermit 代码；本实现适用 GPL-3.0-only，并非 pytket 类的翻译。
见[SV 示例](使用手册.md#sv)。

## 独立 QSE 与 TEM

qse 根据 [McClean 等，arXiv:1603.05681](https://arxiv.org/abs/1603.05681)独立实现。
曾核对上述 Mitiq commit 的 mitiq/qse/{qse.py,qse_utils.py} 流程，未复制代码。
本地使用复 Pauli 乘积与显式秩截断的度量白化，适用 GPL-3.0-only。

2026-11-20 分别核对以下 Apache-2.0 源码快照：

| 项目 | commit | 许可 |
|---|---|---|
| [Qiskit PNA](https://github.com/Qiskit/qiskit-addon-pna) | 9fc9b7fb9c6342fa1e10a7f02b8f8f83d5209fe2 | [Apache-2.0](https://github.com/Qiskit/qiskit-addon-pna/blob/9fc9b7fb9c6342fa1e10a7f02b8f8f83d5209fe2/LICENSE.txt) |
| [Algorithmiq SRC／portc](https://github.com/Algorithmiq/src-method) | 6d39db353a3a9947c0775805c233a3e92c4c7d1b | [License](https://github.com/Algorithmiq/src-method/blob/6d39db353a3a9947c0775805c233a3e92c4c7d1b/LICENSE)、[Notice](https://github.com/Algorithmiq/src-method/blob/6d39db353a3a9947c0775805c233a3e92c4c7d1b/NOTICE) |
| [Algorithmiq monoprop](https://github.com/Algorithmiq/monoprop) | fc2f6fdd0f6c4810c8b0913f4f32b7e3e1567e81 | [License](https://github.com/Algorithmiq/monoprop/blob/fc2f6fdd0f6c4810c8b0913f4f32b7e3e1567e81/LICENSE)、[Notice](https://github.com/Algorithmiq/monoprop/blob/fc2f6fdd0f6c4810c8b0913f4f32b7e3e1567e81/NOTICE) |

上述项目不是分发中的依赖或 TEM 实现，未复制其快照代码。公开云服务文档不等于
服务实现的开源授权。tem 随后依据 [Filippov 等，arXiv:2307.11740v2](https://arxiv.org/html/2307.11740v2)
式 (1)、附录 A/G，独立实现 middle-out MPO 递推及局部 Pauli 信息完备对偶估计。
采用 NumPy/Qiskit，未复制 Algorithmiq、PNA、quimb、portc 或 monoprop 代码。
支持给定局部 Pauli-Lindblad 噪声与单／双比特门，并非官方托管 TEM 服务。
见[QSE](使用手册.md#qse)、[TEM](使用手册.md#tem)。

## 用户提供的研究实现

DD 参考用户本地研究项目 repository/DDPT.py、fullstackqem.py，ML 参考用户提供的
QEMOS／mitigation_2666 特征与训练流程；这些来源树不随包分发，历史路径并非安装依赖。
原始 ML 来源声明保留在 [ml/NOTICE](src/diting_q/ml/NOTICE)。维护者为本分发选择 GPL-3.0，
不因此赋予独立外部仓库或另外获取实验数据以同样许可。

## 独立 IBU

rem/ibu.py 根据 [Pokharel 等，Physical Review Research 6, 013187 (2024)](https://doi.org/10.1103/PhysRevResearch.6.013187)
独立实现迭代 EM 更新，未迁移其代码。本实现适用 GPL-3.0-only，与全矩阵 Bayesian MAP 区分。

## CTMP 与迁移读出方法

类接口来自用户本地 qrem_project/src/methods；CTMP 与助手来自本地 ctmp/ 项目，
于 2026-11-18 迁移，模块头保留来源。CTMP 模型依据
[Bravyi 等，PRA 103, 042605 (2021)](https://doi.org/10.1103/PhysRevA.103.042605)。
2026-11-19 审计对照论文与 Qiskit Ignis 方程，未复制参考项目代码；后续数值与接口修正
记录在模块中，不能称为原样迁移。离线核心从类中移除采集，显式适配放入 interfaces.rem，
响应拟合复用本地估计器。

## 原生内核与依赖

2026-11-26 的 rem/_native_readout.py 中 M3 降维响应／GMRES、逐轴逆，以及
dd/_padding.py 的恒等序列填充是独立 GPL-3.0-only 实现。M3 算法依据
[Nation 等，PRX Quantum 2, 040326 (2021)](https://arxiv.org/abs/2108.12518)。
未复制上游 M3、Qiskit 缓解／填充实现；历史类名表示兼容，非委托外部算法。
这些替换不取消其他改写模块的来源或许可义务。

NumPy、SciPy、Qiskit 为声明依赖，Scikit-learn、Aer、IBM Runtime、QASM3 importer
为可选集成，分别安装并适用各自上游许可。平台适配器接收调用方已认证客户端；
不分发厂商 SDK 源码、平台凭据、模型二进制或外部原始源码树。
