# 贡献指南

[English](CONTRIBUTING.md) | 简体中文

通过 GitHub Issues 提交可复现问题或范围明确的功能建议。请给出 Python、Qiskit、
DiTing-Q 版本、最小线路、预期行为与实际错误。公开报告使用合成数据。

## 本地开发

创建并激活虚拟环境，在仓库根目录运行：

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

包位于 `src/diting_q/`。测试及其子进程使用已安装的包，不通过修改 sys.path 或
PYTHONPATH 绕过安装；可编辑安装直接使用源码。测试不需要凭据或真机，只运行小规模
确定性信道、模型拟合和本地模拟，不能提交云任务或采集研究数据。

可选 ML 源码对照默认跳过；设置 `DITING_Q_REFERENCE_ROOT` 指向包含
`module/machine_learning.py` 的外部参考目录可启用。可选 Mitiq／Qermit 对照分别使用
`DITING_Q_MITIQ_REFERENCE_ROOT`／`DITING_Q_QERMIT_REFERENCE_ROOT`。参考源码不随包分发。

## 修改约定

- 遵守[数据约定](docs/CONVENTIONS.zh-CN.md)，区分 counts、概率与期望值。
- 凭据、认证和提交放在调用方适配层，算法核心保持离线可用。
- 保留原有来源声明，并记录对移植代码的修改。
- 实质性缺陷修复补充回归测试，复用小型夹具。
- 测试输出写入临时目录，示例输出写入 outputs/。
- 不为通过测试而修改历史实验记录。
- 公共行为变更同步修改中英文文档与变更记录。

接入技术遵守[技术规范](docs/ADDING_A_TECHNIQUE.zh-CN.md)。贡献适用 GPL-3.0-only；
不要提交无权按此许可贡献的代码或数据。

## 打包检查

```bash
python -m build
python -m twine check dist/*
python tools/check_distribution.py
```

wheel 只包含 diting_q 及来源声明。源码包另含测试、双语文档与贡献元数据。
排除构建产物、缓存、凭据、模型二进制及研究输出。
