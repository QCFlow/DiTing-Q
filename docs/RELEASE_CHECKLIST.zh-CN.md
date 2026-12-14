[English](RELEASE_CHECKLIST.md) | 简体中文

# 发布检查

在仓库根目录执行：

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m build
python -m twine check dist/*
python tools/check_distribution.py
diting-q-ml --help
diting-q-experiment --help
git diff --check
```

| 检查项 | 要求 |
|---|---|
| 版本 | `pyproject.toml`、包版本、变更记录与发行标签一致 |
| wheel | 包含 `diting_q`、CLI 入口、许可与来源声明；隔离安装后可导入 |
| 源码包 | 包含源码、测试、必要文档、配置与贡献说明 |
| 文档 | 中英文版本配对并互链，本地链接有效，示例与公共 API 一致 |
| 提交内容 | 排除缓存、构建产物、凭据、模型二进制与实验数据 |
| 许可证 | 保留 GPL-3.0-only 及适用的第三方来源、版权与修改声明 |

开发环境与测试要求见[贡献说明](../CONTRIBUTING.zh-CN.md)。
