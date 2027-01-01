# Event-Finance-Frame

[![CI](https://github.com/20070316lbw-netizen/Event-Finance-Frame/actions/workflows/ci.yml/badge.svg)](https://github.com/20070316lbw-netizen/Event-Finance-Frame/actions/workflows/ci.yml)
![Last Commit](https://img.shields.io/github/last-commit/20070316lbw-netizen/Event-Finance-Frame)
[![License](https://img.shields.io/badge/License-PolyForm_Noncommercial_1.0.0-blue)](LICENSE)
---
分钟阶段读取 `HF_API_KEY` 或 `HF_DATA_API_KEY`, 根据文件版本跳过已覆盖的分钟行情

## Zed 工作区

论文和 Studio 各自使用独立 Git 仓库. 首次使用时将 EFF-Papers 克隆到 `papers/`, 将 EFF-Studio 克隆到 `studio/`. 已有独立仓库时跳过此步.

在仓库根目录运行 `uv sync` 安装可编辑的 `event_finance_frame` 包. 按任务单独打开窗口:

- `zed -n .` 开发 EFF, 主窗口排除论文, Studio 和大批数据文件
- `zed -n papers` 编写论文和实验, 共用根目录的 `.venv` 和 `src`
- `zed -n studio` 开发 Rust 项目, 排除 `target` 和 `dist`

实验命令若以仓库根目录为基准, 在 papers 终端先运行 `cd ..`.

## Kaggle 多频预训练

在本地项目根目录运行以下代码, 从两个只读 DuckDB 导出训练包到新目录

```python
from event_finance_frame.pretrain import prepare

print(prepare("dist/kaggle"))
```

用 `uv build --wheel --out-dir dist/kaggle` 打包当前源码。将生成的 wheel 和
`train.f16`, `train.npy`, `valid.f16`, `valid.npy` 放在同一个私有 Kaggle Dataset。
在 Kaggle 导入 [示例 Notebook](examples/kaggle_pretrain.ipynb), 挂载数据并选择加速器。
Notebook 在 Python 3.12+ 环境用 `pip --no-deps` 离线安装 wheel, 沿用已有的 NumPy 和 PyTorch。
CUDA 使用可见 GPU, TPU 使用环境已有的 TorchTPU 或 PyTorch/XLA。首次运行先看 200 步测速结果。

| 模型 | 宽度 | 层数 | 前馈层 | 每个位置激活的参数量 |
| --- | ---: | ---: | --- | ---: |
| dense_s | 256 | 6 | 1024 | 4,731,662 |
| moe_s | 256 | 6 | 8 个 512 维专家, 选 2 个 | 4,743,950 |
| dense_l | 512 | 8 | 2048 | 25,196,046 |
| moe_l | 512 | 8 | 8 个 1024 维专家, 选 2 个 | 25,228,814 |

每个样本以历史成分股的交易日收盘为界, 使用此前完整的 24 个月和 52 周,
截至当日的 126 个交易日及当日美东时间 10:50 到 15:59 的 310 个分钟位置。
按频率依次用 0.1, 0.04, 0.02, 0.001 缩放收盘对前收和高低收对开盘的对数比,
成交量取 `log1p(volume) / 10`。分钟缺口保持 NaN, 不参与注意力键, 池化和重建。
训练截至 2024 年末, 2025 年验证, 2026 年留出。剔除跨分界标签, 低频缺口及
绝对单日对数收益超过项目异常阈值 1.2 的窗口。

训练时随机遮盖 15% 的位置。模型重建被遮盖的特征, 并预测未来 5 个交易日的
累计对数收益分位数, 已实现波动率, 收盘路径极值分位数和标普 500 状态。
实现波动率为日对数收益平方和的平方根, 指数状态按累计对数收益的 -1% 和 1% 分档。
五项任务权重依次为 0.20, 0.20, 0.20, 0.25, 0.15。跨模型对比使用
`task_loss`, 训练用 `loss` 另加 0.01 倍 MoE 均衡项。

默认全局批量 256, 5 亿输入位置向上取整到 3815 步, 计入缺失分钟。
测速另报有效位置吞吐量。每 250 步及训练结束保存 `last.pt`, 并在固定 8 批验证样本上
记录损失。续训传入 `resume` 路径, `steps` 始终表示目标总步数。

---

运行检查与测试

```bash
uv run ruff check .
uv run pytest -v
```
---

## License

本项目代码与发行二进制采用 [PolyForm Noncommercial License 1.0.0](LICENSE) 许可协议, 禁止用于任何商业用途, 仅限非商业学术研究与个人学习使用
