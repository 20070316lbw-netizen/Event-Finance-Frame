# 终点安全不等于路径安全：财报周期、多频信息与五日风险区间共形预测

> 当前研究见 [0001](../../README.md)。随附图表可用于编译。重新生成图表需要旧版 route_a、route_b、route_c 的输出和对应 Parquet 缓存。以下命令从仓库根目录运行。

本目录是一份**简洁 PDF 工作论文/研究报告**的历史归档，整合 Event-Finance-Frame 项目三条研究路线（route_a、route_b、route_c）的实证结果。

- **成品 PDF**：`Event-Finance-Frame-Working-Paper.pdf`（编译后另生成 `main.pdf`，共 25 页，含 5 幅图、9 张表、参考文献与复现附录）
- **LaTeX 源码**：`main.tex`、`sections/`、`tables/`、`figures/`、`refs.bib`
- **数值核验与审稿排雷**：`data/verification_notes.md`、`data/README.md`
- **复现脚本**：`scripts/figures.R`（R + ggplot2）、`scripts/make_tables.py`、`scripts/finalize_tables.py`、`analysis/build_descriptives.py`

> 说明：作者署名、单位与致谢尚未填写；封面的“工作论文（Working Paper）”为占位，可在 `main.tex` 的 `\author{...}` 中替换。本报告为研究性工作论文，不构成投资建议。

## 1. 报告讲了什么

报告围绕一个核心问题：**终点覆盖率达标，是否等于持有期路径安全？**

- 基于 2022-03-07 至 2026-11-24 标普 500 成分股日频与 5 分钟行情，在 393,663 条完整 5 日路径上评估。
- 终点 90% 区间的覆盖率约 89.9%，但同一区间只能保证约 81.7% 的路径安全；18.34% 的路径至少一次越界，其中约 44.7% 是“终点仍安全”的假突破，20.6% 的首次越界发生在隔夜。
- 财报周期窗口占评估样本 19.34%，5 日波动率约为安静期的 1.5 倍；汇总共形校准在该窗口的覆盖率仅约 82%，Event-Mondrian 分层校准将其拉回约 90%，同时存在宽度与整体 IS 的权衡。
- 将 11 维严格事前财报周期特征入模后，M4（+财报）混合模型在 18 个校准后终点候选组合的 MCS 中排名第一；但 Raw 行等权 IS 更低，报告已对此作限定说明。
- 路径上确界共形校准以约 22%–26% 的宽度代价把路径安全率提升至约 89.6%–89.9%；ABM 反射基准在高斯假设下表现不足，尤其在事件窗口。
- 采用 138 次多维安慰剂、截止日复验、冻结切分审计、2014–2021 年早期样本与监控频率敏感性检验，并逐条报告局限。

## 2. 与 route_a / route_b / route_c 的对应

| 报告章节 | 内容 | 主要来源 |
|---|---|---|
| 第 2 节 | 数据、5 日路径、财报周期状态、模型与共形方法 | route_b 数据工程 + route_c 事件面板 + route_a 模型 |
| 3.1 节 | 多频信息、模型比较、预测期限、校准稳定性 | route_a exp1/exp2/exp3 |
| 3.2 节 | 终点—路径缺口、首次越界时点、监控敏感性、ABM 诊断 | route_b phase1/phase2 |
| 3.3 节 | 财报周期、Event-Mondrian、特征入模 × 事后校准 2×2 | route_c exp1 |
| 3.4 节 | 路径上确界共形、ABM 反射、路径安全前沿 | route_c exp2 |
| 3.5 节 | 首次下破生存模型、竞争风险与稳健推断 | route_b phase3 |
| 4.1 节 | 多维安慰剂、截止日、冻结切分、早期样本 | route_c exp3/exp4/audit/history |
| 4.2 节 | 监控频率、目标波动率组合的经济价值初探 | route_a exp4 + route_b phase2 |
| 附录 A/B/C | 模型与特征、补充表、复现说明 | 全部路线 |

## 3. 如何编译 PDF

环境：macOS + TeX Live（XeLaTeX、BibTeX）、R（已安装 ggplot2 与 scales）、Python 3.12（项目 `.venv`）。

```bash
cd papers/0001/legacy/working-paper
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
cp main.pdf Event-Finance-Frame-Working-Paper.pdf
```

或直接运行：

```bash
bash papers/0001/legacy/working-paper/build.sh
```

## 4. 如何重新生成图表与数据

所有命令均在项目根目录执行。

```bash
# 1) 审计与描述性数据（papers/0001/legacy/working-paper/data/*.csv、verification_notes.md）
PYTHONPATH=. .venv/bin/python papers/0001/legacy/working-paper/analysis/build_descriptives.py

# 2) 表格（papers/0001/legacy/working-paper/tables/*.tex）
.venv/bin/python papers/0001/legacy/working-paper/scripts/make_tables.py
.venv/bin/python papers/0001/legacy/working-paper/scripts/finalize_tables.py

# 3) 图（papers/0001/legacy/working-paper/figures/*.pdf；R + ggplot2）
Rscript papers/0001/legacy/working-paper/scripts/figures.R

# 4) 编译 PDF
bash papers/0001/legacy/working-paper/build.sh
```

注：`make_tables.py` 读取 `papers/0001/legacy/working-paper/data/` 与 `route_*/outputs/`，`finalize_tables.py` 补充表注与数学转义；`figures.R` 使用 `R/plot_style.R` 的主题与配色。若要重跑路线实证，请先按 `data/README.md` 与各 route 的 `run_all.py` 重建缓存。

## 5. 关键口径与限制（详见 `data/verification_notes.md`）

- **评估样本**：393,663 条完整 5 日路径、849 个交易日、507 个 ticker，2023-07-03 至 2026-11-17；原始预测 396,027 条中 2,364 条未到期/缺路径（2,200 条最后 5 日未到期 + 164 条 33 起退市/并购窗口），另有 930 条因 48 维特征缺失未进入预测。
- **主模型与口径**：路线 B 路径/生存主模型为 M3 + ACI_NormCQR；路线 C 终点主实验为 6 模型 × 2 校准，路径为 6 模型 × 5 校准；MCS 的 mean_loss 为日期等权，表 2/3 的 IS/PathIS 为行等权。
- **财报披露代理**：事件状态基于 SEC 10-K/10-Q 历史提交日与历史周年/披露间隔估计，不是真实业绩公告日；全文使用“预计披露窗口/披露周期”表述。
- **5 分钟路径**：395 步 = 5 日 ×（1 隔夜 + 78 个 5 分钟收盘）；5 分钟离散监控不是连续监控；1 分钟与柱内高低价代理仅作敏感性。
- **路径极值**：`path_min_rx` / `path_max_rx` 仅作评估标签与已结算校准反馈，不作为预测日特征；训练与校准严格按结算日 purge。
- **事件窗口收益归因**：Cal_TickerSwap 保留 4.0%/11.5% 点估计（n=20，emp_p≈0.048），报告避免绝对因果解读。
- **M4_Filing “排名第 1”**：仅在 18 个校准后候选组合的日期等权 MCS 内成立；Raw 行等权 IS 更低（0.17017/0.17050 对 0.17067），表注与正文均作限定。
- **经济价值**：170 个非重叠 5 日调仓期，含 33 笔估算退出、单边 10bp 成本、无冲击/融资成本；仅为风险预算可行性的初步证据，不是可交易策略的收益证明。
- **未被本报告引用的历史数字**：route_c 的“纯高斯噪声对照”、route_a 的“78,865 持仓观察”、早期训练样本 352,875 等无对应输出，本报告未使用；详见 `data/verification_notes.md`。

## 6. 文件清单

- `main.tex`, `sections/`, `refs.bib`, `main.pdf`, `Event-Finance-Frame-Working-Paper.pdf`
- `figures/fig1_horizon_models.pdf`, `fig2_terminal_path_gap.pdf`, `fig3_event_risk_coverage.pdf`, `fig4_path_frontier.pdf`, `fig5_competing_risk_hr.pdf`
- `tables/tab_*.tex`
- `data/regime_descriptives.csv`, `sample_overview.csv`, `terminal_path_gap.csv`, `regime_risk_benchmark.csv`, `audit_clean.csv`, `README.md`, `verification_notes.md`
- `analysis/build_descriptives.py`, `analysis/build_summary.json`
- `scripts/figures.R`, `scripts/make_tables.py`, `scripts/finalize_tables.py`, `build.sh`
- `notes/key_numbers.md`（写作时使用的关键数值备忘）

---

*本目录由 Event-Finance-Frame 项目自动生成与整理；数据与代码来源见项目根目录。*
