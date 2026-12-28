# paper/data 数据表说明（README）

本目录仅包含论文用描述性统计与新汇总表，以及数值核验笔记；不改动 route_a / route_b / route_c 既有文件。
生成脚本：`paper/analysis/build_descriptives.py`（从工作区既有 parquet/CSV 只读计算）。

## 1. 评估样本（严格对齐路线 C）

- 来源：`data/parquet/route_c/raw_oof_h5.parquet` 中 `model == 'B5_Filing'` 且 `date >= 2023-07-01`；按 `(date, ticker)` 一对一左连 `data/parquet/route_c/event_panel.parquet`；要求 `actual` 非空且 `path_min_rx` / `path_max_rx` 非空。
- 结果：**393,663 行、849 个交易日、507 个 ticker**；可评分区间 **2023-07-03 至 2026-11-17**（原始预测窗口至 2026-11-24）。
- 三态 `filing_regime`：`0 = Post_Filing`（非待披露窗且 `days_since_filing ∈ [1,10]`）、`1 = Quiet`（其余）、`2 = Event_Due`（`est_days_to_anniv ∈ [-4,10]` 或 `days_since_filing ∈ [78,98]`）。评估样本计数 38,134 / 279,389 / 76,140，占比 9.6870% / 70.9716% / 19.3414%。
- 5 日路径：395 步 = 5 个交易日 × (1 个隔夜步 + 78 个 5 分钟收盘步)；5 分钟收盘离散监控；路径极值自 2023-04-01 起提取。
- 基准：当期可观测、特征完整的成分股等权组合；收益为相对该组合的累计对数超额收益（不是官方 S&P 500 价格指数）。

## 2. 文件与字段

### `regime_descriptives.csv`
按 `filing_regime` 的描述性统计（含 `total` 行）。行权：评估样本 393,663。

| 字段 | 说明 |
|---|---|
| `filing_regime`, `regime_label` | `0/1/2/total` 与标签 |
| `n`, `share_pct` | 行数、占评估样本比例（%） |
| `mean_5d`, `std_5d` | `y_5d` 均值、样本标准差（ddof=1），对数收益小数 |
| `q05_5d`, `q95_5d` | `y_5d` 5%/95% 经验分位（线性插值） |
| `mean_abs_5d` | `mean(|y_5d|)` |
| `mean_path_min`, `mean_path_max`, `mean_path_range` | `path_min_rx`、`path_max_rx` 均值，及 `path_max_rx - path_min_rx` 均值 |
| `mean_overnight_var_share_5d` | 可选列；行级前向 5 日隔夜方差占比 `Σ_{t+1..t+5} rx_ov² / Σ_{t+1..t+5} rx_daily²` 的均值；全样本 0.377048 |
| `m3aci_overnight_first_breach_share_pct` | 可选列；路线 B 主模型 M3+ACI 路径破位中，首次破位发生在隔夜步的比例（%）；全样本 20.6009% |

### `sample_overview.csv`
两列 `metric,value`；用于论文样本表/脚注与口径核对。关键行：面板 584,638；in_index 558,189；完整路径（全样本）424,541；每模型原始 OOF 425,919 = 29,892 预热（2023Q2）+ 396,027 评估期；可评分 393,663；无标签 2,364 = 2,200（最后 5 个交易日未到期）+ 164（33 起退市/并购事件窗口）；event_panel 直接筛选 394,593（= 393,663 + 930 特征缺失行）；H=1/5/21 可评分 395,554 / 393,663 / 386,111；`2025-04-08` 分界 train/test/purge gap = 207,202 / 184,146 / 2,315；exp3 entry-date cutoff 381,299（标签最晚 2026-10-15）；audit label-end cutoff 379,089（train 207,202 / test 169,572 / gap 2,315）。

### `terminal_path_gap.csv`
长表：`section,metric,hold_day,horizon_days,sample,value,unit,source,definition`。`value` 在 `unit=pct` 时为百分数（0–100），`pp` 为百分点，`bps` 为基点，`ratio` 为比值，`log_return` 为对数收益小数。主要 section：

- `headline_route_b_m3_aci`：路线 B 主模型 M3_LGBM_MultiFreq + ACI_NormCQR（393,663 条）的终点/路径风险差距；terminal breach 10.2009%，path breach 18.3395%，gap 8.1386pp，whipsaw（路径破而终点不破，条件于路径破位）44.3778%，隔夜首次破位占比 20.6009%，平均超调 84.4924 / 62.4712 bps。
- `breach_timing`：持有日 1–5 的首次破位分布（读自 `phase2_breach_timing.csv`；含累计/占全部破位比例/隔夜占比）。
- `monitoring_sensitivity`：5m close baseline、5m intrabar HL proxy（全样本与测试首年）、1m sync close（测试首年）。
- `abm_horizon`：0.25–5.0 日 KM 生存率、ABM 各基准与方差时钟。注意：发布版 `km_two_surv_vt_published_pct` 在 0.25/0.5 日行按原始方差时间 0.25/0.5 评估，而 `abm_*_var_matched` 与 `elapsed_var_time_at_eq_grid_days` 使用 0.746/0.853；`km_two_surv_vt_matched_pct` 为按匹配方差时间重算的 KM。整数日两者一致。
- `regime_breach_route_b_m3_aci`：路线 B M3+ACI 在 Post/Quiet/Event_Due 下的终端/路径/假突破/隔夜占比。
- `route_c_crosscheck`：路线 C exp1/exp2 关键组合（B5_Base Pooled/Terminal、EM Path Sup；B5_Filing/M4_Filing Pooled Path；M4_Filing EM Path Sup）的 terminal coverage、path coverage、whipsaw、宽度比、PathIS 等。
- `variance_clock`：训练期（<2025-04-08）隔夜方差占比 36.8086%，以及 0.25/0.5 等步对应方差时间 0.746113 / 0.852790。
- `cross_route_checks`：路线 B survival_spells 与路线 C event_panel/raw 评估样本在 393,663 行上路径极值完全一致（max abs diff = 0），终点 `terminal_cum_rx` 与 `y_5d` 最大绝对差 3.6009e-6。

### `regime_risk_benchmark.csv`
**简单无条件基准，不是主要模型结果。** 用训练期 `in_index & y_5d 非空 & label_end_5d < 2023-07-01`（n=158,257）的 `y_5d` 5%/95% 分位（-0.060414 / 0.058023，宽 11.8437%）构造固定 90% 终点区间，在评估样本按 regime 统计覆盖/破位；Event_Due 行另给相对 Quiet 的 `mean_abs_5d`、`std_5d`、`mean_path_range`、`mean_overnight_var_share_5d` 比率（1.4326 / 1.4906 / 1.3227 / 1.4442）。若改用入场日 `<2023-07-01` 拟合，分位为 -0.060034 / 0.057778，结论几乎不变。

### `audit_clean.csv`
由 `route_c/outputs/audit.csv` 清洗：保留 10 个 group（`all,due,dense,2025,2026,offset_0..4`；未含 `other`）与 8 个 task，共 200 行；补充 `role`、`audit_task`、`significant_95_unadjusted`、`is_key_group` 等列。`comparison` 中文标注对比含义：`[terminal]/[path]/[pooled]/[grouped]` 为原始或校准后直接对比；`multi_event: 分组校准 vs 统一校准` 等为同一模型的分组 vs 统一校准对比。`score`/`base_score` 对 terminal 为区间得分，对 path 为路径惩罚区间得分；`daily_diff`、`ci_low`、`ci_high` 为按日配对差及 Bartlett 核 20 阶 HAC 正态近似 95% 区间（未做多重比较校正）。

**AUDIT 重要限定**：audit 样本 = 379,089（`label_end_5d <= 2026-10-08`，train 207,202 / test 169,572 / purge gap 2,315；test 373 日，2025-04-08 至 2026-10-01）。audit 的特征集是 route_b 的 `F2(12)` / `F3(34)` + 8 个财报特征（剔除 3 个 `*_x_vol`），即 daily=12、multi=34、daily_event=20、multi_event=42；**不是**路线 C 主实验的 48 维（37+11）。audit 是对历史关联/增量方向的独立复核，不应表述为路线 C 主结果的直接复现。`group=due` 为 `filing_regime==2`；`dense` 要求未来 5 个交易日每天 78 个 5 分钟桶完整（23,077 行）；`offset_i` 为 `day_idx % 5 == i`。

## 3. 通用约定

- 所有比率若为 `pct` 均以 0–100 表示，保留 4 位小数；`pp` 为百分点；`bps` 为基点。
- 收益为对数小数，保留 6 位小数；`std` 为 ddof=1；分位为线性插值（pandas 默认）。
- MCS 的 `mean_loss` 是**日期等权**（先每日截面均值，再对 849 日等权平均）；`exp*_summary` 的 `interval_score` / `path_is` 是**行等权**。两者数值不可直接混用；详见 `verification_notes.md` §3。
- 路线 B `survival_spells.parquet`、`oof_intervals.parquet` 与路线 C 评估样本在 `(date,ticker)` 上完全一致（393,663）；路径极值、`y_5d` 与 `terminal_cum_rx` 的对应关系已核对。
- 主要核验结论、不一致清单与审稿排雷见 `verification_notes.md`。