# Terminal Coverage Is Not Path Safety

[英文论文](paper/Terminal_Coverage_Is_Not_Path_Safety.pdf) · [实证表](tables/) · [图形](figures/)

## 工作区入口

在 papers/0001 下运行, 使用项目虚拟环境

| 用途 | 入口 | 输出 |
|---|---|---|
| 正式复现 | python run.py | results.duckdb, tables/, figures/, paper/ |
| 单例回放 | python live.py | 编辑文件顶部参数, 查看控制台结果 |
| 固定预测四格对照 | python -m src.path_lab | exploration/001_fixed_oof/ |
| 21 日预热对照 | python -m src.warmup | exploration/002_warmup/ |

探索实验只读主库, 每次重跑会更新对应编号目录。单例补算边界依赖固定预测四格对照。原始面板与审计脚本仍按原有相对路径调用。

预热实验 D 首次拟合使用 21 个已结算训练日, 随后按季度扩展。2023-04 起复用相同训练集的原版 M3_Filing 预测。两组均等满 21 个已结算预测日开始计分, 分别使用最近 21 日和最多 63 日。dates.csv 中 full_window 指凑满 63 日。summary.csv 中 cold 是尚未满 63 日的计分期, 属于 early 的子集。early 和 common 分别表示原版计分前和原版同期, all 为两者合计。original 保留原版预热历史。

## 论文编译

在本目录运行 `bash src/build_paper.sh`。编译中间文件写入 `.build/paper/`, 正式 PDF 写回 `paper/`。分章节源码、表格源码及 refs.bib 与 main.tex 一起保留, 图片引用外部 figures/。

## 主样本

主结果按 **label_end ≤ 2026-10-08** 筛选。五日预测从 2023-07-03 到 2026-10-01，覆盖 816 个预测日、507 个 ticker、378,509 个唯一股票日期组合。10 月只有一个预测日。原 393,082 行版本保留在本地 archive_pre_cutoff/，仅作延长样本对照，末段 SEC 记录可能不完整。

| 口径 | 终点覆盖 | 路径覆盖 | 预计申报窗路径覆盖 |
|---|---:|---:|---:|
| M3 Base 终点校准 | 90.03% | 82.01% | 71.32% |
| M3 Filing 对称路径分组校准 | 94.50% | 89.83% | 90.22% |
| 同上，非对称校准 | 94.48% | 89.78% | 90.13% |

M3 Base 终点与路径覆盖的缺口为 8.03 个百分点。以整日横截面为单位做 2,000 次循环区块重抽样，21 日区块的 95% 区间为 7.29–8.83 个百分点。按年及其他区块长度见 [annual](tables/audit_annual.csv) 和 [bootstrap](tables/audit_bootstrap.csv)。

## 对照和解释

- [申报日历](tables/audit_sec_hits.csv) 仅以预测日之前的 10-K、10-Q 构造时钟，未来实际申报只用于核验。预计窗口随后五个交易日申报率为 39.25%，Quiet 为 0.35%。分母为有 CIK 的股票日期，Quiet 有 1,632 行未映射。同一事件可对应多个预测日。无法从这些日期推定业绩首次公开时间。
- [嵌套消融](tables/exp1_horizon_dm.csv) 固定线性分位数模型，分别从未按未来路径筛选的行情构造 1、5、10、21 日标签。每个期限单独截止和清洗，期限内所有模型共用股票日期。Daily 仅含 15 个日频变量。旧 B3_Daily 等同于 DailyMarketHF，另含 3 个市场日内变量。Base 再加 21 个个股高频变量，Clock 增加 8 个日历变量，Filing 为 BaseClock 加上 3 个波动交互项。收益改善按逐行分数计算，DM 检验用每日平均损失，HAC 滞后取期限长度。另见 [21 日混合模型](tables/exp1_hybrid_h21.csv)。
- [风险配平](tables/matched_risk.csv) 以 M3 Filing 非对称分组路径带为参照，分别匹配平均宽度、总体止损率和已实现下尾 ES5。匹配系数用全评价样本估算，只能事后比较。等宽时 B5 基准与财报方案总体止损率为 5.07% 和 5.06%，预计申报窗为 9.58% 和 4.92%，Quiet 为 4.13% 和 5.08%。不能解读为收益全面提高。止损按首次下触格子的超额对数收益扣 10 bps，年化拖累为单笔均值线性折算。
- [相关性敏感性](tables/exp5_rho.csv) 按等相关公式计算组合风险。M3 Base 在相关系数 0.30 下实现 9.96% 年化波动，过去 63 日相关性版本为 12.18%。区间针对超额收益，净值使用股票简单收益。风险缩放只能视为近似。
- [固定预测重分配](tables/allocation_permutation.csv) 分别在同日股票间打乱标准化上下界变化。加入财报变量的 199 次重分配经验 p 为 0.005，随后加分组校准的 999 次检验 p 为 0.276。此处检验给定预测下的分配效果，与原有模型重训和日历置换分开报告。固定日期平移不作随机化推断。
- [名义覆盖率敏感性](tables/exp2_alpha_sensitivity.csv) 固定原始 5% 和 95% 分位数模型，改变校准水平。保留重新拟合选项。历史日频测试全体 p 为 0.484，预计窗口 p 为 1.54e-7。

### 嵌套线性模型的区间评分改善

| 预测期 | 样本 | 高频相对日频 | 申报特征相对 Base |
|---:|---:|---:|---:|
| 1 日 | 380,400 | 1.55% | 0.45% |
| 5 日 | 378,509 | 1.12% | 2.01% |
| 10 日 | 376,154 | 0.82% | 2.16% |
| 21 日 | 370,972 | 0.16%（p=0.645） | 1.46%（p=0.0013） |

另以 M3 混合架构固定做 21 日配对检验，加入申报特征后评分由 0.34866 降至 0.34217，改善 1.86%（DM = −4.10，p = 0.000042）。

在四个期限上，8 个时钟变量之外再加 3 个波动交互项，均没有显著改善。10 日到 21 日的变化也说明申报信号并非随期限单调增强。

## 数据边界

预测资格按历史成分区间匹配。原五日库在构造市场收益时用了分钟库内所有可用股票的等权均值，含部分成分期外记录。为与已有预测对齐，主表明确沿用这个市场基准。已修复共享代码对 PyArrow 列名的识别。[历史成分基准对照](tables/benchmark_sensitivity.csv) 固定预测，以当时成分均值重新计算每格超额收益，M3 Base 终点和路径覆盖为 90.08% 和 82.14%。没有对这个替代基准重新训练整套模型。

395 步是规则监控网格，含向前填充。2024-12-23 股票中位数仅有 11 个五分钟格。排除跨该日的 2,324 条路径后，终点和路径覆盖为 89.98% 和 81.92%。详见 [稀疏日](tables/audit_sparse_days.csv)、[过滤敏感性](tables/audit_clean_grid.csv) 和 [波动与网格分组](tables/grid_and_volatility.csv)。完整路径筛选可能遗漏退市、停牌等极端观察，没有专门的退市收益数据，不能排除幸存者偏差。

## 复现

在仓库根目录运行。需要项目 Python 环境、R 和 TeX。输入包括 data/lab.duckdb、data/minute_bars.duckdb、data/companyfacts.zip、papers/0001/0001.duckdb。run.py 只读输入并刷新结果。build_panel.py 是独立的上游生成器，不需要在复现前运行。raw_features.parquet 是本地原始特征缓存，原始行情或特征逻辑改变时应重新生成。

```sh
.venv/bin/python papers/0001/run.py
.venv/bin/python papers/0001/audit_before_ppt.py
.venv/bin/python -m pytest test/paper_0001 test/test_factors.py test/test_labels.py test/test_filing_calendar.py -q
```

本次五日主表复用了截止前已生成的季度样本外预测，重算统计及校准。B2 HAR 使用重建后多出的 515 条训练候选波动率标签重新拟合。多期限对照独立训练。旧档案包含原文、图表、结果库和早期探索性计算，不进入主表。

## SEC 版本核对

data/companyfacts.zip 为原快照，data/companyfacts/ 是另一个较新快照。两份文件对历史研究使用的 CIK 和 2011-01-01 至 2022-06-01 的 21,859 条定期申报键给出一致记录。新版在评价期内补录 41 条 10-K 或 10-Q，集中于 2026-07-28 和 07-29。补录会改变 1,409 行的特征，其中 238 行状态改变。保持原预测不变，剔除这 1,409 行后，基准终点覆盖 90.02%、路径覆盖 81.98%、校准后路径覆盖 89.82%。主结果继续使用原快照和原截止日。新增 509 条截止日后至 11-24 的申报不进入主结果。详见 [版本清单](tables/companyfacts_versions.csv) 和 [修订敏感性](tables/calendar_revision.csv)。可用以下命令单独重跑。

```sh
.venv/bin/python papers/0001/companyfacts_audit.py
cd papers/0001
../../.venv/bin/python -m src.calendar_revision
```

## 可选 SEC 更新

保留原 data/companyfacts.zip。将新 [submissions.zip](https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip) 原样放入 data/，可运行下列独立核验。代码读取主文件和历史分片，对照 10-K、10-Q 及 8-K Item 2.02，保留 acceptance 时间，只输出 sec_snapshot.parquet 和 tables/sec_snapshot_validation.csv。该步骤不会改写主库或后移截止日。8-K 提交时间仍可能晚于实际公告。新版本 [companyfacts.zip](https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip) 建议分日期归档。

```sh
.venv/bin/python papers/0001/sec_snapshot.py
```
