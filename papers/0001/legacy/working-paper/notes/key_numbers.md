> 写作过程备忘：以下为写作阶段整理的关键数值，最终以正文、表格与 paper/data/ 下的 CSV/verification_notes.md 为准；部分早期数字已按审计结果修正或加限定。

# 论文关键数值与口径备忘

> 本文件由 lead 维护，用于写作时统一数字口径。所有数值均可追溯至 route_a/route_b/route_c 的 outputs CSV 或 event_panel.parquet。

## 1. 样本与数据

- 日频/分钟样本区间: 2022-03-07 至 2026-11-24。
- 日频面板: 584,638 行; 成分资格 in_index: 558,189 行; 5 日有效标签 (in_index & y_5d): 555,279 条。
- 评估期: 2023-07-03 至 2026-11-17（可评分终点与完整路径）；849 个交易日; 507 个 ticker (与 event_panel 匹配的完整路径样本)。
- 原始 OOF 预测 (2023-04-03 至 2026-11-24): 396,027 条; 可评分 5 日终点: 393,663 条; 完整 395 步 5 分钟路径: 393,663 条。
- 5 分钟路径: 每个交易日 1 个隔夜步 + 78 个 5 分钟收盘步 = 79 步; 5 日 = 395 步; 隔夜收益 = 日频复权对数收益 - 盘中对数收益; 路径终值与日频 y_5d 最大绝对差约 3.6e-6。
- 基准: 当期可观测有效成分股的等权平均对数收益; 与 FRED sp500_index 日对数收益相关系数 0.8985。
- 异常过滤: |日对数收益| > 1.2 视为疑似未复权企业行为异常; 不进入市场基准/日收益/隔夜方差窗口; 跨异常日标签置空。
- 财报特征对齐: 严格 date > filed; 使用 SEC 10-K/10-Q 历史披露日; 最近披露日、四季度前披露日 + 365 天; 无前视。
- 评估样本事件状态: Post_Filing 38,134 (9.69%); Quiet 279,389 (70.97%); Event_Due 76,140 (19.34%); 合计 393,663。
- 事件窗口风险: 5 日收益标准差 5.55% (Event_Due) vs 3.73% (Quiet), 约 1.49 倍; 平均路径幅度 6.30% vs 4.76%, 约 1.32 倍; 平均绝对收益 3.71% vs 2.59%。
- 评估样本均值: 全样本 5 日收益标准差 4.14%; 平均路径幅度 5.07%。

## 2. 终点区间与模型比较 (路线 A / 路线 C)

- 5 日 NormCQR: B5_LinearQR_Full IS 0.17503, 覆盖 89.87%; M4_Hybrid_HAR_LGBM IS 0.17518, 覆盖 89.74%; M3_LGBM_MultiFreq IS 0.17713, 覆盖 89.65%。
- MCS (路线 A, H=5): 4 条校准轨道下 B5 与 M4 均进入 90%/95% MCS; B5 rank 1 p=1; M4 p=0.30 (Raw), 0.53 (NormCQR), 0.835 (EW), 0.894 (ACI)。
- DM (NormCQR): M3 vs B5 +0.002114 (DM +4.211, p=2.54e-5); M4 vs M3 -0.001960 (DM -7.610); M4 vs B4 -0.001575 (DM -3.648); B4 vs B3 -0.000759 (DM -2.225, p=0.0261)。
- 多期限 (NormCQR, 路线 A): H=1 N=395,554; B3 IS 0.07864, B4 0.07761, B5 0.07714, M3 0.07774, M4 0.07718; B4-B3 DM -5.727 (p=1.02e-8)。
- H=5 N=393,663; B3 0.17752, B4 0.17676, B5 0.17503, M3 0.17713, M4 0.17518; B4-B3 DM -2.225 (p=0.0261)。
- H=21 N=386,111; B3 0.35339, B4 0.35612, B5 0.35395, M3 0.35788, M4 0.35362; B4-B3 DM +2.089 (p=0.0367); M4-B4 -0.002498 (DM -1.845, p=0.065)。
- 校准稳定性 H=5 M4: Raw roll RMSE 2.17pp, Q1-Q5 range 1.25pp; NormCQR W=63 1.73pp/1.30pp; EW 0.94 1.22pp/0.71pp; EW 0.96 1.33pp/0.87pp; ACI gamma=0.05 1.33pp/0.45pp。
- DQ 检验: H=5 50/50 组在 5% 拒绝 (max p=2.20e-4); 多期限每 horizon 28/28 拒绝。需在文中解释共同冲击/高功效, 不把 DQ 作为唯一标准。
- 经济价值 (路线 A, 170 周, 单边 10bp): EqualWeight 净年化 12.87%, 波动 12.96%, 净 Sharpe 0.993, MaxDD -13.64%; VolTarget10 M3 净年化 8.41%, 波动 9.67%, 跟踪误差 0.33pp, 净 Sharpe 0.869; VolTarget10 M4 净年化 8.23%, 波动 9.42%, 跟踪误差 0.58pp, Sharpe 0.873; VolTarget10 EWMA 跟踪误差 0.87pp, Sharpe 0.859。

## 3. 终点-路径缺口与首次突破 (路线 B / 路线 C)

- 路线 B 主模型 M3 + ACI_NormCQR: 终点越界 10.20%; 路径至少一次越界 18.34%; 差值 8.14pp。
- 路线 C B5_Base + Pooled_NormCQR: 终点覆盖 89.87% (越界 10.13%); 路径安全 81.67% (越界 18.33%); 路径破而终点不破 (whipsaw) 占路径破 44.72%。
- 首次突破时点 (any breach, 占全样本): Day1 1.513%, Day2 2.980%, Day3 4.130%, Day4 4.768%, Day5 4.949%; 合计 18.34%。
- 隔夜首次突破占比: 20.60% (any); 下破约 20.8%。
- 监控敏感性: 全样本 5m close 18.34%, 5m 柱内高低价代理 19.53% (+1.19pp); 测试首年 (2025-04-08 至 2026-04-08) 5m close 16.48%, 1m 同步收盘 17.00% (+0.52pp), 柱内代理 17.61% (+1.13pp)。
- 方差时钟: 隔夜 step=0 占 5 日总方差 36.81% (pre-cutoff); 等步 t=0.25 实际方差时间 0.746, t=0.5 为 0.853。
- ABM 双边生存率 (t=1): 实测 98.49%, ABM 隐含 99.88%; (t=5): 实测 81.66%, ABM 隐含 79.22%; 前低后反超。
- 生存模型: KM BSS=0; CoxPH_MultiFreq Uno C 0.5731, IBS 0.04223, BSS +0.416%, ECE 0.0070; Weibull AFT C 0.5735, BSS +0.321%; LGBM_DiscreteSurv C 0.5684, BSS +0.163%; ABM_Implied C 0.5544, BSS -0.083%; ABM_Realized C 0.5785, BSS -10.65%, ECE 0.0535。
- 竞争风险稳健推断 (Lower_First / Upper_First): aci_width HR 0.843 (p_boot 9.8e-7) / 0.805 (1.1e-7); interval_skew_asym 1.115 (1.2e-4) / 0.846 (0.003); har_tot_w 1.045 (0.00146) / 1.058 (6.3e-6); downside_dvol_22d 1.021 (0.00439) / 1.017 (0.0709); mkt_dvol_5d 0.929 (0.0115) / 0.930 (0.0619); rv_ratio_dw 1.016 (0.297) / 1.036 (0.00435)。
- 竞争风险消融: GeoOnly 的 Lower_Any BSS +0.246%; Geo+Daily +0.374%; Geo+Daily+HF +0.416%; 高频块联合 Wald p: Lower_Any 0.0076, Lower_First 0.0136, Upper_First 0.00032。几何变量贡献约 62.2% 的 IBS 技能 (report); 需注明机械成分。
- 非重叠 5 日子样本 (41,630 train / 36,736 test): CoxPH_MultiFreq Uno C 0.5612, BSS +0.288%; Weibull AFT C 0.5616, BSS +0.325%。

## 4. 财报周期、Event-Mondrian 与路径安全 (路线 C)

- 终点 B5_Base: Pooled NormCQR 覆盖 89.87%, MPIW 11.84%, IS 0.17503, Quiet 91.56%, Due 82.21%, gap +9.35pp; Event_Mondrian 覆盖 89.87%, MPIW 12.08%, IS 0.17219, Quiet 89.80%, Due 90.13%, gap -0.33pp。
- 终点 B5_Filing: Pooled 89.90%, 11.93%, IS 0.17126, Quiet 90.08%, Due 88.96%, gap +1.12pp; Event_Mondrian 89.79%, 12.01%, IS 0.17168, Quiet 89.76%, Due 89.97%, gap -0.21pp。
- 终点 M4_Filing: Pooled 89.79%, 11.82%, IS 0.17067, Quiet 89.90%, Due 89.12%, gap +0.78pp; Event_Mondrian 89.69%, 11.88%, IS 0.17110, Quiet 89.65%, Due 89.93%, gap -0.28pp。
- 终点 M3_Filing: Pooled 89.67%, 11.88%, IS 0.17185; Event 89.55%, 11.93%, IS 0.17226。
- DM 终点: B5_Filing vs B5_Base (Pooled) -0.003791 (DM -7.52); M3 -0.005301 (-8.53); M4 -0.004528 (-8.11); B5_Base Event vs Pooled -0.002849 (-4.96); M4_Filing Pooled vs B5_Filing Pooled -0.000584 (-2.65); M4_Filing Event vs B5_Filing Event -0.000579 (-2.57); M4_Filing Event vs Pooled +0.000434 (+3.35, 条件覆盖改善的代价); M4_Filing Pooled vs M4_Base Event -0.001612 (-5.46)。
- 终点 MCS (18 组合): M4_Filing Pooled rank 1 p=1 (mean loss 0.17122); M4_Filing Event rank 2 p=0.505; B5_Filing Pooled p=0.505; M4_Base Event p=0.044 被 95% MCS 剔除; 所有 Base Pooled p=0.000。
- 路径 B5_Base: Terminal_NormCQR path_cov 81.67%, due 70.52%, PathIS 0.21914; ABM_Reflection 88.65%, due 78.70%, PathIS 0.20911, width ratio 1.192; Pooled_Path_NormSup 89.74%, due 80.09%, PathIS 0.20904, 1.235; Event_Mondrian_Path_Sup 89.79%, due 90.15%, PathIS 0.20413, 1.258。
- 路径 B5_Filing: Pooled_Path 89.74%, due 88.41%, PathIS 0.20320; Event_Path 89.67%, due 89.95%, PathIS 0.20342。
- 路径 M4_Filing: ABM 88.63%, due 87.80%, PathIS 0.20250; Pooled_Path 89.61%, due 88.59%, PathIS 0.20239, 1.225; Event_Path 89.53%, due 89.91%, PathIS 0.20261, 1.233。
- 路径 MCS (24 组合): M4_Filing Pooled_Path rank 1 p=1; M4_Filing ABM rank 2 p=0.844; M4_Filing Event_Path rank 3 p=0.844; B5_Base Terminal/ABM/Pooled_Path p=0.000 (被剔除)。
- 路径 DM: B5_Base ABM vs Terminal -0.010083 (DM -6.71); B5_Base Event_Path vs Pooled_Path -0.004927 (-5.55); B5_Filing Pooled_Path vs B5_Base Pooled_Path -0.005861 (-7.62); M4_Filing Event_Path vs B5_Filing Event_Path -0.000811 (-2.57); B5_Filing Event_Path vs Pooled_Path +0.000224 (+1.18, p=0.239)。
- 路径宽度代价: 路径安全区间比 B5 终点区间宽约 22.5%-25.8%; Event_Mondrian 在 Due 窗口进一步加宽 (如 B5_Base 路径 15.13%→20.83%; M4_Filing 18.76%→19.76%)。
- 截止日审计 (<= 2026-10-08, n=381,299): B5_Base Event vs Pooled 终点 -0.002700 (DM -5.04), 路径 -0.004656 (-5.69); B5_Filing 终点 +0.000386 (DM +2.63), 路径 +0.000201 (ns); M4_Filing 终点 +0.000377 (DM +2.99), 路径 +0.000187 (ns); 即特征入模后 Event_Mondrian 在终点有小幅代价。
- 安慰剂面板 (138 draws, 16 组): 所有组 n_beats_real=0。Cal_RowPerm 30x: real -0.002849, placebo mean +3.3e-5; Cal_PhaseShift 6x: +1.73e-4; Cal_TickerSwap 20x: -1.15e-4 (保留 4.0% 终点/11.5% 路径); Model_WithinDayPerm 5x: -3.99e-4 (保留 10.5%/12.2%); Model_TickerSwap 5x: -3.94e-4 (保留 10.4%/11.9%); Model_PhaseShift45: B5 保留 19.3%/20.0%, M3 50.9%/47.7%, M4 40.2%/41.4%。
- 冻结切分审计 (route_c/audit.py; train label_end < 2025-04-08, test 2025-04-08 起, n=169,572, 373 日): 路径直接分位预测: multi 0.22579, daily 0.22710, daily+event 0.21919, multi+event 0.21801; multi+event vs multi -0.00776, 95% CI [-0.01109, -0.00443]; 年度 2025/2026 及 5 个非重叠起点均为负。terminal: multi+event 0.18572 vs multi 0.19096; due 路径 multi+event 覆盖 86.74% vs multi 77.79%。
- 早期独立样本 (2014-2021, 2018-2021 测试, 477 tickers, 1003 日, 412,807 行): path score calendar 0.18912, shuffle 0.18933, flag 0.18713, age 0.18740, filing 0.18691; due group 0.24095→0.22791; 2020 年单年区间包含零。

## 5. 论文表格/图计划

- 表 1: 事件状态样本与风险特征 (regime_descriptives)。
- 表 2: 模型与特征组设定。
- 表 3: 5 日终点区间主结果 (6 模型 × Pooled/Event_Mondrian, 含 Raw 基线说明)。
- 表 4: 终点/路径关键 DM 对比与 MCS。
- 表 5: 多期限区间得分与高频增量。
- 表 6: 路径安全结果 (selected tracks)。
- 表 7: 生存模型与竞争风险 (selected)。
- 表 8: 稳健性与安慰剂 (cutoff + 6 类安慰剂)。
- 表 9: 经济价值初探 (Selected strategies)。
- 附录: 特征定义; 完整终点/路径表; 完整安慰剂; 早期样本; 监控敏感性; 复现说明。
- 图 1: 事件窗口风险与条件覆盖 (R)。
- 图 2: 终点-路径缺口与首次突破时点/生存 (R)。
- 图 3: 终点 IS 与多期限高频衰减 (R)。
- 图 4: 路径安全-宽度前沿与分状态覆盖 (R)。
- 图 5: 竞争风险 HR 森林图与特征重要性 (R)。
- 图 6: 安慰剂分布与早期样本验证 (R)。
- 附录图: 经济价值 NAV/跟踪误差; 校准 Pareto; ABM 理论差距。
