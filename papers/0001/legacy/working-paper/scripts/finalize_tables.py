from pathlib import Path

T = Path(__file__).resolve().parents[1] / "tables"

def patch(name, pairs):
    p = T / name
    s = p.read_text(encoding="utf-8")
    for old, new in pairs:
        if old in s:
            s = s.replace(old, new)
        elif new not in s:
            print("MISSING", name, ":", old[:70])
    p.write_text(s, encoding="utf-8")

patch("tab_regime.tex", [
    (r"路径幅度为 $M_{i,t}-m_{i,t}$ 的样本均值。无条件下覆盖是仅用训练期（$\text{label\_end}<2023$ 年 7 月 1 日）拟合的简单 90\% 终点区间在评估期的分状态覆盖率，仅作描述性基准；隔夜方差占比为 5 日总方差中隔夜步的占比；隔夜首次越界占比为路线 B 主模型（M3 + ACI）首次越界发生在隔夜步的比例。数据来源：\texttt{paper/data/regime\_descriptives.csv} 与 \texttt{regime\_risk\_benchmark.csv}。",
     r"路径幅度为 $M_{i,t}-m_{i,t}$ 的样本均值；隔夜方差占比为 5 日总方差中隔夜步的占比；隔夜首次越界占比为路线 B 主模型（M3 + ACI）首次越界发生在隔夜步的比例。数据来源：\texttt{paper/data/regime\_descriptives.csv}；无条件下覆盖率见正文。"),
])

patch("tab_terminal.tex", [
    (r"M4（+财报）+Pooled 在 18 个候选组合的 90\%/95\% MCS 中排名第 1（$p_{\mathrm{MCS}}=1$），其 Event-Mondrian 版本排名第 2（$p_{\mathrm{MCS}}=0.505$）。",
     r"MCS 候选集为 6 个模型 × {Pooled, Event-Mondrian, Event-Mondrian EW} 共 18 个组合，不含 Raw 与 Pooled\_EW；90\% MCS 含 7/18、95\% 含 10/18。M4（+财报）+Pooled 在候选集内排名第 1（$p_{\mathrm{MCS}}=1$），其 Event-Mondrian 版本排名第 2（$p_{\mathrm{MCS}}=0.505$）。按行等权 IS，M4\_Filing Raw（0.17017）与 B5\_Filing Raw（0.17050）低于 M4\_Filing Pooled（0.17067）。"),
])

patch("tab_path.tex", [
    (r"M4（+财报）+Pooled 路径上确界在 24 个候选组合的 MCS 中排名第 1（$p_{\mathrm{MCS}}=1$），其 ABM 与 Event-Mondrian 版本 $p_{\mathrm{MCS}}=0.844$；B5（基准）的终点区间、ABM 与 Pooled 路径上确界均被 95\% MCS 剔除（$p_{\mathrm{MCS}}=0.000$）。",
     r"MCS 候选集为 6 个模型 × {ABM, Pooled 路径, Event-Mondrian 路径, Event-Mondrian EW 路径} 共 24 个组合，不含终点区间；90\% MCS 含 14/24、95\% 含 16/24。M4（+财报）+Pooled 路径上确界排名第 1（$p_{\mathrm{MCS}}=1$），其 ABM 与 Event-Mondrian 版本 $p_{\mathrm{MCS}}=0.844$；B5（基准）的 ABM 与 Pooled 路径上确界均被 95\% MCS 剔除（$p_{\mathrm{MCS}}=0.000$）；终点区间为参照，未进入候选集。在 B5 基准上，Pooled 路径上确界与 ABM 反射的 PathIS 差为 $-0.000074$（DM $=-0.23$，$p=0.819$）。"),

    (r"B5（基准）的终点区间、ABM 与 Pooled 路径上确界均被 95\% MCS 剔除（$p_{\mathrm{MCS}}=0.000$）。",
     r"B5（基准）的 ABM 与 Pooled 路径上确界均被 95\% MCS 剔除（$p_{\mathrm{MCS}}=0.000$）；终点区间为参照，未进入候选集。"),])

patch("tab_audit.tex", [
    (r"注：训练集为到期日早于 2025-04-08 的 207,202 条路径，测试集为之后入场的 169,572 条路径、373 个交易日。",
     r"注：样本为标签到期日不晚于 2026-10-08 的 379,089 条路径；训练集为到期日早于 2025-04-08 的 207,202 条，测试集为之后入场的 169,572 条、373 个交易日，另有 2,315 条跨切分路径。审计特征组为 route\_b 的 $F2$（12 维）/$F3$（34 维）加 8 个财报特征，共 42 维，并非主实验的 48 维；仅作独立方向复核。"),
])

patch("tab_early.tex", [
    (r"2014--2021 年训练样本为 352,875 条，2018--2021 年测试样本为 412,807 条、477 只股票、1,003 个交易日。",
     r"训练期为 2014--2017 年，2018--2021 年测试样本为 412,807 条、477 只股票、1,003 个交易日。"),
])

patch("tab_models.tex", [
    (r"\setlength{\tabcolsep}{4pt}", r"\setlength{\tabcolsep}{2.5pt}"),
])

print("notes patched")
