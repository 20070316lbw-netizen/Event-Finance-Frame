#!/usr/bin/env python3
"""Generate LaTeX tables for the paper from route outputs.

Run from project root: .venv/bin/python papers/0001/legacy/working-paper/scripts/make_tables.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[3]
OUT = PAPER / "tables"
DATA = PAPER / "data"
BUILD = PAPER / "build"
OUT.mkdir(parents=True, exist_ok=True)
BUILD.mkdir(parents=True, exist_ok=True)


def pct(x: float, digits: int = 2) -> str:
    return f"{100.0 * float(x):.{digits}f}"


def num(x: float, digits: int = 4) -> str:
    return f"{float(x):.{digits}f}"


def signed(x: float, digits: int = 4) -> str:
    v = float(x)
    return f"{v:+.{digits}f}"


def sci(x: float, digits: int = 1) -> str:
    v = float(x)
    if abs(v) < 1e-12:
        return "0"
    exp = int(np.floor(np.log10(abs(v))))
    mant = v / (10.0 ** exp)
    return f"{mant:.{digits}f}\\times10^{{{exp}}}"


def tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )


def write_table(name: str, body: str) -> None:
    (OUT / name).write_text(body, encoding="utf-8")


def wrap_table(
    *,
    label: str,
    caption: str,
    colspec: str,
    header: str,
    rows: list[str],
    notes: str,
    size: str = "\\footnotesize",
    tabcolsep: str = "2.5pt",
) -> str:
    return "\n".join(
        [
            "\\begin{table}[htbp]",
            "  \\centering",
            f"  {size}",
            f"  \\setlength{{\\tabcolsep}}{{{tabcolsep}}}",
            "  \\begin{threeparttable}",
            f"  \\caption{{{caption}}}",
            f"  \\label{{{label}}}",
            f"  \\begin{{tabular}}{{{colspec}}}",
            "    \\toprule",
            header,
            "    \\midrule",
            *rows,
            "    \\bottomrule",
            "  \\end{tabular}",
            "  \\begin{tablenotes}[flushleft]",
            "    \\footnotesize",
            f"    {notes}",
            "  \\end{tablenotes}",
            "  \\end{threeparttable}",
            "\\end{table}",
            "",
        ]
    )


# ---------------------------------------------------------------------------
# Table 1: regime descriptives (computed from event panel + raw OOF keys)
# ---------------------------------------------------------------------------
def make_regime_table() -> None:
    """Table 1: regime descriptives, unconditional benchmark coverage and overnight risk shares."""
    reg = pd.read_csv(DATA / "regime_descriptives.csv")
    label_map = {"Post_Filing": "披露后", "Quiet": "安静期", "Event_Due": "预计披露窗口", "Total": "全样本"}
    reg["regime_label"] = reg["regime_label"].map(label_map)
    order_map = {"披露后": 0, "安静期": 1, "预计披露窗口": 2, "全样本": 3}
    reg["order"] = reg["regime_label"].map(order_map)
    reg = reg.sort_values("order")
    rows = []
    for _, r in reg.iterrows():
        rows.append(
            "    " + " & ".join(
                [
                    str(r["regime_label"]),
                    f"{int(r['n']):,}",
                    f"{float(r['share_pct']):.2f}",
                    f"{100*float(r['std_5d']):.2f}",
                    f"{100*float(r['mean_path_range']):.2f}",
                    f"{100*float(r['mean_overnight_var_share_5d']):.2f}",
                    f"{float(r['m3aci_overnight_first_breach_share_pct']):.2f}",
                ]
            ) + " \\\\"
        )
    header = (
        "    \\makecell{财报状态} & \\makecell{观测数} & \\makecell{占比 (\\%)} & "
        "\\makecell{5 日标准差 (\\%)} & \\makecell{平均路径幅度 (\\%)} & "
        "\\makecell{隔夜方差占比 (\\%)} & "
        "\\makecell{隔夜首次越界占比 (\\%)} \\\\"
    )
    body = wrap_table(
        label="tab:regime",
        caption="样本、事件状态与隔夜风险特征（评估期 2023-07-03 至 2026-11-17，$n=393{,}663$ 条完整 5 日路径）",
        colspec="lrrrrrrr",
        header=header,
        rows=rows,
        notes="注：财报状态基于严格事前的 SEC 10-K/10-Q 披露历史构造；预计披露窗口为历史周年/披露间隔估计，并非真实公告日。路径幅度为 $M_{i,t}-m_{i,t}$ 的样本均值。无条件下覆盖是仅用训练期（$\\text{label\\_end}<2023$ 年 7 月 1 日）拟合的简单 90\\% 终点区间在评估期的分状态覆盖率，仅作描述性基准；隔夜方差占比为 5 日总方差中隔夜步的占比；隔夜首次越界占比为路线 B 主模型（M3 + ACI）首次越界发生在隔夜步的比例。数据来源：\\texttt{paper/data/regime\\_descriptives.csv} 与 \\texttt{regime\\_risk\\_benchmark.csv}。",
        tabcolsep="2.5pt",
    )
    write_table("tab_regime.tex", body)



# ---------------------------------------------------------------------------
# Table 2: terminal intervals (route C 2x2)
# ---------------------------------------------------------------------------
def make_terminal_table() -> None:
    d = pd.read_csv(ROOT / "route_c/outputs/exp1_terminal_summary.csv")
    keep = [
        ("B5_Base", "B5 基准", "Pooled_NormCQR", "Pooled"),
        ("B5_Base", "B5 基准", "Event_Mondrian_NormCQR", "Event-Mondrian"),
        ("M3_Base", "M3 基准", "Pooled_NormCQR", "Pooled"),
        ("M3_Base", "M3 基准", "Event_Mondrian_NormCQR", "Event-Mondrian"),
        ("M4_Base", "M4 基准", "Pooled_NormCQR", "Pooled"),
        ("M4_Base", "M4 基准", "Event_Mondrian_NormCQR", "Event-Mondrian"),
        ("B5_Filing", "B5+财报", "Pooled_NormCQR", "Pooled"),
        ("B5_Filing", "B5+财报", "Event_Mondrian_NormCQR", "Event-Mondrian"),
        ("M3_Filing", "M3+财报", "Pooled_NormCQR", "Pooled"),
        ("M3_Filing", "M3+财报", "Event_Mondrian_NormCQR", "Event-Mondrian"),
        ("M4_Filing", "M4+财报", "Pooled_NormCQR", "Pooled"),
        ("M4_Filing", "M4+财报", "Event_Mondrian_NormCQR", "Event-Mondrian"),
    ]
    rows = []
    for m, mlabel, c, clabel in keep:
        r = d[(d["model"] == m) & (d["calibration"] == c)].iloc[0]
        rows.append(
            "    "
            + " & ".join(
                [
                    mlabel,
                    clabel,
                    pct(r["picp"]),
                    pct(r["mpiw"]),
                    num(r["interval_score"]),
                    pct(r["quiet_cov"]),
                    pct(r["due_cov"]),
                    f"{r['quiet_minus_due_pp']:+.2f}",
                ]
            )
            + " \\\\"
        )
    header = (
        "    \\makecell{模型} & \\makecell{校准} & \\makecell{覆盖\\(\\%)} & "
        "\\makecell{均宽\\(\\%)} & \\makecell{区间得分\\IS} & "
        "\\makecell{Quiet 覆盖\\(\\%)} & \\makecell{Due 覆盖\\(\\%)} & "
        "\\makecell{Quiet$-$Due\\(pp)} \\\\"
    )
    body = wrap_table(
        label="tab:terminal",
        caption="五日终点区间：特征入模（Base vs Filing）× 校准方式（Pooled vs Event-Mondrian）",
        colspec="llrrrrrr",
        header=header,
        rows=rows,
        notes="注：名义覆盖率为 90\\%，评估样本 $n=393{,}663$。B5/M3/M4 分别代表全特征线性分位数、多频 LightGBM 与 1:1 混合模型；基准为 37 维多频特征，+财报为加入 11 维严格事前财报周期特征。IS 越小越好。表中仅列 Pooled 与 Event-Mondrian；Raw 与 EW 版本见路线 C 输出。M4（+财报）+Pooled 在 18 个候选组合的 90\\%/95\\% MCS 中排名第 1（$p_{\\mathrm{MCS}}=1$），其 Event-Mondrian 版本排名第 2（$p_{\\mathrm{MCS}}=0.505$）。",
        tabcolsep="3pt",
    )
    write_table("tab_terminal.tex", body)


# ---------------------------------------------------------------------------
# Table 3: path safety
# ---------------------------------------------------------------------------
def make_path_table() -> None:
    d = pd.read_csv(ROOT / "route_c/outputs/exp2_path_summary.csv")
    keep = [
        ("B5_Base", "Terminal_NormCQR", "终点区间"),
        ("B5_Base", "ABM_Reflection", "ABM 反射"),
        ("B5_Base", "Pooled_Path_NormSup", "Pooled 路径"),
        ("B5_Base", "Event_Mondrian_Path_Sup", "Event 路径"),
        ("B5_Filing", "Pooled_Path_NormSup", "Pooled 路径"),
        ("B5_Filing", "Event_Mondrian_Path_Sup", "Event 路径"),
        ("M4_Filing", "ABM_Reflection", "ABM 反射"),
        ("M4_Filing", "Pooled_Path_NormSup", "Pooled 路径"),
        ("M4_Filing", "Event_Mondrian_Path_Sup", "Event 路径"),
        ("M4_Filing", "Event_Mondrian_Path_EWSup", "Event EW 路径"),
    ]
    rows = []
    for m, c, clabel in keep:
        r = d[(d["model"] == m) & (d["calibration"] == c)].iloc[0]
        rows.append(
            "    "
            + " & ".join(
                [
                    m.replace("_Base", "（基准）").replace("_Filing", "（+财报）"),
                    clabel,
                    pct(r["path_cov"]),
                    pct(r["term_cov"]),
                    f"{r['width_ratio_vs_b5_term']:.3f}",
                    num(r["path_is"]),
                    pct(r["due_path_cov"]),
                ]
            )
            + " \\\\"
        )
    header = (
        "    \\makecell{模型} & \\makecell{路径校准} & \\makecell{路径安全\\(\\%)} & "
        "\\makecell{终点覆盖\\(\\%)} & \\makecell{宽度比} & \\makecell{PathIS} & "
        "\\makecell{Due 路径安全 (\\%)} \\\\"
    )
    body = wrap_table(
        label="tab:path",
        caption="五日路径安全：终点区间、ABM 反射与路径上确界共形校准",
        colspec="llrrrrr",
        header=header,
        rows=rows,
        notes="注：评估样本 $n=393{,}663$；路径安全指 5 分钟收盘监控下 395 步均未触碰上下界。宽度比为相对 B5 基准终点 NormCQR 均宽（11.84\\%）的比值；PathIS 越小越好。B5 基准终点区间的假突破率为 44.7\\%（占路径越界样本）。M4（+财报）+Pooled 路径上确界在 24 个候选组合的 MCS 中排名第 1（$p_{\\mathrm{MCS}}=1$），其 ABM 与 Event-Mondrian 版本 $p_{\\mathrm{MCS}}=0.844$；B5（基准）的终点区间、ABM 与 Pooled 路径上确界均被 95\\% MCS 剔除（$p_{\\mathrm{MCS}}=0.000$）。",
        tabcolsep="3pt",
    )
    write_table("tab_path.tex", body)


# ---------------------------------------------------------------------------
# Table 4: survival models
# ---------------------------------------------------------------------------
def make_survival_table() -> None:
    d = pd.read_csv(ROOT / "route_b/outputs/phase3_survival_metrics.csv")
    names = {
        "KM_Baseline": "KM 基准",
        "ABM_Implied": "ABM（隐含波动率）",
        "ABM_Implied_Drift": "ABM（隐含+漂移）",
        "ABM_Realized": "ABM（已实现波动率）",
        "CoxPH_GeoOnly": "CoxPH（仅几何）",
        "CoxPH_NoGeo_MultiFreq": "CoxPH（无几何，多频）",
        "CoxPH_Daily": "CoxPH（日频）",
        "CoxPH_MultiFreq": "CoxPH（多频）",
        "Weibull_AFT": "Weibull AFT",
        "LGBM_DiscreteSurv": "LightGBM 离散生存",
    }
    order = list(names)
    rows = []
    for m in order:
        r = d[d["model"] == m].iloc[0]
        rows.append(
            "    "
            + " & ".join(
                [
                    names[m],
                    f"{r['uno_c_index']:.3f}",
                    f"{r['ibs']:.5f}",
                    f"{100*r['bss_vs_km']:+.3f}",
                    f"{r['ece_d5']:.4f}",
                    pct(r["mean_pred_breach_d5"]),
                    pct(r["obs_breach_d5"]),
                ]
            )
            + " \\\\"
        )
    header = (
        "    \\makecell{模型} & \\makecell{Uno $C$} & \\makecell{IBS} & "
        "\\makecell{BSS\\(\\%)} & \\makecell{ECE} & "
        "\\makecell{预测下破率\\(\\%)} & \\makecell{实测下破率\\(\\%)} \\\\"
    )
    body = wrap_table(
        label="tab:survival",
        caption="五日下破风险的生存模型评估（测试集 184,146 条路径）",
        colspec="lrrrrrr",
        header=header,
        rows=rows,
        notes="注：事件定义为 5 日持有期内至少一次下破；评估时点为第 1--5 日收盘，未下破者观察时长记为 396 日。BSS 相对训练集 KM 基准；ECE 按预测概率分位数分箱。ABM（已实现波动率）虽然 Uno $C$ 较高，但 BSS 与 ECE 明显恶化，说明排序能力不能替代概率校准。",
        tabcolsep="3pt",
    )
    write_table("tab_survival.tex", body)


# ---------------------------------------------------------------------------
# Table 5: placebo battery
# ---------------------------------------------------------------------------
def make_placebo_table() -> None:
    d = pd.read_csv(ROOT / "route_c/outputs/exp4_placebo_summary.csv")
    keep = [
        ("Cal_RowPerm", "Terminal", "B5_Base", "行置换", "终点"),
        ("Cal_RowPerm", "Path", "B5_Base", "行置换", "路径"),
        ("Cal_PhaseShift", "Terminal", "B5_Base", "日期平移", "终点"),
        ("Cal_PhaseShift", "Path", "B5_Base", "日期平移", "路径"),
        ("Cal_TickerSwap", "Terminal", "B5_Base", "CIK 互换", "终点"),
        ("Cal_TickerSwap", "Path", "B5_Base", "CIK 互换", "路径"),
        ("Model_WithinDayPerm_B5", "Terminal", "B5_Filing", "日内置换", "终点"),
        ("Model_WithinDayPerm_B5", "Path", "B5_Filing", "日内置换", "路径"),
        ("Model_TickerSwap_B5", "Terminal", "B5_Filing", "特征端互换", "终点"),
        ("Model_TickerSwap_B5", "Path", "B5_Filing", "特征端互换", "路径"),
        ("Model_PhaseShift45", "Terminal", "B5_Filing", "+45d 平移", "终点"),
        ("Model_PhaseShift45", "Terminal", "M4_Filing", "+45d 平移", "终点"),
    ]
    rows = []
    for fam, target, model, fam_label, tgt in keep:
        r = d[(d["placebo_family"] == fam) & (d["target"] == target) & (d["model"] == model)].iloc[0]
        rows.append(
            "    "
            + " & ".join(
                [
                    fam_label,
                    model.replace("_Base", "（基准）").replace("_Filing", "（+财报）"),
                    tgt,
                    f"{r['real_diff_vs_pooled']:+.6f} ({r['real_dm_vs_pooled']:+.2f})",
                    f"{r['placebo_mean_diff']:+.6f} [{r['placebo_min_diff']:+.6f}, {r['placebo_max_diff']:+.6f}]",
                    f"{int(r['n_beats_real'])}/{int(r['n_draws'])}",
                ]
            )
            + " \\\\"
        )
    header = (
        "    \\makecell{安慰剂家族} & \\makecell{模型} & \\makecell{目标} & "
        "\\makecell{真实 $\\Delta$（DM）} & \\makecell{安慰剂均值 $\\Delta$ [最小, 最大]} & "
        "\\makecell{胜出/次数} \\\\"
    )
    body = wrap_table(
        label="tab:placebo",
        caption="多维安慰剂检验：真实财报日历效果与安慰剂分布",
        colspec="lllrrr",
        header=header,
        rows=rows,
        notes="注：$\\Delta$ 为相对 Pooled 基线模型的日均损失差（终点为 IS，路径为 PathIS），负值表示优于基线；DM 为真实处理对 Pooled 的 Diebold--Mariano 统计量。安慰剂均值与范围为同族抽样下处理对 Pooled 的均值损失的描述性汇总。全部 16 组汇总、138 次抽样中，$n_{\\mathrm{beats\\ real}}=0$；完整结果见 \\texttt{route\\_c/outputs/exp4\\_placebo\\_summary.csv}。",
        tabcolsep="3pt",
    )
    write_table("tab_placebo.tex", body)


# ---------------------------------------------------------------------------
# Table 6: economic value
# ---------------------------------------------------------------------------
def make_econ_table() -> None:
    d = pd.read_csv(ROOT / "route_a/outputs/exp4_economic_value.csv")
    keep = [
        ("EqualWeight_SP500", "等权基准"),
        ("InvWidth_M4_Hybrid_HAR_LGBM", "逆宽度（M4）"),
        ("VolTarget10_B1_EWMA_t", "目标波动率（EWMA）"),
        ("VolTarget10_B3_LinearQR_Daily", "目标波动率（B3 日频）"),
        ("VolTarget10_B4_HAR_QR", "目标波动率（B4 HAR）"),
        ("VolTarget10_M3_LGBM_MultiFreq", "目标波动率（M3 多频）"),
        ("VolTarget10_M4_Hybrid_HAR_LGBM", "目标波动率（M4 混合）"),
    ]
    rows = []
    for key, label in keep:
        r = d[d["strategy"] == key].iloc[0]
        te = "—" if pd.isna(r["vol_tracking_err"]) else f"{100*r['vol_tracking_err']:.2f}"
        rows.append(
            "    "
            + " & ".join(
                [
                    label,
                    pct(r["ann_return_net"]),
                    pct(r["ann_vol"]),
                    te,
                    f"{r['sharpe_net']:.3f}",
                    pct(r["max_drawdown"]),
                    pct(r["avg_turnover"]),
                ]
            )
            + " \\\\"
        )
    header = (
        "    \\makecell{策略} & \\makecell{净年化\\(\\%)} & \\makecell{波动率\\(\\%)} & "
        "\\makecell{跟踪误差\\(pp)} & \\makecell{净 Sharpe} & \\makecell{最大回撤\\(\\%)} & "
        "\\makecell{每期换手 (\\%)} \\\\"
    )
    body = wrap_table(
        label="tab:econ",
        caption="风险区间宽度的经济价值初探（170 个非重叠 5 日调仓期）",
        colspec="lrrrrrr",
        header=header,
        rows=rows,
        notes="注：首期免建仓费，之后按目标权重与漂移权重之差的绝对值收取单边 10 个基点；33 笔持仓因异常或缺失行情按缺口前最后有效价格估算退出。净年化为算术均值年化，波动率基于毛收益；目标波动率组合未计融资成本。比较基准为等权标普 500 成分股组合。本表仅作区间宽度用于风险预算的辅助证据，不构成可交易策略的收益证明。",
        tabcolsep="3pt",
    )
    write_table("tab_econ.tex", body)


# ---------------------------------------------------------------------------
# Table A1: model definitions
# ---------------------------------------------------------------------------
def make_models_table() -> None:
    rows = [
        ("B0 无条件", "无", "0", "最近 252 日经验分位数", "仅作基准"),
        ("B1 EWMA-$t$", "EWMA 波动率", "1", "尺度化 Student-$t$", "参数波动率基准"),
        ("B2 HAR-RV-$t$", "$B4\\_HAR$", "14", "Ridge 对数波动率 + Student-$t$", "高频参数基准"),
        ("B3 日频线性 QR", "$F2$", "12", "线性分位数回归", "日频基准"),
        ("B4 HAR 线性 QR", "$B4\\_HAR$", "14", "线性分位数回归", "纯高频线性"),
        ("B5 全特征线性 QR", "$F3_{\\mathrm{EXT}}$", "37", "线性分位数回归", "路线 A/C 主线性模型"),
        ("M1 LightGBM 日频", "$F1$", "7", "LightGBM 分位数", "树模型基准"),
        ("M2 LightGBM 日频全特征", "$F2$", "12", "LightGBM 分位数", "树模型日频"),
        ("M3 LightGBM 多频", "$F3_{\\mathrm{EXT}}$", "37", "LightGBM 分位数", "路线 A/C 主树模型"),
        ("M4 混合", "$F3_{\\mathrm{EXT}}$", "37", "B5 与 M3 分位数 1:1 平均", "路线 A/C 主混合模型"),
        ("B5/M3/M4 + 财报", "$F3_{\\mathrm{EXT}}$ + 11 维财报", "48", "同对应 Base 模型", "路线 C 财报增强模型"),
    ]
    table_rows = []
    for a, b, c, d, e in rows:
        table_rows.append("    " + f"{a} & {b} & {c} & {d} & {e}" + " \\\\")
    header = (
        "    \\makecell{模型} & \\makecell{特征集} & \\makecell{维度} & "
        "\\makecell{估计方法} & \\makecell{说明} \\\\"
    )
    body = wrap_table(
        label="tab:models",
        caption="终点区间模型与特征集",
        colspec="llcll",
        header=header,
        rows=table_rows,
        notes="注：所有分位数模型拟合约 5\\%、50\\%、95\\% 分位数；LightGBM 统一使用 300 棵树、学习率 0.03、31 个叶子、最小叶样本 250、$\\lambda_2=5$。$F1$ 为 7 维日频波动率；$F2$ 为 12 维日频+动量；$B4\\_HAR$ 为 14 维高频 HAR；$F3_{\\mathrm{EXT}}$ 为 37 维扩展多频特征。财报特征定义见附录正文。",
        tabcolsep="4pt",
    )
    write_table("tab_models.tex", body)


# ---------------------------------------------------------------------------
# Table A2: early sample
# ---------------------------------------------------------------------------
def make_early_table() -> None:
    d = pd.read_csv(ROOT / "route_c/outputs/history.csv")
    rows = []
    for grp, glabel in [("all", "全样本"), ("due", "预计披露窗口")]:
        for m, mlabel in [
            ("shuffle", "随机置换特征"),
            ("flag", "预计披露单标记"),
            ("age", "距上次提交天数"),
            ("filing", "八列历史周期特征"),
        ]:
            r = d[(d["group"] == grp) & (d["model"] == m)].iloc[0]
            rows.append(
                "    "
                + " & ".join(
                    [
                        glabel,
                        mlabel,
                        f"{int(r['n']):,}",
                        f"{r['score']:.5f}",
                        f"{r['diff']:+.5f} [{r['low']:+.5f}, {r['high']:+.5f}]",
                    ]
                )
                + " \\\\"
            )
    header = (
        "    \\makecell{样本} & \\makecell{特征} & \\makecell{观测数} & "
        "\\makecell{路径评分} & \\makecell{相对基线差 [95\\% HAC]} \\\\"
    )
    body = wrap_table(
        label="tab:early",
        caption="早期独立日频样本（2018--2021 测试集）：历史披露周期特征的增量",
        colspec="llrrl",
        header=header,
        rows=rows,
        notes="注：基线为不含财报周期的日历/行情基线（全样本评分 0.18912；预计披露窗口 0.24095）；路径评分基于未来五个收盘点，并非 5 分钟路径。2014--2021 年训练样本为 352,875 条，2018--2021 年测试样本为 412,807 条、477 只股票、1,003 个交易日。2020 单年区间包含零；随机置换为一次固定种子负对照。",
        tabcolsep="3pt",
    )
    write_table("tab_early.tex", body)


# ---------------------------------------------------------------------------
# Table A3: frozen split audit
# ---------------------------------------------------------------------------
def make_audit_table() -> None:
    d = pd.read_csv(ROOT / "route_c/outputs/audit.csv")
    keep = [
        ("terminal", "all", "multi", "daily", "终点", "多频 vs 日频"),
        ("terminal", "all", "multi_event", "multi", "终点", "多频+财报 vs 多频"),
        ("terminal", "all", "multi_event", "daily_event", "终点", "多频+财报 vs 日频+财报"),
        ("path", "all", "multi", "daily", "路径", "多频 vs 日频"),
        ("path", "all", "multi_event", "multi", "路径", "多频+财报 vs 多频"),
        ("path", "due", "multi_event", "multi", "路径（Due）", "多频+财报 vs 多频"),
        ("path", "all", "multi_event", "daily_event", "路径", "多频+财报 vs 日频+财报"),
        ("multi_event", "all", "grouped", "pooled", "路径（分组）", "Event 分组 vs 统一校准"),
    ]
    rows = []
    for task, grp, m, b, tlabel, comp in keep:
        r = d[(d["task"] == task) & (d["group"] == grp) & (d["model"] == m) & (d["base"] == b)].iloc[0]
        rows.append(
            "    "
            + " & ".join(
                [
                    tlabel,
                    comp,
                    f"{int(r['n']):,}",
                    f"{r['daily_diff']:+.5f}",
                    f"[{r['low']:+.5f}, {r['high']:+.5f}]",
                ]
            )
            + " \\\\"
        )
    header = (
        "    \\makecell{任务} & \\makecell{比较} & \\makecell{观测数} & "
        "\\makecell{日均评分差} & \\makecell{95\\% HAC 区间} \\\\"
    )
    body = wrap_table(
        label="tab:audit",
        caption="冻结切分审计：直接分位数预测与 Event-Mondrian 的独立复核（2025-04-08 后测试集）",
        colspec="llrrl",
        header=header,
        rows=rows,
        notes="注：训练集为到期日早于 2025-04-08 的 207,202 条路径，测试集为之后入场的 169,572 条路径、373 个交易日。评分为区间/路径惩罚得分，越低越好；负的日均评分差表示前者更优。区间为按日等权的 Bartlett 核 20 阶 HAC 正态近似区间，未做多重比较校正。分组校准相对统一校准的整体差区间包含零，但将 Due 覆盖率从 87.6\\% 提升至 89.3\\%（同时宽度上升）。",
        tabcolsep="3pt",
    )
    write_table("tab_audit.tex", body)


if __name__ == "__main__":
    make_regime_table()
    make_terminal_table()
    make_path_table()
    make_survival_table()
    make_placebo_table()
    make_econ_table()
    make_models_table()
    make_early_table()
    make_audit_table()
    # Post-process a few generated header fragments to valid LaTeX
    for path in OUT.glob("*.tex"):
        t = path.read_text(encoding="utf-8")
        t = t.replace(r"\(\%)", r" (\%)")
        t = t.replace(r"\(pp)", r" (pp)")
        t = t.replace(r"\IS", "")
        t = t.replace(r"平均路径\幅度", r"平均路径幅度")
        path.write_text(t, encoding="utf-8")
    for path in OUT.glob("*.tex"):
        t = path.read_text(encoding="utf-8")
        t = t.replace("  \\begin{threeparttable}\n", "")
        t = t.replace("  \\begin{tablenotes}[flushleft]\n    \\footnotesize\n", "  \\par\\vspace{2pt}\n  \\begin{minipage}{0.94\\linewidth}\n    \\footnotesize\n")
        t = t.replace("  \\end{tablenotes}\n  \\end{threeparttable}\n", "  \\end{minipage}\n")
        t = t.replace(" \\n    \\midrule", " \\\\n    \\midrule")
        path.write_text(t, encoding="utf-8")
    print("Tables written to", OUT)
