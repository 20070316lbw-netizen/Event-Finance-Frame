"""从 papers/0001/tables/*.csv 自动生成 8 张英文期刊级 booktabs LaTeX 表格"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import PAPER_TEX_DIR, TABLES_DIR


def _pct(val: float, digits: int = 2) -> str:
    """将小数比例格式化为百分比字符串 (带 % 转义)"""
    if pd.isna(val):
        return "---"
    return f"{val * 100:.{digits}f}\\%"


def _signed_pp(val: float, digits: int = 2) -> str:
    """将差值比例格式化为带符号百分点"""
    if pd.isna(val):
        return "---"
    return f"{val * 100:+.{digits}f}"


def _num(val: float, digits: int = 4) -> str:
    """将浮点数格式化为固定小数位"""
    if pd.isna(val):
        return "---"
    return f"{val:.{digits}f}"


def _pval(val: float) -> str:
    """将 p 值格式化为紧凑期刊风格"""
    if pd.isna(val):
        return "---"
    if val < 1e-4:
        return "$<$0.0001"
    return f"{val:.4f}"


def _tex_esc(s: object) -> str:
    """转义 LaTeX 特殊字符"""
    return str(s).replace("_", "\\_").replace("%", "\\%")


def _wrap_table(
    caption: str,
    label: str,
    colspec: str,
    header: str,
    body_lines: list[str],
    note: str,
    *,
    fontsize: str = "\\footnotesize",
    tabcolsep: str = "4pt",
    fit_width: bool = True,
) -> str:
    """组装标准 booktabs 三线表"""
    tab_open = f"\\begin{{tabular}}{{{colspec}}}"
    tab_close = "\\end{tabular}"
    if fit_width:
        tab_open = "{\\setbox0=\\hbox{%\n" + tab_open
        tab_close = tab_close + "%\n}\\ifdim\\wd0>\\linewidth\\resizebox{\\linewidth}{!}{\\box0}\\else\\box0\\fi}"
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        fontsize,
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        tab_open,
        "\\toprule",
        header,
        "\\midrule",
        *body_lines,
        "\\bottomrule",
        tab_close,
        "\\vspace{3pt}",
        f"\\parbox{{\\linewidth}}{{\\scriptsize\\emph{{Notes:}} {note}}}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def _make_tab1_sample_regime(tables_dir: Path, out_dir: Path) -> None:
    """生成 Table 1: 样本构建漏斗与财报周期三态风险描述"""
    aud = pd.read_csv(tables_dir / "data_audit.csv").set_index("metric")["value"]
    reg = pd.read_csv(tables_dir / "regime_descriptives.csv")
    bt = pd.read_csv(tables_dir / "exp3_breach_timing.csv")
    fwd_ov = bt[bt["spec"] == "M3_Base_Pooled_NormCQR"].set_index("regime")["mean_fwd5d_ov_var_share"]
    reg = reg.copy()
    reg["mean_fwd5d_ov_var_share"] = reg["regime"].map(fwd_ov)

    funnel_rows = [
        ("Raw \\texttt{daily\\_panel} (2022-03-08 to 2026-11-17)", f"{int(aud['raw_daily_panel_rows']):,}", "Includes 26,194 non-constituent boundary rows"),
        ("PIT S\\&P 500 Universe (exact \\texttt{membership\\_spells} match)", f"{int(aud['pit_panel_rows']):,}", "Strictly point-in-time index constituents"),
        ("Complete 50-Feature Panel (2022-06-06 to 2026-10-01)", f"{int(aud['complete_panel_rows']):,}", "All 50 $\\mathcal{F}_t$ features and 5d paths non-missing"),
        ("Expanding OOF Window (2023Q2 warm-up + evaluation)", f"{int(aud['oof_warmup_plus_eval_rows']):,}", "15 purged quarters from 2023-04-03"),
        ("Main Evaluation Sample (2023-07-03 to 2026-10-01)", f"{int(aud['eval_complete_rows']):,}", f"{aud['eval_trading_days']} trading days; {aud['eval_tickers']} tickers; complete paths only"),
        ("Strict Settlement Cutoff (\\texttt{label\\_end} $\\le$ 2026-10-08)", f"{int(aud['eval_cutoff_rows']):,}", f"{aud['eval_cutoff_days']} trading days through last SEC filing"),
    ]
    panel_a = [
        "\\multicolumn{7}{l}{\\textbf{Panel A: Point-in-Time Sample Construction Funnel}} \\\\",
        "\\midrule",
        "\\multicolumn{3}{l}{Sample Stage} & \\multicolumn{1}{r}{Obs ($N$)} & \\multicolumn{3}{l}{Scope / Filtering Note} \\\\",
        "\\midrule",
    ]
    for stg, cnt, desc in funnel_rows:
        panel_a.append(f"\\multicolumn{{3}}{{l}}{{{stg}}} & \\multicolumn{{1}}{{r}}{{{cnt}}} & \\multicolumn{{3}}{{l}}{{{desc}}} \\\\")

    panel_b = [
        "\\midrule",
        "\\multicolumn{7}{l}{\\textbf{Panel B: Ex-Ante Filing Regime Risk Profile (Main Evaluation Sample)}} \\\\",
        "\\midrule",
        "Regime & Obs ($N$) & Share & 5d Std Dev & Mean Path Range & Fwd 5d Ovn Var Share & Uncond. Term / Path Cov \\\\",
        "\\midrule",
    ]
    for _, r in reg.iterrows():
        cov_str = f"{r['uncond_term_cov']*100:.2f}\\% / {r['uncond_path_cov']*100:.2f}\\%"
        panel_b.append(
            f"{_tex_esc(r['regime'])} & {int(r['n']):,} & {_pct(r['share'], 2)} & "
            f"{_pct(r['sd_y5d'], 2)} & {_pct(r['mean_path_range'], 2)} & "
            f"{_pct(r['mean_fwd5d_ov_var_share'], 2)} & {cov_str} \\\\"
        )

    tex = _wrap_table(
        "Sample Funnel and Ex-Ante Filing-Regime Risk Characteristics",
        "tab:sample_regime",
        "lrrrrrr",
        "\\multicolumn{7}{l}{Panel A reports sample counts; Panel B summarizes evaluation-period risk by ex-ante regime.} \\\\",
        panel_a + panel_b,
        "All Panel B risk statistics (5d Std Dev, Mean Path Range, and Fwd 5d Ovn Var Share) are realized forward 5-day ($t+1\\dots t+5$) excess-return measures across $N = 378{,}509$ complete paths (2023-07-03 to 2026-10-01); unconditional intervals are 5\\%/95\\% empirical quantiles estimated strictly before 2023-07-01.",
        fontsize="\\scriptsize",
        tabcolsep="4pt",
    )
    (out_dir / "tab_sample_regime.tex").write_text(tex, encoding="utf-8")


def _make_tab2_terminal(tables_dir: Path, out_dir: Path) -> None:
    """生成 Table 2: 5 日终点区间预测主表与两口径 MCS"""
    ts = pd.read_csv(tables_dir / "exp1_terminal_summary.csv")
    mcs_cal = pd.read_csv(tables_dir / "exp1_terminal_mcs_cal.csv").set_index("candidate")
    mcs_all = pd.read_csv(tables_dir / "exp1_terminal_mcs_all.csv").set_index("candidate")

    # 展示全 12 个模型在 Pooled_NormCQR 与核心 6 模型在 EM_NormCQR / Raw 的代表行
    sel = [
        ("B0_Hist", "Pooled_NormCQR"),
        ("B1_EWMA_t", "Pooled_NormCQR"),
        ("B2_HAR_t", "Pooled_NormCQR"),
        ("B3_Daily", "Pooled_NormCQR"),
        ("B4_HF", "Pooled_NormCQR"),
        ("M1_Daily", "Pooled_NormCQR"),
        ("B5_Base", "Raw"),
        ("B5_Base", "Pooled_NormCQR"),
        ("B5_Base", "EM_NormCQR"),
        ("M2_Base", "Pooled_NormCQR"),
        ("M2_Base", "EM_NormCQR"),
        ("M3_Base", "Pooled_NormCQR"),
        ("M3_Base", "EM_NormCQR"),
        ("B5_Filing", "Raw"),
        ("B5_Filing", "Pooled_NormCQR"),
        ("B5_Filing", "EM_NormCQR"),
        ("M2_Filing", "Pooled_NormCQR"),
        ("M2_Filing", "EM_NormCQR"),
        ("M3_Filing", "Raw"),
        ("M3_Filing", "Pooled_NormCQR"),
        ("M3_Filing", "EM_NormCQR"),
    ]
    body = []
    for m, cal in sel:
        r = ts[(ts["model"] == m) & (ts["calibrator"] == cal)].iloc[0]
        cand = f"{m} | {cal}"
        p_all = _num(float(mcs_all.loc[cand, "p_mcs"]), 3) if cand in mcs_all.index else "---"
        p_cal = _num(float(mcs_cal.loc[cand, "p_mcs"]), 3) if cand in mcs_cal.index else "---"
        body.append(
            f"{_tex_esc(m)} & {_tex_esc(cal)} & {_pct(r['picp'], 2)} & {_pct(r['mpiw'], 2)} & "
            f"{_num(r['row_is'], 5)} & {_num(r['daily_is'], 5)} & "
            f"{_pct(r['quiet_cov'], 2)} & {_pct(r['due_cov'], 2)} & {_signed_pp(r['quiet_minus_due'], 2)} & "
            f"{_pct(r['due_width'], 2)} & {p_all} & {p_cal} \\\\"
        )

    header = (
        "Model & Calibrator & PICP & MPIW & Row IS & Daily IS & "
        "Quiet & Due & Q$-$D & Due W & $p_{\\mathrm{MCS}}^{\\mathrm{All}}$ & $p_{\\mathrm{MCS}}^{\\mathrm{Cal}}$ \\\\"
    )
    tex = _wrap_table(
        "Five-Day Terminal Prediction Interval Performance ($\\alpha = 0.10$, $N = 378{,}509$)",
        "tab:terminal",
        "llrrrrrrrrrr",
        header,
        body,
        "Row IS averages observations equally; Daily IS averages daily cross-sectional means (matching DM-HAC and MCS). $p_{\\mathrm{MCS}}^{\\mathrm{All}}$ spans all 84 model--calibrator pairs; $p_{\\mathrm{MCS}}^{\\mathrm{Cal}}$ spans the 18 calibrated Base/Filing combinations (Pooled, EM, EM-EW). Pre-sort quantile crossing rates are reported in \\texttt{exp1\\_crossing\\_rates.csv}.",
        fontsize="\\scriptsize",
        tabcolsep="3.2pt",
    )
    (out_dir / "tab_terminal_main.tex").write_text(tex, encoding="utf-8")


def _make_tab3_horizons(tables_dir: Path, out_dir: Path) -> None:
    """生成 Table 3: 多预测期限 H=1, 5, 21 与校准器 Pareto 前沿"""
    mh = pd.read_csv(tables_dir / "exp1_multi_horizon.csv")
    mh_dm = pd.read_csv(tables_dir / "exp1_horizon_dm.csv")
    par = pd.read_csv(tables_dir / "exp1_calibration_pareto.csv")

    lines = [
        "\\multicolumn{9}{l}{\\textbf{Panel A: Nested Linear QR Comparisons (Pooled NormCQR)}} \\\\",
        "\\midrule",
        "H & Model & Reference & Obs & PICP & MPIW & Row IS & Gain & DM $t$ ($p$) \\\\",
        "\\midrule",
    ]
    for _, test in mh_dm.iterrows():
        h = int(test.horizon)
        m, ref = test.comparison.split(" vs ")
        r = mh[(mh.horizon == h) & (mh.model == m)].iloc[0]
        lines.append(
            f"{h} & {m} & {ref} & {int(r.n):,} & {_pct(r.picp,2)} & {_pct(r.mpiw,2)} & "
            f"{r.row_is:.5f} & {test.gain_pct:+.2f}\\% & {test.dm_stat:+.2f} ({_pval(test.p_value)}) \\\\"
        )

    lines.extend([
        "\\midrule",
        "\\multicolumn{9}{l}{\\textbf{Panel B: Calibration Hyperparameter Trade-Offs (5-Day Horizon, M3\\_Base vs. M3\\_Filing)}} \\\\",
        "\\midrule",
        "Model & Calibrator & PICP & MPIW & Row IS & Roll RMSE (pp) & Vol Q Spread (pp) & Due Cov & Q$-$D (pp) \\\\",
        "\\midrule",
    ])
    keep_cals = ("Raw","Pooled_W63","EM_W63","EM_EW_0.96")
    for m in ("M3_Base", "M3_Filing"):
        for c in keep_cals:
            r = par[(par["model"] == m) & (par["calibrator"] == c)].iloc[0]
            lines.append(
                f"{_tex_esc(m)} & {_tex_esc(c)} & {_pct(r['picp'], 2)} & {_pct(r['mpiw'], 2)} & "
                f"{_num(r['row_is'], 5)} & {r['rolling_cov_rmse']*100:.2f} & "
                f"{r['vol_q_spread']*100:.2f} & {_pct(r['due_cov'], 2)} & {_signed_pp(r['quiet_minus_due'], 2)} \\\\"
            )

    tex = _wrap_table(
        "Multi-Horizon Predictive Decay and Conformal Calibration Trade-Offs",
        "tab:horizons",
        "llrrrrrrr",
        "\\multicolumn{9}{l}{Panel A tests horizon decay ($H\\in\\{1,5,10,21\\}$); Panel B compares rolling calibration parameters at $H=5$.} \\\\",
        lines,
        "DM-HAC tests in Panel A compare each model against its stated reference with Bartlett lag truncation equal to $H$. Roll RMSE is the 63-day rolling coverage RMSE relative to 90\\%; Vol Q Spread is the max-minus-min coverage range across daily ex-ante 22-day volatility quintiles.",
        fontsize="\\scriptsize",
        tabcolsep="3.5pt",
    )
    (out_dir / "tab_horizons.tex").write_text(tex, encoding="utf-8")


def _make_tab4_path(tables_dir: Path, out_dir: Path) -> None:
    """生成 Table 4: 路径安全共形前沿与置信水平敏感性"""
    ps = pd.read_csv(tables_dir / "exp2_path_summary.csv")
    mcs_cal = pd.read_csv(tables_dir / "exp2_path_mcs_cal.csv").set_index("candidate")
    alp = pd.read_csv(tables_dir / "exp2_alpha_sensitivity.csv")

    sel_a = [
        ("B5_Base", "Terminal_NormCQR"),
        ("B5_Base", "ABM_Reflection"),
        ("B5_Base", "Pooled_PS_Sym"),
        ("B5_Base", "Pooled_PS_Asym"),
        ("B5_Base", "EM_PS_Sym"),
        ("B5_Base", "EM_PS_Asym"),
        ("M3_Base", "Terminal_NormCQR"),
        ("M3_Base", "Pooled_PS_Sym"),
        ("M3_Base", "ACI_PS_Sym"),
        ("M3_Base", "EM_PS_Sym"),
        ("B5_Filing", "Pooled_PS_Sym"),
        ("B5_Filing", "EM_PS_Sym"),
        ("B5_Filing", "EM_PS_Asym"),
        ("M3_Filing", "Terminal_NormCQR"),
        ("M3_Filing", "ABM_Reflection"),
        ("M3_Filing", "Pooled_PS_Sym"),
        ("M3_Filing", "Pooled_PS_Asym"),
        ("M3_Filing", "ACI_PS_Sym"),
        ("M3_Filing", "EM_PS_Sym"),
        ("M3_Filing", "EM_PS_Asym"),
        ("DP_Filing", "Raw"),
        ("DP_Filing", "EM_PS_Sym"),
    ]
    lines = [
        "\\multicolumn{11}{l}{\\textbf{Panel A: 90\\% Path-Safety Conformal Frontier ($\\alpha = 0.10$, $N = 378{,}509$)}} \\\\",
        "\\midrule",
        "Model & Calibrator & Path Safe & Term Cov & Whipsaw & W. Ratio & Row PathIS & Daily PathIS & Quiet Path & Due Path & $p_{\\mathrm{MCS}}^{\\mathrm{Cal}}$ \\\\",
        "\\midrule",
    ]
    for m, cal in sel_a:
        r = ps[(ps["model"] == m) & (ps["calibrator"] == cal)].iloc[0]
        cand = f"{m} | {cal}"
        p_cal = _num(float(mcs_cal.loc[cand, "p_mcs"]), 3) if cand in mcs_cal.index else "---"
        lines.append(
            f"{_tex_esc(m)} & {_tex_esc(cal)} & {_pct(r['path_cov'], 2)} & {_pct(r['term_cov'], 2)} & "
            f"{_pct(r['whipsaw_cond'], 2)} & {_num(r['width_ratio'], 3)} & "
            f"{_num(r['row_path_is'], 5)} & {_num(r['daily_path_is'], 5)} & "
            f"{_pct(r['quiet_path_cov'], 2)} & {_pct(r['due_path_cov'], 2)} & {p_cal} \\\\"
        )

    lines.extend([
        "\\midrule",
        "\\multicolumn{11}{l}{\\textbf{Panel B: Confidence Level Sensitivity ($\\alpha \\in \\{0.05, 0.10, 0.20\\}$, M3\\_Filing vs. B5\\_Base)}} \\\\",
        "\\midrule",
        "$\\alpha$ (Target) & Model & Calibrator & Path Safe & Term Cov & Whipsaw & W. Ratio & Row PathIS & Quiet Path & Due Path & Q$-$D (pp) \\\\",
        "\\midrule",
    ])
    for a_val in (0.20, 0.10, 0.05):
        for m, cal in (
            ("B5_Base", "Terminal_NormCQR"),
            ("B5_Base", "EM_PS_Sym"),
            ("M3_Filing", "ABM_Reflection"),
            ("M3_Filing", "Pooled_PS_Sym"),
            ("M3_Filing", "EM_PS_Sym"),
            ("M3_Filing", "EM_PS_Asym"),
        ):
            r = alp[(alp["alpha"] == a_val) & (alp["model"] == m) & (alp["calibrator"] == cal)].iloc[0]
            lines.append(
                f"{a_val:.2f} ({(1-a_val)*100:.0f}\\%) & {_tex_esc(m)} & {_tex_esc(cal)} & "
                f"{_pct(r['path_cov'], 2)} & {_pct(r['term_cov'], 2)} & {_pct(r['whipsaw_cond'], 2)} & "
                f"{_num(r['width_ratio'], 3)} & {_num(r['row_path_is'], 5)} & "
                f"{_pct(r['quiet_path_cov'], 2)} & {_pct(r['due_path_cov'], 2)} & {_signed_pp(r['quiet_minus_due_path'], 2)} \\\\"
            )

    tex = _wrap_table(
        "Intra-Horizon Path-Safety Conformal Frontier and Confidence-Level Sensitivity",
        "tab:path",
        "llrrrrrrrrr",
        "\\multicolumn{11}{l}{Panel A evaluates all 5m paths at $\\alpha=0.10$; Panel B varies nominal $\\alpha$ holding the initial 5th and 95th percentile forecasts fixed.} \\\\",
        lines,
        "Whipsaw reports $\\Prob(C^{\\mathrm{term}}=1 \\mid C^{\\mathrm{path}}=0)$. W. Ratio normalizes mean interval width by \\texttt{B5\\_Base | Terminal\\_NormCQR} at the matching $\\alpha$. $p_{\\mathrm{MCS}}^{\\mathrm{Cal}}$ spans calibrated path candidates (excluding Terminal baseline and raw direct-path).",
        fontsize="\\scriptsize",
        tabcolsep="3.0pt",
    )
    (out_dir / "tab_path_main.tex").write_text(tex, encoding="utf-8")


def _make_tab5_survival(tables_dir: Path, out_dir: Path) -> None:
    """生成 Table 5: 监控敏感性, 整数日 KM vs ABM, 生存模型与竞争风险 HR"""
    mon = pd.read_csv(tables_dir / "exp3_monitoring_sensitivity.csv")
    surv = pd.read_csv(tables_dir / "exp3_survival_metrics.csv")
    hr = pd.read_csv(tables_dir / "exp3_competing_risk_hr.csv")
    spl = pd.read_csv(tables_dir / "exp3_survival_split_audit.csv").set_index("segment")["n"]
    tr_n = int(spl.loc["Train (label_end < 2025-04-08)"])
    gap_n = int(spl.loc["Purge_Gap"])
    te_n = int(spl.loc["Test (date >= 2025-04-08)"])

    lines = [
        "\\multicolumn{8}{l}{\\textbf{Panel A: Monitoring Grid Sensitivity (M3\\_Base Pooled NormCQR)}} \\\\",
        "\\midrule",
        "Sample Window & Monitoring Grid & \\multicolumn{2}{r}{Obs ($N$)} & \\multicolumn{2}{r}{Breach Rate} & \\multicolumn{2}{r}{Delta vs. 5m (pp)} \\\\",
        "\\midrule",
    ]
    win_short = {
        "Full_Eval (2023-07 to 2026-10)": "Full Eval (2023-07--2026-10)",
        "Year1_Subsample (2025-04 to 2026-04)": "Year-1 Sub. (2025-04--2026-04)",
    }
    for _, r in mon.iterrows():
        w_lbl = win_short.get(str(r["window"]), _tex_esc(r["window"]))
        lines.append(
            f"{w_lbl} & {_tex_esc(r['grid'])} & \\multicolumn{{2}}{{r}}{{{int(r['n']):,}}} & "
            f"\\multicolumn{{2}}{{r}}{{{_pct(r['path_breach_rate'], 2)}}} & \\multicolumn{{2}}{{r}}{{{r['delta_vs_5m_pp']:+.2f}}} \\\\"
        )

    lines.extend([
        "\\midrule",
        f"\\multicolumn{{8}}{{l}}{{\\textbf{{Panel B: Out-of-Sample First-Passage Survival Models (Test $N = {te_n:,}$ after 2025-04-08 Split)}}}} \\\\",
        "\\midrule",
        "Event & Model & C-index & IBS & BSS vs. KM & ECE (5d) & \\multicolumn{2}{r}{Wald/LR $p$} \\\\",
        "\\midrule",
    ])
    for ev in ("Lower_Any", "Lower_First", "Upper_First"):
        sub = surv[surv["event"] == ev]
        for _, r in sub.iterrows():
            lines.append(
                f"{_tex_esc(ev)} & {_tex_esc(r['model'])} & {_num(r['c_index'], 4)} & "
                f"{_num(r['ibs'], 5)} & {r['bss_vs_km']*100:+.2f}\\% & {_num(r['ece_day5'], 4)} & "
                f"\\multicolumn{{2}}{{r}}{{{_pval(r['wald_vs_prev_p'])}}} \\\\"
            )
        if ev != "Upper_First":
            lines.append("\\midrule")

    lines.extend([
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Panel C: Competing-Risk Cause-Specific Cox PH Hazard Ratios (+1 SD, Key Covariates)}} \\\\",
        "\\midrule",
        "Covariate & Lower HR & Lower 95\\% CI & Lower $p_{\\mathrm{boot}}$ & Lower $p_{\\mathrm{DK}}$ & Upper HR & Upper $p_{\\mathrm{boot}}$ & Non-Ovlp $p_{\\mathrm{L/U}}$ \\\\",
        "\\midrule",
    ])
    lo_hr = hr[hr["event"] == "Lower_First"].set_index("covariate")
    up_hr = hr[hr["event"] == "Upper_First"].set_index("covariate")
    key_covs = [
        "interval_width",
        "interval_skew",
        "excess_vol_22d",
        "downside_vol_22d",
        "market_vol_5d",
        "total_vol_5d",
        "total_vol_ratio_1d_22d",
        "jump_ratio_5d",
        "overnight_share_5d",
        "is_event_due",
        "is_post_filing",
    ]
    for c in key_covs:
        rl = lo_hr.loc[c]
        ru = up_hr.loc[c]
        ci_str = f"[{rl['hr_ci_low']:.3f}, {rl['hr_ci_high']:.3f}]"
        no_str = f"{_pval(rl['nonoverlap_p_date'])} / {_pval(ru['nonoverlap_p_date'])}"
        lines.append(
            f"{_tex_esc(c)} & {rl['hr']:.3f} & {ci_str} & {_pval(rl['p_boot'])} & "
            f"{_pval(rl['p_dk_hac5'])} & {ru['hr']:.3f} & {_pval(ru['p_boot'])} & {no_str} \\\\"
        )

    tex = _wrap_table(
        "Monitoring Frequency Sensitivity, Survival Prediction, and Competing-Risk Inference",
        "tab:survival",
        "llrrrrrr",
        "\\multicolumn{8}{l}{Panel A tests discrete grid density; Panel B evaluates OOS survival ($t\\in[1,5]$); Panel C reports robust HRs.} \\\\",
        lines,
        f"Panel B splits at 2025-04-08 with strict settlement purge ({tr_n:,} train; {te_n:,} test; {gap_n:,} purged gap paths). In Panel C, $p_{{\\mathrm{{boot}}}}$ uses a 10-day circular block bootstrap ($B=100$); $p_{{\\mathrm{{DK}}}}$ uses Driscoll--Kraay HAC (max lag 5); the final column reports date-clustered $p$-values from a separate non-overlapping (every 5th day) Cox refit.",
        fontsize="\\scriptsize",
        tabcolsep="3.4pt",
    )
    (out_dir / "tab_survival.tex").write_text(tex, encoding="utf-8")


def _make_tab6_placebo_robust(tables_dir: Path, out_dir: Path) -> None:
    """生成 Table 6: 八大类安慰剂, 截止日/冻结审计与 2014-2021 历史检验"""
    pl = pd.read_csv(tables_dir / "exp4_placebo_summary.csv")
    cut = pd.read_csv(tables_dir / "exp4_cutoff_audit.csv")
    frz = pd.read_csv(tables_dir / "exp4_frozen_audit.csv")
    hs = pd.read_csv(tables_dir / "exp4_historical_2014_2021.csv")

    lines = [
        "\\multicolumn{9}{l}{\\textbf{Panel A: Eight-Family Placebo Battery (4 Calibration-Side, 4 Model-Side; PathIS Loss)}} \\\\",
        "\\midrule",
        "Placebo Family & $N_{\\mathrm{dr}}$ & Real Diff & DM & Pl. Mean & Range [Min, Max] & Ret. & Beats/$p$ & Due (Real/Pl.) \\\\",
        "\\midrule",
    ]
    pl_short = {
        "Model_PhaseShift45_B5_Filing": "Model\\_Shift45\\_B5",
        "Model_PhaseShift45_M2_Filing": "Model\\_Shift45\\_M2",
        "Model_PhaseShift45_M3_Filing": "Model\\_Shift45\\_M3",
    }
    pl_p = pl[pl["metric"] == "Path_IS"]
    for _, r in pl_p.iterrows():
        rng_s = f"[{r['placebo_min']:.5f}, {r['placebo_max']:.5f}]"
        beats_s = "---" if pd.isna(r["emp_p"]) else f"{int(r['n_beats_real'])}/{r['emp_p']:.3f}"
        cov_s = f"{r['real_due_cov']*100:.1f}\\%/{r['placebo_mean_due_cov']*100:.1f}\\%"
        fam_s = pl_short.get(str(r["family"]), _tex_esc(r["family"]))
        lines.append(
            f"{fam_s} & {int(r['n_draws'])} & {r['real_diff']:.5f} & {r['real_dm']:.2f} & "
            f"{r['placebo_mean']:.5f} & {rng_s} & {r['retention_pct']:.1f}\\% & {beats_s} & {cov_s} \\\\"
        )

    lines.extend([
        "\\midrule",
        "\\multicolumn{9}{l}{\\textbf{Panel B: Settlement Cutoff Audit, Frozen-Split Audit, and 2014--2021 Historical OOS Validation}} \\\\",
        "\\midrule",
        "Audit / Slice & Comp. / Model & Obs ($N$) & Pool Cov & EM Cov & Metric/Diff & 95\\% HAC CI & DM $t$ & $p$-val \\\\",
        "\\midrule",
    ])
    for m in ("B5_Base", "M3_Filing"):
        rc = cut[(cut["target"] == "Path") & (cut["model"] == m)]
        rp = rc[rc["calibrator"] == "Pooled_PS_Sym"].iloc[0]
        re = rc[rc["calibrator"] == "EM_PS_Sym"].iloc[0]
        lines.append(
            f"Cutoff ($\\le$26-10-08) & {_tex_esc(m)} Path & {int(rp['n']):,} & {_pct(rp['picp'], 2)} & "
            f"{_pct(re['picp'], 2)} & {rp['row_is']:.5f}/{re['row_is']:.5f} & Due: {rp['due_cov']*100:.1f}\\% $\\to$ {re['due_cov']*100:.1f}\\% & --- & --- \\\\"
        )
    frz_short = {
        "Full_Frozen_Test": "Full",
        "Year_2025": "2025",
        "Year_2026": "2026",
        "Event_Due_Only": "Event\\_Due",
        "NonOverlap_Phase_0": "Phase\\_0",
    }
    for seg in ("Full_Frozen_Test", "Year_2025", "Year_2026", "Event_Due_Only", "NonOverlap_Phase_0"):
        rf = frz[(frz["segment"] == seg) & (frz["target"] == "Path")].iloc[0]
        lines.append(
            f"Frozen ({frz_short[seg]}) & B5\\_Fil vs Base & {int(rf['n']):,} & --- & --- & "
            f"{rf['daily_diff']:.5f} & [{rf['ci_low']:.5f}, {rf['ci_high']:.5f}] & {rf['dm_stat']:.2f} & {_pval(rf['p_value'])} \\\\"
        )
    hist_short = {
        "All_2018_2021": "All 18--21",
        "Due_2018_2021": "Due 18--21",
        "Year_2018": "2018",
        "Year_2019": "2019",
        "Year_2020": "2020",
        "Year_2021": "2021",
    }
    mod_short = {
        "Daily_FullFiling": "FullFiling",
        "Daily_PermutedFiling": "PermFiling",
    }
    for sl, mod in (
        ("All_2018_2021", "Daily_FullFiling"),
        ("Due_2018_2021", "Daily_FullFiling"),
        ("All_2018_2021", "Daily_PermutedFiling"),
        ("Year_2018", "Daily_FullFiling"),
        ("Year_2019", "Daily_FullFiling"),
        ("Year_2020", "Daily_FullFiling"),
        ("Year_2021", "Daily_FullFiling"),
    ):
        rh = hs[(hs["slice"] == sl) & (hs["model"] == mod)].iloc[0]
        lines.append(
            f"Hist. ({hist_short[sl]}) & {mod_short[mod]} & {int(rh['n_test']):,} & {_pct(rh['pooled_path_cov'], 2)} & "
            f"{_pct(rh['em_path_cov'], 2)} & {rh['daily_diff_vs_base']:.5f} & [{rh['ci_low']:.5f}, {rh['ci_high']:.5f}] & {rh['dm_stat']:.2f} & {_pval(rh['p_value'])} \\\\"
        )

    tex = _wrap_table(
        "Placebo Diagnostics, Settlement Cutoff Audit, Frozen-Split Audit, and Historical Validation",
        "tab:placebo",
        "lrrrrrrrr",
        "\\multicolumn{9}{l}{Panel A tests calendar specificity; Panel B evaluates cutoff, frozen split, and 2018--2021 OOS daily paths.} \\\\",
        lines,
        "Fixed time shifts have no randomization $p$-value. For random draws, empirical $p$-values follow $(1 + n_{\\mathrm{beats}}) / (1 + N_{\\mathrm{draws}})$. Due (Real/Pl.) evaluates path safety strictly on the true SEC Event\\_Due window across all calibration-side and model-side placebos. Historical validation trains on 2014--2017 PIT daily paths constructed from SEC \\texttt{companyfacts.zip} and tests out-of-sample on 2018--2021 (daily close-to-close path extrema; 2020 heterogeneity is transparently retained).",
        fontsize="\\scriptsize",
        tabcolsep="3.0pt",
    )
    (out_dir / "tab_placebo_robust.tex").write_text(tex, encoding="utf-8")


def _make_tab7_economic(tables_dir: Path, out_dir: Path) -> None:
    """生成 Table 7: 目标波动率组合与持有期内止损叠加经济价值"""
    vt = pd.read_csv(tables_dir / "exp5_vol_target_backtest.csv")
    ov = pd.read_csv(tables_dir / "exp5_path_risk_overlay.csv")

    lines = [
        "\\multicolumn{9}{l}{\\textbf{Panel A: Non-Overlapping Five-Day Rebalanced Portfolios (10 bps One-Way Cost, 5-Phase Mean)}} \\\\",
        "\\midrule",
        "Model & Strategy & Net Ret & Real Vol & Vol Err & Net Sharpe & Max DD & Weekly 5\\% ES & 5d Turn \\\\",
        "\\midrule",
    ]
    vt10 = vt[vt["cost_bps_oneway"] == 10.0]
    for _, r in vt10.iterrows():
        lines.append(
            f"{_tex_esc(r['model'])} & {_tex_esc(r['strategy'])} & {_pct(r['net_ann_ret'], 2)} & "
            f"{_pct(r['realized_ann_vol'], 2)} & {r['vol_track_err_10']*100:.2f} pp & "
            f"{r['net_sharpe']:.3f} & {_pct(r['max_drawdown'], 2)} & {_pct(r['weekly_es_05'], 2)} & {_pct(r['turnover_5d'], 2)} \\\\"
        )

    lines.extend([
        "\\midrule",
        "\\multicolumn{9}{l}{\\textbf{Panel B: Intra-Horizon Stop-Loss / Margin-Call Overlay ($N = 378{,}509$ Hedged 5d Paths, Log Excess Return Units)}} \\\\",
        "\\midrule",
        "Interval Rule & \\multicolumn{1}{r}{Stop Rate} & Quiet / Due & Due/Q & Whipsaw & Unc. Whip. & Forgone & Net Drag & CVaR5 Imp (A/D) \\\\",
        "\\midrule",
    ])
    for _, r in ov.iterrows():
        qd_s = f"{r['stop_out_quiet']*100:.2f}\\% / {r['stop_out_due']*100:.2f}\\%"
        cvar_s = f"{r['cvar05_improvement_bps']:+.1f} / {r['due_cvar05_improvement_bps']:+.1f}"
        lines.append(
            f"{_tex_esc(r['spec'])} & \\multicolumn{{1}}{{r}}{{{_pct(r['stop_out_rate'], 2)}}} & {qd_s} & {r['due_to_quiet_ratio']:.2f}$\\times$ & "
            f"{_pct(r['whipsaw_cond_rate'], 2)} & {_pct(r['whipsaw_uncond_rate'], 2)} & "
            f"{r['mean_whipsaw_forgone_bps']:.1f} & {r['mean_net_stop_effect_bps']:+.2f} & {cvar_s} \\\\"
        )

    tex = _wrap_table(
        "Economic Risk-Management Diagnostics: Volatility Targeting and Stop-Loss Overlays",
        "tab:economic",
        "llrrrrrrr",
        "\\multicolumn{9}{l}{Panel A averages across all five non-overlapping 5-day phases; Panel B evaluates 5m exact stop-outs.} \\\\",
        lines,
        "Panel A uses settled 5-day simple returns from \\texttt{lab.prices} with 10 bps one-way turnover cost after the initial allocation. Panel B evaluates market-hedged 5-day paths stopped at the exact 5-minute lower breach step (minus 10 bps exit cost) in log excess return units ($y_{\\mathrm{ex}}$); Forgone (bps) averages loss conditional on whipsaw stops, Net Drag (bps) averages trade-level stop impact across all paths, and CVaR5 Imp (A/D) reports 5\\% expected-shortfall improvement in bps across All / Event\\_Due paths.",
        fontsize="\\scriptsize",
        tabcolsep="2.8pt",
    )
    (out_dir / "tab_economic.tex").write_text(tex, encoding="utf-8")


def _make_tab_a1_models(out_dir: Path) -> None:
    """生成 Table A1: 模型与特征体系总表"""
    rows = [
        ("B0\\_Hist", "Unconditional", "0", "Rolling 252d empirical 5\\%/50\\%/95\\% quantiles of settled $Y$"),
        ("B1\\_EWMA\\_t", "EWMA Vol", "1", "Student-$t$ scale model on standardized residuals $Y / (\\sqrt{H}\\cdot\\mathrm{ewma\\_vol})$"),
        ("B2\\_HAR\\_t", "HAR\\_14", "14", "Ridge log-volatility regression on 14 HAR core terms + Student-$t$ residual quantiles"),
        ("B3\\_Daily", "Daily\\_18", "18", "Huberized L2 linear QR ($\\delta=0.005, \\lambda=10^{-3}$) on 11 daily + 7 market features"),
        ("B4\\_HF", "Intraday\\_28", "28", "Huberized L2 linear QR on 21 5m intraday/HAR/jump/overnight + 7 market features"),
        ("B5\\_Base", "Base\\_39", "39", "Huberized L2 linear QR on all 11 daily + 7 market + 21 intraday features"),
        ("B5\\_Filing", "Full\\_50", "50", "B5\\_Base augmented with 11 strictly ex-ante SEC 10-K/10-Q filing-cycle features"),
        ("M1\\_Daily", "Daily\\_18", "18", "LightGBM quantile regression (300 trees, lr=0.03, leaves=31, min\\_child=250)"),
        ("M2\\_Base", "Base\\_39", "39", "LightGBM quantile regression on Base\\_39 multi-frequency feature set"),
        ("M2\\_Filing", "Full\\_50", "50", "LightGBM quantile regression on Full\\_50 feature set"),
        ("M3\\_Base", "Base\\_39", "39", "50/50 equal-weight quantile ensemble of B5\\_Base and M2\\_Base"),
        ("M3\\_Filing", "Full\\_50", "50", "50/50 equal-weight quantile ensemble of B5\\_Filing and M2\\_Filing"),
        ("DP\\_Base", "Base\\_39", "39", "Direct LightGBM quantile fit on $(m_{i,t}, Y_{i,t}, M_{i,t})$ path extrema"),
        ("DP\\_Filing", "Full\\_50", "50", "Direct LightGBM quantile fit on path extrema with 11 filing-cycle features"),
    ]
    body = [f"{m} & {f} & {d} & {desc} \\\\" for m, f, d, desc in rows]
    tex = _wrap_table(
        "Forecasting Model Architectures and Feature Set Taxonomy",
        "tab:models_appendix",
        "llrl",
        "Model & Feature Set & Dim & Estimation Specification \\\\",
        body,
        "All models train on a 15-quarter expanding window starting 2023-04-03 with strict settlement purge ($\\mathrm{label\\_end} < Q_{\\mathrm{start}}$). Feature sets: \\texttt{Daily\\_18} = 11 daily return/volatility/GK + 7 market/dispersion; \\texttt{Intraday\\_28} = 21 5m realized/jump/semivariance/overnight/skewness + 7 market; \\texttt{Base\\_39} = union; \\texttt{Full\\_50} = \\texttt{Base\\_39} + 11 SEC filing-cycle indicators, harmonics, and volatility interactions.",
        fontsize="\\scriptsize",
        tabcolsep="4pt",
    )
    (out_dir / "tab_models_appendix.tex").write_text(tex, encoding="utf-8")


def generate_all_tables(
    tables_dir: Path = TABLES_DIR,
    paper_dir: Path = PAPER_TEX_DIR,
) -> None:
    """读取全部实验 CSV 并批量写出 LaTeX 三线表文件

    Args:
        tables_dir: 实验 CSV 输出目录, 默认 papers/0001/tables
        paper_dir: LaTeX 论文目录, 默认 papers/0001/paper

    Returns:
        None

    Raises:
        FileNotFoundError: 缺少必要实验 CSV 文件

    Example:
        >>> # generate_all_tables()
        >>> True
        True
    """
    out_dir = paper_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    _make_tab1_sample_regime(tables_dir, out_dir)
    _make_tab2_terminal(tables_dir, out_dir)
    _make_tab3_horizons(tables_dir, out_dir)
    _make_tab4_path(tables_dir, out_dir)
    _make_tab5_survival(tables_dir, out_dir)
    _make_tab6_placebo_robust(tables_dir, out_dir)
    _make_tab7_economic(tables_dir, out_dir)
    _make_tab_a1_models(out_dir)
    print(f"已生成 8 张 LaTeX 表格至 {out_dir}")
