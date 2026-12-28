"""实验 2: 路径安全前沿, 直接路径极值建模, 对称/非对称与 ACI/Event-Mondrian 校准及置信水平敏感性"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from event_finance_frame.metrics.quantile import pre_sort_crossing_rate

from . import ALPHA, EVAL_START, WARMUP_START
from .conformal_ext import calibrate_path_all
from .data import save_table
from .exp_1_terminal_and_horizons import FEATURE_SET_MAP
from .models import fit_predict_expanding
from .stats import eval_path_metrics, pairwise_dm_row, run_mcs

PATH_DERIVED_MODELS = [
    "B5_Base",
    "M2_Base",
    "M3_Base",
    "B5_Filing",
    "M2_Filing",
    "M3_Filing",
]
DIRECT_PATH_MODELS = ["DP_Base", "DP_Filing"]
ALPHA_LEVELS = (0.05, 0.10, 0.20)
ALPHA_MODELS = ["B5_Base", "B5_Filing", "M2_Filing", "M3_Filing"]


def _alpha_sensitivity(
    complete_df: pd.DataFrame,
    oof_h5_map: dict[str, pd.DataFrame],
    ref_width_by_alpha: dict[float, float],
    *, refit=False,
) -> pd.DataFrame:
    """检验名义错失率 alpha in {0.05, 0.10, 0.20} 下的路径安全与宽度权衡"""
    eval_ts = pd.Timestamp(EVAL_START)
    rows = []
    cals_keep = (
        "Terminal_NormCQR",
        "ABM_Reflection",
        "Pooled_PS_Sym",
        "Pooled_PS_Asym",
        "EM_PS_Sym",
        "EM_PS_Asym",
    )

    for alp in ALPHA_LEVELS:
        if not refit or abs(alp - ALPHA) < 1e-9:
            model_map = {m: oof_h5_map[m] for m in ALPHA_MODELS}
        else:
            long_df = fit_predict_expanding(
                complete_df,
                ALPHA_MODELS,
                target_col="label_5d",
                end_col="label_end_date",
                horizon=5,
                alpha=alp,
                min_start=WARMUP_START,
            )
            model_map = {
                m: g.sort_values(["date", "ticker"]).reset_index(drop=True)
                for m, g in long_df.groupby("model", sort=False)
            }

        # 先算基准宽度 B5_Base Terminal_NormCQR
        if alp not in ref_width_by_alpha:
            b5_cal, _ = calibrate_path_all(model_map["B5_Base"], alpha=alp, window_days=63)
            b5_ev = b5_cal[b5_cal["date"] >= eval_ts]
            ref_width_by_alpha[alp] = float(
                (b5_ev["term_upper"] - b5_ev["term_lower"]).mean()
            )
        ref_w = ref_width_by_alpha[alp]

        for m in ALPHA_MODELS:
            cal_df, col_map = calibrate_path_all(model_map[m], alpha=alp, window_days=63)
            ev = cal_df[cal_df["date"] >= eval_ts].reset_index(drop=True)
            for cname in cals_keep:
                lo_c, hi_c = col_map[cname]
                met, _ = eval_path_metrics(ev, lo_c, hi_c, ref_width=ref_w, alpha=alp)
                rows.append(
                    {
                        "refit": refit,
                        "alpha": alp,
                        "target_cov": 1.0 - alp,
                        "model": m,
                        "calibrator": cname,
                        **met,
                    }
                )
    return pd.DataFrame(rows)


def run_exp_2(con: duckdb.DuckDBPyConnection) -> dict[str, object]:
    """执行实验 2: 路径上确界前沿, 直接路径基线, 显著性检验与置信水平敏感性

    Args:
        con: 可写 DuckDB 连接 (results.duckdb)

    Returns:
        dict[str, object]: 实验 2 关键路径覆盖率与宽度比摘要

    Raises:
        RuntimeError: 缺少 exp1_oof_h5 或计算失败

    Example:
        >>> # run_exp_2(con)
        >>> True
        True
    """
    complete_df = con.execute("SELECT * FROM complete_panel ORDER BY date, ticker").df()
    complete_df["date"] = pd.to_datetime(complete_df["date"])
    complete_df["label_end_date"] = pd.to_datetime(complete_df["label_end_date"])

    oof_h5 = con.execute("SELECT * FROM exp1_oof_h5 ORDER BY model, date, ticker").df()
    oof_h5["date"] = pd.to_datetime(oof_h5["date"])
    oof_h5["label_end"] = pd.to_datetime(oof_h5["label_end"])
    oof_map = {
        m: g.reset_index(drop=True)
        for m, g in oof_h5.groupby("model", sort=False)
        if m in PATH_DERIVED_MODELS
    }

    dp_long = fit_predict_expanding(
        complete_df,
        DIRECT_PATH_MODELS,
        target_col="label_5d",
        end_col="label_end_date",
        horizon=5,
        alpha=ALPHA,
        min_start=WARMUP_START,
    )
    save_table(con, "exp2_dp_oof_h5", dp_long, save_csv=False)
    for m in DIRECT_PATH_MODELS:
        oof_map[m] = (
            dp_long[dp_long["model"] == m]
            .sort_values(["date", "ticker"])
            .reset_index(drop=True)
        )

    eval_ts = pd.Timestamp(EVAL_START)
    all_cal_eval: dict[str, pd.DataFrame] = {}
    col_maps: dict[str, dict[str, tuple[str, str]]] = {}

    for m in PATH_DERIVED_MODELS + DIRECT_PATH_MODELS:
        cal_df, cmap = calibrate_path_all(oof_map[m], alpha=ALPHA, window_days=63)
        all_cal_eval[m] = cal_df[cal_df["date"] >= eval_ts].reset_index(drop=True)
        col_maps[m] = cmap

    ref_width_010 = float(
        (all_cal_eval["B5_Base"]["term_upper"] - all_cal_eval["B5_Base"]["term_lower"]).mean()
    )

    sum_rows = []
    loss_eval_map: dict[tuple[str, str], np.ndarray] = {}
    mcs_all_dict: dict[str, pd.Series] = {}
    mcs_cal_dict: dict[str, pd.Series] = {}
    cal_set_mcs = {
        "ABM_Reflection",
        "Pooled_PS_Sym",
        "Pooled_PS_Asym",
        "ACI_PS_Sym",
        "EM_PS_Sym",
        "EM_PS_Asym",
        "EM_EW_PS_Sym",
    }

    for m in PATH_DERIVED_MODELS:
        ev = all_cal_eval[m]
        cross_ev = pre_sort_crossing_rate(oof_map[m][oof_map[m]["date"] >= eval_ts])
        fset = FEATURE_SET_MAP[m]
        for cname, (lo_c, hi_c) in col_maps[m].items():
            met, pis_arr = eval_path_metrics(ev, lo_c, hi_c, ref_width=ref_width_010, alpha=ALPHA)
            loss_eval_map[(m, cname)] = pis_arr
            daily_s = pd.Series(pis_arr, index=ev["date"]).groupby(level=0).mean().sort_index()
            key = f"{m} | {cname}"
            mcs_all_dict[key] = daily_s
            if cname in cal_set_mcs:
                mcs_cal_dict[key] = daily_s
            sum_rows.append(
                {
                    "model": m,
                    "feature_set": fset,
                    "calibrator": cname,
                    **met,
                    "crossing_rate_eval": cross_ev,
                }
            )

    dp_cals = (
        ("Raw", ("lower", "upper")),
        ("Pooled_PS_Sym", ("ps_sym_lower", "ps_sym_upper")),
        ("Pooled_PS_Asym", ("ps_asym_lower", "ps_asym_upper")),
        ("EM_PS_Sym", ("em_ps_sym_lower", "em_ps_sym_upper")),
        ("EM_PS_Asym", ("em_ps_asym_lower", "em_ps_asym_upper")),
    )
    for m in DIRECT_PATH_MODELS:
        ev = all_cal_eval[m]
        cross_ev = pre_sort_crossing_rate(oof_map[m][oof_map[m]["date"] >= eval_ts])
        fset = "Base_39" if m == "DP_Base" else "Full_50"
        for cname, (lo_c, hi_c) in dp_cals:
            met, pis_arr = eval_path_metrics(ev, lo_c, hi_c, ref_width=ref_width_010, alpha=ALPHA)
            loss_eval_map[(m, cname)] = pis_arr
            daily_s = pd.Series(pis_arr, index=ev["date"]).groupby(level=0).mean().sort_index()
            key = f"{m} | {cname}"
            mcs_all_dict[key] = daily_s
            if cname != "Raw":
                mcs_cal_dict[key] = daily_s
            sum_rows.append(
                {
                    "model": m,
                    "feature_set": fset,
                    "calibrator": cname,
                    **met,
                    "crossing_rate_eval": cross_ev,
                }
            )

    summary_df = pd.DataFrame(sum_rows)
    save_table(con, "exp2_path_summary", summary_df)

    # 关键 DM-HAC 对比
    ref_df = all_cal_eval["B5_Base"]
    dm_pairs = [
        ("B5_Base ABM_Reflection vs Terminal_NormCQR", ("B5_Base", "ABM_Reflection"), ("B5_Base", "Terminal_NormCQR")),
        ("B5_Base Pooled_PS_Sym vs Terminal_NormCQR", ("B5_Base", "Pooled_PS_Sym"), ("B5_Base", "Terminal_NormCQR")),
        ("B5_Base Pooled_PS_Sym vs ABM_Reflection", ("B5_Base", "Pooled_PS_Sym"), ("B5_Base", "ABM_Reflection")),
        ("B5_Base EM_PS_Sym vs Pooled_PS_Sym", ("B5_Base", "EM_PS_Sym"), ("B5_Base", "Pooled_PS_Sym")),
        ("B5_Base EM_PS_Asym vs EM_PS_Sym", ("B5_Base", "EM_PS_Asym"), ("B5_Base", "EM_PS_Sym")),
        ("M3_Base Pooled_PS_Sym vs Terminal_NormCQR", ("M3_Base", "Pooled_PS_Sym"), ("M3_Base", "Terminal_NormCQR")),
        ("M3_Base ACI_PS_Sym vs Pooled_PS_Sym", ("M3_Base", "ACI_PS_Sym"), ("M3_Base", "Pooled_PS_Sym")),
        ("M3_Base EM_PS_Sym vs Pooled_PS_Sym", ("M3_Base", "EM_PS_Sym"), ("M3_Base", "Pooled_PS_Sym")),
        ("M3_Filing Pooled_PS_Sym vs M3_Base Pooled_PS_Sym", ("M3_Filing", "Pooled_PS_Sym"), ("M3_Base", "Pooled_PS_Sym")),
        ("M3_Filing EM_PS_Sym vs M3_Base EM_PS_Sym", ("M3_Filing", "EM_PS_Sym"), ("M3_Base", "EM_PS_Sym")),
        ("M3_Filing EM_PS_Sym vs B5_Filing EM_PS_Sym", ("M3_Filing", "EM_PS_Sym"), ("B5_Filing", "EM_PS_Sym")),
        ("M3_Filing Pooled_PS_Asym vs Pooled_PS_Sym", ("M3_Filing", "Pooled_PS_Asym"), ("M3_Filing", "Pooled_PS_Sym")),
        ("M3_Filing EM_PS_Asym vs EM_PS_Sym", ("M3_Filing", "EM_PS_Asym"), ("M3_Filing", "EM_PS_Sym")),
        ("M3_Filing ACI_PS_Sym vs Pooled_PS_Sym", ("M3_Filing", "ACI_PS_Sym"), ("M3_Filing", "Pooled_PS_Sym")),
        ("M2_Filing EM_PS_Sym vs DP_Filing EM_PS_Sym", ("M2_Filing", "EM_PS_Sym"), ("DP_Filing", "EM_PS_Sym")),
        ("M3_Filing EM_PS_Sym vs DP_Filing EM_PS_Sym", ("M3_Filing", "EM_PS_Sym"), ("DP_Filing", "EM_PS_Sym")),
        ("M3_Base EM_PS_Sym vs DP_Base EM_PS_Sym", ("M3_Base", "EM_PS_Sym"), ("DP_Base", "EM_PS_Sym")),
    ]
    dm_rows = [
        pairwise_dm_row(ref_df, loss_eval_map[a], loss_eval_map[b], label=lbl, max_lag=5)
        for lbl, a, b in dm_pairs
    ]
    save_table(con, "exp2_path_dm", pd.DataFrame(dm_rows))

    mcs_all_df = run_mcs(mcs_all_dict, block_len=5, n_boot=1000, seed=42)
    mcs_cal_df = run_mcs(mcs_cal_dict, block_len=5, n_boot=1000, seed=42)
    save_table(con, "exp2_path_mcs_all", mcs_all_df)
    save_table(con, "exp2_path_mcs_cal", mcs_cal_df)

    # 月度路径覆盖追踪
    mo_rows = []
    for m in ("M3_Base", "M3_Filing"):
        ev = all_cal_eval[m].copy()
        ev["month"] = ev["date"].dt.to_period("M").dt.start_time
        for cname in ("Terminal_NormCQR", "ABM_Reflection", "Pooled_PS_Sym", "ACI_PS_Sym", "EM_PS_Sym", "EM_PS_Asym"):
            lo_c, hi_c = col_maps[m][cname]
            pmin = ev["path_min_rx"].to_numpy(dtype=np.float64)
            pmax = ev["path_max_rx"].to_numpy(dtype=np.float64)
            lo = ev[lo_c].to_numpy(dtype=np.float64)
            hi = ev[hi_c].to_numpy(dtype=np.float64)
            tmp = pd.DataFrame(
                {
                    "month": ev["month"],
                    "path_cov": ((pmin >= lo) & (pmax <= hi)).astype(float),
                    "term_cov": ((ev["actual"].to_numpy() >= lo) & (ev["actual"].to_numpy() <= hi)).astype(float),
                    "width": hi - lo,
                }
            )
            agg = tmp.groupby("month", as_index=False).agg(
                n=("path_cov", "size"),
                path_cov=("path_cov", "mean"),
                term_cov=("term_cov", "mean"),
                mean_width=("width", "mean"),
            )
            agg.insert(0, "calibrator", cname)
            agg.insert(0, "model", m)
            mo_rows.append(agg)
    save_table(con, "exp2_monthly_path_cov", pd.concat(mo_rows, ignore_index=True))

    # 持久化实验 3 与实验 5 所需的基准区间宽表
    key_df = all_cal_eval["B5_Base"][
        ["ticker", "date", "label_end", "filing_regime", "actual", "path_min_rx", "path_max_rx"]
    ].copy()
    key_specs = [
        ("b5_base_term", "B5_Base", "term"),
        ("b5_base_abm", "B5_Base", "abm"),
        ("b5_base_ps", "B5_Base", "ps_sym"),
        ("m3_base_term", "M3_Base", "term"),
        ("m3_base_aci_term", "M3_Base", None),
        ("m3_base_ps", "M3_Base", "ps_sym"),
        ("m3_filing_term", "M3_Filing", "term"),
        ("m3_filing_ps", "M3_Filing", "ps_sym"),
        ("m3_filing_em_ps", "M3_Filing", "em_ps_sym"),
        ("m3_filing_em_asym", "M3_Filing", "em_ps_asym"),
    ]
    for pref, m_name, c_pref in key_specs:
        if c_pref is not None:
            key_df[f"{pref}_lower"] = all_cal_eval[m_name][f"{c_pref}_lower"].to_numpy()
            key_df[f"{pref}_upper"] = all_cal_eval[m_name][f"{c_pref}_upper"].to_numpy()
            key_df[f"{pref}_median"] = all_cal_eval[m_name]["median"].to_numpy()

    # 从 exp1_oof_h5 校准 M3_Base ACI_NormCQR 作为生存/首触主基准之一
    from .conformal_ext import calibrate_terminal_all

    m3_base_oof = oof_map["M3_Base"]
    m3_term_all, _ = calibrate_terminal_all(m3_base_oof, alpha=ALPHA, window_days=63)
    m3_term_ev = m3_term_all[m3_term_all["date"] >= eval_ts].reset_index(drop=True)
    assert np.array_equal(m3_term_ev["ticker"].to_numpy(), key_df["ticker"].to_numpy())
    key_df["m3_base_aci_term_lower"] = m3_term_ev["aci_lower"].to_numpy()
    key_df["m3_base_aci_term_upper"] = m3_term_ev["aci_upper"].to_numpy()
    key_df["m3_base_aci_term_median"] = m3_term_ev["median"].to_numpy()
    save_table(con, "exp2_key_intervals", key_df, save_csv=False)

    # alpha in {0.05, 0.10, 0.20} 敏感性
    alpha_df = _alpha_sensitivity(complete_df, oof_map, {0.10: ref_width_010})
    save_table(con, "exp2_alpha_sensitivity", alpha_df)

    m3f_em = summary_df[
        (summary_df["model"] == "M3_Filing") & (summary_df["calibrator"] == "EM_PS_Sym")
    ].iloc[0]
    b5b_term = summary_df[
        (summary_df["model"] == "B5_Base") & (summary_df["calibrator"] == "Terminal_NormCQR")
    ].iloc[0]
    return {
        "ref_width": ref_width_010,
        "b5_base_term_path_cov": float(b5b_term["path_cov"]),
        "b5_base_whipsaw_cond": float(b5b_term["whipsaw_cond"]),
        "m3_filing_em_ps_path_cov": float(m3f_em["path_cov"]),
        "m3_filing_em_ps_due_cov": float(m3f_em["due_path_cov"]),
        "m3_filing_em_ps_width_ratio": float(m3f_em["width_ratio"]),
    }
