"""实验 1: 终点区间预测比较, Event-Mondrian 分层校准, 多预测期限衰减与校准超参前沿"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from event_finance_frame.conformal import ConformalCalibrator
from event_finance_frame.metrics.quantile import pre_sort_crossing_rate

from . import ALPHA, EVAL_START, WARMUP_START
from .conformal_ext import (
    calibrate_terminal_all,
)
from .data import save_table
from .models import fit_predict_expanding
from .stats import eval_terminal_metrics, pairwise_dm_row, run_mcs

TERMINAL_MODELS = [
    "B0_Hist",
    "B1_EWMA_t",
    "B2_HAR_t",
    "B3_Daily",
    "B4_HF",
    "B5_Base",
    "B5_Filing",
    "M1_Daily",
    "M2_Base",
    "M2_Filing",
    "M3_Base",
    "M3_Filing",
]

FEATURE_SET_MAP = {
    "B0_Hist": "Unconditional",
    "B1_EWMA_t": "EWMA",
    "B2_HAR_t": "HAR_14",
    "B3_Daily": "Daily_18",
    "B4_HF": "Intraday_28",
    "B5_Base": "Base_39",
    "B5_Filing": "Full_50",
    "M1_Daily": "Daily_18",
    "M2_Base": "Base_39",
    "M2_Filing": "Full_50",
    "M3_Base": "Base_39",
    "M3_Filing": "Full_50",
}

def _cal_pareto(oof_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """评估 M3_Base 与 M3_Filing 在不同滚动窗长, 指数衰减与 ACI 步长下的权衡前沿"""
    rows = []
    eval_ts = pd.Timestamp(EVAL_START)
    for model_name in ("M3_Base", "M3_Filing"):
        sub = oof_map[model_name]
        configs = [
            ("Raw", "raw", {"window": 63}),
            ("Split_Add", "additive", {"window": 63}),
            ("Pooled_W42", "pooled", {"window": 42}),
            ("Pooled_W63", "pooled", {"window": 63}),
            ("Pooled_W126", "pooled", {"window": 126}),
            ("EW_0.94", "ew_norm", {"window": 63, "decay": 0.94}),
            ("EW_0.96", "ew_norm", {"window": 63, "decay": 0.96}),
            ("EW_0.98", "ew_norm", {"window": 63, "decay": 0.98}),
            ("ACI_0.01", "aci", {"window": 63, "gamma": 0.01}),
            ("ACI_0.02", "aci", {"window": 63, "gamma": 0.02}),
            ("ACI_0.05", "aci", {"window": 63, "gamma": 0.05}),
            ("EM_W63", "em", {"window": 63}),
            ("EM_EW_0.96", "em_ew", {"window": 63, "decay": 0.96}),
        ]
        for label, mode, kw in configs:
            cal = ConformalCalibrator(sub, alpha=ALPHA, window_days=kw["window"])
            base = cal.data.copy()
            if mode == "raw":
                lo_col, hi_col = "lower", "upper"
            elif mode == "em":
                res = cal.norm_cqr(group_col="filing_regime", min_group_size=100, prefix="p")
                base = pd.concat([base, res], axis=1)
                lo_col, hi_col = "p_lower", "p_upper"
            elif mode == "em_ew":
                res = cal.weighted_group_cqr(
                    group_col="filing_regime",
                    min_group_size=100,
                    decay=kw["decay"],
                    prefix="p",
                )
                base = pd.concat([base, res], axis=1)
                lo_col, hi_col = "p_lower", "p_upper"
            else:
                res = cal.norm_cqr(
                    mode=mode,
                    decay=kw.get("decay", 0.96),
                    gamma=kw.get("gamma", 0.02),
                    prefix="p",
                )
                base = pd.concat([base, res], axis=1)
                lo_col, hi_col = "p_lower", "p_upper"

            ev = base[base["date"] >= eval_ts]
            met, _ = eval_terminal_metrics(ev, lo_col, hi_col, alpha=ALPHA)
            rows.append({"model": model_name, "calibrator": label, **met})
    return pd.DataFrame(rows)


def run_exp_1(con: duckdb.DuckDBPyConnection) -> dict[str, object]:
    """执行实验 1 并将 OOF 预测表及汇总检验结果写入 results.duckdb 与 CSV

    Args:
        con: 可写 DuckDB 连接 (results.duckdb)

    Returns:
        dict[str, object]: 实验 1 关键诊断摘要字典

    Raises:
        RuntimeError: 数据库读取或模型拟合异常

    Example:
        >>> # run_exp_1(con)
        >>> True
        True
    """
    complete_df = con.execute("SELECT * FROM complete_panel ORDER BY date, ticker").df()
    complete_df["date"] = pd.to_datetime(complete_df["date"])
    complete_df["label_end_date"] = pd.to_datetime(complete_df["label_end_date"])

    oof_long = fit_predict_expanding(
        complete_df,
        TERMINAL_MODELS,
        target_col="label_5d",
        end_col="label_end_date",
        horizon=5,
        alpha=ALPHA,
        min_start=WARMUP_START,
    )
    save_table(con, "exp1_oof_h5", oof_long, save_csv=False)

    eval_ts = pd.Timestamp(EVAL_START)
    oof_map: dict[str, pd.DataFrame] = {}
    cross_rows = []
    cal_eval_map: dict[str, pd.DataFrame] = {}
    loss_eval_map: dict[tuple[str, str], np.ndarray] = {}
    sum_rows = []

    mcs_all_dict: dict[str, pd.Series] = {}
    mcs_cal_dict: dict[str, pd.Series] = {}
    mcs_pool_dict: dict[str, pd.Series] = {}
    mcs_6_models = {"B5_Base", "M2_Base", "M3_Base", "B5_Filing", "M2_Filing", "M3_Filing"}
    mcs_3_cals = {"Pooled_NormCQR", "EM_NormCQR", "EM_EW_NormCQR"}

    for m in TERMINAL_MODELS:
        sub = oof_long[oof_long["model"] == m].sort_values(["date", "ticker"]).reset_index(drop=True)
        oof_map[m] = sub
        ev_raw = sub[sub["date"] >= eval_ts]
        cross_rows.append(
            {
                "model": m,
                "feature_set": FEATURE_SET_MAP[m],
                "crossing_rate_full_oof": pre_sort_crossing_rate(sub),
                "crossing_rate_eval": pre_sort_crossing_rate(ev_raw),
            }
        )

        cal_df, col_map = calibrate_terminal_all(sub, alpha=ALPHA, window_days=63)
        ev_cal = cal_df[cal_df["date"] >= eval_ts].reset_index(drop=True)
        cal_eval_map[m] = ev_cal

        for cname, (lo_c, hi_c) in col_map.items():
            met, is_arr = eval_terminal_metrics(ev_cal, lo_c, hi_c, alpha=ALPHA)
            loss_eval_map[(m, cname)] = is_arr
            daily_s = (
                pd.Series(is_arr, index=ev_cal["date"])
                .groupby(level=0)
                .mean()
                .sort_index()
            )
            key = f"{m} | {cname}"
            mcs_all_dict[key] = daily_s
            if m in mcs_6_models and cname in mcs_3_cals:
                mcs_cal_dict[key] = daily_s
            if cname == "Pooled_NormCQR":
                mcs_pool_dict[m] = daily_s

            sum_rows.append(
                {
                    "model": m,
                    "feature_set": FEATURE_SET_MAP[m],
                    "calibrator": cname,
                    **met,
                    "crossing_rate_eval": cross_rows[-1]["crossing_rate_eval"],
                }
            )

    summary_df = pd.DataFrame(sum_rows)
    save_table(con, "exp1_crossing_rates", pd.DataFrame(cross_rows))
    save_table(con, "exp1_terminal_summary", summary_df)

    # 成对 DM-HAC 检验
    dm_pairs = [
        ("M2_Base Pooled vs B5_Base Pooled", ("M2_Base", "Pooled_NormCQR"), ("B5_Base", "Pooled_NormCQR")),
        ("M3_Base Pooled vs B5_Base Pooled", ("M3_Base", "Pooled_NormCQR"), ("B5_Base", "Pooled_NormCQR")),
        ("M3_Base Pooled vs M2_Base Pooled", ("M3_Base", "Pooled_NormCQR"), ("M2_Base", "Pooled_NormCQR")),
        ("B5_Base EM vs B5_Base Pooled", ("B5_Base", "EM_NormCQR"), ("B5_Base", "Pooled_NormCQR")),
        ("M2_Base EM vs M2_Base Pooled", ("M2_Base", "EM_NormCQR"), ("M2_Base", "Pooled_NormCQR")),
        ("M3_Base EM vs M3_Base Pooled", ("M3_Base", "EM_NormCQR"), ("M3_Base", "Pooled_NormCQR")),
        ("B5_Filing Pooled vs B5_Base Pooled", ("B5_Filing", "Pooled_NormCQR"), ("B5_Base", "Pooled_NormCQR")),
        ("M2_Filing Pooled vs M2_Base Pooled", ("M2_Filing", "Pooled_NormCQR"), ("M2_Base", "Pooled_NormCQR")),
        ("M3_Filing Pooled vs M3_Base Pooled", ("M3_Filing", "Pooled_NormCQR"), ("M3_Base", "Pooled_NormCQR")),
        ("B5_Filing Pooled vs B5_Base EM", ("B5_Filing", "Pooled_NormCQR"), ("B5_Base", "EM_NormCQR")),
        ("M2_Filing Pooled vs M2_Base EM", ("M2_Filing", "Pooled_NormCQR"), ("M2_Base", "EM_NormCQR")),
        ("M3_Filing Pooled vs M3_Base EM", ("M3_Filing", "Pooled_NormCQR"), ("M3_Base", "EM_NormCQR")),
        ("M2_Filing Pooled vs B5_Filing Pooled", ("M2_Filing", "Pooled_NormCQR"), ("B5_Filing", "Pooled_NormCQR")),
        ("M3_Filing Pooled vs B5_Filing Pooled", ("M3_Filing", "Pooled_NormCQR"), ("B5_Filing", "Pooled_NormCQR")),
        ("B5_Filing EM vs B5_Filing Pooled", ("B5_Filing", "EM_NormCQR"), ("B5_Filing", "Pooled_NormCQR")),
        ("M2_Filing EM vs M2_Filing Pooled", ("M2_Filing", "EM_NormCQR"), ("M2_Filing", "Pooled_NormCQR")),
        ("M3_Filing EM vs M3_Filing Pooled", ("M3_Filing", "EM_NormCQR"), ("M3_Filing", "Pooled_NormCQR")),
        ("M3_Base ACI vs M3_Base Pooled", ("M3_Base", "ACI_NormCQR"), ("M3_Base", "Pooled_NormCQR")),
        ("M3_Base EW vs M3_Base Pooled", ("M3_Base", "EW_NormCQR"), ("M3_Base", "Pooled_NormCQR")),
        ("B5_Filing Raw vs M3_Filing Pooled", ("B5_Filing", "Raw"), ("M3_Filing", "Pooled_NormCQR")),
        ("M3_Filing Raw vs M3_Filing Pooled", ("M3_Filing", "Raw"), ("M3_Filing", "Pooled_NormCQR")),
    ]
    dm_rows = []
    ref_df = cal_eval_map["B5_Base"]
    for label, pair_a, pair_b in dm_pairs:
        dm_rows.append(
            pairwise_dm_row(
                ref_df,
                loss_eval_map[pair_a],
                loss_eval_map[pair_b],
                label=label,
                max_lag=5,
            )
        )
    save_table(con, "exp1_terminal_dm", pd.DataFrame(dm_rows))

    mcs_all_df = run_mcs(mcs_all_dict, block_len=5, n_boot=1000, seed=42)
    mcs_cal_df = run_mcs(mcs_cal_dict, block_len=5, n_boot=1000, seed=42)
    mcs_pool_df = run_mcs(mcs_pool_dict, block_len=5, n_boot=1000, seed=42)
    save_table(con, "exp1_terminal_mcs_all", mcs_all_df)
    save_table(con, "exp1_terminal_mcs_cal", mcs_cal_df)
    save_table(con, "exp1_terminal_mcs_pooled", mcs_pool_df)

    # 校准超参 Pareto 与多期限分析
    pareto_df = _cal_pareto(oof_map)
    save_table(con, "exp1_calibration_pareto", pareto_df)

    from .horizons import hybrid_check, run_horizons
    mh_df, mh_dm_df = run_horizons()
    save_table(con, "exp1_multi_horizon", mh_df)
    save_table(con, "exp1_horizon_dm", mh_dm_df)
    save_table(con, "exp1_hybrid_h21", hybrid_check())

    m3f_pool = summary_df[
        (summary_df["model"] == "M3_Filing")
        & (summary_df["calibrator"] == "Pooled_NormCQR")
    ].iloc[0]
    b5b_pool = summary_df[
        (summary_df["model"] == "B5_Base")
        & (summary_df["calibrator"] == "Pooled_NormCQR")
    ].iloc[0]
    return {
        "n_eval": int(m3f_pool["n"]),
        "b5_base_pooled_is": float(b5b_pool["row_is"]),
        "b5_base_due_cov": float(b5b_pool["due_cov"]),
        "m3_filing_pooled_is": float(m3f_pool["row_is"]),
        "mcs_cal_top1": str(mcs_cal_df["candidate"].iloc[0]),
        "mcs_cal_in90": int(mcs_cal_df["in_90"].sum()),
    }
