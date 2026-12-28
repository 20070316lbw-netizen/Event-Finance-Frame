"""实验 4: 八大类安慰剂检验, 严格结算截止日审计, 冻结切分审计与 2014-2021 独立历史样本验证"""

from __future__ import annotations

import json
import zipfile

import duckdb
import numpy as np
import pandas as pd

from event_finance_frame.conformal import ConformalCalibrator
from event_finance_frame.factors.filing import FILING_FEATURES, FilingFactor
from event_finance_frame.factors.price import PriceFactor
from event_finance_frame.labels.path import PathLabel
from event_finance_frame.metrics.interval import interval_score, path_interval_score
from event_finance_frame.metrics.statistical import dm_hac_test, nw_hac_mean
from event_finance_frame.models.linear.huber_quantile import HuberQuantileRegressor

from . import (
    ALPHA,
    COMPANYFACTS_ZIP,
    EVAL_START,
    F_BASE,
    F_DAILY,
    F_FULL,
    FILING_CUTOFF,
    LAB_DB,
    WARMUP_START,
)
from .conformal_ext import calibrate_path_all, calibrate_terminal_all
from .data import save_table
from .models import fit_predict_expanding
from .stats import (
    eval_path_metrics,
    eval_terminal_metrics,
    pairwise_dm_row,
)

HIST_BASE_FEATURES = [c for c in F_DAILY if c in (
    "mom_5d", "mom_21d", "mom_63d", "downside_vol_22d",
    "excess_vol_5d", "excess_vol_22d", "excess_vol_63d",
    "gk_vol_5d", "gk_vol_22d", "price_mom_20d", "excess_vol_ewma",
    "market_vol_5d", "market_vol_22d", "market_mom_21d", "cs_disp_5d",
)]
HIST_FILING_FEATURES = [
    "has_filing_hist",
    "is_anniv_1_5",
    "is_anniv_m4_0",
    "is_anniv_6_10",
    "is_dsf_due",
    "is_post_filing",
    "filing_cycle_sin",
    "filing_cycle_cos",
]


def _eval_cal_pair(
    oof: pd.DataFrame,
    regime_series: np.ndarray,
    *,
    true_regime: np.ndarray,
    eval_ts: pd.Timestamp,
) -> dict[str, float]:
    """在给定 regime 序列下计算 EM 相对 Pooled 的终点 IS 与路径 PathIS 差值"""
    tmp = oof.copy()
    tmp["filing_regime"] = regime_series
    tmp["_true_regime"] = true_regime
    cal = ConformalCalibrator(tmp, alpha=ALPHA, window_days=63)
    pool_t = cal.norm_cqr(mode="pooled", prefix="tp")
    em_t = cal.norm_cqr(group_col="filing_regime", min_group_size=100, prefix="te")
    pool_p = cal.path_supremum(prefix="pp")
    em_p = cal.path_supremum(group_col="filing_regime", min_group_size=100, prefix="pe")

    df = pd.concat([cal.data, pool_t, em_t, pool_p, em_p], axis=1)
    ev = df[df["date"] >= eval_ts].reset_index(drop=True)
    y = ev["actual"].to_numpy(dtype=np.float64)
    pmin = ev["path_min_rx"].to_numpy(dtype=np.float64)
    pmax = ev["path_max_rx"].to_numpy(dtype=np.float64)
    due_m = ev["_true_regime"].to_numpy() == 2

    is_pool = interval_score(y, ev["tp_lower"], ev["tp_upper"], alpha=ALPHA)
    is_em = interval_score(y, ev["te_lower"], ev["te_upper"], alpha=ALPHA)
    pis_pool = path_interval_score(pmin, pmax, ev["pp_lower"], ev["pp_upper"], alpha=ALPHA)
    pis_em = path_interval_score(pmin, pmax, ev["pe_lower"], ev["pe_upper"], alpha=ALPHA)

    dates = pd.to_datetime(ev["date"])
    dm_t = dm_hac_test(
        pd.Series(is_em, index=dates), pd.Series(is_pool, index=dates), max_lag=5
    )
    dm_p = dm_hac_test(
        pd.Series(pis_em, index=dates), pd.Series(pis_pool, index=dates), max_lag=5
    )
    return {
        "term_diff": float(np.mean(is_em - is_pool)),
        "term_dm": float(dm_t["dm_stat"]),
        "term_due_cov": float(np.mean(((y >= ev["te_lower"]) & (y <= ev["te_upper"]))[due_m])),
        "path_diff": float(np.mean(pis_em - pis_pool)),
        "path_dm": float(dm_p["dm_stat"]),
        "path_due_cov": float(np.mean(((pmin >= ev["pe_lower"]) & (pmax <= ev["pe_upper"]))[due_m])),
    }


def _eval_model_vs_base(
    oof_cand: pd.DataFrame,
    loss_base_t: np.ndarray,
    loss_base_p: np.ndarray,
    *,
    eval_ts: pd.Timestamp,
) -> dict[str, float]:
    """在 Pooled 校准下计算财报增强/安慰剂模型相对无财报基准的 IS 与 PathIS 差值"""
    cal = ConformalCalibrator(oof_cand, alpha=ALPHA, window_days=63)
    tp = cal.norm_cqr(mode="pooled", prefix="tp")
    pp = cal.path_supremum(prefix="pp")
    df = pd.concat([cal.data, tp, pp], axis=1)
    ev = df[df["date"] >= eval_ts].reset_index(drop=True)
    y = ev["actual"].to_numpy(dtype=np.float64)
    pmin = ev["path_min_rx"].to_numpy(dtype=np.float64)
    pmax = ev["path_max_rx"].to_numpy(dtype=np.float64)
    due_m = ev["filing_regime"].to_numpy() == 2

    is_c = interval_score(y, ev["tp_lower"], ev["tp_upper"], alpha=ALPHA)
    pis_c = path_interval_score(pmin, pmax, ev["pp_lower"], ev["pp_upper"], alpha=ALPHA)
    dates = pd.to_datetime(ev["date"])
    dm_t = dm_hac_test(
        pd.Series(is_c, index=dates), pd.Series(loss_base_t, index=dates), max_lag=5
    )
    dm_p = dm_hac_test(
        pd.Series(pis_c, index=dates), pd.Series(loss_base_p, index=dates), max_lag=5
    )
    return {
        "term_diff": float(np.mean(is_c - loss_base_t)),
        "term_dm": float(dm_t["dm_stat"]),
        "term_due_cov": float(np.mean(((y >= ev["tp_lower"]) & (y <= ev["tp_upper"]))[due_m])),
        "path_diff": float(np.mean(pis_c - loss_base_p)),
        "path_dm": float(dm_p["dm_stat"]),
        "path_due_cov": float(np.mean(((pmin >= ev["pp_lower"]) & (pmax <= ev["pp_upper"]))[due_m])),
    }


def _run_placebos(
    complete_df: pd.DataFrame,
    oof_h5: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """执行校准端与模型端八大类安慰剂检验"""
    eval_ts = pd.Timestamp(EVAL_START)
    with duckdb.connect(str(LAB_DB), read_only=True) as con:
        uni_df = con.execute("SELECT snapshot_date, ticker, cik FROM universe").df()
        fil_df = con.execute("SELECT cik, filed, form, report_date FROM filing_calendar").df()

    b5_base = oof_h5[oof_h5["model"] == "B5_Base"].sort_values(["date", "ticker"]).reset_index(drop=True)
    b5_fil = oof_h5[oof_h5["model"] == "B5_Filing"].sort_values(["date", "ticker"]).reset_index(drop=True)
    m2_base = oof_h5[oof_h5["model"] == "M2_Base"].sort_values(["date", "ticker"]).reset_index(drop=True)
    m2_fil = oof_h5[oof_h5["model"] == "M2_Filing"].sort_values(["date", "ticker"]).reset_index(drop=True)
    m3_base = oof_h5[oof_h5["model"] == "M3_Base"].sort_values(["date", "ticker"]).reset_index(drop=True)
    m3_fil = oof_h5[oof_h5["model"] == "M3_Filing"].sort_values(["date", "ticker"]).reset_index(drop=True)

    # 构建与 complete_panel 对齐的 cik 历史用于 TickerSwap
    ff_base = FilingFactor(b5_base[["ticker", "date"]], uni_df, fil_df, strict=True)
    ff_base.init_filing()
    panel_ff = FilingFactor(complete_df[["ticker", "date"]], uni_df, fil_df, strict=True)
    panel_ff.init_filing()
    orig_ciks = np.array(sorted({str(c) for c in panel_ff.data["cik"].dropna().unique()}))

    reg_orig = b5_base["filing_regime"].to_numpy().copy()

    # 真实处理效应
    real_cal = _eval_cal_pair(b5_base, reg_orig, true_regime=reg_orig, eval_ts=eval_ts)

    def _base_losses(oof_b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        cal = ConformalCalibrator(oof_b, alpha=ALPHA, window_days=63)
        tp = cal.norm_cqr(mode="pooled", prefix="tp")
        pp = cal.path_supremum(prefix="pp")
        d = pd.concat([cal.data, tp, pp], axis=1)
        ev = d[d["date"] >= eval_ts].reset_index(drop=True)
        return (
            interval_score(ev["actual"], ev["tp_lower"], ev["tp_upper"], alpha=ALPHA),
            path_interval_score(ev["path_min_rx"], ev["path_max_rx"], ev["pp_lower"], ev["pp_upper"], alpha=ALPHA),
        )

    b5b_lt, b5b_lp = _base_losses(b5_base)
    m2b_lt, m2b_lp = _base_losses(m2_base)
    m3b_lt, m3b_lp = _base_losses(m3_base)
    real_b5_m = _eval_model_vs_base(b5_fil, b5b_lt, b5b_lp, eval_ts=eval_ts)
    real_m2_m = _eval_model_vs_base(m2_fil, m2b_lt, m2b_lp, eval_ts=eval_ts)
    real_m3_m = _eval_model_vs_base(m3_fil, m3b_lt, m3b_lp, eval_ts=eval_ts)

    draws = []
    rng = np.random.default_rng(42)

    # 1. Cal_RowPerm (30 draws)
    for k in range(30):
        res = _eval_cal_pair(b5_base, rng.permutation(reg_orig), true_regime=reg_orig, eval_ts=eval_ts)
        draws.append({"family": "Cal_RowPerm", "draw": k + 1, "real_ref": "Cal_EM_vs_Pooled", **res})

    # 2. Cal_WithinDaySwap (20 draws, 保持每日三态精确股数)
    _, d_inv = np.unique(b5_base["date"].to_numpy(), return_inverse=True)
    day_idx_list = [np.flatnonzero(d_inv == d) for d in range(d_inv.max() + 1)]
    for k in range(20):
        swapped = reg_orig.copy()
        for ix in day_idx_list:
            swapped[ix] = swapped[rng.permutation(ix)]
        res = _eval_cal_pair(b5_base, swapped, true_regime=reg_orig, eval_ts=eval_ts)
        draws.append({"family": "Cal_WithinDaySwap", "draw": k + 1, "real_ref": "Cal_EM_vs_Pooled", **res})

    # 3. Cal_TickerSwap (20 draws, 跨股票交换 CIK 保持公司周期序列)
    fil_clean = fil_df.copy()
    fil_clean["cik"] = fil_clean["cik"].astype(str)
    for k in range(20):
        perm_ciks = rng.permutation(orig_ciks)
        cik_map = dict(zip(orig_ciks, perm_ciks))
        uni_swap = uni_df.copy()
        uni_swap["cik"] = uni_swap["cik"].astype(str).map(lambda c, m=cik_map: m.get(c, c))
        ff_s = FilingFactor(b5_base[["ticker", "date"]], uni_swap, fil_clean, strict=True)
        ff_s.init_filing()
        cf_s = ff_s.cycle_features(
            vol_w=complete_df[complete_df["date"] >= pd.Timestamp(WARMUP_START)]
            .sort_values(["date", "ticker"])["total_vol_5d"]
            .reset_index(drop=True)
        )
        res = _eval_cal_pair(b5_base, cf_s["filing_regime"].to_numpy(), true_regime=reg_orig, eval_ts=eval_ts)
        draws.append({"family": "Cal_TickerSwap", "draw": k + 1, "real_ref": "Cal_EM_vs_Pooled", **res})

    # 4. Cal_PhaseShift (6 shifts: +15..+65 days)
    for shift_d in (15, 25, 35, 45, 55, 65):
        fil_sh = fil_clean.copy()
        fil_sh["filed"] = pd.to_datetime(fil_sh["filed"]) + pd.Timedelta(days=shift_d)
        ff_sh = FilingFactor(b5_base[["ticker", "date"]], uni_df, fil_sh, strict=True)
        ff_sh.init_filing()
        cf_sh = ff_sh.cycle_features(
            vol_w=complete_df[complete_df["date"] >= pd.Timestamp(WARMUP_START)]
            .sort_values(["date", "ticker"])["total_vol_5d"]
            .reset_index(drop=True)
        )
        res = _eval_cal_pair(b5_base, cf_sh["filing_regime"].to_numpy(), true_regime=reg_orig, eval_ts=eval_ts)
        draws.append({"family": "Cal_PhaseShift", "draw": shift_d, "real_ref": "Cal_EM_vs_Pooled", **res})

    # 5. Model_WithinDayPerm (5 draws on B5_Filing)
    _, comp_d_inv = np.unique(complete_df["date"].to_numpy(), return_inverse=True)
    comp_day_list = [np.flatnonzero(comp_d_inv == d) for d in range(comp_d_inv.max() + 1)]
    for k in range(5):
        df_p = complete_df.copy()
        mat = df_p[FILING_FEATURES].to_numpy(dtype=np.float64).copy()
        for ix in comp_day_list:
            mat[ix] = mat[rng.permutation(ix)]
        df_p[FILING_FEATURES] = mat
        oof_p = fit_predict_expanding(df_p, ["B5_Filing"], min_start=WARMUP_START)
        # 还原真实 filing_regime 以便报告真实的 Event_Due 覆盖率
        oof_p["filing_regime"] = b5_base["filing_regime"].to_numpy()
        res = _eval_model_vs_base(oof_p, b5b_lt, b5b_lp, eval_ts=eval_ts)
        draws.append({"family": "Model_WithinDayPerm", "draw": k + 1, "real_ref": "B5_Filing_vs_Base", **res})

    # 6. Model_TickerSwap (5 draws on B5_Filing)
    for k in range(5):
        perm_ciks = rng.permutation(orig_ciks)
        cik_map = dict(zip(orig_ciks, perm_ciks))
        uni_swap = uni_df.copy()
        uni_swap["cik"] = uni_swap["cik"].astype(str).map(lambda c, m=cik_map: m.get(c, c))
        ff_m = FilingFactor(complete_df[["ticker", "date"]], uni_swap, fil_clean, strict=True)
        ff_m.init_filing()
        cf_m = ff_m.cycle_features(vol_w=complete_df["total_vol_5d"])
        df_p = complete_df.copy()
        for col in FILING_FEATURES:
            df_p[col] = cf_m[col].to_numpy()
        oof_p = fit_predict_expanding(df_p, ["B5_Filing"], min_start=WARMUP_START)
        oof_p["filing_regime"] = b5_base["filing_regime"].to_numpy()
        res = _eval_model_vs_base(oof_p, b5b_lt, b5b_lp, eval_ts=eval_ts)
        draws.append({"family": "Model_TickerSwap", "draw": k + 1, "real_ref": "B5_Filing_vs_Base", **res})

    # 7. Model_GaussianNoise (5 draws on B5_Filing)
    for k in range(5):
        rng_g = np.random.default_rng(101 + k)
        df_p = complete_df.copy()
        df_p[FILING_FEATURES] = rng_g.normal(size=(len(df_p), len(FILING_FEATURES)))
        oof_p = fit_predict_expanding(df_p, ["B5_Filing"], min_start=WARMUP_START)
        oof_p["filing_regime"] = b5_base["filing_regime"].to_numpy()
        res = _eval_model_vs_base(oof_p, b5b_lt, b5b_lp, eval_ts=eval_ts)
        draws.append({"family": "Model_GaussianNoise", "draw": k + 1, "real_ref": "B5_Filing_vs_Base", **res})

    # 8. Model_PhaseShift45 (+45d on B5_Filing, M2_Filing, M3_Filing)
    fil_45 = fil_clean.copy()
    fil_45["filed"] = pd.to_datetime(fil_45["filed"]) + pd.Timedelta(days=45)
    ff_45 = FilingFactor(complete_df[["ticker", "date"]], uni_df, fil_45, strict=True)
    ff_45.init_filing()
    cf_45 = ff_45.cycle_features(vol_w=complete_df["total_vol_5d"])
    df_45 = complete_df.copy()
    for col in FILING_FEATURES:
        df_45[col] = cf_45[col].to_numpy()
    oof_45 = fit_predict_expanding(
        df_45, ["B5_Filing", "M2_Filing", "M3_Filing"], min_start=WARMUP_START
    )
    for m_name, base_lt, base_lp, ref_tag in (
        ("B5_Filing", b5b_lt, b5b_lp, "B5_Filing_vs_Base"),
        ("M2_Filing", m2b_lt, m2b_lp, "M2_Filing_vs_Base"),
        ("M3_Filing", m3b_lt, m3b_lp, "M3_Filing_vs_Base"),
    ):
        sub_45 = oof_45[oof_45["model"] == m_name].sort_values(["date", "ticker"]).reset_index(drop=True)
        sub_45["filing_regime"] = b5_base["filing_regime"].to_numpy()
        res = _eval_model_vs_base(sub_45, base_lt, base_lp, eval_ts=eval_ts)
        draws.append({"family": f"Model_PhaseShift45_{m_name}", "draw": 45, "real_ref": ref_tag, **res})

    draws_df = pd.DataFrame(draws)
    real_map = {
        "Cal_EM_vs_Pooled": real_cal,
        "B5_Filing_vs_Base": real_b5_m,
        "M2_Filing_vs_Base": real_m2_m,
        "M3_Filing_vs_Base": real_m3_m,
    }
    sum_rows = []
    for fam, grp in draws_df.groupby("family", sort=False):
        r_tag = grp["real_ref"].iloc[0]
        real = real_map[r_tag]
        n_d = len(grp)
        for metric, diff_col, dm_col, cov_col in (
            ("Terminal_IS", "term_diff", "term_dm", "term_due_cov"),
            ("Path_IS", "path_diff", "path_dm", "path_due_cov"),
        ):
            r_diff = real[diff_col]
            n_beats = int(np.sum(grp[diff_col].to_numpy() <= r_diff))
            p_mean = float(grp[diff_col].mean())
            sum_rows.append(
                {
                    "family": fam,
                    "real_ref": r_tag,
                    "metric": metric,
                    "n_draws": n_d,
                    "real_diff": r_diff,
                    "real_dm": real[dm_col],
                    "placebo_mean": p_mean,
                    "placebo_min": float(grp[diff_col].min()),
                    "placebo_max": float(grp[diff_col].max()),
                    "retention_pct": float(100.0 * p_mean / r_diff) if abs(r_diff) > 1e-12 else np.nan,
                    "n_beats_real": n_beats,
                    "emp_p": np.nan if "PhaseShift" in fam else float((1 + n_beats) / (1 + n_d)),
                    "real_due_cov": real[cov_col],
                    "placebo_mean_due_cov": float(grp[cov_col].mean()),
                }
            )
    return pd.DataFrame(sum_rows), draws_df


def _run_cutoff_and_frozen_audit(
    complete_df: pd.DataFrame,
    oof_h5: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """执行严格结算截止日审计 (label_end <= 2026-10-08) 与独立冻结切分审计"""
    eval_ts = pd.Timestamp(EVAL_START)
    cutoff_ts = pd.Timestamp(FILING_CUTOFF)

    # 1) 严格结算截止日审计
    cut_rows = []
    cal_eval_cut: dict[str, pd.DataFrame] = {}
    for m in ("B5_Base", "B5_Filing", "M3_Base", "M3_Filing"):
        sub = oof_h5[oof_h5["model"] == m].sort_values(["date", "ticker"]).reset_index(drop=True)
        t_df, t_map = calibrate_terminal_all(sub, alpha=ALPHA, window_days=63)
        p_df, p_map = calibrate_path_all(sub, alpha=ALPHA, window_days=63)

        t_cut = t_df[(t_df["date"] >= eval_ts) & (t_df["label_end"] <= cutoff_ts)].reset_index(drop=True)
        p_cut = p_df[(p_df["date"] >= eval_ts) & (p_df["label_end"] <= cutoff_ts)].reset_index(drop=True)
        cal_eval_cut[f"{m}_t"] = t_cut
        cal_eval_cut[f"{m}_p"] = p_cut

        if m == "B5_Base":
            ref_w = float((p_cut["term_upper"] - p_cut["term_lower"]).mean())

        for cname in ("Pooled_NormCQR", "EM_NormCQR"):
            lo_c, hi_c = t_map[cname]
            met, _ = eval_terminal_metrics(t_cut, lo_c, hi_c, alpha=ALPHA)
            cut_rows.append({"target": "Terminal", "model": m, "calibrator": cname, **met})
        for cname in ("Pooled_PS_Sym", "EM_PS_Sym"):
            lo_c, hi_c = p_map[cname]
            met, _ = eval_path_metrics(p_cut, lo_c, hi_c, ref_width=ref_w, alpha=ALPHA)
            cut_rows.append(
                {
                    "target": "Path",
                    "model": m,
                    "calibrator": cname,
                    "n": met["n"],
                    "picp": met["path_cov"],
                    "lower_breach": met["path_lo_breach"],
                    "upper_breach": met["path_hi_breach"],
                    "mpiw": met["mpiw"],
                    "row_is": met["row_path_is"],
                    "daily_is": met["daily_path_is"],
                    "post_cov": met["post_path_cov"],
                    "quiet_cov": met["quiet_path_cov"],
                    "due_cov": met["due_path_cov"],
                    "quiet_minus_due": met["quiet_minus_due_path"],
                    "due_width": met["due_width"],
                }
            )
    cutoff_df = pd.DataFrame(cut_rows)

    # 2) 独立冻结切分审计 (固定 2025-01-01 前训练, 2025-01-02..2026-10-08 结算测试)
    split_ts = pd.Timestamp("2025-01-01")
    tr_df = complete_df[complete_df["label_end_date"] < split_ts]
    te_df = complete_df[
        (complete_df["date"] >= split_ts) & (complete_df["label_end_date"] <= cutoff_ts)
    ].sort_values(["date", "ticker"]).reset_index(drop=True)
    assert tr_df["label_end_date"].max() < te_df["date"].min()

    taus = (ALPHA / 2.0, 0.50, 1.0 - ALPHA / 2.0)
    preds_frz: dict[str, pd.DataFrame] = {}
    for m_name, feats in (("B5_Base", F_BASE), ("B5_Filing", F_FULL)):
        x_tr = tr_df[feats].to_numpy(dtype=np.float64)
        y_tr = tr_df["label_5d"].to_numpy(dtype=np.float64)
        x_te = te_df[feats].to_numpy(dtype=np.float64)
        p = np.empty((len(te_df), 3), dtype=np.float64)
        for j, tau in enumerate(taus):
            p[:, j] = HuberQuantileRegressor(alpha=tau, delta=0.005, l2=1e-3, max_iter=20).fit(x_tr, y_tr).predict(x_te)
        preds_frz[m_name] = pd.DataFrame(
            {
                "ticker": te_df["ticker"].to_numpy(),
                "date": te_df["date"].to_numpy(),
                "label_end": te_df["label_end_date"].to_numpy(),
                "filing_regime": te_df["filing_regime"].to_numpy(),
                "day_idx": te_df["day_idx"].to_numpy(),
                "actual": te_df["label_5d"].to_numpy(dtype=np.float64),
                "path_min_rx": te_df["path_min_rx"].to_numpy(dtype=np.float64),
                "path_max_rx": te_df["path_max_rx"].to_numpy(dtype=np.float64),
                "raw_lower": p[:, 0],
                "raw_median": p[:, 1],
                "raw_upper": p[:, 2],
            }
        )

    # 跳过前 63 个交易日校准预热期, 仅在已充分预热的样本评估
    warm_days = np.sort(te_df["date"].unique())
    eval_start_frz = warm_days[63]

    frz_rows = []
    cal_frz = {}
    for m_name in ("B5_Base", "B5_Filing"):
        t_df, _ = calibrate_terminal_all(preds_frz[m_name], alpha=ALPHA, window_days=63)
        p_df, _ = calibrate_path_all(preds_frz[m_name], alpha=ALPHA, window_days=63)
        d = t_df[["ticker", "date", "filing_regime", "day_idx", "actual", "path_min_rx", "path_max_rx"]].copy()
        d["t_pool_lo"], d["t_pool_hi"] = t_df["pool_lower"], t_df["pool_upper"]
        d["t_em_lo"], d["t_em_hi"] = t_df["em_lower"], t_df["em_upper"]
        d["p_pool_lo"], d["p_pool_hi"] = p_df["ps_sym_lower"], p_df["ps_sym_upper"]
        d["p_em_lo"], d["p_em_hi"] = p_df["em_ps_sym_lower"], p_df["em_ps_sym_upper"]
        cal_frz[m_name] = d[d["date"] >= eval_start_frz].reset_index(drop=True)

    base_f = cal_frz["B5_Base"]
    fil_f = cal_frz["B5_Filing"]
    segs = [
        ("Full_Frozen_Test", np.ones(len(base_f), dtype=bool)),
        ("Year_2025", base_f["date"].dt.year == 2025),
        ("Year_2026", base_f["date"].dt.year == 2026),
        ("Event_Due_Only", base_f["filing_regime"] == 2),
    ] + [(f"NonOverlap_Phase_{p}", base_f["day_idx"] % 5 == p) for p in range(5)]

    for seg_name, m_seg in segs:
        m_arr = np.asarray(m_seg, dtype=bool)
        for target, col_lo, col_hi, comp_lbl in (
            ("Terminal", "t_pool_lo", "t_pool_hi", "B5_Filing vs B5_Base (Pooled)"),
            ("Path", "p_pool_lo", "p_pool_hi", "B5_Filing vs B5_Base (Pooled)"),
        ):
            fn = interval_score if target == "Terminal" else path_interval_score
            if target == "Terminal":
                la = fn(fil_f["actual"][m_arr], fil_f[col_lo][m_arr], fil_f[col_hi][m_arr], alpha=ALPHA)
                lb = fn(base_f["actual"][m_arr], base_f[col_lo][m_arr], base_f[col_hi][m_arr], alpha=ALPHA)
            else:
                la = fn(fil_f["path_min_rx"][m_arr], fil_f["path_max_rx"][m_arr], fil_f[col_lo][m_arr], fil_f[col_hi][m_arr], alpha=ALPHA)
                lb = fn(base_f["path_min_rx"][m_arr], base_f["path_max_rx"][m_arr], base_f[col_lo][m_arr], base_f[col_hi][m_arr], alpha=ALPHA)
            lag = 1 if seg_name.startswith("NonOverlap") else 5
            res = pairwise_dm_row(base_f.loc[m_arr], la, lb, label=f"{target} {comp_lbl}", max_lag=lag)
            nw = nw_hac_mean(
                pd.Series(la - lb, index=base_f.loc[m_arr, "date"]).groupby(level=0).mean().to_numpy(),
                max_lag=lag,
            )
            frz_rows.append(
                {
                    "segment": seg_name,
                    "target": target,
                    "comparison": comp_lbl,
                    "n": int(np.sum(m_arr)),
                    "n_days": int(nw["n"]),
                    "daily_diff": nw["mean"],
                    "ci_low": nw["ci_low"],
                    "ci_high": nw["ci_high"],
                    "dm_stat": res["dm_stat"],
                    "p_value": res["p_value"],
                }
            )
    return cutoff_df, pd.DataFrame(frz_rows)


def _extract_companyfacts_filings(ciks: set[str]) -> pd.DataFrame:
    """从 data/companyfacts.zip 中提取历史 10-K/10-Q 提交日历"""
    rows = []
    with zipfile.ZipFile(COMPANYFACTS_ZIP) as zf:
        avail = set(zf.namelist())
        for cik in sorted(ciks):
            fname = f"CIK{str(cik).zfill(10)}.json"
            if fname not in avail:
                continue
            data = json.loads(zf.read(fname))
            seen: set[tuple[str, str, str]] = set()
            for tax in data.get("facts", {}).values():
                for concept in tax.values():
                    for unit_rows in concept.get("units", {}).values():
                        for r in unit_rows:
                            form = r.get("form")
                            filed = r.get("filed")
                            if form in ("10-K", "10-Q") and filed and "2011-01-01" <= filed <= "2022-06-01":
                                end_dt = r.get("end") or filed
                                key = (filed, form, end_dt)
                                if key not in seen:
                                    seen.add(key)
                                    rows.append(
                                        {
                                            "cik": str(cik),
                                            "filed": filed,
                                            "form": form,
                                            "report_date": end_dt,
                                        }
                                    )
    df = pd.DataFrame(rows)
    return df.drop_duplicates(subset=["cik", "filed", "form"]).sort_values(["cik", "filed"]).reset_index(drop=True)


def _run_historical_2014_2021() -> pd.DataFrame:
    """从 SEC companyfacts 与 lab.duckdb 构建 2014-2021 独立日频样本并做 2018-2021 样本外验证"""
    with duckdb.connect(str(LAB_DB), read_only=True) as con:
        cal_df = con.execute(
            """
            SELECT date, is_open
            FROM market_calendar
            WHERE date BETWEEN DATE '2013-06-01' AND DATE '2022-01-15'
            """
        ).df()
        uni_df = con.execute(
            """
            SELECT DISTINCT CAST(snapshot_date AS DATE) AS snapshot_date,
                            ticker, CAST(cik AS VARCHAR) AS cik
            FROM universe
            WHERE snapshot_date BETWEEN DATE '2013-01-01' AND DATE '2022-01-15'
            """
        ).df()
        raw_df = con.execute(
            """
            WITH cal AS (
                SELECT CAST(date AS DATE) AS date,
                       ROW_NUMBER() OVER (ORDER BY CAST(date AS DATE)) AS day_idx
                FROM market_calendar
                WHERE is_open AND date BETWEEN DATE '2013-06-01' AND DATE '2022-01-15'
            ),
            uni_dates AS (
                SELECT DISTINCT CAST(snapshot_date AS DATE) AS snap FROM universe
            ),
            px_s AS (
                SELECT CAST(p.date AS DATE) AS date, c.day_idx, p.ticker,
                       p.open, p.high, p.low, p.close, p.adj_close,
                       LAG(p.adj_close) OVER (PARTITION BY p.ticker ORDER BY c.day_idx) AS prev_adj,
                       LAG(c.day_idx) OVER (PARTITION BY p.ticker ORDER BY c.day_idx) AS prev_idx
                FROM prices p
                JOIN cal c ON CAST(p.date AS DATE) = c.date
                WHERE p.date BETWEEN DATE '2013-06-01' AND DATE '2022-01-15'
            ),
            pit AS (
                SELECT px.*, ud.snap
                FROM px_s px
                ASOF LEFT JOIN uni_dates ud ON px.date >= ud.snap
            ),
            in_pit AS (
                SELECT pit.*
                FROM pit
                JOIN universe u ON pit.snap = CAST(u.snapshot_date AS DATE) AND pit.ticker = u.ticker
            ),
            clean_p AS (
                SELECT *,
                       CASE WHEN prev_idx = day_idx - 1 AND adj_close > 0 AND prev_adj > 0
                                 AND ABS(LN(adj_close / prev_adj)) <= 1.2
                            THEN LN(adj_close / prev_adj) ELSE NULL END AS r_daily,
                       CASE WHEN prev_idx = day_idx - 1 AND adj_close > 0 AND prev_adj > 0
                                 AND ABS(LN(adj_close / prev_adj)) > 1.2
                            THEN TRUE ELSE FALSE END AS is_corp_action_anomaly
                FROM in_pit
            ),
            mkt AS (
                SELECT date, AVG(r_daily) AS mkt_r_daily
                FROM clean_p WHERE r_daily IS NOT NULL
                GROUP BY date
            )
            SELECT c.date, c.day_idx, c.ticker, c.open, c.high, c.low, c.close, c.adj_close,
                   c.r_daily, m.mkt_r_daily,
                   c.r_daily - m.mkt_r_daily AS rx_daily,
                   c.is_corp_action_anomaly
            FROM clean_p c
            JOIN mkt m USING (date)
            ORDER BY c.ticker, c.date
            """
        ).df()

    ciks = set(uni_df["cik"].dropna().astype(str).unique())
    fil_df = _extract_companyfacts_filings(ciks)

    raw_df["date"] = pd.to_datetime(raw_df["date"])
    pf = PriceFactor(raw_df, calendar_df=cal_df)
    pf.init_panel()
    raw_df["price_mom_20d"] = pf.price_momentum(20)
    raw_df["excess_vol_ewma"] = pf.ewma_volatility()
    raw_df["cs_disp_5d"] = pf.cross_sectional_dispersion(5)
    raw_df["mom_5d"] = pf.rolling_return(5)
    raw_df["mom_21d"] = pf.rolling_return(21)
    raw_df["mom_63d"] = pf.rolling_return(63)
    raw_df["downside_vol_22d"] = pf.downside_volatility(22)
    raw_df["excess_vol_5d"] = pf.rolling_volatility(5)
    raw_df["excess_vol_22d"] = pf.rolling_volatility(22)
    raw_df["excess_vol_63d"] = pf.rolling_volatility(63)
    raw_df["gk_vol_5d"] = pf.gk_volatility(5)
    raw_df["gk_vol_22d"] = pf.gk_volatility(22)

    with duckdb.connect() as mem:
        mem.register("r_tbl", raw_df[["date", "mkt_r_daily"]].drop_duplicates().sort_values("date"))
        mkt = mem.execute("SELECT date, mkt_r_daily FROM r_tbl ORDER BY date").df()
        mkt["market_vol_5d"] = mkt["mkt_r_daily"].rolling(5).std()
        mkt["market_vol_22d"] = mkt["mkt_r_daily"].rolling(22).std()
        mkt["market_mom_21d"] = mkt["mkt_r_daily"].rolling(21).sum()
        raw_df = raw_df.merge(
            mkt[["date", "market_vol_5d", "market_vol_22d", "market_mom_21d"]],
            on="date",
            how="left",
        )

    pl = PathLabel(raw_df, calendar_df=cal_df).daily_path(ret="rx_daily", horizon=5)
    raw_df["y_5d"] = pl["y_5d"].to_numpy()
    raw_df["path_min_rx"] = pl["path_min_rx"].to_numpy()
    raw_df["path_max_rx"] = pl["path_max_rx"].to_numpy()
    raw_df["label_end_5d"] = pd.to_datetime(pl["label_end_5d"])

    ff = FilingFactor(raw_df[["ticker", "date"]], uni_df, fil_df, strict=True)
    ff.init_filing()
    cf = ff.cycle_features(vol_w=raw_df["excess_vol_5d"])
    for col in HIST_FILING_FEATURES + ["filing_regime"]:
        raw_df[col] = cf[col].to_numpy()

    req = [*HIST_BASE_FEATURES, *HIST_FILING_FEATURES, "y_5d", "path_min_rx", "path_max_rx", "label_end_5d"]
    hist = raw_df.loc[
        raw_df[req].notna().all(axis=1)
        & (raw_df["date"] >= pd.Timestamp("2014-01-01"))
        & (raw_df["label_end_5d"] <= pd.Timestamp("2021-12-31"))
    ].copy().sort_values(["date", "ticker"]).reset_index(drop=True)

    tr = hist[hist["label_end_5d"] < pd.Timestamp("2018-01-01")].reset_index(drop=True)
    te = hist[hist["date"] >= pd.Timestamp("2018-01-01")].reset_index(drop=True)
    assert tr["label_end_5d"].max() < te["date"].min()

    rng = np.random.default_rng(42)
    te_perm = te[HIST_FILING_FEATURES].to_numpy(dtype=np.float64).copy()
    tr_perm = tr[HIST_FILING_FEATURES].to_numpy(dtype=np.float64).copy()
    tr_perm = tr_perm[rng.permutation(len(tr_perm))]
    te_perm = te_perm[rng.permutation(len(te_perm))]

    tr_full = tr.copy()
    te_full = te.copy()
    perm_cols = [f"perm_{c}" for c in HIST_FILING_FEATURES]
    for j, c in enumerate(perm_cols):
        tr_full[c] = tr_perm[:, j]
        te_full[c] = te_perm[:, j]

    specs = [
        ("Daily_Base", HIST_BASE_FEATURES),
        ("Daily_PermutedFiling", HIST_BASE_FEATURES + perm_cols),
        ("Daily_DSF_Only", HIST_BASE_FEATURES + ["has_filing_hist", "filing_cycle_sin", "filing_cycle_cos"]),
        ("Daily_DueFlag_Only", HIST_BASE_FEATURES + ["is_anniv_1_5", "is_anniv_m4_0", "is_anniv_6_10", "is_dsf_due"]),
        ("Daily_FullFiling", HIST_BASE_FEATURES + HIST_FILING_FEATURES),
    ]
    taus = (ALPHA / 2.0, 0.50, 1.0 - ALPHA / 2.0)
    warm_start_2018 = np.sort(te["date"].unique())[63]

    cal_te: dict[str, pd.DataFrame] = {}
    for m_name, feats in specs:
        x_tr = tr_full[feats].to_numpy(dtype=np.float64)
        y_tr = tr_full["y_5d"].to_numpy(dtype=np.float64)
        x_te = te_full[feats].to_numpy(dtype=np.float64)
        p = np.empty((len(te_full), 3), dtype=np.float64)
        for j, tau in enumerate(taus):
            p[:, j] = HuberQuantileRegressor(alpha=tau, delta=0.005, l2=1e-3, max_iter=20).fit(x_tr, y_tr).predict(x_te)
        oof = pd.DataFrame(
            {
                "ticker": te_full["ticker"].to_numpy(),
                "date": te_full["date"].to_numpy(),
                "label_end": te_full["label_end_5d"].to_numpy(),
                "filing_regime": te_full["filing_regime"].to_numpy(),
                "actual": te_full["y_5d"].to_numpy(dtype=np.float64),
                "path_min_rx": te_full["path_min_rx"].to_numpy(dtype=np.float64),
                "path_max_rx": te_full["path_max_rx"].to_numpy(dtype=np.float64),
                "raw_lower": p[:, 0],
                "raw_median": p[:, 1],
                "raw_upper": p[:, 2],
            }
        )
        p_cal, _ = calibrate_path_all(oof, alpha=ALPHA, window_days=63)
        ev = p_cal[p_cal["date"] >= warm_start_2018].reset_index(drop=True)
        ev["pis_pool"] = path_interval_score(ev["path_min_rx"], ev["path_max_rx"], ev["ps_sym_lower"], ev["ps_sym_upper"], alpha=ALPHA)
        ev["pis_em"] = path_interval_score(ev["path_min_rx"], ev["path_max_rx"], ev["em_ps_sym_lower"], ev["em_ps_sym_upper"], alpha=ALPHA)
        ev["cov_pool"] = ((ev["path_min_rx"] >= ev["ps_sym_lower"]) & (ev["path_max_rx"] <= ev["ps_sym_upper"])).astype(float)
        ev["cov_em"] = ((ev["path_min_rx"] >= ev["em_ps_sym_lower"]) & (ev["path_max_rx"] <= ev["em_ps_sym_upper"])).astype(float)
        cal_te[m_name] = ev

    base_ev = cal_te["Daily_Base"]
    slices = [
        ("All_2018_2021", np.ones(len(base_ev), dtype=bool)),
        ("Due_2018_2021", base_ev["filing_regime"] == 2),
        ("Year_2018", base_ev["date"].dt.year == 2018),
        ("Year_2019", base_ev["date"].dt.year == 2019),
        ("Year_2020", base_ev["date"].dt.year == 2020),
        ("Year_2021", base_ev["date"].dt.year == 2021),
    ]
    rows = []
    for sl_name, m_sl in slices:
        m_arr = np.asarray(m_sl, dtype=bool)
        for m_name, _ in specs:
            ev = cal_te[m_name]
            if m_name == "Daily_Base":
                nw = {"mean": 0.0, "ci_low": np.nan, "ci_high": np.nan, "t_stat": np.nan, "p_val": np.nan}
            else:
                d_diff = (
                    pd.Series((ev["pis_pool"][m_arr] - base_ev["pis_pool"][m_arr]).to_numpy(), index=ev.loc[m_arr, "date"])
                    .groupby(level=0)
                    .mean()
                    .to_numpy()
                )
                nw = nw_hac_mean(d_diff, max_lag=5)
            rows.append(
                {
                    "slice": sl_name,
                    "model": m_name,
                    "n_train": len(tr),
                    "n_test": int(np.sum(m_arr)),
                    "n_days": int(ev.loc[m_arr, "date"].nunique()),
                    "n_tickers": int(ev.loc[m_arr, "ticker"].nunique()),
                    "pooled_path_cov": float(ev["cov_pool"][m_arr].mean()),
                    "em_path_cov": float(ev["cov_em"][m_arr].mean()),
                    "pooled_path_is": float(ev["pis_pool"][m_arr].mean()),
                    "em_path_is": float(ev["pis_em"][m_arr].mean()),
                    "daily_diff_vs_base": nw["mean"],
                    "ci_low": nw["ci_low"],
                    "ci_high": nw["ci_high"],
                    "dm_stat": nw["t_stat"],
                    "p_value": nw["p_val"],
                }
            )
    return pd.DataFrame(rows)


def run_exp_4(con: duckdb.DuckDBPyConnection) -> dict[str, object]:
    """执行实验 4 全部稳健性与安慰剂审计并落库导出 CSV

    Args:
        con: 可写 DuckDB 连接 (results.duckdb)

    Returns:
        dict[str, object]: 安慰剂最高胜率, 截止日复验及 2018-2021 历史验证摘要

    Raises:
        RuntimeError: 源表读取或计算异常

    Example:
        >>> # run_exp_4(con)
        >>> True
        True
    """
    complete_df = con.execute("SELECT * FROM complete_panel ORDER BY date, ticker").df()
    complete_df["date"] = pd.to_datetime(complete_df["date"])
    complete_df["label_end_date"] = pd.to_datetime(complete_df["label_end_date"])

    oof_h5 = con.execute("SELECT * FROM exp1_oof_h5 ORDER BY model, date, ticker").df()
    oof_h5["date"] = pd.to_datetime(oof_h5["date"])
    oof_h5["label_end"] = pd.to_datetime(oof_h5["label_end"])

    placebo_sum, placebo_draws = _run_placebos(complete_df, oof_h5)
    save_table(con, "exp4_placebo_summary", placebo_sum)
    save_table(con, "exp4_placebo_draws", placebo_draws)

    cutoff_df, frozen_df = _run_cutoff_and_frozen_audit(complete_df, oof_h5)
    save_table(con, "exp4_cutoff_audit", cutoff_df)
    save_table(con, "exp4_frozen_audit", frozen_df)

    hist_df = _run_historical_2014_2021()
    save_table(con, "exp4_historical_2014_2021", hist_df)

    hist_all = hist_df[
        (hist_df["slice"] == "All_2018_2021") & (hist_df["model"] == "Daily_FullFiling")
    ].iloc[0]
    return {
        "placebo_max_beats": int(placebo_sum["n_beats_real"].max()),
        "placebo_total_rows": len(placebo_draws),
        "cutoff_n": int(cutoff_df["n"].iloc[0]),
        "hist_n_test": int(hist_all["n_test"]),
        "hist_full_filing_diff": float(hist_all["daily_diff_vs_base"]),
        "hist_full_filing_dm": float(hist_all["dm_stat"]),
    }
