"""实验 5: 非重叠五日目标波动率组合与持有期内止损/保证金追缴叠加风险回测"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from .data import save_table


def _phase_portfolio_metrics(
    period_rets: list[np.ndarray],
    turnovers: list[np.ndarray],
    cost_bps: float,
) -> dict[str, float]:
    """跨 5 个非重叠调仓相位汇总年化收益, 波动, 夏普, Sortino, 最大回撤与周 ES"""
    ann_rets, ann_vols, sharpes, sortinos, mdds, es5s, turns = [], [], [], [], [], [], []
    cost_dec = cost_bps * 1e-4

    for gross, turn in zip(period_rets, turnovers):
        net = gross - cost_dec * turn
        # 5 交易日调仓, 一年约 252/5 = 50.4 期
        periods_per_yr = 252.0 / 5.0
        mean_p = float(np.mean(net))
        sd_p = float(np.std(net, ddof=1))
        ann_r = float(np.expm1(np.mean(np.log1p(np.maximum(net, -0.99))) * periods_per_yr))
        ann_v = sd_p * np.sqrt(periods_per_yr)
        sharpe = (mean_p / max(sd_p, 1e-12)) * np.sqrt(periods_per_yr)
        down_sd = float(np.sqrt(np.mean(np.minimum(net, 0.0) ** 2)))
        sortino = (mean_p / max(down_sd, 1e-12)) * np.sqrt(periods_per_yr)

        nav = np.cumprod(1.0 + net)
        peak = np.maximum.accumulate(np.insert(nav, 0, 1.0))[1:]
        mdd = float(np.min(nav / peak - 1.0))
        q05 = float(np.quantile(net, 0.05))
        es5 = float(np.mean(net[net <= q05]))

        ann_rets.append(ann_r)
        ann_vols.append(ann_v)
        sharpes.append(sharpe)
        sortinos.append(sortino)
        mdds.append(mdd)
        es5s.append(es5)
        turns.append(float(np.mean(turn)))

    return {
        "net_ann_ret": float(np.mean(ann_rets)),
        "realized_ann_vol": float(np.mean(ann_vols)),
        "vol_track_err_10": float(abs(np.mean(ann_vols) - 0.10)),
        "net_sharpe": float(np.mean(sharpes)),
        "net_sortino": float(np.mean(sortinos)),
        "max_drawdown": float(np.mean(mdds)),
        "weekly_es_05": float(np.mean(es5s)),
        "turnover_5d": float(np.mean(turns)),
        "n_periods_per_phase": len(period_rets[0]),
    }


def _simulate_vol_portfolios(df: pd.DataFrame, rho=0.30) -> pd.DataFrame:
    """按 5 个非重叠相位模拟 EW, InvWidth, InvDown 与 10% VolTarget 组合"""
    # 为每只股票在非重叠调仓日上计算目标权重并跟踪漂移权重算换手
    width_specs = [
        ("EqualWeight", "ew", None, None),
        ("B3_Daily_Pooled", "inv_w", "b3_lo", "b3_hi"),
        ("B5_Base_Pooled", "inv_w", "b5_lo", "b5_hi"),
        ("M3_Base_Pooled", "inv_w", "m3b_lo", "m3b_hi"),
        ("M3_Filing_Pooled", "inv_w", "m3f_lo", "m3f_hi"),
        ("B5_Base_Pooled", "inv_down", "b5_lo", "b5_hi"),
        ("M3_Filing_Pooled", "inv_down", "m3f_lo", "m3f_hi"),
        ("B1_EWMA_t_Pooled", "vt10", "b1_lo", "b1_hi"),
        ("B3_Daily_Pooled", "vt10", "b3_lo", "b3_hi"),
        ("B5_Base_Pooled", "vt10", "b5_lo", "b5_hi"),
        ("M3_Base_Pooled", "vt10", "m3b_lo", "m3b_hi"),
        ("M3_Filing_Pooled", "vt10", "m3f_lo", "m3f_hi"),
        ("M3_Filing_EM", "vt10", "m3fem_lo", "m3fem_hi"),
    ]

    z95 = 1.6448536269514722
    target_5d_vol = 0.10 / np.sqrt(252.0 / 5.0)
    uniq_days = np.sort(df["date"].unique())

    # 预分组加速 5 相位回测
    by_day = {d: g for d, g in df.groupby("date", sort=True)}

    rows = []
    for model_lbl, strat, lo_c, hi_c in width_specs:
        if strat != "vt10" and not (np.isscalar(rho) and rho == .30):
            continue
        phase_rets = []
        phase_turns = []
        for p in range(5):
            reb_days = uniq_days[p::5]
            prev_drifted: dict[str, float] = {}
            g_list = []
            t_list = []
            for idx_d, d in enumerate(reb_days):
                sub = by_day[d]
                tickers = sub["ticker"].to_numpy()
                ret_s = sub["settled_ret_5d"].to_numpy(dtype=np.float64)

                if strat == "ew":
                    w = np.full(len(sub), 1.0 / len(sub), dtype=np.float64)
                elif strat == "inv_w":
                    width = np.maximum(sub[hi_c].to_numpy() - sub[lo_c].to_numpy(), 1e-4)
                    raw_w = 1.0 / width
                    w = raw_w / np.sum(raw_w)
                elif strat == "inv_down":
                    med = sub[lo_c.replace("_lo", "_med")].to_numpy() if lo_c != "m3fem_lo" else sub["m3f_med"].to_numpy()
                    down = np.maximum(med - sub[lo_c].to_numpy(), 1e-4)
                    raw_w = 1.0 / down
                    w = raw_w / np.sum(raw_w)
                else:
                    # 10% 年化目标波动率组合: 先按逆区间宽度截面分配, 再按区间隐含 5 日波动率缩放到 10% 目标
                    width = np.maximum(sub[hi_c].to_numpy() - sub[lo_c].to_numpy(), 1e-4)
                    inv_w = 1.0 / width
                    w_base = inv_w / np.sum(inv_w)
                    sig_5d_stock = width / (2.0 * z95)
                    corr = float(rho if np.isscalar(rho) else rho.loc[d])
                    exposure = w_base * sig_5d_stock
                    port_sig_5d = np.sqrt((1-corr)*np.sum(exposure**2)+corr*exposure.sum()**2)
                    lev = float(np.clip(target_5d_vol / max(port_sig_5d, 1e-4), 0.2, 2.0))
                    w = w_base * lev

                port_ret = float(np.sum(w * ret_s))
                if idx_d == 0:
                    turn = 0.0  # 首期建仓成本单独说明
                else:
                    all_tk = set(prev_drifted.keys()) | set(tickers)
                    w_map = dict(zip(tickers, w))
                    # 双向绝对换手之和, 乘单边 cost_bps 即双边买入与卖出各自承担单边成本
                    turn = sum(abs(w_map.get(tk, 0.0) - prev_drifted.get(tk, 0.0)) for tk in all_tk)

                # 更新期末漂移权重
                post_val = w * (1.0 + ret_s)
                tot_val = 1.0 + port_ret
                prev_drifted = {
                    tk: float(pv / max(tot_val, 1e-6)) for tk, pv in zip(tickers, post_val)
                }
                g_list.append(port_ret)
                t_list.append(turn)

            phase_rets.append(np.array(g_list))
            phase_turns.append(np.array(t_list))

        for cost_bps in (0.0, 10.0, 20.0):
            met = _phase_portfolio_metrics(phase_rets, phase_turns, cost_bps)
            rows.append(
                {
                    "model": model_lbl,
                    "strategy": strat,
                    "cost_bps_oneway": cost_bps,
                    **met,
                }
            )
    return pd.DataFrame(rows)


def _simulate_stop_overlay(
    df: pd.DataFrame,
    fp_df: pd.DataFrame,
) -> pd.DataFrame:
    """利用 5 分钟精确首次下触结果评估止损/保证金追缴叠加的假止损成本与尾部保护"""
    specs = [
        ("B5_Base | Terminal_NormCQR", "b5_base_term", "b5_base_term_lower"),
        ("B5_Base | ABM_Reflection", "b5_base_abm", "b5_base_abm_lower"),
        ("B5_Base | Pooled_PS_Sym", "b5_base_ps", "b5_base_ps_lower"),
        ("M3_Filing | Pooled_PS_Sym", "m3_filing_ps", "m3_filing_ps_lower"),
        ("M3_Filing | EM_PS_Sym", "m3_filing_em_ps", "m3_filing_em_ps_lower"),
        ("M3_Filing | EM_PS_Asym", "m3_filing_em_asym", "m3_filing_em_asym_lower"),
    ]

    reg = df["filing_regime"].to_numpy()
    y_ex = df["actual"].to_numpy(dtype=np.float64)
    due_mask = reg == 2
    rows = []

    for label, fp_pref, lo_col in specs:
        lo_step = fp_df[f"{fp_pref}_lo_step"].to_numpy(dtype=np.float64)
        hi_step = fp_df[f"{fp_pref}_hi_step"].to_numpy(dtype=np.float64)
        lo_rx = fp_df[f"{fp_pref}_lo_rx"].to_numpy(dtype=np.float64)
        stopped = np.isfinite(lo_step) & (
            ~np.isfinite(hi_step) | (lo_step <= hi_step)
        )
        any_lo = np.isfinite(lo_step)
        lo_bound = df[lo_col].to_numpy(dtype=np.float64)
        # 假止损: 盘中下破止损线, 但第 5 日收盘超额收益重新回到下界之上
        whipsaw_stop = any_lo & (y_ex >= lo_bound)
        stopped_rx = np.where(
            any_lo,
            lo_rx - 0.0010,
            y_ex,
        )
        forgone_bps = (y_ex[whipsaw_stop] - stopped_rx[whipsaw_stop]) * 10000.0
        net_diff_bps = (stopped_rx - y_ex) * 10000.0
        mean_net_bps = float(np.mean(net_diff_bps))

        due_rate = float(np.mean(any_lo[due_mask]))
        quiet_rate = float(np.mean(any_lo[reg == 1]))
        q05_no = float(np.quantile(y_ex, 0.05))
        q05_st = float(np.quantile(stopped_rx, 0.05))
        cvar05_no = float(np.mean(y_ex[y_ex <= q05_no]))
        cvar05_st = float(np.mean(stopped_rx[stopped_rx <= q05_st]))

        q05_due_no = float(np.quantile(y_ex[due_mask], 0.05))
        q05_due_st = float(np.quantile(stopped_rx[due_mask], 0.05))
        cvar05_due_no = float(np.mean(y_ex[due_mask][y_ex[due_mask] <= q05_due_no]))
        cvar05_due_st = float(np.mean(stopped_rx[due_mask][stopped_rx[due_mask] <= q05_due_st]))

        rows.append(
            {
                "spec": label,
                "n": len(df),
                "stop_out_rate": float(np.mean(any_lo)),
                "stop_out_quiet": quiet_rate,
                "stop_out_due": due_rate,
                "due_to_quiet_ratio": due_rate / max(quiet_rate, 1e-8),
                "whipsaw_cond_rate": float(np.sum(whipsaw_stop) / max(int(np.sum(any_lo)), 1)),
                "whipsaw_uncond_rate": float(np.mean(whipsaw_stop)),
                "mean_whipsaw_forgone_bps": float(np.mean(forgone_bps)) if np.any(whipsaw_stop) else 0.0,
                "mean_net_stop_effect_bps": mean_net_bps,
                "ann_stop_drag_pct": mean_net_bps * (252.0 / 5.0) / 100.0,
                "trade_cvar05_unhedged": cvar05_no,
                "trade_cvar05_stopped": cvar05_st,
                "cvar05_improvement_bps": (cvar05_st - cvar05_no) * 10000.0,
                "due_cvar05_improvement_bps": (cvar05_due_st - cvar05_due_no) * 10000.0,
                "first_lo_only_rate": float(np.mean(stopped)),
            }
        )
    return pd.DataFrame(rows)


def run_exp_5(con: duckdb.DuckDBPyConnection) -> dict[str, object]:
    """执行实验 5 经济价值回测并导出表格至 DuckDB 与 CSV

    Args:
        con: 可写 DuckDB 连接 (results.duckdb)

    Returns:
        dict[str, object]: 目标波动率追踪误差与止损假突破降低幅度摘要

    Raises:
        RuntimeError: 缺少前置实验表或回测异常

    Example:
        >>> # run_exp_5(con)
        >>> True
        True
    """
    panel_df = con.execute(
        """
        SELECT ticker, date, settled_ret_5d
        FROM complete_panel
        WHERE date >= DATE '2023-07-01'
        ORDER BY date, ticker
        """
    ).df()
    panel_df["date"] = pd.to_datetime(panel_df["date"])

    key_df = con.execute("SELECT * FROM exp2_key_intervals ORDER BY date, ticker").df()
    key_df["date"] = pd.to_datetime(key_df["date"])
    fp_df = con.execute("SELECT * FROM exp3_first_passage ORDER BY date, ticker").df()
    fp_df["date"] = pd.to_datetime(fp_df["date"])

    # 补充 B1_EWMA_t, B3_Daily 与 M3_Filing 终端校准宽度用于经济价值对照
    oof_extra = con.execute(
        """
        SELECT model, ticker, date, label_end, filing_regime, actual, raw_lower, raw_median, raw_upper
        FROM exp1_oof_h5
        WHERE model IN ('B1_EWMA_t', 'B3_Daily', 'M3_Filing')
        ORDER BY model, date, ticker
        """
    ).df()
    oof_extra["date"] = pd.to_datetime(oof_extra["date"])
    oof_extra["label_end"] = pd.to_datetime(oof_extra["label_end"])

    from .conformal_ext import calibrate_terminal_all

    eval_ts = pd.Timestamp("2023-07-01")
    b1_cal, _ = calibrate_terminal_all(oof_extra[oof_extra["model"] == "B1_EWMA_t"])
    b3_cal, _ = calibrate_terminal_all(oof_extra[oof_extra["model"] == "B3_Daily"])
    m3f_cal, _ = calibrate_terminal_all(oof_extra[oof_extra["model"] == "M3_Filing"])
    b1_ev = b1_cal[b1_cal["date"] >= eval_ts].reset_index(drop=True)
    b3_ev = b3_cal[b3_cal["date"] >= eval_ts].reset_index(drop=True)
    m3f_ev = m3f_cal[m3f_cal["date"] >= eval_ts].reset_index(drop=True)

    df = key_df.merge(panel_df, on=["ticker", "date"], how="inner")
    assert len(df) == len(key_df) == len(fp_df) == 378509
    for other in (fp_df,b1_ev,b3_ev,m3f_ev):
        assert np.array_equal(df[["date","ticker"]].values,other[["date","ticker"]].values)
    assert np.array_equal(df["ticker"].to_numpy(), m3f_ev["ticker"].to_numpy())

    df["b1_lo"], df["b1_hi"], df["b1_med"] = b1_ev["pool_lower"].to_numpy(), b1_ev["pool_upper"].to_numpy(), b1_ev["median"].to_numpy()
    df["b3_lo"], df["b3_hi"], df["b3_med"] = b3_ev["pool_lower"].to_numpy(), b3_ev["pool_upper"].to_numpy(), b3_ev["median"].to_numpy()
    df["b5_lo"], df["b5_hi"], df["b5_med"] = df["b5_base_term_lower"].to_numpy(), df["b5_base_term_upper"].to_numpy(), df["b5_base_term_median"].to_numpy()
    df["m3b_lo"], df["m3b_hi"], df["m3b_med"] = df["m3_base_term_lower"].to_numpy(), df["m3_base_term_upper"].to_numpy(), df["m3_base_term_median"].to_numpy()
    df["m3f_lo"], df["m3f_hi"], df["m3f_med"] = df["m3_filing_term_lower"].to_numpy(), df["m3_filing_term_upper"].to_numpy(), df["m3_filing_term_median"].to_numpy()
    df["m3fem_lo"], df["m3fem_hi"] = m3f_ev["em_lower"].to_numpy(), m3f_ev["em_upper"].to_numpy()

    vt_df = _simulate_vol_portfolios(df)
    save_table(con, "exp5_vol_target_backtest", vt_df)

    # 仅使用预测日前 63 个交易日的个股日收益，剔除窗口内缺日的股票。
    from .horizons import raw_panel
    raw=raw_panel()
    daily=raw.pivot(index="date",columns="ticker",values="r_daily").sort_index()
    rolling={}
    for day,sub in df.groupby("date"):
        pos=daily.index.get_loc(day)
        hist=daily.iloc[pos-63:pos][sub.ticker].dropna(axis=1)
        z=((hist-hist.mean())/hist.std()).dropna(axis=1)
        n=z.shape[1]
        assert n>1 and len(z)==63
        rolling[day]=np.clip((z.sum(axis=1).var()-n)/(n*(n-1)),0,1)
    series=pd.Series(rolling)
    sensitivity=[vt_df[vt_df.strategy=="vt10"].assign(rho="0.30")]
    for label,rho in [("0.15",.15),("0.45",.45),("rolling63",series)]:
        sensitivity.append(_simulate_vol_portfolios(df,rho).assign(rho=label))
    save_table(con,"exp5_rho",pd.concat(sensitivity,ignore_index=True))
    save_table(con,"exp5_daily_rho",series.rename_axis("date").reset_index(name="rho"))
    overlay_df = _simulate_stop_overlay(df, fp_df)
    save_table(con, "exp5_path_risk_overlay", overlay_df)

    ew10 = vt_df[(vt_df["model"] == "EqualWeight") & (vt_df["cost_bps_oneway"] == 10.0)].iloc[0]
    m3_vt = vt_df[(vt_df["model"] == "M3_Filing_Pooled") & (vt_df["strategy"] == "vt10") & (vt_df["cost_bps_oneway"] == 10.0)].iloc[0]
    ov_b5 = overlay_df[overlay_df["spec"] == "B5_Base | Terminal_NormCQR"].iloc[0]
    ov_m3f = overlay_df[overlay_df["spec"] == "M3_Filing | EM_PS_Sym"].iloc[0]

    return {
        "ew_10bps_sharpe": float(ew10["net_sharpe"]),
        "m3f_vt10_vol": float(m3_vt["realized_ann_vol"]),
        "m3f_vt10_sharpe": float(m3_vt["net_sharpe"]),
        "stop_whipsaw_b5_term": float(ov_b5["whipsaw_cond_rate"]),
        "stop_whipsaw_m3f_em_ps": float(ov_m3f["whipsaw_cond_rate"]),
    }
