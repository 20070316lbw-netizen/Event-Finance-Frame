"""0001 数据底座构建, PIT 成分校准, 多期限与可结算标签生成及防泄漏审计"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from event_finance_frame.db import get_duckdb
from event_finance_frame.db.results import save_table as write_table
from event_finance_frame.factors.filing import FILING_FEATURES, FilingFactor
from event_finance_frame.labels.horizon import HorizonLabel

from . import (
    EVAL_START,
    F_FULL,
    FILING_CUTOFF,
    LAB_DB,
    MINUTE_DB,
    PAPER_0001_DB,
    REGIME_NAMES,
    RESULTS_DB,
    TABLES_DIR,
    WARMUP_START,
)

save_table = partial(write_table, csv_dir=TABLES_DIR)


def _compute_regime_descriptives(
    complete_df: pd.DataFrame,
    tables_dir: Path,
) -> pd.DataFrame:
    """计算评估期各财报周期状态的风险特征及训练期无条件区间覆盖对照"""
    train_df = complete_df[complete_df["label_end_date"] < pd.Timestamp(EVAL_START)]
    eval_df = complete_df[complete_df["date"] >= pd.Timestamp(EVAL_START)].copy()

    q_lo = float(np.quantile(train_df["label_5d"], 0.05))
    q_hi = float(np.quantile(train_df["label_5d"], 0.95))

    eval_df["path_range"] = eval_df["path_max_rx"] - eval_df["path_min_rx"]
    eval_df["uncond_term_cov"] = (
        (eval_df["label_5d"] >= q_lo) & (eval_df["label_5d"] <= q_hi)
    ).astype(float)
    eval_df["uncond_path_cov"] = (
        (eval_df["path_min_rx"] >= q_lo) & (eval_df["path_max_rx"] <= q_hi)
    ).astype(float)
    eval_df["regime_name"] = eval_df["filing_regime"].map(REGIME_NAMES)

    n_total = len(eval_df)
    rows = []
    for label in ["Post_Filing", "Quiet", "Event_Due", "All"]:
        sub = eval_df if label == "All" else eval_df[eval_df["regime_name"] == label]
        rows.append(
            {
                "regime": label,
                "n": len(sub),
                "share": float(len(sub) / n_total),
                "mean_y5d": float(sub["label_5d"].mean()),
                "sd_y5d": float(sub["label_5d"].std(ddof=1)),
                "mean_path_range": float(sub["path_range"].mean()),
                "median_path_range": float(sub["path_range"].median()),
                "p95_path_range": float(np.quantile(sub["path_range"], 0.95)),
                "mean_total_vol_5d": float(sub["total_vol_5d"].mean()),
                "mean_overnight_share_5d": float(sub["overnight_share_5d"].mean()),
                "mean_day_ov_var_share": float(sub["ov_var_share_day"].mean()),
                "uncond_term_cov": float(sub["uncond_term_cov"].mean()),
                "uncond_path_cov": float(sub["uncond_path_cov"].mean()),
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(tables_dir / "regime_descriptives.csv", index=False)
    return out


def build_results_db(
    *,
    results_db: Path = RESULTS_DB,
    paper_0001_db: Path = PAPER_0001_DB,
    lab_db: Path = LAB_DB,
    minute_db: Path = MINUTE_DB,
    tables_dir: Path = TABLES_DIR,
) -> dict[str, int | float | str]:
    """以只读方式挂载 0001.duckdb 与 lab.duckdb 构建完整 PIT 研究面板并审计边界

    Args:
        results_db: 输出数据库路径, 默认 papers/0001/results.duckdb
        paper_0001_db: 只读 0001 原库路径, 默认 papers/0001/0001.duckdb
        lab_db: 只读主行情库路径, 默认 data/lab.duckdb
        minute_db: 只读分钟库路径, 默认 data/minute_bars.duckdb
        tables_dir: CSV 输出目录, 默认 papers/0001/tables

    Returns:
        dict[str, int | float | str]: 样本漏斗, 一致性与时间边界审计摘要

    Raises:
        FileNotFoundError: 只读源库不存在
        AssertionError: PIT 成分数, 唯一主键或 FilingFactor 校验失败

    Example:
        >>> audit = build_results_db()  # doctest: +SKIP
        >>> int(audit["eval_complete_rows"]) == 378509  # doctest: +SKIP
        True
    """
    for p in (paper_0001_db, lab_db, minute_db):
        if not p.exists():
            raise FileNotFoundError(f"只读数据库不存在: {p}")

    tables_dir.mkdir(parents=True, exist_ok=True)

    with get_duckdb(paper_0001_db, read_only=True) as con:
        con.execute(f"ATTACH '{lab_db}' AS lab (READ_ONLY)")
        con.execute(f"ATTACH '{minute_db}' AS mb (READ_ONLY)")

        raw_dp_rows = int(
            con.execute("SELECT COUNT(*) FROM panel.daily_panel").fetchone()[0]
        )
        pit_spells_rows = int(
            con.execute(
                """
                WITH sp AS (
                    SELECT DISTINCT ticker,
                           CAST(spell_start AS DATE) AS s0,
                           CAST(spell_end AS DATE) AS s1
                    FROM mb.membership_spells
                )
                SELECT COUNT(*)
                FROM panel.daily_panel d
                JOIN sp s
                  ON d.ticker = s.ticker
                 AND CAST(d.date AS DATE) BETWEEN s.s0 AND s.s1
                """
            ).fetchone()[0]
        )

        cal_df = con.execute(
            """
            SELECT date, is_open
            FROM lab.market_calendar
            WHERE date BETWEEN DATE '2022-03-07' AND DATE '2026-12-04'
            """
        ).df()

        px_df = con.execute(
            """
            WITH tickers AS (SELECT DISTINCT ticker FROM main.point_panel_19),
            cal AS (
                SELECT CAST(date AS DATE) AS date,
                       ROW_NUMBER() OVER (ORDER BY date) AS c_idx
                FROM lab.market_calendar
                WHERE is_open
            ),
            raw_p AS (
                SELECT CAST(p.date AS DATE) AS date,
                       c.c_idx,
                       p.ticker,
                       p.adj_close,
                       LAG(p.adj_close) OVER (PARTITION BY p.ticker ORDER BY c.c_idx) AS prev_adj,
                       LAG(c.c_idx) OVER (PARTITION BY p.ticker ORDER BY c.c_idx) AS prev_idx
                FROM lab.prices p
                JOIN tickers t USING (ticker)
                JOIN cal c ON CAST(p.date AS DATE) = c.date
                WHERE p.date BETWEEN DATE '2022-03-07' AND DATE '2026-12-04'
            )
            SELECT date,
                   ticker,
                   adj_close,
                   CASE
                       WHEN prev_idx = c_idx - 1 AND adj_close > 0 AND prev_adj > 0
                            AND ABS(LN(adj_close / prev_adj)) <= 1.2
                       THEN LN(adj_close / prev_adj)
                       ELSE NULL
                   END AS r_daily,
                   CASE
                       WHEN prev_idx = c_idx - 1 AND adj_close > 0 AND prev_adj > 0
                            AND ABS(LN(adj_close / prev_adj)) > 1.2
                       THEN TRUE
                       ELSE FALSE
                   END AS is_corp_action_anomaly
            FROM raw_p
            ORDER BY ticker, date
            """
        ).df()

        pit_df = con.execute(
            """
            SELECT d.*
            FROM panel.daily_panel d
            JOIN main.point_panel_19 p
              ON d.ticker = p.ticker AND d.date = p.date
            ORDER BY d.date, d.ticker
            """
        ).df()

        uni_df = con.execute("SELECT snapshot_date, ticker, cik FROM lab.universe").df()
        fil_df = con.execute(
            "SELECT cik, filed, form, report_date FROM lab.filing_calendar"
        ).df()

    assert len(pit_df) == pit_spells_rows == 555279, (
        f"PIT 样本数不一致: pit={len(pit_df)}, spells={pit_spells_rows}"
    )

    from .horizons import raw_panel
    dp_raw = raw_panel()
    hl_dp = HorizonLabel(dp_raw, calendar_df=cal_df)
    dp_horizons = pd.DataFrame(
        {
            "ticker": dp_raw["ticker"].to_numpy(),
            "date": pd.to_datetime(dp_raw["date"]).to_numpy(),
            "label_1d": hl_dp.future_log_return("rx_daily", 1).to_numpy(),
            "label_end_1d": pd.to_datetime(hl_dp.label_end(1)).to_numpy(),
            "label_21d": hl_dp.future_log_return("rx_daily", 21).to_numpy(),
            "label_end_21d": pd.to_datetime(hl_dp.label_end(21)).to_numpy(),
            "fut_vol_5d": hl_dp.future_realized_vol("tot_var_ex", 5).to_numpy(),
        }
    )

    hl_px = HorizonLabel(px_df, calendar_df=cal_df)
    sr_df = hl_px.settled_return("r_daily", 5)
    px_settled = pd.DataFrame(
        {
            "ticker": px_df["ticker"].to_numpy(),
            "date": pd.to_datetime(px_df["date"]).to_numpy(),
            "settled_ret_5d": sr_df["settled_ret_5d"].to_numpy(),
            "ret_tot_5d": sr_df["ret_tot_5d"].to_numpy(),
            "estimated_exit": sr_df["estimated_exit"].to_numpy(dtype=bool),
        }
    )

    for h in (1,21):
        dp_horizons.loc[dp_horizons[f"label_end_{h}d"] > pd.Timestamp(FILING_CUTOFF),
                        [f"label_{h}d",f"label_end_{h}d"]] = np.nan

    pit_df["date"] = pd.to_datetime(pit_df["date"])
    pit_df["label_end_date"] = pd.to_datetime(pit_df["label_end_date"])
    pit_df["ov_var_share_day"] = np.maximum(
        pit_df["tot_var_ex"] - pit_df["rv_ex_5m"], 0.0
    ) / np.maximum(pit_df["tot_var_ex"], 1e-10)

    pit_df = pit_df.merge(dp_horizons, on=["ticker", "date"], how="left")
    pit_df = pit_df.merge(px_settled, on=["ticker", "date"], how="left")
    pit_df = pit_df.sort_values(["date", "ticker"]).reset_index(drop=True)

    # 校验 FilingFactor 严格复现 0001.duckdb 财报特征
    ff = FilingFactor(pit_df[["ticker", "date"]], uni_df, fil_df, strict=True)
    ff.init_filing()
    cf = ff.cycle_features(vol_w=pit_df["total_vol_5d"])
    assert int(np.max(np.abs(cf["filing_regime"].to_numpy() - pit_df["filing_regime"].to_numpy()))) == 0
    for col in FILING_FEATURES:
        diff = np.nanmax(np.abs(cf[col].to_numpy() - pit_df[col].to_numpy()))
        assert diff < 1e-12, f"财报特征 {col} 校验误差过大: {diff}"

    req_cols = [*F_FULL, "label_5d", "label_end_date", "path_min_rx", "path_max_rx"]
    complete_mask = pit_df[req_cols].notna().all(axis=1) & pit_df.label_end_date.le(pd.Timestamp(FILING_CUTOFF))
    complete_df = pit_df.loc[complete_mask].copy().reset_index(drop=True)

    with get_duckdb(results_db, read_only=False) as out_con:
        save_table(out_con, "pit_panel", pit_df, csv_dir=tables_dir, save_csv=False)
        save_table(out_con, "complete_panel", complete_df, csv_dir=tables_dir, save_csv=False)

        eval_df = complete_df[complete_df["date"] >= pd.Timestamp(EVAL_START)]
        cutoff_df = eval_df[eval_df["label_end_date"] <= pd.Timestamp(FILING_CUTOFF)]
        warmup_df = complete_df[complete_df["date"] >= pd.Timestamp(WARMUP_START)]

        max_term_diff = float(
            np.max(np.abs(complete_df["terminal_cum_rx"] - complete_df["label_5d"]))
        )
        assert max_term_diff < 1e-5, f"路径终值与日频标签偏差异常: {max_term_diff}"
        assert len(eval_df) == 378509, f"主评估样本量异常: {len(eval_df)}"
        assert eval_df["settled_ret_5d"].notna().all()

        audit = {
            "raw_daily_panel_rows": raw_dp_rows,
            "non_pit_rows_dropped": raw_dp_rows - len(pit_df),
            "pit_panel_rows": len(pit_df),
            "pit_membership_spells_rows": pit_spells_rows,
            "complete_panel_rows": len(complete_df),
            "complete_min_date": str(complete_df["date"].min().date()),
            "complete_max_date": str(complete_df["date"].max().date()),
            "oof_warmup_plus_eval_rows": len(warmup_df),
            "eval_complete_rows": len(eval_df),
            "eval_trading_days": int(eval_df["date"].nunique()),
            "eval_tickers": int(eval_df["ticker"].nunique()),
            "eval_min_date": str(eval_df["date"].min().date()),
            "eval_max_date": str(eval_df["date"].max().date()),
            "eval_max_label_end_date": str(eval_df["label_end_date"].max().date()),
            "eval_estimated_exits": int(eval_df["estimated_exit"].sum()),
            "eval_cutoff_rows": len(cutoff_df),
            "eval_cutoff_days": int(cutoff_df["date"].nunique()),
            "h5_intersection_h1_rows": int(eval_df["label_1d"].notna().sum()),
            "h5_intersection_h21_rows": int(eval_df["label_21d"].notna().sum()),
            "max_terminal_label_diff": max_term_diff,
        }
        audit_df = pd.DataFrame([{"metric": k, "value": str(v)} for k, v in audit.items()])
        save_table(out_con, "data_audit", audit_df, csv_dir=tables_dir, save_csv=True)

        reg_df = _compute_regime_descriptives(complete_df, tables_dir)
        save_table(out_con, "regime_descriptives", reg_df, csv_dir=tables_dir, save_csv=False)

    return audit
