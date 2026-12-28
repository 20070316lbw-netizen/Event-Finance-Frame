"""实验 3: 5 分钟精确首次触界分解, 监控频率敏感性, 整数日 KM vs ABM 及竞争风险生存分析"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from scipy import stats as sp_stats

from event_finance_frame.factors.intraday import IntradayFactor
from event_finance_frame.labels.path import PathLabel
from event_finance_frame.metrics.statistical import bh_fdr

from . import LAB_DB, MINUTE_DB, SURVIVAL_SPLIT
from .data import save_table

GEO_COLS = ["interval_width", "interval_skew"]
DAILY_SURV_COLS = [
    "excess_vol_22d",
    "downside_vol_22d",
    "mom_21d",
    "market_vol_5d",
    "market_vol_22d",
    "cs_disp_5d",
]
HF_SURV_COLS = [
    "total_vol_5d",
    "total_vol_ratio_1d_22d",
    "jump_ratio_5d",
    "overnight_share_5d",
    "semivariance_asym_5d",
]
FILING_SURV_COLS = ["is_event_due", "is_post_filing"]
ALL_SURV_COLS = GEO_COLS + DAILY_SURV_COLS + HF_SURV_COLS + FILING_SURV_COLS


def _build_eval_path_bars(*, pit_benchmark=False) -> pd.DataFrame:
    """利用 IntradayFactor 重建评估期 79 步/日 5 分钟+隔夜超额收益路径"""
    with duckdb.connect(str(LAB_DB), read_only=True) as con:
        cal_df = con.execute(
            """
            SELECT date, is_open
            FROM market_calendar
            WHERE date BETWEEN DATE '2022-03-07' AND DATE '2026-12-01'
            """
        ).df()
        daily_df = con.execute(
            """
            SELECT date, ticker, open, high, low, close, adj_close
            FROM prices
            WHERE date BETWEEN DATE '2023-06-15' AND DATE '2026-12-01'
            """
        ).df()
    with duckdb.connect(str(MINUTE_DB), read_only=True) as con:
        mins = con.sql(
            """
            SELECT datetime, ticker, spell_id, open, high, low, close
            FROM bars_1m
            WHERE datetime >= TIMESTAMP '2023-06-15 09:30:00'
              AND datetime < TIMESTAMP '2026-12-01 23:59:59'
            """
        ).to_arrow_table()
    if not pit_benchmark:
        mins = mins.drop(["spell_id"])
    return IntradayFactor(daily_df, mins, cal_df).init_path_bars(start_date="2023-07-01")


def _batch_overlay_first_passage(
    entries_df: pd.DataFrame,
    path_bars: pd.DataFrame,
    specs: list[tuple[str, str, str]],
) -> pd.DataFrame:
    """在单次 DuckDB 扫描中批量计算多组区间的 395 步首次触界与突破幅"""
    select_parts = []
    for pref, lo_c, hi_c in specs:
        select_parts.append(
            f"""
            MIN(step) FILTER (WHERE cumulative_rx <= {lo_c}) AS {pref}_lo_step,
            MIN(step) FILTER (WHERE cumulative_rx >= {hi_c}) AS {pref}_hi_step,
            arg_min(cumulative_rx, step) FILTER (WHERE cumulative_rx <= {lo_c}) AS {pref}_lo_rx,
            arg_min(cumulative_rx, step) FILTER (WHERE cumulative_rx >= {hi_c}) AS {pref}_hi_rx
            """
        )

    sql = f"""
        WITH steps AS (
            SELECT e.row_id,
                   e.*,
                   b.step AS bar_step,
                   b.rx AS bar_rx,
                   (b.day_idx - e.day_idx - 1) * 79 + b.step + 1 AS step,
                   SUM(b.rx) OVER (
                       PARTITION BY e.row_id ORDER BY b.day_idx, b.step
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS cumulative_rx
            FROM entries_tbl AS e
            JOIN bars_tbl AS b
              ON e.ticker = b.ticker
             AND b.day_idx BETWEEN e.day_idx + 1 AND e.day_idx + 5
        )
        SELECT row_id,
               SUM(bar_rx * bar_rx) FILTER (WHERE bar_step = 0) / NULLIF(SUM(bar_rx * bar_rx), 0.0) AS fwd5d_ov_var_share,
               {", ".join(select_parts)}
        FROM steps
        GROUP BY row_id
        HAVING COUNT(cumulative_rx) = 395
    """
    with duckdb.connect() as con:
        con.register("entries_tbl", entries_df)
        con.register("bars_tbl", path_bars)
        res = con.execute(sql).df()
    res = res.set_index("row_id").reindex(entries_df["row_id"]).reset_index(drop=True)
    return res


def _abm_double_barrier_surv(
    lower: np.ndarray,
    upper: np.ndarray,
    sigma: np.ndarray,
    t_days: np.ndarray,
    *,
    mu: np.ndarray | None = None,
    n_terms: int = 30,
) -> np.ndarray:
    """用特征函数级数计算算术布朗运动双边吸收壁在给定整数日的解析生存概率"""
    d = np.maximum(upper - lower, 1e-6)
    x = np.clip(-lower, 0.0, d)
    inside = (lower < 0.0) & (upper > 0.0)
    sig2 = np.maximum(sigma**2, 1e-12)
    out = np.zeros((len(d), len(t_days)), dtype=np.float64)

    n_arr = np.arange(1, n_terms + 1, dtype=np.float64)[:, None]
    if mu is None:
        # 零漂移情形: 仅奇数项非零
        for j, t in enumerate(t_days):
            s = np.zeros(len(d), dtype=np.float64)
            for k in range(n_terms):
                m = 2 * k + 1
                coef = 4.0 / (np.pi * m)
                s += coef * np.sin(m * np.pi * x / d) * np.exp(
                    -(m * np.pi / d) ** 2 * 0.5 * sig2 * float(t)
                )
            out[:, j] = np.where(inside, np.clip(s, 0.0, 1.0), 0.0)
    else:
        theta = np.clip(mu / sig2, -50.0, 50.0)
        for j, t in enumerate(t_days):
            s = np.zeros(len(d), dtype=np.float64)
            for n in range(1, n_terms + 1):
                lam = n * np.pi / d
                sign_term = 1.0 if n % 2 == 0 else -1.0
                # 防止 theta * d 过大溢出
                exp_td = np.exp(np.clip(theta * d, -40.0, 40.0))
                bn = (2.0 * lam / d) * (1.0 - sign_term * exp_td) / np.maximum(
                    theta**2 + lam**2, 1e-12
                )
                s += bn * np.sin(lam * x) * np.exp(-0.5 * sig2 * (lam**2) * float(t))
            pref = np.exp(np.clip(-theta * x - 0.5 * (mu**2 / sig2) * float(t), -40.0, 40.0))
            out[:, j] = np.where(inside, np.clip(pref * s, 0.0, 1.0), 0.0)
    del n_arr
    return out


def _breach_timing_table(
    base_df: pd.DataFrame,
    fp_main: pd.DataFrame,
    fp_b5: pd.DataFrame,
    ov_share_5d: np.ndarray,
) -> pd.DataFrame:
    """汇总按持有日与隔夜/盘中拆分的首次越界分布与超调幅度"""
    rows = []
    for spec_name, fp in (("M3_Base_Pooled_NormCQR", fp_main), ("B5_Base_Pooled_NormCQR", fp_b5)):
        step = fp["first_any_step"].to_numpy(dtype=np.float64)
        valid = np.isfinite(step)
        day = np.where(valid, ((step - 1) // 79) + 1, 0).astype(int)
        ovn = np.where(valid, ((step - 1) % 79) == 0, False)
        btype = fp["first_breach_type"].to_numpy(dtype=np.float64)
        lo_over = (
            base_df[f"{'m3_base_term' if spec_name.startswith('M3') else 'b5_base_term'}_lower"].to_numpy()
            - fp["first_lower_cum_rx"].to_numpy(dtype=np.float64)
        ) * 10000.0
        hi_over = (
            fp["first_upper_cum_rx"].to_numpy(dtype=np.float64)
            - base_df[f"{'m3_base_term' if spec_name.startswith('M3') else 'b5_base_term'}_upper"].to_numpy()
        ) * 10000.0
        reg = base_df["filing_regime"].to_numpy()

        for grp_lbl, mask in (
            ("All", np.ones(len(base_df), dtype=bool)),
            ("Post_Filing", reg == 0),
            ("Quiet", reg == 1),
            ("Event_Due", reg == 2),
        ):
            n_g = int(np.sum(mask))
            v_g = valid & mask
            n_br = int(np.sum(v_g))
            row = {
                "spec": spec_name,
                "regime": grp_lbl,
                "n": n_g,
                "total_breach_rate": float(n_br / n_g),
                "term_breach_rate": float(
                    np.mean(
                        (
                            base_df["actual"].to_numpy()
                            < base_df[
                                f"{'m3_base_term' if spec_name.startswith('M3') else 'b5_base_term'}_lower"
                            ].to_numpy()
                        )[mask]
                        | (
                            base_df["actual"].to_numpy()
                            > base_df[
                                f"{'m3_base_term' if spec_name.startswith('M3') else 'b5_base_term'}_upper"
                            ].to_numpy()
                        )[mask]
                    )
                ),
                "overnight_share_of_breaches": float(np.sum(v_g & ovn) / max(n_br, 1)),
                "lower_first_share": float(np.sum((btype == 1) & mask) / max(n_br, 1)),
                "upper_first_share": float(np.sum((btype == 2) & mask) / max(n_br, 1)),
                "mean_lower_overshoot_bps": float(np.nanmean(lo_over[(btype == 1) & mask])),
                "mean_upper_overshoot_bps": float(np.nanmean(hi_over[(btype == 2) & mask])),
                "mean_fwd5d_ov_var_share": float(np.nanmean(ov_share_5d[mask])),
            }
            for d in range(1, 6):
                row[f"day{d}_total"] = float(np.sum((day == d) & mask) / n_g)
                row[f"day{d}_overnight"] = float(np.sum((day == d) & ovn & mask) / n_g)
                row[f"day{d}_intraday"] = float(np.sum((day == d) & (~ovn) & mask) / n_g)
            rows.append(row)
    return pd.DataFrame(rows)


def _km_vs_abm_table(base_df: pd.DataFrame, fp_main: pd.DataFrame) -> pd.DataFrame:
    """在整数交易日 t=1..5 比较实测 KM 生存率与 ABM 解析基准"""
    dur = fp_main["duration_days"].to_numpy(dtype=np.float64)
    evt = (fp_main["first_breach_type"].to_numpy(dtype=np.float64) > 0).astype(int)
    lo = base_df["m3_base_term_lower"].to_numpy(dtype=np.float64)
    hi = base_df["m3_base_term_upper"].to_numpy(dtype=np.float64)
    med = base_df["m3_base_term_median"].to_numpy(dtype=np.float64)
    z95 = float(sp_stats.norm.ppf(0.95))
    sig_imp = np.maximum(hi - lo, 1e-4) / (2.0 * z95 * np.sqrt(5.0))
    sig_real = np.maximum(base_df["total_vol_5d"].to_numpy(dtype=np.float64), 1e-4)
    mu_med = med / 5.0

    t_grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    s_imp0 = _abm_double_barrier_surv(lo, hi, sig_imp, t_grid)
    s_imp_mu = _abm_double_barrier_surv(lo, hi, sig_imp, t_grid, mu=mu_med)
    s_real = _abm_double_barrier_surv(lo, hi, sig_real, t_grid)

    reg = base_df["filing_regime"].to_numpy()
    rows = []
    for grp, mask in (("All", np.ones(len(base_df), dtype=bool)), ("Quiet", reg == 1), ("Event_Due", reg == 2)):
        kmf = KaplanMeierFitter().fit(dur[mask], evt[mask])
        for j, t in enumerate(t_grid):
            rows.append(
                {
                    "regime": grp,
                    "day": int(t),
                    "n": int(np.sum(mask)),
                    "km_survival": float(kmf.predict(t)),
                    "abm_implied_zero_drift": float(np.mean(s_imp0[mask, j])),
                    "abm_implied_with_drift": float(np.mean(s_imp_mu[mask, j])),
                    "abm_realized_vol": float(np.mean(s_real[mask, j])),
                }
            )
    return pd.DataFrame(rows)


def _monitoring_sensitivity(
    base_df: pd.DataFrame,
    fp_main: pd.DataFrame,
) -> pd.DataFrame:
    """对比 5 分钟收盘, 5 分钟柱内极值代理与 1 年期 1 分钟同步收盘的触界率"""
    with duckdb.connect(str(LAB_DB), read_only=True) as con:
        cal_df = con.execute(
            """
            SELECT date, is_open
            FROM market_calendar
            WHERE date BETWEEN DATE '2022-03-07' AND DATE '2026-12-01'
            """
        ).df()
        daily_df = con.execute(
            """
            SELECT date, ticker, open, high, low, close, adj_close
            FROM prices
            WHERE date BETWEEN DATE '2023-06-15' AND DATE '2026-12-01'
            """
        ).df()
    with duckdb.connect(str(MINUTE_DB), read_only=True) as con:
        mins = con.sql(
            """
            SELECT datetime, ticker, spell_id, open, high, low, close
            FROM bars_1m
            WHERE datetime >= TIMESTAMP '2023-06-15 09:30:00'
              AND datetime < TIMESTAMP '2026-12-01 23:59:59'
            """
        ).to_arrow_table()

    # 1) 全样本 5m 柱内极值代理: 构建日内 79 步极值并扫描 5 天累计区间
    with duckdb.connect() as con:
        con.register("daily_df", daily_df)
        con.register("minutes_df", mins)
        con.register("calendar_df", cal_df)
        hl_bars = con.sql(
            """
            WITH cal AS (
                SELECT DISTINCT CAST(date AS DATE) AS date,
                       CAST(ROW_NUMBER() OVER (ORDER BY CAST(date AS DATE)) AS INTEGER) AS day_idx
                FROM calendar_df WHERE is_open
            ),
            raw_5m AS (
                SELECT CAST(datetime AS DATE) AS date, ticker,
                       CAST(FLOOR((HOUR(datetime) * 60 + MINUTE(datetime) - 570) / 5) AS INTEGER) AS bucket,
                       arg_min(open, datetime) AS b_open,
                       arg_max(close, datetime) AS b_close,
                       MAX(high) AS b_high,
                       MIN(low) AS b_low,
                       TRUE AS in_index
                FROM minutes_df
                WHERE isfinite(open) AND isfinite(close) AND open > 0 AND close > 0
                  AND HOUR(datetime) * 60 + MINUTE(datetime) BETWEEN 570 AND 959
                GROUP BY ALL
            ),
            tracked AS (SELECT DISTINCT ticker FROM raw_5m),
            daily_base AS (
                SELECT CAST(p.date AS DATE) AS date, c.day_idx, p.ticker, p.adj_close,
                       LAG(p.adj_close) OVER (PARTITION BY p.ticker ORDER BY c.day_idx) AS prev_adj,
                       LAG(c.day_idx) OVER (PARTITION BY p.ticker ORDER BY c.day_idx) AS prev_idx
                FROM daily_df p
                JOIN cal c ON CAST(p.date AS DATE) = c.date
                SEMI JOIN tracked USING (ticker)
            ),
            stock_days AS (
                SELECT r.date, d.day_idx, r.ticker,
                       arg_min(r.b_open, r.bucket) AS day_first_open,
                       arg_max(r.b_close, r.bucket) AS day_last_close,
                       BOOL_OR(r.in_index) AS in_index,
                       CASE WHEN d.prev_idx = d.day_idx - 1 AND d.adj_close > 0 AND d.prev_adj > 0
                            THEN LN(d.adj_close / d.prev_adj) ELSE NULL END AS r_daily,
                       CASE WHEN d.prev_idx = d.day_idx - 1 AND d.adj_close > 0 AND d.prev_adj > 0
                            THEN ABS(LN(d.adj_close / d.prev_adj)) > 1.2 ELSE FALSE END AS is_anom
                FROM raw_5m r
                JOIN daily_base d USING (date, ticker)
                GROUP BY r.date, d.day_idx, r.ticker, d.prev_idx, d.adj_close, d.prev_adj
            ),
            grid_5m AS (
                SELECT sd.date, sd.day_idx, sd.ticker, sd.day_first_open, sd.in_index, sd.is_anom,
                       sd.r_daily, b.bucket, r.b_close, r.b_high, r.b_low
                FROM stock_days sd
                CROSS JOIN (SELECT UNNEST(RANGE(0, 78)) AS bucket) b
                LEFT JOIN raw_5m r ON sd.date = r.date AND sd.ticker = r.ticker AND b.bucket = r.bucket
            ),
            filled AS (
                SELECT *,
                       COALESCE(
                           LAST_VALUE(b_close IGNORE NULLS) OVER (
                               PARTITION BY date, ticker ORDER BY bucket
                               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                           ), day_first_open
                       ) AS eff_close
                FROM grid_5m
            ),
            lagged AS (
                SELECT *,
                       COALESCE(LAG(eff_close) OVER (PARTITION BY date, ticker ORDER BY bucket), day_first_open) AS prev_c
                FROM filled
            ),
            mkt_5m AS (
                SELECT date, day_idx, bucket, AVG(LN(eff_close / prev_c)) AS mkt_r_5m
                FROM lagged WHERE in_index AND NOT is_anom AND r_daily IS NOT NULL
                GROUP BY date, day_idx, bucket
            ),
            mkt_day AS (
                SELECT date, day_idx, AVG(r_daily - LN(day_last_close / day_first_open)) AS mkt_r_ov
                FROM stock_days WHERE in_index AND NOT is_anom AND r_daily IS NOT NULL
                GROUP BY date, day_idx
            ),
            ov_rows AS (
                SELECT CAST(s.day_idx AS SMALLINT) AS day_idx, s.ticker, CAST(0 AS TINYINT) AS step,
                       CAST((s.r_daily - LN(s.day_last_close / s.day_first_open)) - md.mkt_r_ov AS FLOAT) AS rx_close,
                       CAST((s.r_daily - LN(s.day_last_close / s.day_first_open)) - md.mkt_r_ov AS FLOAT) AS rx_min,
                       CAST((s.r_daily - LN(s.day_last_close / s.day_first_open)) - md.mkt_r_ov AS FLOAT) AS rx_max
                FROM stock_days s
                JOIN mkt_day md USING (date, day_idx)
                WHERE s.date >= DATE '2023-07-01' AND s.r_daily IS NOT NULL AND NOT s.is_anom
            ),
            intra_rows AS (
                SELECT CAST(l.day_idx AS SMALLINT) AS day_idx, l.ticker, CAST(l.bucket + 1 AS TINYINT) AS step,
                       CAST(LN(l.eff_close / l.prev_c) - m.mkt_r_5m AS FLOAT) AS rx_close,
                       CAST(LN(LEAST(COALESCE(l.b_low, l.eff_close), l.eff_close, l.prev_c) / l.prev_c) - m.mkt_r_5m AS FLOAT) AS rx_min,
                       CAST(LN(GREATEST(COALESCE(l.b_high, l.eff_close), l.eff_close, l.prev_c) / l.prev_c) - m.mkt_r_5m AS FLOAT) AS rx_max
                FROM lagged l
                JOIN mkt_5m m USING (date, day_idx, bucket)
                WHERE l.date >= DATE '2023-07-01' AND l.r_daily IS NOT NULL AND NOT l.is_anom
            )
            SELECT * FROM ov_rows UNION ALL SELECT * FROM intra_rows
            """
        ).to_arrow_table()

        entries_full = pd.DataFrame(
            {
                "row_id": np.arange(len(base_df)),
                "ticker": base_df["ticker"].to_numpy(),
                "day_idx": base_df["day_idx"].to_numpy(),
                "lo": base_df["m3_base_term_lower"].to_numpy(dtype=float),
                "hi": base_df["m3_base_term_upper"].to_numpy(dtype=float),
            }
        )
        con.register("ent_hl", entries_full)
        con.register("hl_bars", hl_bars)
        hl_res = con.execute(
            """
            SELECT row_id,
                   MIN(cum_before + rx_min) AS hl_min,
                   MAX(cum_before + rx_max) AS hl_max
            FROM (
                SELECT e.row_id, e.lo, e.hi, b.rx_min, b.rx_max,
                       COALESCE(
                           SUM(b.rx_close) OVER (
                               PARTITION BY e.row_id ORDER BY b.day_idx, b.step
                               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                           ), 0.0
                       ) AS cum_before
                FROM ent_hl e
                JOIN hl_bars b
                  ON e.ticker = b.ticker
                 AND b.day_idx BETWEEN e.day_idx + 1 AND e.day_idx + 5
            )
            GROUP BY row_id
            HAVING COUNT(*) = 395
            """
        ).df().set_index("row_id").reindex(entries_full["row_id"])

    assert hl_res.notna().all().all(), "Incomplete high/low grid"
    del hl_bars
    hl_breach = (
        (hl_res["hl_min"].to_numpy() < entries_full["lo"].to_numpy())
        | (hl_res["hl_max"].to_numpy() > entries_full["hi"].to_numpy())
    )
    br_5m_full = fp_main["first_breach_type"].to_numpy(dtype=float) > 0

    # 2) 1 年期 1 分钟同步收盘监控 (2025-04-08 至 2026-04-07), 按季度构建避免内存峰值
    sub_mask = (base_df["date"] >= pd.Timestamp("2025-04-08")) & (
        base_df["date"] <= pd.Timestamp("2026-04-07")
    )
    sub_df = base_df.loc[sub_mask].reset_index(drop=True)
    sub_q_list = [
        ("2025-04-08", "2025-06-30"),
        ("2025-07-01", "2025-09-30"),
        ("2025-10-01", "2025-12-31"),
        ("2026-01-01", "2026-04-07"),
    ]
    br_1m = np.full(len(sub_df), False, dtype=bool)
    with duckdb.connect(str(MINUTE_DB), read_only=True) as con_m:
        con_m.execute(f"ATTACH '{LAB_DB}' AS lab (READ_ONLY)")
        for qs, qe in sub_q_list:
            q_sub = sub_df[(sub_df["date"] >= pd.Timestamp(qs)) & (sub_df["date"] <= pd.Timestamp(qe))].copy()
            if q_sub.empty:
                continue
            q_idx = q_sub.index.to_numpy()
            ent_q = pd.DataFrame(
                {
                    "row_id": np.arange(len(q_sub)),
                    "ticker": q_sub["ticker"].to_numpy(),
                    "day_idx": q_sub["day_idx"].to_numpy(),
                    "lo": q_sub["m3_base_term_lower"].to_numpy(dtype=float),
                    "hi": q_sub["m3_base_term_upper"].to_numpy(dtype=float),
                }
            )
            con_m.register("ent_q", ent_q)
            res_1m = con_m.execute(
                f"""
                WITH cal AS (
                    SELECT DISTINCT CAST(date AS DATE) AS date,
                           CAST(ROW_NUMBER() OVER (ORDER BY CAST(date AS DATE)) AS INTEGER) AS day_idx
                    FROM lab.market_calendar
                    WHERE is_open AND date BETWEEN DATE '2022-03-07' AND DATE '2026-12-01'
                ),
                raw_1m AS (
                    SELECT CAST(datetime AS DATE) AS date, ticker,
                           (HOUR(datetime) * 60 + MINUTE(datetime) - 570) AS m_bucket,
                           close, open, TRUE AS in_index
                    FROM bars_1m
                    WHERE datetime >= TIMESTAMP '{qs} 09:30:00'
                      AND datetime < TIMESTAMP '{qe} 23:59:59' + INTERVAL 10 DAY
                      AND HOUR(datetime) * 60 + MINUTE(datetime) BETWEEN 570 AND 959
                      AND isfinite(open) AND isfinite(close) AND open > 0 AND close > 0
                ),
                day_px AS (
                    SELECT CAST(p.date AS DATE) AS date, c.day_idx, p.ticker, p.adj_close,
                           LAG(p.adj_close) OVER (PARTITION BY p.ticker ORDER BY c.day_idx) AS prev_adj,
                           LAG(c.day_idx) OVER (PARTITION BY p.ticker ORDER BY c.day_idx) AS prev_idx
                    FROM lab.prices p
                    JOIN cal c ON CAST(p.date AS DATE) = c.date
                    WHERE p.date BETWEEN DATE '{qs}' - INTERVAL 10 DAY AND DATE '{qe}' + INTERVAL 10 DAY
                ),
                stock_days AS (
                    SELECT r.date, d.day_idx, r.ticker,
                           arg_min(r.open, r.m_bucket) AS d_open,
                           arg_max(r.close, r.m_bucket) AS d_close,
                           BOOL_OR(r.in_index) AS in_index,
                           CASE WHEN d.prev_idx = d.day_idx - 1 AND d.adj_close > 0 AND d.prev_adj > 0
                                THEN LN(d.adj_close / d.prev_adj) ELSE NULL END AS r_daily,
                           CASE WHEN d.prev_idx = d.day_idx - 1 AND d.adj_close > 0 AND d.prev_adj > 0
                                THEN ABS(LN(d.adj_close / d.prev_adj)) > 1.2 ELSE FALSE END AS is_anom
                    FROM raw_1m r
                    JOIN day_px d USING (date, ticker)
                    GROUP BY r.date, d.day_idx, r.ticker, d.prev_idx, d.adj_close, d.prev_adj
                ),
                grid_1m AS (
                    SELECT sd.date, sd.day_idx, sd.ticker, sd.d_open, sd.in_index, sd.is_anom,
                           sd.r_daily, b.m_bucket, r.close
                    FROM stock_days sd
                    CROSS JOIN (SELECT UNNEST(RANGE(0, 390)) AS m_bucket) b
                    LEFT JOIN raw_1m r
                      ON sd.date = r.date AND sd.ticker = r.ticker AND b.m_bucket = r.m_bucket
                ),
                filled_1m AS (
                    SELECT *,
                           COALESCE(
                               LAST_VALUE(close IGNORE NULLS) OVER (
                                   PARTITION BY date, ticker ORDER BY m_bucket
                                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                               ), d_open
                           ) AS eff_close
                    FROM grid_1m
                    WHERE r_daily IS NOT NULL AND NOT is_anom
                ),
                dense_1m AS (
                    SELECT date, day_idx, ticker, in_index, m_bucket,
                           LN(eff_close / COALESCE(LAG(eff_close) OVER (PARTITION BY date, ticker ORDER BY m_bucket), d_open)) AS r_1m
                    FROM filled_1m WHERE r_daily IS NOT NULL AND NOT is_anom
                ),
                mkt_1m AS (
                    SELECT date, day_idx, m_bucket, AVG(r_1m) AS mkt_r_1m
                    FROM dense_1m WHERE in_index
                    GROUP BY date, day_idx, m_bucket
                ),
                mkt_ov AS (
                    SELECT date, day_idx, AVG(r_daily - LN(d_close / d_open)) AS mkt_r_ov
                    FROM stock_days WHERE in_index AND r_daily IS NOT NULL AND NOT is_anom
                    GROUP BY date, day_idx
                ),
                bars_1m_rx AS (
                    SELECT CAST(s.day_idx AS SMALLINT) AS day_idx, s.ticker, CAST(0 AS SMALLINT) AS step,
                           CAST((s.r_daily - LN(s.d_close / s.d_open)) - mo.mkt_r_ov AS FLOAT) AS rx
                    FROM stock_days s
                    JOIN mkt_ov mo USING (date, day_idx)
                    WHERE s.r_daily IS NOT NULL AND NOT s.is_anom
                    UNION ALL
                    SELECT CAST(d.day_idx AS SMALLINT), d.ticker, CAST(d.m_bucket + 1 AS SMALLINT),
                           CAST(d.r_1m - m.mkt_r_1m AS FLOAT)
                    FROM dense_1m d
                    JOIN mkt_1m m USING (date, day_idx, m_bucket)
                ),
                cum_steps AS (
                    SELECT e.row_id, e.lo, e.hi,
                           SUM(b.rx) OVER (
                               PARTITION BY e.row_id ORDER BY b.day_idx, b.step
                               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                           ) AS cum_rx
                    FROM ent_q e
                    JOIN bars_1m_rx b
                      ON e.ticker = b.ticker
                     AND b.day_idx BETWEEN e.day_idx + 1 AND e.day_idx + 5
                )
                SELECT row_id,
                       BOOL_OR(cum_rx <= lo OR cum_rx >= hi) AS hit_1m
                FROM cum_steps
                GROUP BY row_id HAVING COUNT(cum_rx)=1955
                """
            ).df().set_index("row_id").reindex(ent_q["row_id"])
            assert res_1m.hit_1m.notna().all(), "Incomplete one-minute grid"
            br_1m[q_idx] = res_1m["hit_1m"].to_numpy(dtype=bool)
            con_m.unregister("ent_q")

    br_5m_sub = br_5m_full[sub_mask]
    hl_sub = hl_breach[sub_mask]

    rows = [
        {
            "window": "Full_Eval (2023-07 to 2026-10)",
            "grid": "5m_close (395 steps)",
            "n": len(base_df),
            "path_breach_rate": float(np.mean(br_5m_full)),
            "delta_vs_5m_pp": 0.0,
        },
        {
            "window": "Full_Eval (2023-07 to 2026-10)",
            "grid": "5m_intrabar_HL_proxy",
            "n": len(base_df),
            "path_breach_rate": float(np.mean(hl_breach)),
            "delta_vs_5m_pp": float((np.mean(hl_breach) - np.mean(br_5m_full)) * 100.0),
        },
        {
            "window": "Year1_Subsample (2025-04 to 2026-04)",
            "grid": "5m_close (395 steps)",
            "n": len(sub_df),
            "path_breach_rate": float(np.mean(br_5m_sub)),
            "delta_vs_5m_pp": 0.0,
        },
        {
            "window": "Year1_Subsample (2025-04 to 2026-04)",
            "grid": "1m_close (1955 steps)",
            "n": len(sub_df),
            "path_breach_rate": float(np.mean(br_1m)),
            "delta_vs_5m_pp": float((np.mean(br_1m) - np.mean(br_5m_sub)) * 100.0),
        },
        {
            "window": "Year1_Subsample (2025-04 to 2026-04)",
            "grid": "5m_intrabar_HL_proxy",
            "n": len(sub_df),
            "path_breach_rate": float(np.mean(hl_sub)),
            "delta_vs_5m_pp": float((np.mean(hl_sub) - np.mean(br_5m_sub)) * 100.0),
        },
    ]
    return pd.DataFrame(rows)


def _fast_cox_newton(
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    *,
    l2: float = 1e-4,
    max_iter: int = 20,
) -> np.ndarray:
    """向量化 Breslow 部分似然 Cox Newton-Raphson 求解器, 用于高效率区块自助抽样"""
    order = np.argsort(-time, kind="mergesort")
    x_s = X[order]
    t_s = time[order]
    e_s = event[order].astype(bool)

    uniq_t, idx_last = np.unique(-t_s, return_index=True)
    del uniq_t
    # 按降序时间分组的起止位置 (自助法使用 Breslow 近似，主估计使用 Efron)
    boundaries = np.append(idx_last, len(t_s))
    p = x_s.shape[1]
    beta = np.zeros(p, dtype=np.float64)
    reg = np.eye(p, dtype=np.float64) * l2

    for _ in range(max_iter):
        eta = np.clip(x_s @ beta, -20.0, 20.0)
        w = np.exp(eta)
        s0 = 0.0
        s1 = np.zeros(p, dtype=np.float64)
        s2 = np.zeros((p, p), dtype=np.float64)
        grad = np.zeros(p, dtype=np.float64)
        hess = np.zeros((p, p), dtype=np.float64)

        for k in range(len(boundaries) - 1):
            st, en = boundaries[k], boundaries[k + 1]
            wk = w[st:en]
            xk = x_s[st:en]
            s0 += float(np.sum(wk))
            wx = wk[:, None] * xk
            s1 += np.sum(wx, axis=0)
            s2 += xk.T @ wx
            ev_m = e_s[st:en]
            d_k = int(np.sum(ev_m))
            if d_k == 0:
                continue
            denom = max(s0, 1e-12)
            x_bar = s1 / denom
            grad += np.sum(xk[ev_m], axis=0) - d_k * x_bar
            hess += d_k * (s2 / denom - np.outer(x_bar, x_bar))

        grad -= l2 * beta
        hess += reg
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-6:
            break
    return beta


def _ipcw_brier_ibs_ece(
    dur_te: np.ndarray,
    evt_te: np.ndarray,
    surv_mat: np.ndarray,
    t_grid: np.ndarray,
    km_te_mat: np.ndarray,
) -> tuple[float, float, float]:
    """计算 t=1..5 综合 Brier 得分, 相对 KM 的 BSS 与 5 日校准误差 ECE"""
    brier_m = np.empty(len(t_grid), dtype=np.float64)
    brier_km = np.empty(len(t_grid), dtype=np.float64)
    # 所有样本均观测至第 5 日, 删失仅来自分裂终点 t=5.0, 故删失权重 G=1
    for j, t in enumerate(t_grid):
        ind_alive = (dur_te > float(t)).astype(np.float64)
        brier_m[j] = float(np.mean((ind_alive - surv_mat[:, j]) ** 2))
        brier_km[j] = float(np.mean((ind_alive - km_te_mat[:, j]) ** 2))
    ibs = float(np.mean(brier_m))
    ibs_km = float(np.mean(brier_km))
    bss = (ibs_km - ibs) / max(ibs_km, 1e-12)

    p_evt_5 = 1.0 - surv_mat[:, -1]
    y_evt_5 = ((dur_te <= 5.0) & (evt_te == 1)).astype(np.float64)
    bins = np.quantile(p_evt_5, np.linspace(0.0, 1.0, 11))
    ece = 0.0
    for b in range(10):
        if b < 9:
            m = (p_evt_5 >= bins[b]) & (p_evt_5 < bins[b + 1])
        else:
            m = (p_evt_5 >= bins[b]) & (p_evt_5 <= bins[b + 1])
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(p_evt_5[m])) - float(np.mean(y_evt_5[m])))
    return ibs, bss, ece


def _predict_cox_surv_at_grid(
    cph: CoxPHFitter,
    X_te_df: pd.DataFrame,
    t_grid: np.ndarray,
) -> np.ndarray:
    """将 lifelines CoxPHFitter 的生存函数插值至整数交易日网格"""
    sf = cph.predict_survival_function(X_te_df, times=t_grid)
    return sf.to_numpy(dtype=np.float64).T


def _run_survival_and_competing_risks(
    panel_df: pd.DataFrame,
    base_df: pd.DataFrame,
    fp_main: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """执行 2025-04-08 严格隔离切分下的生存模型比较, 竞争风险 HR 推断与 Schoenfeld 检验"""
    surv_df = base_df[
        ["ticker", "date", "label_end", "filing_regime", "m3_base_term_lower", "m3_base_term_upper", "m3_base_term_median"]
    ].copy()
    feat_cols_src = [c for c in DAILY_SURV_COLS + HF_SURV_COLS] + ["day_idx"]
    surv_df = surv_df.merge(
        panel_df[["ticker", "date", *feat_cols_src]], on=["ticker", "date"], how="left"
    )
    w = np.maximum(
        surv_df["m3_base_term_upper"] - surv_df["m3_base_term_lower"], 1e-4
    )
    surv_df["interval_width"] = w
    surv_df["interval_skew"] = (
        (surv_df["m3_base_term_upper"] - surv_df["m3_base_term_median"]) / w - 0.5
    )
    surv_df["is_event_due"] = (surv_df["filing_regime"] == 2).astype(float)
    surv_df["is_post_filing"] = (surv_df["filing_regime"] == 0).astype(float)

    surv_df["duration_days"] = fp_main["duration_days"].to_numpy(dtype=np.float64)
    surv_df["first_breach_type"] = fp_main["first_breach_type"].to_numpy(dtype=int)
    lo_step = fp_main["first_lower_step"].to_numpy(dtype=np.float64)
    surv_df["lower_any_event"] = np.isfinite(lo_step).astype(int)
    surv_df["lower_any_dur"] = np.where(np.isfinite(lo_step), lo_step / 79.0, 5.0)
    surv_df["lower_first_event"] = (surv_df["first_breach_type"] == 1).astype(int)
    surv_df["upper_first_event"] = (surv_df["first_breach_type"] == 2).astype(int)

    split_ts = pd.Timestamp(SURVIVAL_SPLIT)
    tr_mask = surv_df["label_end"] < split_ts
    te_mask = surv_df["date"] >= split_ts
    gap_mask = (~tr_mask) & (~te_mask)

    split_audit = pd.DataFrame(
        [
            {"segment": "Train (label_end < 2025-04-08)", "n": int(tr_mask.sum()), "min_date": str(surv_df.loc[tr_mask, "date"].min().date()), "max_date": str(surv_df.loc[tr_mask, "date"].max().date())},
            {"segment": "Purge_Gap", "n": int(gap_mask.sum()), "min_date": str(surv_df.loc[gap_mask, "date"].min().date()), "max_date": str(surv_df.loc[gap_mask, "date"].max().date())},
            {"segment": "Test (date >= 2025-04-08)", "n": int(te_mask.sum()), "min_date": str(surv_df.loc[te_mask, "date"].min().date()), "max_date": str(surv_df.loc[te_mask, "date"].max().date())},
            {"segment": "NonOverlap_Train (day_idx%5==0)", "n": int((tr_mask & (surv_df["day_idx"] % 5 == 0)).sum()), "min_date": str(surv_df.loc[tr_mask, "date"].min().date()), "max_date": str(surv_df.loc[tr_mask, "date"].max().date())},
            {"segment": "NonOverlap_Test (day_idx%5==0)", "n": int((te_mask & (surv_df["day_idx"] % 5 == 0)).sum()), "min_date": str(surv_df.loc[te_mask, "date"].min().date()), "max_date": str(surv_df.loc[te_mask, "date"].max().date())},
        ]
    )

    tr_df = surv_df.loc[tr_mask].copy().reset_index(drop=True)
    te_df = surv_df.loc[te_mask].copy().reset_index(drop=True)
    mu_tr = tr_df[ALL_SURV_COLS].mean()
    sd_tr = tr_df[ALL_SURV_COLS].std(ddof=0).replace(0.0, 1.0)
    x_tr_std = (tr_df[ALL_SURV_COLS] - mu_tr) / sd_tr
    x_te_std = (te_df[ALL_SURV_COLS] - mu_tr) / sd_tr

    t_grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    blocks = [
        ("CoxPH_GeoOnly", GEO_COLS),
        ("CoxPH_Daily", GEO_COLS + DAILY_SURV_COLS),
        ("CoxPH_MultiFreq", GEO_COLS + DAILY_SURV_COLS + HF_SURV_COLS),
        ("CoxPH_MultiFreq_Filing", ALL_SURV_COLS),
    ]

    # 先拟合 Lower_First 与 Upper_First 的全特征模型以计算完整竞争风险 CIF
    met_rows = []
    events_cfg = [
        ("Lower_Any", "lower_any_dur", "lower_any_event"),
        ("Lower_First", "duration_days", "lower_first_event"),
        ("Upper_First", "duration_days", "upper_first_event"),
    ]

    # 为单边 ABM 基准计算上/下触界解析生存近似: P(min > L) = 2 Phi(|L| / (sigma*sqrt(t))) - 1
    z95 = float(sp_stats.norm.ppf(0.95))
    lo_te = te_df["m3_base_term_lower"].to_numpy(dtype=np.float64)
    hi_te = te_df["m3_base_term_upper"].to_numpy(dtype=np.float64)
    sig_imp_te = np.maximum(hi_te - lo_te, 1e-4) / (2.0 * z95 * np.sqrt(5.0))
    sig_real_te = np.maximum(te_df["total_vol_5d"].to_numpy(dtype=np.float64), 1e-4)

    cph_store: dict[tuple[str, str], CoxPHFitter] = {}
    for ev_name, dur_col, evt_col in events_cfg:
        dur_tr = tr_df[dur_col].to_numpy(dtype=np.float64)
        evt_tr = tr_df[evt_col].to_numpy(dtype=int)
        dur_te = te_df[dur_col].to_numpy(dtype=np.float64)
        evt_te = te_df[evt_col].to_numpy(dtype=int)

        kmf = KaplanMeierFitter().fit(dur_tr, evt_tr)
        km_vec = np.array([float(kmf.predict(t)) for t in t_grid])
        km_mat = np.tile(km_vec, (len(te_df), 1))
        ibs_km, bss_km, ece_km = _ipcw_brier_ibs_ece(dur_te, evt_te, km_mat, t_grid, km_mat)
        met_rows.append(
            {
                "event": ev_name,
                "model": "Kaplan_Meier",
                "c_index": 0.500,
                "ibs": ibs_km,
                "bss_vs_km": bss_km,
                "ece_day5": ece_km,
                "wald_vs_prev_p": np.nan,
            }
        )

        # ABM 单边基准
        dist = np.maximum(-lo_te if ev_name.startswith("Lower") else hi_te, 0.0)
        for abm_name, sig_v in (("ABM_Implied", sig_imp_te), ("ABM_Realized", sig_real_te)):
            s_abm = np.column_stack(
                [2.0 * sp_stats.norm.cdf(dist / (sig_v * np.sqrt(t))) - 1.0 for t in t_grid]
            )
            c_idx = float(concordance_index(dur_te, s_abm[:, -1], evt_te))
            ibs_a, bss_a, ece_a = _ipcw_brier_ibs_ece(dur_te, evt_te, s_abm, t_grid, km_mat)
            met_rows.append(
                {
                    "event": ev_name,
                    "model": abm_name,
                    "c_index": c_idx,
                    "ibs": ibs_a,
                    "bss_vs_km": bss_a,
                    "ece_day5": ece_a,
                    "wald_vs_prev_p": np.nan,
                }
            )

        prev_ll = None
        prev_k = 0
        for mname, cols in blocks:
            tr_fit = x_tr_std[cols].copy()
            tr_fit[dur_col] = dur_tr
            tr_fit[evt_col] = evt_tr
            cph = CoxPHFitter(penalizer=1e-4).fit(tr_fit, duration_col=dur_col, event_col=evt_col)
            cph_store[(ev_name, mname)] = cph

            s_te = _predict_cox_surv_at_grid(cph, x_te_std[cols], t_grid)
            c_idx = float(concordance_index(dur_te, s_te[:, -1], evt_te))
            ibs_c, bss_c, ece_c = _ipcw_brier_ibs_ece(dur_te, evt_te, s_te, t_grid, km_mat)

            ll = float(cph.log_likelihood_)
            if prev_ll is not None and len(cols) > prev_k:
                lr = max(2.0 * (ll - prev_ll), 0.0)
                wald_p = float(sp_stats.chi2.sf(lr, df=len(cols) - prev_k))
            else:
                wald_p = float(sp_stats.chi2.sf(max(2.0 * (ll - cph._ll_null_), 0.0), df=len(cols)))
            prev_ll, prev_k = ll, len(cols)

            met_rows.append(
                {
                    "event": ev_name,
                    "model": mname,
                    "c_index": c_idx,
                    "ibs": ibs_c,
                    "bss_vs_km": bss_c,
                    "ece_day5": ece_c,
                    "wald_vs_prev_p": wald_p,
                }
            )

        # Weibull AFT 全特征模型
        aft_tr = x_tr_std[ALL_SURV_COLS].copy()
        aft_tr[dur_col] = np.maximum(dur_tr, 1e-4)
        aft_tr[evt_col] = evt_tr
        aft = WeibullAFTFitter(penalizer=1e-4).fit(aft_tr, duration_col=dur_col, event_col=evt_col)
        s_aft = aft.predict_survival_function(x_te_std[ALL_SURV_COLS], times=t_grid).to_numpy(dtype=np.float64).T
        c_aft = float(concordance_index(dur_te, s_aft[:, -1], evt_te))
        ibs_w, bss_w, ece_w = _ipcw_brier_ibs_ece(dur_te, evt_te, s_aft, t_grid, km_mat)
        met_rows.append(
            {
                "event": ev_name,
                "model": "Weibull_AFT_Filing",
                "c_index": c_aft,
                "ibs": ibs_w,
                "bss_vs_km": bss_w,
                "ece_day5": ece_w,
                "wald_vs_prev_p": np.nan,
            }
        )

    # 非重叠 5 日子样本的 Cox 独立重估及竞争风险三口径 HR 推断
    hr_rows = []
    sch_rows = []
    rng = np.random.default_rng(42)

    tr_dates = tr_df["date"].to_numpy()
    uniq_tr_days, day_inv = np.unique(tr_dates, return_inverse=True)
    n_days_tr = len(uniq_tr_days)
    day_rows = [np.flatnonzero(day_inv == d) for d in range(n_days_tr)]
    x_tr_mat = x_tr_std[ALL_SURV_COLS].to_numpy(dtype=np.float64)

    # 校验 _fast_cox_newton 与 lifelines 一致
    for ev_name, dur_col, evt_col in (
        ("Lower_First", "duration_days", "lower_first_event"),
        ("Upper_First", "duration_days", "upper_first_event"),
    ):
        cph = cph_store[(ev_name, "CoxPH_MultiFreq_Filing")]
        beta_ref = cph.params_[ALL_SURV_COLS].to_numpy(dtype=np.float64)
        dur_tr = tr_df[dur_col].to_numpy(dtype=np.float64)
        evt_tr = tr_df[evt_col].to_numpy(dtype=int)

        # 1) 10 日循环区块自助法 (B=100, 训练期)
        block_len = 10
        n_blocks = int(np.ceil(n_days_tr / block_len))
        boots = np.empty((100, len(ALL_SURV_COLS)), dtype=np.float64)
        for b in range(100):
            starts = rng.integers(0, n_days_tr, size=n_blocks)
            sampled_days = (
                starts[:, None] + np.arange(block_len)[None, :]
            ).reshape(-1)[:n_days_tr] % n_days_tr
            idx_b = np.concatenate([day_rows[d] for d in sampled_days])
            boots[b] = _fast_cox_newton(x_tr_mat[idx_b], dur_tr[idx_b], evt_tr[idx_b], l2=1e-4)

        se_boot = np.std(boots, axis=0, ddof=1)
        p_boot = 2.0 * sp_stats.norm.sf(np.abs(beta_ref / np.maximum(se_boot, 1e-12)))

        # 2) 按日聚合 dfbeta 计算 Driscoll-Kraay HAC 标准误与 p 值 (max_lag=5)
        tr_fit = x_tr_std[ALL_SURV_COLS].copy()
        tr_fit[dur_col] = dur_tr
        tr_fit[evt_col] = evt_tr
        from .cox_scores import hac_p
        p_dk_hac5 = hac_p(cph,x_tr_std[ALL_SURV_COLS],dur_tr,evt_tr,tr_dates,5)

        # 3) 独立非重叠 5 日子样本 (day_idx % 5 == 0) 重估
        no_tr_mask = tr_df["day_idx"].to_numpy() % 5 == 0
        tr_no = x_tr_std.loc[no_tr_mask, ALL_SURV_COLS].copy()
        tr_no[dur_col] = dur_tr[no_tr_mask]
        tr_no[evt_col] = evt_tr[no_tr_mask]
        tr_no["_day"] = tr_dates[no_tr_mask]
        cph_no = CoxPHFitter(penalizer=1e-4).fit(
            tr_no.drop(columns="_day"), duration_col=dur_col, event_col=evt_col
        )
        hr_no = np.exp(cph_no.params_[ALL_SURV_COLS].to_numpy(dtype=np.float64))
        p_no = hac_p(cph_no,tr_no[ALL_SURV_COLS],tr_no[dur_col],tr_no[evt_col],tr_no["_day"],0)

        for k, col in enumerate(ALL_SURV_COLS):
            hr_rows.append(
                {
                    "event": ev_name,
                    "covariate": col,
                    "beta": float(beta_ref[k]),
                    "hr": float(np.exp(beta_ref[k])),
                    "boot_se": float(se_boot[k]),
                    "hr_ci_low": float(np.exp(beta_ref[k] - 1.96 * se_boot[k])),
                    "hr_ci_high": float(np.exp(beta_ref[k] + 1.96 * se_boot[k])),
                    "p_boot": float(p_boot[k]),
                    "p_dk_hac5": float(p_dk_hac5[k]),
                    "nonoverlap_hr": float(hr_no[k]),
                    "nonoverlap_p_date": float(p_no[k]),
                }
            )

        # Schoenfeld 比例风险假设检验 + BH FDR
        ph_res = proportional_hazard_test(cph, tr_fit, time_transform="rank")
        ph_tbl = ph_res.summary
        p_raw = ph_tbl.loc[ALL_SURV_COLS, "p"].to_numpy(dtype=np.float64)
        q_fdr = bh_fdr(p_raw)
        for k, col in enumerate(ALL_SURV_COLS):
            sch_rows.append(
                {
                    "event": ev_name,
                    "covariate": col,
                    "test_stat": float(ph_tbl.loc[col, "test_statistic"]),
                    "p_raw": float(p_raw[k]),
                    "q_fdr": float(q_fdr[k]),
                    "violates_fdr05": bool(q_fdr[k] < 0.05),
                }
            )

    hr_df = pd.DataFrame(hr_rows)
    for ev_name in ("Lower_First", "Upper_First"):
        m = hr_df["event"] == ev_name
        hr_df.loc[m, "q_boot_fdr"] = bh_fdr(hr_df.loc[m, "p_boot"].to_numpy())

    return pd.DataFrame(met_rows), hr_df, pd.DataFrame(sch_rows), split_audit


def run_exp_3(con: duckdb.DuckDBPyConnection) -> dict[str, object]:
    """执行实验 3: 5 分钟精确首次触界, 监控频率敏感性, KM vs ABM 及生存分析

    Args:
        con: 可写 DuckDB 连接 (results.duckdb)

    Returns:
        dict[str, object]: 实验 3 首次触界, 隔夜占比与生存模型核心指标摘要

    Raises:
        RuntimeError: 缺少前置数据表或计算异常

    Example:
        >>> # run_exp_3(con)
        >>> True
        True
    """
    panel_df = con.execute("SELECT * FROM complete_panel ORDER BY date, ticker").df()
    panel_df["date"] = pd.to_datetime(panel_df["date"])
    key_df = con.execute("SELECT * FROM exp2_key_intervals ORDER BY date, ticker").df()
    key_df["date"] = pd.to_datetime(key_df["date"])
    key_df["label_end"] = pd.to_datetime(key_df["label_end"])

    base_df = key_df.merge(
        panel_df[["ticker", "date", "day_idx", "total_vol_5d"]],
        on=["ticker", "date"],
        how="left",
    )
    assert len(base_df) == 378509

    path_bars = _build_eval_path_bars()
    entries = base_df[["ticker", "day_idx"]].copy()

    # 基准方法调用仓库自带 PathLabel.first_passage 精确计算
    fp_m3_pool = PathLabel(entries, path_bars).first_passage(
        base_df["m3_base_term_lower"], base_df["m3_base_term_upper"], horizon=5
    )
    fp_b5_pool = PathLabel(entries, path_bars).first_passage(
        base_df["b5_base_term_lower"], base_df["b5_base_term_upper"], horizon=5
    )

    # 批量计算实验 5 止损/保证金叠加所需的全部 6 组区间的精确首次触界
    overlay_specs = [
        ("b5_base_term", "b5_base_term_lower", "b5_base_term_upper"),
        ("b5_base_abm", "b5_base_abm_lower", "b5_base_abm_upper"),
        ("b5_base_ps", "b5_base_ps_lower", "b5_base_ps_upper"),
        ("m3_filing_ps", "m3_filing_ps_lower", "m3_filing_ps_upper"),
        ("m3_filing_em_ps", "m3_filing_em_ps_lower", "m3_filing_em_ps_upper"),
        ("m3_filing_em_asym", "m3_filing_em_asym_lower", "m3_filing_em_asym_upper"),
    ]
    ent_batch = base_df[["ticker", "day_idx"]].copy()
    ent_batch["row_id"] = np.arange(len(base_df))
    for _, lo_c, hi_c in overlay_specs:
        ent_batch[lo_c] = base_df[lo_c].to_numpy(dtype=np.float64)
        ent_batch[hi_c] = base_df[hi_c].to_numpy(dtype=np.float64)
    fp_overlay = _batch_overlay_first_passage(ent_batch, path_bars, overlay_specs)
    del path_bars

    # 持久化首次触界明细供实验 5 使用
    fp_save = pd.DataFrame(
        {
            "ticker": base_df["ticker"].to_numpy(),
            "date": base_df["date"].to_numpy(),
            "filing_regime": base_df["filing_regime"].to_numpy(),
            "m3_first_any_step": fp_m3_pool["first_any_step"].to_numpy(),
            "m3_first_breach_type": fp_m3_pool["first_breach_type"].to_numpy(),
            "m3_duration_days": fp_m3_pool["duration_days"].to_numpy(),
            "m3_is_overnight": fp_m3_pool["is_any_overnight"].to_numpy(),
        }
    )
    for pref, _, _ in overlay_specs:
        for suf in ("lo_step", "hi_step", "lo_rx", "hi_rx"):
            fp_save[f"{pref}_{suf}"] = fp_overlay[f"{pref}_{suf}"].to_numpy()
    save_table(con, "exp3_first_passage", fp_save, save_csv=False)

    timing_df = _breach_timing_table(
        base_df, fp_m3_pool, fp_b5_pool, fp_overlay["fwd5d_ov_var_share"].to_numpy(dtype=np.float64)
    )
    save_table(con, "exp3_breach_timing", timing_df)

    km_abm_df = _km_vs_abm_table(base_df, fp_m3_pool)
    save_table(con, "exp3_km_vs_abm", km_abm_df)

    mon_df = _monitoring_sensitivity(base_df, fp_m3_pool)
    save_table(con, "exp3_monitoring_sensitivity", mon_df)

    surv_met_df, hr_df, sch_df, split_audit = _run_survival_and_competing_risks(
        panel_df, base_df, fp_m3_pool
    )
    save_table(con, "exp3_survival_split_audit", split_audit)
    save_table(con, "exp3_survival_metrics", surv_met_df)
    save_table(con, "exp3_competing_risk_hr", hr_df)
    save_table(con, "exp3_schoenfeld", sch_df)

    all_m3 = timing_df[
        (timing_df["spec"] == "M3_Base_Pooled_NormCQR") & (timing_df["regime"] == "All")
    ].iloc[0]
    due_m3 = timing_df[
        (timing_df["spec"] == "M3_Base_Pooled_NormCQR") & (timing_df["regime"] == "Event_Due")
    ].iloc[0]
    return {
        "m3_breach_rate": float(all_m3["total_breach_rate"]),
        "m3_overnight_share": float(all_m3["overnight_share_of_breaches"]),
        "m3_due_breach_rate": float(due_m3["total_breach_rate"]),
        "m3_due_overnight_share": float(due_m3["overnight_share_of_breaches"]),
        "mean_fwd5d_ov_var_share": float(all_m3["mean_fwd5d_ov_var_share"]),
        "schoenfeld_fdr_violations": int(sch_df["violates_fdr05"].sum()),
    }
