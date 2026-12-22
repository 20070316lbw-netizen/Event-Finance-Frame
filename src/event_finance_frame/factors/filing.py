"""SEC 财报披露事件的 Point-in-Time 对齐与周期特征工具"""

from __future__ import annotations

from collections.abc import Sequence

import duckdb
import numpy as np
import pandas as pd

__all__ = ["FILING_FEATURES", "FilingFactor"]

FILING_FEATURES = [
    "has_filing_hist",
    "is_anniv_1_5",
    "is_anniv_m4_0",
    "is_anniv_6_10",
    "is_dsf_due",
    "is_post_filing",
    "filing_cycle_sin",
    "filing_cycle_cos",
    "anniv_1_5_x_vol",
    "anniv_6_10_x_vol",
    "event_due_x_vol",
]


class FilingFactor:
    """SEC 财报披露事件的 Point-in-Time 对齐与周期特征计算器

    处理流程:
        1. init_filing() 在内存 DuckDB 中通过 ASOF LEFT JOIN 把股票映射到当时有效的 CIK,
           再关联该日之前 (strict=True 时严格早于) 最近一次财报披露日并写入 self.data
        2. cycle_features() 基于 self.data 中的 days_since_filing, est_days_to_anniv 与周度波动率,
           生成 11 维周期交互特征及三态 filing_regime (0=披露后, 1=安静期, 2=预计披露期)

    方法:
        init_filing(): 执行 PIT 财报事件对齐并将 7 个基础列写回 self.data
        cycle_features(vol_w=None, vol_col="har_tot_w"): 构造 11 维财报周期特征与三态分组
    """

    def __init__(
        self,
        daily_df: pd.DataFrame,
        universe_df: pd.DataFrame | None = None,
        filing_calendar_df: pd.DataFrame | None = None,
        *,
        strict: bool = True,
        forms: Sequence[str] | None = ("10-K", "10-Q"),
    ) -> None:
        self._orig_index = daily_df.index
        self.data = daily_df.copy()
        self.universe_df = universe_df
        self.filing_calendar_df = filing_calendar_df
        self.strict = strict
        self.forms = forms

    def init_filing(self) -> pd.DataFrame:
        """用内存 DuckDB ASOF LEFT JOIN 将财报披露事件按 Point-in-Time 对齐并写入 self.data

        Args:
            None: 使用初始化传入的 daily_df, universe_df 与 filing_calendar_df

        Returns:
            pd.DataFrame: 保持原始索引的面板, 新增 cik, last_filed, last_form,
            last_report_date, days_since_filing, est_days_to_anniv, is_filing_day 列

        Raises:
            ValueError: 缺少 universe_df 或 filing_calendar_df
            duckdb.Error: 输入表缺少必需列或 SQL 执行失败

        Example:
            >>> daily = pd.DataFrame({"date": ["2024-02-01", "2024-02-02", "2024-02-05"], "ticker": ["AAPL"] * 3})
            >>> uni = pd.DataFrame({"snapshot_date": ["2024-01-01"], "ticker": ["AAPL"], "cik": ["0000320193"]})
            >>> filings = pd.DataFrame({
            ...     "cik": ["0000320193"],
            ...     "accn": ["a1"],
            ...     "filed": ["2024-02-02"],
            ...     "form": ["10-Q"],
            ...     "report_date": ["2023-12-30"],
            ... })
            >>> out = FilingFactor(daily, uni, filings, strict=True).init_filing()
            >>> out["days_since_filing"].astype("Int64").tolist()
            [<NA>, <NA>, 3]
        """
        if self.universe_df is None or self.filing_calendar_df is None:
            raise ValueError(
                "init_filing 需要同时传入 universe_df 与 filing_calendar_df"
            )

        cmp_op = ">" if self.strict else ">="
        form_filter = (
            f"WHERE form IN ({', '.join(repr(f) for f in self.forms)})"
            if self.forms is not None
            else ""
        )
        keys_df = pd.DataFrame(
            {
                "_row_id": np.arange(len(self.data), dtype=np.int64),
                "date": self.data["date"].to_numpy(),
                "ticker": self.data["ticker"].astype(str).to_numpy(),
            }
        )

        sql = f"""
            WITH key_base AS (
                SELECT _row_id, CAST(date AS DATE) AS date, ticker
                FROM keys_df
            ),
            uni AS (
                SELECT CAST(snapshot_date AS DATE) AS snapshot_date,
                       CAST(ticker AS VARCHAR) AS ticker,
                       CAST(cik AS VARCHAR) AS cik
                FROM universe_df
            ),
            stock_cik AS (
                SELECT k._row_id, k.date, k.ticker, u.cik
                FROM key_base AS k
                ASOF LEFT JOIN uni AS u
                  ON k.ticker = u.ticker
                 AND k.date >= u.snapshot_date
            ),
            daily_filings AS (
                SELECT CAST(cik AS VARCHAR) AS cik,
                       CAST(filed AS DATE) AS filed,
                       MIN(form) AS form,
                       MAX(CAST(report_date AS DATE)) AS report_date
                FROM filing_calendar_df
                {form_filter}
                GROUP BY CAST(cik AS VARCHAR), CAST(filed AS DATE)
            ),
            f_hist AS (
                SELECT cik, filed, form, report_date,
                       LAG(filed, 3) OVER (PARTITION BY cik ORDER BY filed) AS prev3_filed
                FROM daily_filings
            )
            SELECT s.cik,
                   fh.filed AS last_filed,
                   fh.form AS last_form,
                   fh.report_date AS last_report_date,
                   CAST(s.date - fh.filed AS INTEGER) AS days_since_filing,
                   CAST((fh.prev3_filed + INTERVAL 365 DAY)::DATE - s.date AS INTEGER) AS est_days_to_anniv,
                   COALESCE(s.date = fh.filed, FALSE) AS is_filing_day
            FROM stock_cik AS s
            ASOF LEFT JOIN f_hist AS fh
              ON s.cik = fh.cik
             AND s.date {cmp_op} fh.filed
            ORDER BY s._row_id
        """

        with duckdb.connect() as con:
            con.register("keys_df", keys_df)
            con.register("universe_df", self.universe_df)
            con.register("filing_calendar_df", self.filing_calendar_df)
            aligned = con.execute(sql).df()

        for col in aligned.columns:
            self.data[col] = aligned[col].set_axis(self._orig_index)
        return self.data

    def cycle_features(
        self,
        vol_w: pd.Series | None = None,
        *,
        vol_col: str = "har_tot_w",
    ) -> pd.DataFrame:
        """基于 days_since_filing, est_days_to_anniv 与周度波动率构造 11 维财报周期特征与三态分组

        Args:
            vol_w: 可选日尺度周度波动率序列, 为 None 时读取 self.data[vol_col]
            vol_col: 当 vol_w 为 None 时使用的波动率列名, 默认 "har_tot_w"

        Returns:
            pd.DataFrame: 沿用原始索引的宽表, 含 FILING_FEATURES 11 列及
            filing_regime (0=披露后, 1=安静期, 2=预计披露期):
            has_filing_hist, is_anniv_1_5, is_anniv_m4_0, is_anniv_6_10, is_dsf_due,
            is_post_filing, filing_cycle_sin, filing_cycle_cos,
            anniv_1_5_x_vol, anniv_6_10_x_vol, event_due_x_vol, filing_regime

        Raises:
            KeyError: self.data 缺少 days_since_filing, est_days_to_anniv 或波动率列

        Example:
            >>> df = pd.DataFrame({
            ...     "days_since_filing": [90.0, 5.0],
            ...     "est_days_to_anniv": [3.0, 86.0],
            ...     "har_tot_w": [0.02, 0.02],
            ... })
            >>> FilingFactor(df).cycle_features()["filing_regime"].tolist()
            [2, 0]
        """
        dsf = pd.to_numeric(self.data["days_since_filing"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        ann = pd.to_numeric(self.data["est_days_to_anniv"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        vol_src = (
            self.data[vol_col] if vol_w is None else vol_w.reindex(self._orig_index)
        )
        har_w = pd.to_numeric(vol_src, errors="coerce").to_numpy(dtype=np.float64)

        ann_1_5 = ((ann >= 1.0) & (ann <= 5.0)).astype(np.float64)
        ann_m4_0 = ((ann >= -4.0) & (ann <= 0.0)).astype(np.float64)
        ann_6_10 = ((ann >= 6.0) & (ann <= 10.0)).astype(np.float64)
        dsf_due = ((dsf >= 78.0) & (dsf <= 98.0)).astype(np.float64)
        event_due = (
            (ann_1_5 > 0.0) | (ann_m4_0 > 0.0) | (ann_6_10 > 0.0) | (dsf_due > 0.0)
        )
        post_filing = ((~event_due) & (dsf >= 1.0) & (dsf <= 10.0)).astype(np.float64)
        phase = np.where(
            np.isfinite(dsf), 2.0 * np.pi * np.clip(dsf, 0.0, 120.0) / 91.25, 0.0
        )

        return pd.DataFrame(
            {
                "has_filing_hist": np.isfinite(dsf).astype(np.float64),
                "is_anniv_1_5": ann_1_5,
                "is_anniv_m4_0": ann_m4_0,
                "is_anniv_6_10": ann_6_10,
                "is_dsf_due": dsf_due,
                "is_post_filing": post_filing,
                "filing_cycle_sin": np.where(np.isfinite(dsf), np.sin(phase), 0.0),
                "filing_cycle_cos": np.where(np.isfinite(dsf), np.cos(phase), 0.0),
                "anniv_1_5_x_vol": ann_1_5 * har_w,
                "anniv_6_10_x_vol": ann_6_10 * har_w,
                "event_due_x_vol": event_due.astype(np.float64) * har_w,
                "filing_regime": np.where(
                    event_due, 2, np.where(post_filing > 0.0, 0, 1)
                ).astype(np.int8),
            },
            index=self._orig_index,
        )
