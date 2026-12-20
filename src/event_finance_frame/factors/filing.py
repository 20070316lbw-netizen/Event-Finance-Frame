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
        1. align() 调用 _build_sql() 通过 DuckDB ASOF LEFT JOIN 先把股票映射到当时有效的 CIK,
           再关联该日之前 (strict=True 时严格早于) 最近一次财报披露日, 避免前视偏差
        2. cycle_features() 基于距上次披露天数、去年同季周年倒计时与周度波动率,
           生成 11 维周期/交互特征以及三态 filing_regime (0=披露后, 1=安静期, 2=预计披露期)

    方法:
        align(keys=None): 将财报披露事件按 Point-in-Time 对齐到 (date, ticker)
        cycle_features(days_since_filing, est_days_to_anniv, vol_w): 构造 11 维财报周期特征与三态分组
        _build_sql(): 内部 SQL 生成器, 负责 CIK 映射、财报去重与 ASOF 对齐
    """

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        *,
        strict: bool = True,
        forms: Sequence[str] | None = ("10-K", "10-Q"),
    ) -> None:
        self.con = con
        self.strict = strict
        self.forms = forms

    def align(
        self,
        keys: pd.DataFrame | duckdb.DuckDBPyRelation | None = None,
    ) -> duckdb.DuckDBPyRelation:
        """用 DuckDB ASOF LEFT JOIN 将财报披露事件按 Point-in-Time 对齐到 (date, ticker)

        Args:
            keys: 可选目标主键面板 (含 date, ticker), 为 None 时默认对齐 prices 表

        Returns:
            duckdb.DuckDBPyRelation: 按 (date, ticker) 升序的惰性关系, 含
            date, ticker, cik, last_filed, last_form, last_report_date,
            days_since_filing, est_days_to_anniv, is_filing_day

        Raises:
            duckdb.Error: 缺少 universe, filing_calendar 或 prices 表

        Example:
            >>> with duckdb.connect() as con:
            ...     _ = con.execute("CREATE TABLE prices(date DATE, ticker VARCHAR)")
            ...     _ = con.execute("CREATE TABLE universe(snapshot_date DATE, ticker VARCHAR, cik VARCHAR)")
            ...     _ = con.execute("CREATE TABLE filing_calendar(cik VARCHAR, accn VARCHAR, filed DATE, form VARCHAR, report_date DATE)")
            ...     _ = con.execute("INSERT INTO prices VALUES ('2024-02-01', 'AAPL'), ('2024-02-02', 'AAPL'), ('2024-02-05', 'AAPL')")
            ...     _ = con.execute("INSERT INTO universe VALUES ('2024-01-01', 'AAPL', '0000320193')")
            ...     _ = con.execute("INSERT INTO filing_calendar VALUES ('0000320193', 'a1', '2024-02-02', '10-Q', '2023-12-30')")
            ...     FilingFactor(con, strict=True).align().select("days_since_filing").fetchall()
            [(None,), (None,), (3,)]
        """
        cmp_op = ">" if self.strict else ">="
        form_filter = (
            f"WHERE form IN ({', '.join(repr(f) for f in self.forms)})"
            if self.forms is not None
            else ""
        )
        if keys is None:
            return self.con.sql(
                self._build_sql(
                    "SELECT CAST(date AS DATE) AS date, ticker FROM prices",
                    cmp_op=cmp_op,
                    form_filter=form_filter,
                )
            )
        rel = (
            keys
            if isinstance(keys, duckdb.DuckDBPyRelation)
            else self.con.from_df(
                pd.DataFrame(
                    {
                        "date": pd.to_datetime(keys["date"]).dt.date,
                        "ticker": keys["ticker"].astype(str),
                    }
                )
            )
        )
        return rel.query(
            "_filing_keys",
            self._build_sql(
                "SELECT CAST(date AS DATE) AS date, ticker FROM _filing_keys",
                cmp_op=cmp_op,
                form_filter=form_filter,
            ),
        )

    @staticmethod
    def _build_sql(key_src: str, *, cmp_op: str, form_filter: str) -> str:
        """构建财报 PIT 对齐的 DuckDB CTE 流水线

        key_base -> stock_cik -> daily_filings -> f_hist -> 最终 ASOF LEFT JOIN
            key_base: 待对齐的 (date, ticker) 主键表 (来自 prices 或外部 keys)
            stock_cik: 用 ASOF LEFT JOIN universe 把股票映射到该日之前最新生效的 CIK
            daily_filings: 从 filing_calendar 按 form 过滤 (默认 10-K/10-Q), 并按 (cik, filed) 去重
            f_hist: 用 LAG(filed, 3) 取 3 次之前的披露日 (去年同季) 作为 prev3_filed
            最终查询: 再次 ASOF LEFT JOIN 取最近一次已披露财报 (strict 时要求 s.date > fh.filed),
                      计算 days_since_filing、est_days_to_anniv (prev3_filed + 365 天倒计时) 与 is_filing_day
        """
        return f"""
            WITH key_base AS (
                {key_src}
            ),
            stock_cik AS (
                SELECT k.date, k.ticker, u.cik
                FROM key_base AS k
                ASOF LEFT JOIN universe AS u
                  ON k.ticker = u.ticker
                 AND k.date >= u.snapshot_date
            ),
            daily_filings AS (
                SELECT cik, filed, MIN(form) AS form, MAX(report_date) AS report_date
                FROM filing_calendar
                {form_filter}
                GROUP BY cik, filed
            ),
            f_hist AS (
                SELECT cik, filed, form, report_date,
                       LAG(filed, 3) OVER (PARTITION BY cik ORDER BY filed) AS prev3_filed
                FROM daily_filings
            )
            SELECT s.date, s.ticker, s.cik,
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
            ORDER BY s.date, s.ticker
        """

    @staticmethod
    def cycle_features(
        days_since_filing: pd.Series,
        est_days_to_anniv: pd.Series,
        vol_w: pd.Series,
    ) -> pd.DataFrame:
        """根据距上次披露天数, 去年同季周年倒计时与周度波动率构造 11 维财报周期特征与三态分组

        Args:
            days_since_filing: 距最近一次披露的日历天数序列
            est_days_to_anniv: 距去年同季披露日加 365 天的日历倒计时序列
            vol_w: 日尺度周度波动率序列 (如 har_tot_w)

        Returns:
            pd.DataFrame: 沿用 days_since_filing 索引的宽表, 含 FILING_FEATURES 11 列及
            filing_regime (0=披露后, 1=安静期, 2=预计披露期):
            has_filing_hist, is_anniv_1_5, is_anniv_m4_0, is_anniv_6_10, is_dsf_due,
            is_post_filing, filing_cycle_sin, filing_cycle_cos,
            anniv_1_5_x_vol, anniv_6_10_x_vol, event_due_x_vol, filing_regime

        Raises:
            ValueError: 三个输入序列长度不一致

        Example:
            >>> FilingFactor.cycle_features(pd.Series([90.0, 5.0]), pd.Series([3.0, 86.0]), pd.Series([0.02, 0.02]))["filing_regime"].tolist()
            [2, 0]
        """
        dsf = pd.to_numeric(days_since_filing, errors="coerce").to_numpy(dtype=np.float64)
        ann = pd.to_numeric(est_days_to_anniv, errors="coerce").to_numpy(dtype=np.float64)
        har_w = pd.to_numeric(vol_w, errors="coerce").to_numpy(dtype=np.float64)
        if not (len(dsf) == len(ann) == len(har_w)):
            raise ValueError("days_since_filing, est_days_to_anniv 与 vol_w 长度必须一致")

        ann_1_5 = ((ann >= 1.0) & (ann <= 5.0)).astype(np.float64)
        ann_m4_0 = ((ann >= -4.0) & (ann <= 0.0)).astype(np.float64)
        ann_6_10 = ((ann >= 6.0) & (ann <= 10.0)).astype(np.float64)
        dsf_due = ((dsf >= 78.0) & (dsf <= 98.0)).astype(np.float64)
        event_due = (ann_1_5 > 0.0) | (ann_m4_0 > 0.0) | (ann_6_10 > 0.0) | (dsf_due > 0.0)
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
            index=days_since_filing.index,
        )
