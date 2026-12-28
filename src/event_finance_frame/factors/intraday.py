"""基于内存 DuckDB SQL 的日频与分钟高频聚合初始化工具"""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
import pandas as pd

from .price import ANOMALY_RET_THRESHOLD

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = ["IntradayFactor"]


def _has_col(table: pd.DataFrame | pa.Table, col: str) -> bool:
    """判断 DataFrame 或 PyArrow Table 是否包含指定列名"""
    cols = table.column_names if hasattr(table, "column_names") else table.columns
    return col in cols


class IntradayFactor:
    """日频与 1 分钟行情的内存 DuckDB 聚合初始化器

    不再挂载外部数据库, 直接接收 daily_df, minutes_df 与可选 calendar_df,
    在临时内存 DuckDB 中将常规盘 09:30-15:59 重采样为 78 个 5 分钟格子并反推隔夜收益,
    同时计算相对等权市场的超额收益路径并自动屏蔽疑似未复权异常日

    方法:
        init_panel(): 聚合清洗后的日频高频统计面板 (含 RV, BPV, Jump, 半方差, 偏度, 隔夜收益等)
        init_path_bars(start_date=None): 生成每天 1 格隔夜 + 78 格盘中共 79 步的超额收益路径
        init_all(path_start_date=None): 一次内存扫描同时生成 (panel, path_bars)
    """

    def __init__(
        self,
        daily_df: pd.DataFrame | pa.Table,
        minutes_df: pd.DataFrame | pa.Table,
        calendar_df: pd.DataFrame | pa.Table | None = None,
        *,
        anomaly_threshold: float = ANOMALY_RET_THRESHOLD,
    ) -> None:
        self.daily_df = daily_df
        self.minutes_df = minutes_df
        self.calendar_df = calendar_df
        self.anomaly_threshold = float(anomaly_threshold)
        self.panel: pd.DataFrame | None = None
        self.path_bars: pd.DataFrame | None = None

    def _register(self, con: duckdb.DuckDBPyConnection) -> None:
        """在临时内存 DuckDB 连接中注册输入表"""
        con.register("daily_df", self.daily_df)
        con.register("minutes_df", self.minutes_df)
        if self.calendar_df is not None:
            con.register("calendar_df", self.calendar_df)

    def _cal_sql(self) -> str:
        """生成交易日历映射 CTE SQL"""
        if self.calendar_df is not None:
            where_open = "WHERE is_open" if _has_col(self.calendar_df, "is_open") else ""
            src = f"""
            SELECT DISTINCT CAST(date AS DATE) AS date
            FROM calendar_df
            {where_open}
            """
        else:
            src = """
            SELECT DISTINCT CAST(date AS DATE) AS date
            FROM daily_df
            """
        return f"""
        SELECT date,
               CAST(ROW_NUMBER() OVER (ORDER BY date) AS INTEGER) AS day_idx
        FROM ({src})
        """

    def _raw_5m_sql(self) -> str:
        """生成常规盘 5 分钟聚合 SQL"""
        if _has_col(self.minutes_df, "spell_id"):
            in_index_expr = "BOOL_OR(spell_id IS NOT NULL)"
        elif _has_col(self.minutes_df, "in_index"):
            in_index_expr = "BOOL_OR(COALESCE(in_index, FALSE))"
        else:
            in_index_expr = "TRUE"
        return f"""
        SELECT CAST(datetime AS DATE) AS date,
               ticker,
               CAST(FLOOR((HOUR(datetime) * 60 + MINUTE(datetime) - 570) / 5) AS INTEGER) AS bucket,
               arg_min(open, datetime) AS b_open,
               arg_max(close, datetime) AS b_close,
               MAX(high) AS b_high,
               MIN(low) AS b_low,
               {in_index_expr} AS in_index
        FROM minutes_df
        WHERE isfinite(open) AND isfinite(close)
          AND open > 0 AND close > 0
          AND HOUR(datetime) * 60 + MINUTE(datetime) BETWEEN 570 AND 959
        GROUP BY ALL
        """

    def _stock_days_sql(self) -> str:
        """生成日频价格与 5 分钟首尾聚合 SQL"""
        return f"""
        WITH cal AS ({self._cal_sql()}),
        tracked_tickers AS (
            SELECT DISTINCT ticker FROM raw_5m
        ),
        daily_base AS (
            SELECT CAST(p.date AS DATE) AS date,
                   c.day_idx,
                   p.ticker,
                   p.open,
                   p.high,
                   p.low,
                   p.close,
                   p.adj_close,
                   LAG(p.adj_close) OVER (PARTITION BY p.ticker ORDER BY c.day_idx) AS prev_adj,
                   LAG(c.day_idx) OVER (PARTITION BY p.ticker ORDER BY c.day_idx) AS prev_day_idx
            FROM daily_df AS p
            JOIN cal AS c
              ON CAST(p.date AS DATE) = c.date
            SEMI JOIN tracked_tickers AS t USING (ticker)
        ),
        daily_px AS (
            SELECT date,
                   day_idx,
                   ticker,
                   CASE
                       WHEN prev_day_idx = day_idx - 1
                            AND isfinite(adj_close) AND isfinite(prev_adj)
                            AND adj_close > 0 AND prev_adj > 0
                       THEN LN(adj_close / prev_adj)
                       ELSE NULL
                   END AS r_daily,
                   CASE
                       WHEN isfinite(open) AND isfinite(close) AND isfinite(low) AND isfinite(high)
                            AND open > 0 AND close > 0 AND low > 0 AND high >= low
                       THEN GREATEST(
                           0.5 * POWER(LN(high / low), 2)
                           - (2.0 * LN(2.0) - 1.0) * POWER(LN(close / open), 2),
                           0.0
                       )
                       ELSE NULL
                   END AS gk_var,
                   CASE
                       WHEN prev_day_idx = day_idx - 1
                            AND isfinite(adj_close) AND isfinite(prev_adj)
                            AND adj_close > 0 AND prev_adj > 0
                       THEN ABS(LN(adj_close / prev_adj)) > {self.anomaly_threshold}
                       ELSE FALSE
                   END AS is_corp_action_anomaly
            FROM daily_base
        )
        SELECT r.date,
               d.day_idx,
               r.ticker,
               arg_min(r.b_open, r.bucket) AS day_first_open,
               arg_max(r.b_close, r.bucket) AS day_last_close,
               MAX(r.b_high) AS day_high,
               MIN(r.b_low) AS day_low,
               COUNT(*) AS n_obs_buckets,
               BOOL_OR(r.in_index) AS in_index,
               d.r_daily,
               d.gk_var,
               COALESCE(d.is_corp_action_anomaly, FALSE) AS is_corp_action_anomaly
        FROM raw_5m AS r
        JOIN daily_px AS d USING (date, ticker)
        GROUP BY r.date, d.day_idx, r.ticker, d.r_daily, d.gk_var, d.is_corp_action_anomaly
        """

    def _stage2_ctes(self) -> str:
        """从 raw_5m 与 stock_days 构建 78 格稠密网格, 市场均值与超额收益 CTE"""
        return """
        grid_5m AS (
            SELECT sd.date, sd.day_idx, sd.ticker, sd.day_first_open,
                   sd.in_index, sd.is_corp_action_anomaly, b.bucket, r.b_close
            FROM stock_days AS sd
            CROSS JOIN (SELECT UNNEST(RANGE(0, 78)) AS bucket) AS b
            LEFT JOIN raw_5m AS r
              ON sd.date = r.date AND sd.ticker = r.ticker AND b.bucket = r.bucket
        ),
        filled_5m AS (
            SELECT *,
                   COALESCE(
                       LAST_VALUE(b_close IGNORE NULLS) OVER (
                           PARTITION BY date, ticker ORDER BY bucket
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ),
                       day_first_open
                   ) AS eff_close
            FROM grid_5m
        ),
        dense_5m AS (
            SELECT date, day_idx, ticker, in_index, is_corp_action_anomaly, bucket,
                   LN(eff_close / COALESCE(LAG(eff_close) OVER (PARTITION BY date, ticker ORDER BY bucket), day_first_open)) AS r_5m
            FROM filled_5m
        ),
        stock_ov AS (
            SELECT date, day_idx, ticker, in_index, is_corp_action_anomaly,
                   n_obs_buckets, gk_var, r_daily,
                   r_daily - LN(day_last_close / day_first_open) AS r_ov,
                   LN(day_high / day_low) AS intraday_range
            FROM stock_days
            WHERE r_daily IS NOT NULL
        ),
        mkt_5m AS (
            SELECT d.date, d.day_idx, d.bucket, AVG(d.r_5m) AS mkt_r_5m
            FROM dense_5m AS d
            JOIN stock_ov AS o USING (date, day_idx, ticker)
            WHERE d.in_index AND NOT d.is_corp_action_anomaly
            GROUP BY d.date, d.day_idx, d.bucket
        ),
        mkt_day AS (
            WITH intra_agg AS (
                SELECT date, day_idx,
                       SUM(mkt_r_5m * mkt_r_5m) AS mkt_rv_5m,
                       MAX(CASE WHEN ABS(mkt_r_5m) > 1e-12 THEN bucket ELSE 0 END) AS max_active_bucket
                FROM mkt_5m
                GROUP BY date, day_idx
            )
            SELECT o.date, o.day_idx,
                   AVG(o.r_ov) AS mkt_r_ov,
                   AVG(o.r_daily) AS mkt_r_daily,
                   ia.mkt_rv_5m, ia.max_active_bucket
            FROM stock_ov AS o
            JOIN intra_agg AS ia USING (date, day_idx)
            WHERE o.in_index AND NOT o.is_corp_action_anomaly
            GROUP BY o.date, o.day_idx, ia.mkt_rv_5m, ia.max_active_bucket
        ),
        excess_5m AS (
            SELECT d.date, d.day_idx, d.ticker, d.bucket, d.r_5m,
                   d.r_5m - m.mkt_r_5m AS rx_5m,
                   d.bucket <= md.max_active_bucket AS is_active_bucket
            FROM dense_5m AS d
            JOIN mkt_5m AS m USING (date, day_idx, bucket)
            JOIN mkt_day AS md USING (date, day_idx)
        )
        """

    def _base_cte(self) -> str:
        """组合单次查询所需的完整 CTE 流水线"""
        return f"""
        raw_5m AS ({self._raw_5m_sql()}),
        stock_days AS ({self._stock_days_sql()}),
        {self._stage2_ctes()}
        """

    @staticmethod
    def _panel_select_sql() -> str:
        """基于 stock_ov, mkt_day, excess_5m 生成日频高频统计表查询语句"""
        return """
        lagged_ex AS (
            SELECT *,
                   LAG(rx_5m) OVER (PARTITION BY date, ticker ORDER BY bucket) AS prev_rx_5m
            FROM excess_5m
        ),
        agg_5m AS (
            SELECT date, day_idx, ticker,
                   SUM(r_5m * r_5m) AS rv_5m,
                   SUM(rx_5m * rx_5m) AS rv_ex_5m,
                   (PI() / 2.0) * SUM(
                       CASE WHEN is_active_bucket AND bucket > 0
                            THEN ABS(rx_5m) * ABS(prev_rx_5m) ELSE 0.0 END
                   ) AS bpv_ex_5m,
                   SUM(CASE WHEN rx_5m > 0 THEN rx_5m * rx_5m ELSE 0.0 END) AS rs_pos_ex,
                   SUM(CASE WHEN rx_5m < 0 THEN rx_5m * rx_5m ELSE 0.0 END) AS rs_neg_ex,
                   SUM(CASE WHEN is_active_bucket THEN POWER(rx_5m, 3) ELSE 0.0 END) AS m3_ex,
                   SUM(CASE WHEN is_active_bucket THEN 1 ELSE 0 END) AS n_active_buckets
            FROM lagged_ex
            GROUP BY date, day_idx, ticker
        )
        SELECT o.date, CAST(o.day_idx AS INTEGER) AS day_idx, o.ticker,
               o.in_index, o.is_corp_action_anomaly, o.n_obs_buckets,
               o.gk_var,
               CASE WHEN o.is_corp_action_anomaly THEN NULL ELSE o.r_daily END AS r_daily,
               md.mkt_r_daily,
               CASE WHEN o.is_corp_action_anomaly THEN NULL ELSE o.r_daily - md.mkt_r_daily END AS rx_daily,
               CASE WHEN o.is_corp_action_anomaly THEN NULL ELSE o.r_ov - md.mkt_r_ov END AS rx_ov,
               CASE WHEN o.is_corp_action_anomaly THEN NULL ELSE POWER(o.r_ov - md.mkt_r_ov, 2) END AS ov_var_ex,
               a.rv_5m, a.rv_ex_5m, a.bpv_ex_5m,
               GREATEST(a.rv_ex_5m - a.bpv_ex_5m, 0.0) AS jump_ex_5m,
               a.rs_pos_ex, a.rs_neg_ex,
               CASE WHEN o.is_corp_action_anomaly THEN NULL ELSE a.rv_ex_5m + POWER(o.r_ov - md.mkt_r_ov, 2) END AS tot_var_ex,
               o.intraday_range,
               CASE
                   WHEN a.rv_ex_5m > 1e-12 AND a.n_active_buckets > 5
                   THEN SQRT(a.n_active_buckets) * a.m3_ex / POWER(a.rv_ex_5m, 1.5)
                   ELSE 0.0
               END AS rskew_ex,
               md.mkt_rv_5m
        FROM stock_ov AS o
        JOIN mkt_day AS md USING (date, day_idx)
        JOIN agg_5m AS a USING (date, day_idx, ticker)
        ORDER BY o.ticker, o.day_idx
        """

    @staticmethod
    def _bars_select_sql(start_date: str | None = None) -> str:
        """基于 stock_ov, mkt_day, excess_5m 生成 79 步路径查询语句"""
        date_filter = f"AND o.date >= DATE '{start_date}'" if start_date else ""
        return f"""
        valid_days AS (
            SELECT o.day_idx, o.ticker, o.r_ov - md.mkt_r_ov AS rx_ov
            FROM stock_ov AS o
            JOIN mkt_day AS md USING (date, day_idx)
            WHERE NOT o.is_corp_action_anomaly
            {date_filter}
        )
        SELECT CAST(day_idx AS SMALLINT) AS day_idx, ticker,
               CAST(0 AS TINYINT) AS step, CAST(rx_ov AS FLOAT) AS rx
        FROM valid_days
        UNION ALL
        SELECT CAST(e.day_idx AS SMALLINT), e.ticker,
               CAST(e.bucket + 1 AS TINYINT), CAST(e.rx_5m AS FLOAT)
        FROM excess_5m AS e
        SEMI JOIN valid_days AS v USING (day_idx, ticker)
        ORDER BY day_idx, ticker, step
        """

    def init_panel(self) -> pd.DataFrame:
        """聚合清洗后的日频高频统计表并保存至 self.panel

        Args:
            None: 使用初始化传入的 daily_df, minutes_df 与可选 calendar_df

        Returns:
            pd.DataFrame: 按 (ticker, day_idx) 升序的日频高频统计面板,
            已自动将 is_corp_action_anomaly 为 True 的行收益与含隔夜方差置空

        Raises:
            duckdb.Error: 输入表缺少必需列或 SQL 执行失败

        Example:
            >>> daily = pd.DataFrame({
            ...     "date": ["2024-01-02", "2024-01-03"],
            ...     "ticker": ["A", "A"],
            ...     "open": [100.0, 102.0],
            ...     "high": [102.0, 104.0],
            ...     "low": [99.0, 101.0],
            ...     "close": [101.0, 103.0],
            ...     "adj_close": [101.0, 103.0],
            ... })
            >>> mins = pd.DataFrame({
            ...     "datetime": pd.to_datetime(["2024-01-02 09:30", "2024-01-03 09:30", "2024-01-03 10:00"]),
            ...     "ticker": ["A", "A", "A"],
            ...     "open": [100.0, 102.0, 103.0],
            ...     "high": [101.0, 103.0, 104.0],
            ...     "low": [100.0, 102.0, 103.0],
            ...     "close": [101.0, 103.0, 103.0],
            ... })
            >>> panel = IntradayFactor(daily, mins).init_panel()
            >>> "rv_ex_5m" in panel.columns and len(panel) == 1
            True
        """
        with duckdb.connect() as con:
            self._register(con)
            df = con.execute(
                f"WITH {self._base_cte()}, {self._panel_select_sql()}"
            ).df()
        df["date"] = pd.to_datetime(df["date"])
        self.panel = df
        return df

    def init_path_bars(self, *, start_date: str | None = None) -> pd.DataFrame:
        """生成每天 1 格隔夜 + 78 格盘中 (共 79 步) 的超额收益路径并保存至 self.path_bars

        Args:
            start_date: 可选路径起始日期字符串 (YYYY-MM-DD), 为 None 时保留全部有效交易日

        Returns:
            pd.DataFrame: 按 (day_idx, ticker, step) 排序的路径表, 含 day_idx, ticker, step (0..78), rx

        Raises:
            duckdb.Error: 输入表缺少必需列或 SQL 执行失败

        Example:
            >>> daily = pd.DataFrame({
            ...     "date": ["2024-01-02", "2024-01-03"],
            ...     "ticker": ["A", "A"],
            ...     "open": [100.0, 102.0],
            ...     "high": [102.0, 104.0],
            ...     "low": [99.0, 101.0],
            ...     "close": [101.0, 103.0],
            ...     "adj_close": [101.0, 103.0],
            ... })
            >>> mins = pd.DataFrame({
            ...     "datetime": pd.to_datetime(["2024-01-02 09:30", "2024-01-03 09:30"]),
            ...     "ticker": ["A", "A"],
            ...     "open": [100.0, 102.0],
            ...     "high": [101.0, 103.0],
            ...     "low": [100.0, 102.0],
            ...     "close": [101.0, 103.0],
            ... })
            >>> len(IntradayFactor(daily, mins).init_path_bars())
            79
        """
        with duckdb.connect() as con:
            self._register(con)
            df = con.execute(
                f"WITH {self._base_cte()}, {self._bars_select_sql(start_date)}"
            ).df()
        self.path_bars = df
        return df

    def init_all(
        self, *, path_start_date: str | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """单次内存扫描同时计算日频高频统计面板与 79 步超额收益路径

        Args:
            path_start_date: 可选路径起始日期字符串 (YYYY-MM-DD), 默认 None

        Returns:
            tuple[pd.DataFrame, pd.DataFrame]: (panel, path_bars) 二元组

        Raises:
            duckdb.Error: 输入表缺少必需列或 SQL 执行失败

        Example:
            >>> daily = pd.DataFrame({
            ...     "date": ["2024-01-02", "2024-01-03"],
            ...     "ticker": ["A", "A"],
            ...     "open": [100.0, 102.0],
            ...     "high": [102.0, 104.0],
            ...     "low": [99.0, 101.0],
            ...     "close": [101.0, 103.0],
            ...     "adj_close": [101.0, 103.0],
            ... })
            >>> mins = pd.DataFrame({
            ...     "datetime": pd.to_datetime(["2024-01-02 09:30", "2024-01-03 09:30"]),
            ...     "ticker": ["A", "A"],
            ...     "open": [100.0, 102.0],
            ...     "high": [101.0, 103.0],
            ...     "low": [100.0, 102.0],
            ...     "close": [101.0, 103.0],
            ... })
            >>> panel, bars = IntradayFactor(daily, mins).init_all()
            >>> (len(panel), len(bars))
            (1, 79)
        """
        with duckdb.connect() as con:
            self._register(con)
            con.execute(f"CREATE TEMP TABLE raw_5m AS {self._raw_5m_sql()}")
            con.execute(f"CREATE TEMP TABLE stock_days AS {self._stock_days_sql()}")
            con.execute(
                """
                CREATE TEMP TABLE stock_ov AS
                SELECT date, day_idx, ticker, in_index, is_corp_action_anomaly,
                       n_obs_buckets, gk_var, r_daily,
                       r_daily - LN(day_last_close / day_first_open) AS r_ov,
                       LN(day_high / day_low) AS intraday_range
                FROM stock_days
                WHERE r_daily IS NOT NULL
                """
            )
            con.execute(
                """
                CREATE TEMP TABLE dense_5m AS
                WITH grid_5m AS (
                    SELECT sd.date, sd.day_idx, sd.ticker, sd.day_first_open,
                           sd.in_index, sd.is_corp_action_anomaly, b.bucket, r.b_close
                    FROM stock_days AS sd
                    CROSS JOIN (SELECT UNNEST(RANGE(0, 78)) AS bucket) AS b
                    LEFT JOIN raw_5m AS r
                      ON sd.date = r.date AND sd.ticker = r.ticker AND b.bucket = r.bucket
                ),
                filled_5m AS (
                    SELECT *,
                           COALESCE(
                               LAST_VALUE(b_close IGNORE NULLS) OVER (
                                   PARTITION BY date, ticker ORDER BY bucket
                                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                               ),
                               day_first_open
                           ) AS eff_close
                    FROM grid_5m
                )
                SELECT date, day_idx, ticker, in_index, is_corp_action_anomaly, bucket,
                       LN(eff_close / COALESCE(LAG(eff_close) OVER (PARTITION BY date, ticker ORDER BY bucket), day_first_open)) AS r_5m
                FROM filled_5m
                """
            )
            con.execute(
                """
                CREATE TEMP TABLE mkt_5m AS
                SELECT d.date, d.day_idx, d.bucket, AVG(d.r_5m) AS mkt_r_5m
                FROM dense_5m AS d
                JOIN stock_ov AS o USING (date, day_idx, ticker)
                WHERE d.in_index AND NOT d.is_corp_action_anomaly
                GROUP BY d.date, d.day_idx, d.bucket
                """
            )
            con.execute(
                """
                CREATE TEMP TABLE mkt_day AS
                WITH intra_agg AS (
                    SELECT date, day_idx,
                           SUM(mkt_r_5m * mkt_r_5m) AS mkt_rv_5m,
                           MAX(CASE WHEN ABS(mkt_r_5m) > 1e-12 THEN bucket ELSE 0 END) AS max_active_bucket
                    FROM mkt_5m
                    GROUP BY date, day_idx
                )
                SELECT o.date, o.day_idx,
                       AVG(o.r_ov) AS mkt_r_ov,
                       AVG(o.r_daily) AS mkt_r_daily,
                       ia.mkt_rv_5m, ia.max_active_bucket
                FROM stock_ov AS o
                JOIN intra_agg AS ia USING (date, day_idx)
                WHERE o.in_index AND NOT o.is_corp_action_anomaly
                GROUP BY o.date, o.day_idx, ia.mkt_rv_5m, ia.max_active_bucket
                """
            )
            con.execute(
                """
                CREATE TEMP TABLE excess_5m AS
                SELECT d.date, d.day_idx, d.ticker, d.bucket, d.r_5m,
                       d.r_5m - m.mkt_r_5m AS rx_5m,
                       d.bucket <= md.max_active_bucket AS is_active_bucket
                FROM dense_5m AS d
                JOIN mkt_5m AS m USING (date, day_idx, bucket)
                JOIN mkt_day AS md USING (date, day_idx)
                """
            )
            panel = con.execute(f"WITH {self._panel_select_sql()}").df()
            bars = con.execute(f"WITH {self._bars_select_sql(path_start_date)}").df()

        panel["date"] = pd.to_datetime(panel["date"])
        self.panel = panel
        self.path_bars = bars
        return panel, bars
