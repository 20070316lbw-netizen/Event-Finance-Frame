"""基于 DuckDB Relation 的日频与分钟高频聚合工具"""

from __future__ import annotations

import duckdb

from .price import ANOMALY_RET_THRESHOLD

__all__ = ["IntradayFactor"]


class IntradayFactor:
    """分钟线 DuckDB 惰性聚合器, 返回原生 DuckDBPyRelation 不创建临时表

    主要作用:
        在 DuckDB 中通过 _base_cte() 把日频价格与 1 分钟行情对齐、重采样为
        美股常规盘 78 个 5 分钟格子并反推隔夜收益, 计算相对等权市场的超额收益路径。
        注意: 所有公开方法返回惰性 Relation, 实际取数据需调用 .df() / .fetchall()。

    方法:
        daily_prices(only_tracked=False): 对齐交易日历的日频 OHLC 与复权收盘价
        daily_stats(): 聚合日频高频统计量 (RV, BPV, Jump, 半方差, 偏度, 隔夜收益等)
        path_bars(path_start_date=None): 生成每天 1 格隔夜 + 78 格盘中 (共 79 步) 的超额收益路径
        _base_cte(): 内部公共 CTE 流水线, 统一构建日频基准、5 分钟稠密网格与市场超额收益
    """

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        start_date: str,
        end_date: str,
        *,
        anomaly_threshold: float = ANOMALY_RET_THRESHOLD,
    ) -> None:
        self.con = con
        self.start_date = start_date
        self.end_date = end_date
        self.anomaly_threshold = float(anomaly_threshold)

    def _base_cte(self) -> str:
        """构建日频与 5 分钟高频超额收益的公共 DuckDB CTE 流水线

        cal -> tracked_tickers -> daily_base -> daily_px
            cal: 从 market_calendar 表过滤出区间内的开盘日期, 用 ROW_NUMBER() 给每一个交易日编一个连续整数 day_idx 用于判断是否相邻交易日
            tracked_tickers: 从 mb.bars_1m 表提取分钟线覆盖的股票列表
            daily_base & daily_px: 把日频 prices 表和交易日历对齐, 用 LAG 提取前一天复权收盘价, 计算:
                r_daily: 相邻交易日的复权对数收益 (停牌缺日或非正价为 NULL)
                gk_var: 日频 Garman-Klass 高低开收盘方差 (下界截断为 0)
                is_corp_action_anomaly: |r_daily| > anomaly_threshold (默认 1.2) 的疑似未复权异常日标记

        raw_5m -> stock_days -> grid_5m -> filled_5m -> dense_5m
            raw_5m: 只取美股常规盘 09:30-15:59 (换算成分钟是 570-959), 按 5 分钟切分成 bucket 0..77 共 78 格并聚合 OHLC 与成分股标记
            stock_days: 把 raw_5m 按 (date, ticker) 汇总首开/末收/最高/最低与有效格数, 并关联 daily_px
            grid_5m: 对每个 (stock_day) 与 bucket 0..77 做 CROSS JOIN 展开完整 78 格, 左连 raw_5m
            filled_5m: 对缺失分钟格用 LAST_VALUE(b_close IGNORE NULLS) 向前填充, 开盘初仍缺失则用 day_first_open 兜底
            dense_5m: 在填满的 78 格收盘价上计算相邻 5 分钟对数收益 r_5m

        stock_ov:
            r_ov = r_daily - LN(day_last_close / day_first_open)
            拿日频复权对数总收益减去盘中对数收益反推隔夜, 保证 隔夜 + 78 格盘中 ≡ 日频总收益;
            同时计算盘中对数振幅 intraday_range

        mkt_5m -> mkt_day -> excess_5m:
            mkt_5m: 仅用成分股且非异常日, 按 (date, day_idx, bucket) 求等权平均 5 分钟市场收益 mkt_r_5m
            mkt_day: 计算等权市场隔夜/日频收益 (mkt_r_ov, mkt_r_daily)、市场已实现方差 mkt_rv_5m 及当日最后活跃格 max_active_bucket
            excess_5m: 个股 5 分钟收益减去市场均值得到超额收益 rx_5m, 并标记是否位于活跃交易时段 is_active_bucket
        """
        return f"""
        cal AS (
            SELECT date,
                   CAST(ROW_NUMBER() OVER (ORDER BY date) AS INTEGER) AS day_idx
            FROM market_calendar
            WHERE is_open
              AND date BETWEEN DATE '{self.start_date}' AND DATE '{self.end_date}'
        ),
        tracked_tickers AS (
            SELECT DISTINCT ticker FROM mb.bars_1m
        ),
        daily_base AS (
            SELECT p.date, c.day_idx, p.ticker, p.open, p.high, p.low, p.close, p.adj_close,
                   LAG(p.adj_close) OVER (PARTITION BY p.ticker ORDER BY c.day_idx) AS prev_adj,
                   LAG(c.day_idx) OVER (PARTITION BY p.ticker ORDER BY c.day_idx) AS prev_day_idx
            FROM prices AS p
            JOIN cal AS c USING (date)
            SEMI JOIN tracked_tickers AS t USING (ticker)
        ),
        daily_px AS (
            SELECT date, day_idx, ticker,
                   CASE
                       WHEN prev_day_idx = day_idx - 1 AND adj_close > 0 AND prev_adj > 0
                       THEN LN(adj_close / prev_adj)
                       ELSE NULL
                   END AS r_daily,
                   CASE
                       WHEN open > 0 AND close > 0 AND low > 0 AND high >= low
                       THEN GREATEST(
                           0.5 * POWER(LN(high / low), 2)
                           - (2.0 * LN(2.0) - 1.0) * POWER(LN(close / open), 2),
                           0.0
                       )
                       ELSE NULL
                   END AS gk_var,
                   CASE
                       WHEN prev_day_idx = day_idx - 1 AND adj_close > 0 AND prev_adj > 0
                       THEN ABS(LN(adj_close / prev_adj)) > {self.anomaly_threshold}
                       ELSE FALSE
                   END AS is_corp_action_anomaly
            FROM daily_base
        ),
        raw_5m AS (
            SELECT CAST(datetime AS DATE) AS date,
                   ticker,
                   CAST(FLOOR((HOUR(datetime) * 60 + MINUTE(datetime) - 570) / 5) AS INTEGER) AS bucket,
                   arg_min(open, datetime) AS b_open,
                   arg_max(close, datetime) AS b_close,
                   MAX(high) AS b_high,
                   MIN(low) AS b_low,
                   BOOL_OR(spell_id IS NOT NULL) AS in_index
            FROM mb.bars_1m
            WHERE datetime >= TIMESTAMP '{self.start_date} 09:30:00'
              AND datetime < TIMESTAMP '{self.end_date} 23:59:59'
              AND open > 0 AND close > 0
              AND HOUR(datetime) * 60 + MINUTE(datetime) BETWEEN 570 AND 959
            GROUP BY ALL
        ),
        stock_days AS (
            SELECT r.date, d.day_idx, r.ticker,
                   arg_min(r.b_open, r.bucket) AS day_first_open,
                   arg_max(r.b_close, r.bucket) AS day_last_close,
                   MAX(r.b_high) AS day_high,
                   MIN(r.b_low) AS day_low,
                   COUNT(*) AS n_obs_buckets,
                   BOOL_OR(r.in_index) AS in_index,
                   d.r_daily, d.gk_var,
                   COALESCE(d.is_corp_action_anomaly, FALSE) AS is_corp_action_anomaly
            FROM raw_5m AS r
            JOIN daily_px AS d USING (date, ticker)
            GROUP BY r.date, d.day_idx, r.ticker, d.r_daily, d.gk_var, d.is_corp_action_anomaly
        ),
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

    def daily_prices(self, *, only_tracked: bool = False) -> duckdb.DuckDBPyRelation:
        """对齐交易日历

        Args:
            only_tracked: 是否仅保留 mb.bars_1m 覆盖的股票, 默认 False

        Returns:
            duckdb.DuckDBPyRelation: 按 (ticker, day_idx) 升序的日频行情关系, 含
            date, day_idx, ticker, open, high, low, close, adj_close

        Raises:
            duckdb.Error: 缺少表或查询失败

        Example:
            >>> with duckdb.connect() as con:
            ...     _ = con.execute("CREATE TABLE market_calendar(date DATE, is_open BOOLEAN)")
            ...     _ = con.execute("CREATE TABLE prices(date DATE, ticker VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, adj_close DOUBLE)")
            ...     _ = con.execute("INSERT INTO market_calendar VALUES ('2024-01-02', TRUE)")
            ...     _ = con.execute("INSERT INTO prices VALUES ('2024-01-02', 'A', 10, 11, 9, 10, 10)")
            ...     IntradayFactor(con, "2024-01-01", "2024-01-31").daily_prices().fetchall()[0][1:3]
            (1, 'A')
        """
        semi = (
            "SEMI JOIN (SELECT DISTINCT ticker FROM mb.bars_1m) AS t USING (ticker)"
            if only_tracked
            else ""
        )
        return self.con.sql(
            f"""
            WITH cal AS (
                SELECT date,
                       CAST(ROW_NUMBER() OVER (ORDER BY date) AS INTEGER) AS day_idx
                FROM market_calendar
                WHERE is_open
                  AND date BETWEEN DATE '{self.start_date}' AND DATE '{self.end_date}'
            )
            SELECT p.date, c.day_idx, p.ticker, p.open, p.high, p.low, p.close, p.adj_close
            FROM prices AS p
            JOIN cal AS c USING (date)
            {semi}
            ORDER BY p.ticker, c.day_idx
            """
        )

    def daily_stats(self) -> duckdb.DuckDBPyRelation:
        """将常规盘切分成 78 个 5分钟并反推隔夜收益, 聚合日频高频统计 (RV, BPV, Jump, 半方差, 偏度, 振幅, 隔夜收益/方差等), 注意取数据要加 .df()

        Args:
            None: 使用初始化传入的 con, start_date, end_date

        Returns:
            duckdb.DuckDBPyRelation: 按 (ticker, day_idx) 升序的日频高频统计惰性关系, 含:
            - 主键与标记: date, day_idx, ticker, in_index, is_corp_action_anomaly, n_obs_buckets
            - 日频与隔夜: gk_var, r_daily, mkt_r_daily, rx_daily, rx_ov, ov_var_ex
            - 波动与跳跃: rv_5m, rv_ex_5m, bpv_ex_5m, jump_ex_5m, rs_pos_ex, rs_neg_ex, tot_var_ex
            - 振幅偏度与市场: intraday_range, rskew_ex, mkt_rv_5m

        Raises:
            duckdb.Error: 缺少日频或分钟表

        Example:
            >>> con = duckdb.connect("data/lab.duckdb", read_only=True)  # doctest: +SKIP
            >>> _ = con.execute("ATTACH 'data/minute_bars.duckdb' AS mb (READ_ONLY)")  # doctest: +SKIP
            >>> rel = IntradayFactor(con, "2024-01-02", "2024-01-31").daily_stats()  # doctest: +SKIP
            >>> "rv_ex_5m" in rel.columns  # doctest: +SKIP
            True
        """
        return self.con.sql(
            f"""
            WITH {self._base_cte()},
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
                   o.gk_var, o.r_daily, md.mkt_r_daily,
                   o.r_daily - md.mkt_r_daily AS rx_daily,
                   o.r_ov - md.mkt_r_ov AS rx_ov,
                   POWER(o.r_ov - md.mkt_r_ov, 2) AS ov_var_ex,
                   a.rv_5m, a.rv_ex_5m, a.bpv_ex_5m,
                   GREATEST(a.rv_ex_5m - a.bpv_ex_5m, 0.0) AS jump_ex_5m,
                   a.rs_pos_ex, a.rs_neg_ex,
                   a.rv_ex_5m + POWER(o.r_ov - md.mkt_r_ov, 2) AS tot_var_ex,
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
        )

    def path_bars(
        self, *, path_start_date: str | None = None
    ) -> duckdb.DuckDBPyRelation:
        """生成 一个隔夜 + 78个盘中 的超额收益路径

        Args:
            path_start_date: 路径起始日期, 默认等于 start_date

        Returns:
            duckdb.DuckDBPyRelation: 含 day_idx, ticker, step (0=隔夜 rx_ov, 1..78=盘中 5 分钟 rx_5m), rx 的惰性关系

        Raises:
            duckdb.Error: 缺少日频或分钟表

        Example:
            >>> con = duckdb.connect("data/lab.duckdb", read_only=True)  # doctest: +SKIP
            >>> _ = con.execute("ATTACH 'data/minute_bars.duckdb' AS mb (READ_ONLY)")  # doctest: +SKIP
            >>> bars = IntradayFactor(con, "2024-01-02", "2024-01-31").path_bars()  # doctest: +SKIP
            >>> bars.columns  # doctest: +SKIP
            ['day_idx', 'ticker', 'step', 'rx']
        """
        cutoff = path_start_date or self.start_date
        return self.con.sql(
            f"""
            WITH {self._base_cte()},
            valid_days AS (
                SELECT o.day_idx, o.ticker, o.r_ov - md.mkt_r_ov AS rx_ov
                FROM stock_ov AS o
                JOIN mkt_day AS md USING (date, day_idx)
                WHERE o.date >= DATE '{cutoff}'
                  AND NOT o.is_corp_action_anomaly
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
        )
