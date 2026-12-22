"""日频前视终点收益率, 未来实现波动率与可结算收益标签工具"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

__all__ = ["HorizonLabel"]


class HorizonLabel:
    """日频前视标签计算器, 按全局交易日历对齐到期日与未来窗口

    处理流程:
        1. init_panel() 通过内存 DuckDB 构建全局连续交易日历 self.calendar (优先使用 calendar_df),
           将 day_idx 写入 self.data 并记录最大交易日序号 _max_day_idx
        2. 后续前视标签方法通过内存 DuckDB SQL 按 day_idx 严格对齐未来窗口 (停牌缺日返回 NaN),
           并在读取收益/方差列时自动屏蔽 anomaly_col 标记的异常日

    方法:
        init_panel(): 初始化全局交易日历并映射 day_idx
        label_end(horizon): 计算计划到期交易日
        is_complete(horizon): 判断样本在全局交易日历内是否已完整到期
        future_simple_return(horizon): 计算未来 horizon 个交易日的简单收益率
        future_excess_return(benchmark_df, horizon): 计算相对基准指数的未来超额简单收益率
        future_log_return(ret, horizon): 要求连续无停牌无异常, 累计未来对数收益率
        future_realized_vol(var, horizon): 累计未来连续方差并开方得未来实现波动率
        settled_return(r_daily, horizon): 计算可结算总收益 (首次遇到缺失或异常日即退出持有现金)
    """

    def __init__(
        self,
        daily_df: pd.DataFrame,
        calendar_df: pd.DataFrame | None = None,
        *,
        anomaly_col: str | None = "is_corp_action_anomaly",
    ) -> None:
        self._orig_index = daily_df.index
        self.calendar_df = calendar_df
        self.anomaly_col = (
            anomaly_col if anomaly_col and anomaly_col in daily_df.columns else None
        )
        self.data = daily_df.copy()
        self.calendar: pd.DataFrame | None = None
        self._max_day_idx = 0

        if "day_idx" in self.data.columns and calendar_df is None:
            self.data["date"] = pd.to_datetime(self.data["date"])
            cal = (
                self.data[["date", "day_idx"]]
                .dropna(subset=["day_idx"])
                .drop_duplicates()
                .sort_values("day_idx")
                .reset_index(drop=True)
            )
            cal["day_idx"] = cal["day_idx"].astype(np.int32)
            self.calendar = cal
            self._max_day_idx = int(cal["day_idx"].max()) if len(cal) else 0

    def init_panel(self) -> pd.DataFrame:
        """初始化全局交易日历并映射 day_idx 到 self.data

        Args:
            None: 使用初始化传入的 daily_df 与可选 calendar_df

        Returns:
            pd.DataFrame: 保持原始索引且包含 day_idx 列的面板

        Raises:
            KeyError: 输入面板缺少 date 列
            duckdb.Error: SQL 执行失败

        Example:
            >>> df = pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "ticker": ["A", "A"]})
            >>> HorizonLabel(df).init_panel()["day_idx"].tolist()
            [1, 2]
        """
        dates_src = pd.DataFrame({"date": self.data["date"].to_numpy()})
        with duckdb.connect() as con:
            con.register("dates_src", dates_src)
            if self.calendar_df is not None:
                con.register("calendar_df", self.calendar_df)
                where_open = (
                    "WHERE is_open" if "is_open" in self.calendar_df.columns else ""
                )
                cal = con.execute(
                    f"""
                    SELECT date,
                           CAST(ROW_NUMBER() OVER (ORDER BY date) AS INTEGER) AS day_idx
                    FROM (
                        SELECT DISTINCT CAST(date AS DATE) AS date
                        FROM calendar_df
                        {where_open}
                    )
                    ORDER BY day_idx
                    """
                ).df()
            elif "day_idx" in self.data.columns:
                existing = pd.DataFrame(
                    {
                        "date": self.data["date"].to_numpy(),
                        "day_idx": self.data["day_idx"].to_numpy(),
                    }
                )
                con.register("existing", existing)
                cal = con.execute(
                    """
                    SELECT DISTINCT CAST(date AS DATE) AS date,
                                    CAST(day_idx AS INTEGER) AS day_idx
                    FROM existing
                    WHERE day_idx IS NOT NULL
                    ORDER BY day_idx
                    """
                ).df()
            else:
                cal = con.execute(
                    """
                    SELECT date,
                           CAST(ROW_NUMBER() OVER (ORDER BY date) AS INTEGER) AS day_idx
                    FROM (SELECT DISTINCT CAST(date AS DATE) AS date FROM dates_src)
                    ORDER BY day_idx
                    """
                ).df()

        cal["date"] = pd.to_datetime(cal["date"])
        cal["day_idx"] = cal["day_idx"].astype(np.int32)
        self.calendar = cal
        self._max_day_idx = int(cal["day_idx"].max()) if len(cal) else 0

        self.data["date"] = pd.to_datetime(self.data["date"])
        if self.calendar_df is not None or "day_idx" not in self.data.columns:
            day_map = pd.Series(cal["day_idx"].to_numpy(), index=cal["date"])
            self.data["day_idx"] = self.data["date"].map(day_map)
        return self.data

    def _ensure_init(self) -> None:
        """若尚未建立日历映射则先执行 init_panel"""
        if self.calendar is None:
            self.init_panel()

    def _extract_col_df(
        self, col_or_series: pd.Series | str, *, mask_anomaly: bool
    ) -> pd.DataFrame:
        """提取目标列并按需屏蔽异常日, 生成用于内存 DuckDB 查询的轻量表"""
        self._ensure_init()
        raw = (
            self.data[col_or_series]
            if isinstance(col_or_series, str)
            else col_or_series.reindex(self._orig_index)
        )
        vals = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=np.float64)
        if mask_anomaly and self.anomaly_col is not None:
            vals = np.where(self.data[self.anomaly_col].to_numpy(dtype=bool), np.nan, vals)
        df = pd.DataFrame(
            {
                "_row_id": np.arange(len(self.data), dtype=np.int64),
                "day_idx": self.data["day_idx"].to_numpy(),
                "val": vals,
            }
        )
        if "ticker" in self.data.columns:
            df["ticker"] = self.data["ticker"].to_numpy()
        return df

    def label_end(self, horizon: int = 5, *, name: str | None = None) -> pd.Series:
        """按全局交易日历计算计划到期交易日

        Args:
            horizon: 正整数交易日数, 默认 5
            name: 自定义列名, 默认 f"label_end_{horizon}d"

        Returns:
            pd.Series: 原索引到期日期序列, 超出日历末尾时为 NaT

        Raises:
            ValueError: horizon 非正

        Example:
            >>> df = pd.DataFrame({"date": ["2025-03-07", "2025-03-10"], "ticker": "A"})
            >>> hl = HorizonLabel(df)
            >>> _ = hl.init_panel()
            >>> hl.label_end(1).iloc[0]
            Timestamp('2025-03-10 00:00:00')
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        self._ensure_init()
        assert self.calendar is not None
        date_map = pd.Series(
            self.calendar["date"].to_numpy(), index=self.calendar["day_idx"]
        )
        out = (self.data["day_idx"] + horizon).map(date_map)
        return pd.Series(out.to_numpy(), index=self._orig_index, name=name or f"label_end_{horizon}d")

    def is_complete(self, horizon: int = 5, *, name: str | None = None) -> pd.Series:
        """判断样本在全局交易日历内是否已完整到期

        Args:
            horizon: 正整数交易日数, 默认 5
            name: 自定义列名, 默认 f"is_complete_{horizon}d"

        Returns:
            pd.Series: 原索引布尔序列

        Raises:
            ValueError: horizon 非正

        Example:
            >>> df = pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "ticker": "A"})
            >>> hl = HorizonLabel(df)
            >>> _ = hl.init_panel()
            >>> hl.is_complete(1).tolist()
            [True, False]
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        self._ensure_init()
        flag = ((self.data["day_idx"] + horizon) <= self._max_day_idx).fillna(False)
        return pd.Series(
            flag.to_numpy(dtype=bool),
            index=self._orig_index,
            name=name or f"is_complete_{horizon}d",
        )

    def future_simple_return(
        self,
        horizon: int = 1,
        *,
        price_col: str = "adj_close",
        name: str | None = None,
    ) -> pd.Series:
        """计算未来 horizon 个交易日的简单收益率

        Args:
            horizon: 正整数交易日数, 默认 1
            price_col: 价格列名, 默认 "adj_close"
            name: 自定义列名, 默认 f"future_return_{horizon}d"

        Returns:
            pd.Series: 原索引未来简单收益率序列

        Raises:
            ValueError: horizon 非正
            KeyError: 缺少价格列

        Example:
            >>> df = pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "ticker": "A", "adj_close": [100.0, 110.0]})
            >>> hl = HorizonLabel(df)
            >>> _ = hl.init_panel()
            >>> hl.future_simple_return(1).round(6).tolist()
            [0.1, nan]
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        src = self._extract_col_df(price_col, mask_anomaly=False)
        has_ticker = "ticker" in src.columns
        t_sel = "ticker," if has_ticker else ""
        t_join = "f.ticker = b.ticker AND " if has_ticker else ""
        sql = f"""
        WITH base AS (
            SELECT _row_id, {t_sel} CAST(day_idx AS INTEGER) AS day_idx,
                   CASE WHEN isfinite(val) THEN val ELSE NULL END AS val
            FROM src
        ),
        lookup AS (
            SELECT {t_sel} day_idx, val
            FROM base
            WHERE day_idx IS NOT NULL AND val IS NOT NULL
        )
        SELECT CASE WHEN b.val != 0 THEN f.val / b.val - 1.0 ELSE NULL END AS val
        FROM base AS b
        LEFT JOIN lookup AS f
          ON {t_join}f.day_idx = b.day_idx + {horizon}
        ORDER BY b._row_id
        """
        with duckdb.connect() as con:
            con.register("src", src)
            vals = con.execute(sql).df()["val"].to_numpy(dtype=np.float64)
        return pd.Series(vals, index=self._orig_index, name=name or f"future_return_{horizon}d")

    def future_excess_return(
        self,
        benchmark_df: pd.DataFrame,
        horizon: int = 1,
        *,
        price_col: str = "adj_close",
        benchmark_col: str = "close",
        name: str | None = None,
    ) -> pd.Series:
        """计算未来 horizon 个交易日个股相对基准指数的超额简单收益率

        Args:
            benchmark_df: 基准指数 DataFrame, 含 date 与 benchmark_col 列
            horizon: 正整数交易日数, 默认 1
            price_col: 个股价格列名, 默认 "adj_close"
            benchmark_col: 基准点位列名, 默认 "close"
            name: 自定义列名, 默认 f"excess_return_{horizon}d"

        Returns:
            pd.Series: 原索引未来超额简单收益率序列

        Raises:
            ValueError: horizon 非正
            KeyError: 缺少必需列

        Example:
            >>> px = pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "ticker": "A", "adj_close": [100.0, 110.0]})
            >>> sp = pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "close": [200.0, 210.0]})
            >>> hl = HorizonLabel(px)
            >>> _ = hl.init_panel()
            >>> hl.future_excess_return(sp, 1).round(6).tolist()
            [0.05, nan]
        """
        stock_ret = self.future_simple_return(horizon, price_col=price_col)
        end_dates = self.label_end(horizon)
        pairs = pd.DataFrame(
            {
                "_row_id": np.arange(len(self.data), dtype=np.int64),
                "start_date": self.data["date"].to_numpy(),
                "end_date": end_dates.to_numpy(),
                "stock_ret": stock_ret.to_numpy(dtype=np.float64),
            }
        )
        bench = pd.DataFrame(
            {
                "date": benchmark_df["date"].to_numpy(),
                "px": pd.to_numeric(
                    benchmark_df[benchmark_col], errors="coerce"
                ).to_numpy(dtype=np.float64),
            }
        )
        sql = """
        WITH b AS (
            SELECT CAST(date AS DATE) AS date,
                   CASE WHEN isfinite(px) THEN px ELSE NULL END AS px
            FROM bench
        )
        SELECT CASE
                   WHEN bs.px > 0 AND be.px IS NOT NULL
                   THEN p.stock_ret - (be.px / bs.px - 1.0)
                   ELSE NULL
               END AS val
        FROM pairs AS p
        LEFT JOIN b AS bs ON CAST(p.start_date AS DATE) = bs.date
        LEFT JOIN b AS be ON CAST(p.end_date AS DATE) = be.date
        ORDER BY p._row_id
        """
        with duckdb.connect() as con:
            con.register("pairs", pairs)
            con.register("bench", bench)
            vals = con.execute(sql).df()["val"].to_numpy(dtype=np.float64)
        return pd.Series(vals, index=self._orig_index, name=name or f"excess_return_{horizon}d")

    def future_log_return(
        self,
        ret: pd.Series | str = "rx_daily",
        horizon: int = 5,
        *,
        name: str | None = None,
    ) -> pd.Series:
        """要求未来连续 horizon 个交易日无停牌无异常, 累计未来对数收益率

        Args:
            ret: 单日对数收益率 Series 或 data 中的列名, 默认 "rx_daily"
            horizon: 持有期交易日数, 默认 5
            name: 自定义列名, 默认 f"y_{horizon}d"

        Returns:
            pd.Series: 原索引未来累计对数收益率序列

        Raises:
            ValueError: horizon 非正

        Example:
            >>> df = pd.DataFrame({"date": pd.date_range("2024-01-02", periods=3), "ticker": "A", "rx_daily": [0.0, 0.01, 0.02]})
            >>> hl = HorizonLabel(df)
            >>> _ = hl.init_panel()
            >>> hl.future_log_return(horizon=2).round(4).tolist()
            [0.03, nan, nan]
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        src = self._extract_col_df(ret, mask_anomaly=True)
        has_ticker = "ticker" in src.columns
        t_sel = "ticker," if has_ticker else ""
        t_join = "f.ticker = b.ticker AND " if has_ticker else ""
        sql = f"""
        WITH base AS (
            SELECT _row_id, {t_sel} CAST(day_idx AS INTEGER) AS day_idx,
                   CASE WHEN isfinite(val) THEN val ELSE NULL END AS val
            FROM src
        ),
        lookup AS (
            SELECT {t_sel} day_idx, val
            FROM base
            WHERE day_idx IS NOT NULL AND val IS NOT NULL
        ),
        agg AS (
            SELECT b._row_id, SUM(f.val) AS y
            FROM base AS b
            JOIN lookup AS f
              ON {t_join}f.day_idx BETWEEN b.day_idx + 1 AND b.day_idx + {horizon}
            GROUP BY b._row_id
            HAVING COUNT(*) = {horizon}
        )
        SELECT a.y AS val
        FROM base AS b
        LEFT JOIN agg AS a USING (_row_id)
        ORDER BY b._row_id
        """
        with duckdb.connect() as con:
            con.register("src", src)
            vals = con.execute(sql).df()["val"].to_numpy(dtype=np.float64)
        return pd.Series(vals, index=self._orig_index, name=name or f"y_{horizon}d")

    def future_realized_vol(
        self,
        var: pd.Series | str = "tot_var_ex",
        horizon: int = 5,
        *,
        name: str | None = None,
    ) -> pd.Series:
        """累计未来连续 horizon 个交易日的方差并开方, 计算未来实现波动率

        Args:
            var: 单日方差 Series 或 data 中的列名, 默认 "tot_var_ex"
            horizon: 持有期交易日数, 默认 5
            name: 自定义列名, 默认 f"fut_vol_{horizon}d"

        Returns:
            pd.Series: 原索引未来实现波动率序列

        Raises:
            ValueError: horizon 非正

        Example:
            >>> df = pd.DataFrame({"date": pd.date_range("2024-01-02", periods=3), "ticker": "A", "tot_var_ex": [0.0, 0.0002, 0.0002]})
            >>> hl = HorizonLabel(df)
            >>> _ = hl.init_panel()
            >>> hl.future_realized_vol(horizon=2).round(4).tolist()
            [0.02, nan, nan]
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        src = self._extract_col_df(var, mask_anomaly=True)
        has_ticker = "ticker" in src.columns
        t_sel = "ticker," if has_ticker else ""
        t_join = "f.ticker = b.ticker AND " if has_ticker else ""
        sql = f"""
        WITH base AS (
            SELECT _row_id, {t_sel} CAST(day_idx AS INTEGER) AS day_idx,
                   CASE WHEN isfinite(val) THEN val ELSE NULL END AS val
            FROM src
        ),
        lookup AS (
            SELECT {t_sel} day_idx, val
            FROM base
            WHERE day_idx IS NOT NULL AND val IS NOT NULL
        ),
        agg AS (
            SELECT b._row_id,
                   SQRT(GREATEST(SUM(GREATEST(f.val, 0.0)), 1e-8)) AS y
            FROM base AS b
            JOIN lookup AS f
              ON {t_join}f.day_idx BETWEEN b.day_idx + 1 AND b.day_idx + {horizon}
            GROUP BY b._row_id
            HAVING COUNT(*) = {horizon}
        )
        SELECT a.y AS val
        FROM base AS b
        LEFT JOIN agg AS a USING (_row_id)
        ORDER BY b._row_id
        """
        with duckdb.connect() as con:
            con.register("src", src)
            vals = con.execute(sql).df()["val"].to_numpy(dtype=np.float64)
        return pd.Series(vals, index=self._orig_index, name=name or f"fut_vol_{horizon}d")

    def settled_return(
        self,
        r_daily: pd.Series | str = "r_daily",
        horizon: int = 5,
    ) -> pd.DataFrame:
        """计算未来 horizon 日可结算总收益, 首次遇到缺失或异常日即退出持有现金

        Args:
            r_daily: 单日对数总收益 Series 或列名, 默认 "r_daily"
            horizon: 持有期交易日数, 默认 5

        Returns:
            pd.DataFrame: 原索引宽表, 含 ret_tot_{h}d, settled_ret_{h}d,
            estimated_exit, is_complete_{h}d

        Raises:
            ValueError: horizon 非正

        Example:
            >>> df = pd.DataFrame({"date": pd.date_range("2024-01-02", periods=3), "ticker": "A", "r_daily": [0.0, np.log(1.1), np.nan]})
            >>> hl = HorizonLabel(df)
            >>> _ = hl.init_panel()
            >>> out = hl.settled_return(horizon=2)
            >>> round(float(out["settled_ret_2d"].iloc[0]), 4), bool(out["estimated_exit"].iloc[0])
            (0.1, True)
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        src = self._extract_col_df(r_daily, mask_anomaly=True)
        has_ticker = "ticker" in src.columns
        t_sel = "ticker," if has_ticker else ""
        t_join = "f.ticker = b.ticker AND " if has_ticker else ""
        sql = f"""
        WITH base AS (
            SELECT _row_id, {t_sel} CAST(day_idx AS INTEGER) AS day_idx,
                   CASE WHEN isfinite(val) THEN val ELSE NULL END AS val
            FROM src
        ),
        lookup AS (
            SELECT {t_sel} day_idx, val
            FROM base
            WHERE day_idx IS NOT NULL AND val IS NOT NULL
        ),
        steps AS (
            SELECT b._row_id,
                   CAST(s.k AS INTEGER) AS k,
                   f.val,
                   COALESCE(b.day_idx + {horizon} <= {self._max_day_idx}, FALSE) AS is_comp
            FROM base AS b
            CROSS JOIN range(1, {horizon + 1}) AS s(k)
            LEFT JOIN lookup AS f
              ON {t_join}f.day_idx = b.day_idx + CAST(s.k AS INTEGER)
        ),
        row_miss AS (
            SELECT _row_id,
                   ANY_VALUE(is_comp) AS is_comp,
                   MIN(k) FILTER (WHERE val IS NULL) AS first_miss
            FROM steps
            GROUP BY _row_id
        ),
        agg AS (
            SELECT s._row_id,
                   rm.is_comp,
                   rm.first_miss IS NULL AS all_valid,
                   SUM(CASE WHEN s.k < COALESCE(rm.first_miss, {horizon + 1}) THEN s.val ELSE 0.0 END) AS fut_r
            FROM steps AS s
            JOIN row_miss AS rm USING (_row_id)
            GROUP BY s._row_id, rm.is_comp, rm.first_miss
        )
        SELECT fut_r, all_valid, is_comp
        FROM agg
        ORDER BY _row_id
        """
        with duckdb.connect() as con:
            con.register("src", src)
            raw = con.execute(sql).df()

        fut_r = raw["fut_r"].to_numpy(dtype=np.float64)
        all_valid = raw["all_valid"].to_numpy(dtype=bool)
        complete = raw["is_comp"].to_numpy(dtype=bool)
        return pd.DataFrame(
            {
                f"ret_tot_{horizon}d": np.where(complete & all_valid, np.expm1(fut_r), np.nan),
                f"settled_ret_{horizon}d": np.where(complete, np.expm1(fut_r), np.nan),
                "estimated_exit": complete & ~all_valid,
                f"is_complete_{horizon}d": complete,
            },
            index=self._orig_index,
        )
