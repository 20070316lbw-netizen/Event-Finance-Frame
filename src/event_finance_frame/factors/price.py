"""日频量价与横截面因子工具"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

__all__ = ["ANOMALY_RET_THRESHOLD", "PriceFactor"]

ANOMALY_RET_THRESHOLD = 1.2


class PriceFactor:
    """日频量价与横截面因子计算器

    处理流程:
        1. init_panel() 通过内存 DuckDB 补齐交易日序号 day_idx, 严格相邻交易日对数收益率 r_daily,
           疑似未复权异常标记 is_corp_action_anomaly (并屏蔽异常日), 市场等权收益 mkt_r_daily,
           超额对数收益 rx_daily 与 Garman-Klass 方差 gk_var (已有列默认保留不被覆盖)
        2. 后续因子方法基于 self.data 计算动量, 波动率, 下行波动率, GK 波动率, EWMA 波动率与横截面离散度

    方法:
        init_panel(): 初始化并补齐日频基础收益, 市场收益与异常屏蔽标记
        price_momentum(): 按交易日历错位计算价格动量
        rolling_return(): 滚动累计对数收益率
        rolling_volatility(): 滚动收益率标准差
        downside_volatility(): 负收益半方差开方的下行波动率
        gk_volatility(): 滚动 Garman-Klass 日尺度波动率
        ewma_volatility(): 平方收益的 EWMA 波动率
        cross_sectional_dispersion(): 每日横截面超额收益标准差的滚动均值
    """

    def __init__(
        self,
        daily_df: pd.DataFrame,
        calendar_df: pd.DataFrame | None = None,
        *,
        price_col: str = "adj_close",
        anomaly_threshold: float = ANOMALY_RET_THRESHOLD,
    ) -> None:
        self._orig_index = daily_df.index
        self.calendar_df = calendar_df
        self.price_col = price_col
        self.anomaly_threshold = float(anomaly_threshold)
        self.data = daily_df.copy()

    def _align(self, s: pd.Series, name: str) -> pd.Series:
        """将排序后的序列还原到输入数据的原始索引并命名"""
        out = s.reindex(self._orig_index) if not s.index.equals(self._orig_index) else s
        return out.rename(name)

    def _sorted_work(self) -> pd.DataFrame:
        """按 (ticker, day_idx/date) 稳定排序用于滚动计算"""
        sort_cols = [c for c in ("ticker", "day_idx", "date") if c in self.data.columns]
        if "day_idx" in sort_cols and "date" in sort_cols:
            sort_cols.remove("date")
        return (
            self.data.sort_values(sort_cols, kind="mergesort")
            if sort_cols
            else self.data
        )

    @staticmethod
    def _roll(
        work: pd.DataFrame,
        s: pd.Series,
        window: int,
        agg: str,
        min_periods: int | None = None,
    ) -> pd.Series:
        """按股票分组 (若有 ticker 列) 执行滚动窗口聚合"""
        mp = window if min_periods is None else min_periods
        if "ticker" in work.columns:
            rolled = s.groupby(work["ticker"], sort=False).rolling(
                window=window, min_periods=mp
            )
            return pd.Series(getattr(rolled, agg)().to_numpy(), index=work.index)
        return getattr(s.rolling(window=window, min_periods=mp), agg)()

    def _init_dateless_panel(self) -> pd.DataFrame:
        """针对无 date 列的极简单序列面板初始化基础收益与波动率前置列"""
        has_ticker = "ticker" in self.data.columns
        if self.price_col in self.data.columns:
            px = pd.to_numeric(self.data[self.price_col], errors="coerce")
            prev = (
                px.groupby(self.data["ticker"], sort=False).shift(1)
                if has_ticker
                else px.shift(1)
            )
            valid = (px > 0) & (prev > 0)
            raw_ret = np.where(valid, np.log(px / prev), np.nan)
            if "is_corp_action_anomaly" not in self.data.columns:
                self.data["is_corp_action_anomaly"] = valid.to_numpy(dtype=bool) & (
                    np.abs(raw_ret) > self.anomaly_threshold
                )
            if "r_daily" not in self.data.columns:
                anom = self.data["is_corp_action_anomaly"].to_numpy(dtype=bool)
                self.data["r_daily"] = np.where(anom, np.nan, raw_ret)

        if "is_corp_action_anomaly" in self.data.columns:
            anom = self.data["is_corp_action_anomaly"].to_numpy(dtype=bool)
            for col in ("r_daily", "rx_daily"):
                if col in self.data.columns:
                    self.data[col] = self.data[col].mask(anom)

        ohlc = ("open", "high", "low", "close")
        if "gk_var" not in self.data.columns and all(c in self.data.columns for c in ohlc):
            o, h, lo, c = (self.data[k].to_numpy(dtype=float) for k in ohlc)
            valid = (o > 0) & (c > 0) & (lo > 0) & (h >= lo)
            raw_gk = 0.5 * np.log(np.where(valid, h / lo, 1.0)) ** 2 - (
                2.0 * np.log(2.0) - 1.0
            ) * np.log(np.where(valid, c / o, 1.0)) ** 2
            self.data["gk_var"] = np.where(valid, np.maximum(raw_gk, 0.0), np.nan)
        return self.data

    def init_panel(self) -> pd.DataFrame:
        """初始化日频量价前置列并写回 self.data

        若输入面板含 date 列, 则通过内存 DuckDB 补齐缺失的 day_idx, is_corp_action_anomaly,
        r_daily, mkt_r_daily, rx_daily 与 gk_var, 已有列保留原值并按异常标记屏蔽收益

        Args:
            None: 使用初始化传入的 daily_df 与可选 calendar_df

        Returns:
            pd.DataFrame: 保持原始索引的初始化面板

        Raises:
            duckdb.Error: SQL 执行或类型转换失败

        Example:
            >>> df = pd.DataFrame({
            ...     "date": ["2024-01-02", "2024-01-03"],
            ...     "ticker": ["A", "A"],
            ...     "adj_close": [100.0, 110.0],
            ... })
            >>> panel = PriceFactor(df).init_panel()
            >>> round(float(panel["r_daily"].iloc[1]), 4)
            0.0953
        """
        if "date" not in self.data.columns:
            return self._init_dateless_panel()

        cols = set(self.data.columns)
        has_ticker = "ticker" in cols
        has_price = self.price_col in cols
        has_ohlc = all(c in cols for c in ("open", "high", "low", "close"))
        has_in_index = "in_index" in cols
        has_day_idx = "day_idx" in cols
        has_r_daily = "r_daily" in cols
        has_rx_daily = "rx_daily" in cols
        has_mkt_r = "mkt_r_daily" in cols
        has_anom = "is_corp_action_anomaly" in cols
        has_gk = "gk_var" in cols

        keep_cols = [
            c
            for c in (
                "date",
                "ticker",
                "day_idx",
                self.price_col,
                "open",
                "high",
                "low",
                "close",
                "in_index",
                "r_daily",
                "mkt_r_daily",
                "rx_daily",
                "is_corp_action_anomaly",
                "gk_var",
            )
            if c in cols
        ]
        keep_cols = list(dict.fromkeys(keep_cols))
        work_src = self.data[keep_cols].copy()
        work_src["_row_id"] = np.arange(len(work_src), dtype=np.int64)

        if has_day_idx:
            cal_cte = ""
            day_join = ""
            day_expr = "CAST(p.day_idx AS INTEGER)"
        elif self.calendar_df is not None:
            where_open = "WHERE is_open" if "is_open" in self.calendar_df.columns else ""
            cal_cte = f"""
            cal AS (
                SELECT date,
                       CAST(ROW_NUMBER() OVER (ORDER BY date) AS INTEGER) AS day_idx
                FROM (
                    SELECT DISTINCT CAST(date AS DATE) AS date
                    FROM calendar_df
                    {where_open}
                )
            ),
            """
            day_join = "LEFT JOIN cal AS c ON CAST(p.date AS DATE) = c.date"
            day_expr = "c.day_idx"
        else:
            cal_cte = """
            cal AS (
                SELECT date,
                       CAST(ROW_NUMBER() OVER (ORDER BY date) AS INTEGER) AS day_idx
                FROM (SELECT DISTINCT CAST(date AS DATE) AS date FROM work_src)
            ),
            """
            day_join = "LEFT JOIN cal AS c ON CAST(p.date AS DATE) = c.date"
            day_expr = "c.day_idx"

        part_sql = "PARTITION BY p.ticker" if has_ticker else ""
        px_col = f'CAST(p."{self.price_col}" AS DOUBLE)'
        ticker_sel = "p.ticker," if has_ticker else ""
        in_index_sel = "COALESCE(p.in_index, FALSE) AS in_index," if has_in_index else "TRUE AS in_index,"

        if has_price:
            lag_cols = f"""
            LAG({px_col}) OVER ({part_sql} ORDER BY {day_expr}) AS _prev_px,
            LAG({day_expr}) OVER ({part_sql} ORDER BY {day_expr}) AS _prev_day_idx,
            """
            raw_ret_expr = """
            CASE
                WHEN _prev_day_idx = day_idx - 1
                     AND isfinite(_px) AND isfinite(_prev_px)
                     AND _px > 0 AND _prev_px > 0
                THEN LN(_px / _prev_px)
                ELSE NULL
            END
            """
        else:
            lag_cols = ""
            raw_ret_expr = "NULL::DOUBLE"

        anom_expr = (
            "COALESCE(p_anom, FALSE)"
            if has_anom
            else (
                f"COALESCE(ABS({raw_ret_expr}) > {self.anomaly_threshold}, FALSE)"
                if has_price
                else "FALSE"
            )
        )
        r_raw_expr = (
            "CASE WHEN isfinite(p_r_daily) THEN p_r_daily ELSE NULL END"
            if has_r_daily
            else raw_ret_expr
        )
        r_daily_expr = f"CASE WHEN {anom_expr} THEN NULL ELSE {r_raw_expr} END"

        gk_expr = (
            "p_gk_var"
            if has_gk
            else (
                """
                CASE
                    WHEN isfinite(_open) AND isfinite(_close) AND isfinite(_low) AND isfinite(_high)
                         AND _open > 0 AND _close > 0 AND _low > 0 AND _high >= _low
                    THEN GREATEST(
                        0.5 * POWER(LN(_high / _low), 2)
                        - (2.0 * LN(2.0) - 1.0) * POWER(LN(_close / _open), 2),
                        0.0
                    )
                    ELSE NULL
                END
                """
                if has_ohlc
                else "NULL::DOUBLE"
            )
        )

        extra_src = [
            f"{px_col} AS _px" if has_price else "",
            "p.open AS _open, p.high AS _high, p.low AS _low, p.close AS _close" if has_ohlc else "",
            "p.r_daily AS p_r_daily" if has_r_daily else "",
            "p.rx_daily AS p_rx_daily" if has_rx_daily else "",
            "p.mkt_r_daily AS p_mkt_r_daily" if has_mkt_r else "",
            "p.is_corp_action_anomaly AS p_anom" if has_anom else "",
            "p.gk_var AS p_gk_var" if has_gk else "",
        ]
        extra_select = ",\n".join(s for s in extra_src if s)
        if extra_select:
            extra_select = ",\n" + extra_select

        rx_src_expr = (
            "CASE WHEN is_corp_action_anomaly THEN NULL ELSE p_rx_daily END"
            if has_rx_daily
            else "r_daily - mkt_r_daily"
        )
        mkt_src_expr = "p_mkt_r_daily" if has_mkt_r else "m.mkt_r_daily"

        sql = f"""
        WITH {cal_cte}
        base AS (
            SELECT p._row_id,
                   {ticker_sel}
                   {day_expr} AS day_idx,
                   {in_index_sel}
                   {lag_cols}
                   1 AS _dummy
                   {extra_select}
            FROM work_src AS p
            {day_join}
        ),
        calc AS (
            SELECT *,
                   {anom_expr} AS is_corp_action_anomaly,
                   {r_daily_expr} AS r_daily,
                   {gk_expr} AS gk_var
            FROM base
        ),
        mkt AS (
            SELECT day_idx,
                   AVG(r_daily) AS mkt_r_daily
            FROM calc
            WHERE day_idx IS NOT NULL AND in_index AND isfinite(r_daily)
            GROUP BY day_idx
        )
        SELECT c._row_id,
               c.day_idx,
               c.is_corp_action_anomaly,
               c.r_daily,
               {mkt_src_expr} AS mkt_r_daily,
               {rx_src_expr.replace("mkt_r_daily", mkt_src_expr)} AS rx_daily,
               c.gk_var
        FROM calc AS c
        LEFT JOIN mkt AS m USING (day_idx)
        ORDER BY c._row_id
        """

        with duckdb.connect() as con:
            con.register("work_src", work_src)
            if self.calendar_df is not None and not has_day_idx:
                con.register("calendar_df", self.calendar_df)
            res = con.execute(sql).df()

        self.data["date"] = pd.to_datetime(self.data["date"])
        if not has_day_idx:
            self.data["day_idx"] = res["day_idx"].set_axis(self._orig_index)
        if not has_anom:
            self.data["is_corp_action_anomaly"] = res["is_corp_action_anomaly"].set_axis(
                self._orig_index
            )
        if has_price or has_r_daily:
            self.data["r_daily"] = res["r_daily"].set_axis(self._orig_index)
            if not has_mkt_r:
                self.data["mkt_r_daily"] = res["mkt_r_daily"].set_axis(self._orig_index)
            self.data["rx_daily"] = res["rx_daily"].set_axis(self._orig_index)
        elif has_rx_daily:
            self.data["rx_daily"] = res["rx_daily"].set_axis(self._orig_index)
        if (has_ohlc or has_gk) and not has_gk:
            self.data["gk_var"] = res["gk_var"].set_axis(self._orig_index)
        return self.data

    def price_momentum(
        self,
        window: int = 20,
        *,
        skip: int = 0,
        name: str | None = None,
    ) -> pd.Series:
        """按交易日历错位计算价格动量 price[t - skip] / price[t - skip - window] - 1

        Args:
            window: 回溯交易日数, 默认 20
            skip: 跳过最近交易日数, 默认 0
            name: 自定义列名, 默认 price_mom_{window}d 或 price_mom_{window}_{skip}

        Returns:
            pd.Series: 原索引动量序列, 停牌缺日或样本不足时为 NaN

        Raises:
            KeyError: 缺少价格列

        Example:
            >>> df = pd.DataFrame({
            ...     "date": pd.date_range("2024-01-02", periods=3),
            ...     "ticker": "A",
            ...     "adj_close": [100.0, 110.0, 121.0],
            ... })
            >>> pf = PriceFactor(df)
            >>> _ = pf.init_panel()
            >>> pf.price_momentum(1, skip=1).round(6).tolist()
            [nan, nan, 0.1]
        """
        label = name or (
            f"price_mom_{window}d" if skip == 0 else f"price_mom_{window}_{skip}"
        )
        if "day_idx" in self.data.columns:
            has_ticker = "ticker" in self.data.columns
            src = pd.DataFrame(
                {
                    "_row_id": np.arange(len(self.data), dtype=np.int64),
                    "day_idx": self.data["day_idx"].to_numpy(),
                    "px": pd.to_numeric(self.data[self.price_col], errors="coerce").to_numpy(
                        dtype=np.float64
                    ),
                }
            )
            if has_ticker:
                src["ticker"] = self.data["ticker"].to_numpy()
            t_sel = "ticker," if has_ticker else ""
            near_on = "p_near.ticker = b.ticker AND " if has_ticker else ""
            far_on = "p_far.ticker = b.ticker AND " if has_ticker else ""
            sql = f"""
            WITH base AS (
                SELECT _row_id, {t_sel} CAST(day_idx AS INTEGER) AS day_idx,
                       CASE WHEN isfinite(px) THEN px ELSE NULL END AS px
                FROM src
            ),
            lookup AS (
                SELECT {t_sel} day_idx, px
                FROM base
                WHERE day_idx IS NOT NULL AND px IS NOT NULL
            )
            SELECT CASE
                       WHEN p_far.px > 0 THEN p_near.px / p_far.px - 1.0
                       ELSE NULL
                   END AS val
            FROM base AS b
            LEFT JOIN lookup AS p_near
              ON {near_on}p_near.day_idx = b.day_idx - {skip}
            LEFT JOIN lookup AS p_far
              ON {far_on}p_far.day_idx = b.day_idx - {skip + window}
            ORDER BY b._row_id
            """
            with duckdb.connect() as con:
                con.register("src", src)
                vals = con.execute(sql).df()["val"].to_numpy(dtype=np.float64)
            return pd.Series(vals, index=self._orig_index, name=label)

        work = self._sorted_work()
        px = work[self.price_col]
        if "ticker" in work.columns:
            g = px.groupby(work["ticker"], sort=False)
            out = g.shift(skip) / g.shift(skip + window) - 1.0
        else:
            out = px.shift(skip) / px.shift(skip + window) - 1.0
        return self._align(out, label)

    def rolling_return(
        self,
        window: int = 21,
        *,
        col: str = "rx_daily",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算过去 window 交易日的滚动累计对数收益率

        Args:
            window: 滚动窗口交易日数, 默认 21
            col: 输入单日对数收益列名, 默认 "rx_daily"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 f"mom_{window}d"

        Returns:
            pd.Series: 原索引累计收益率序列

        Raises:
            KeyError: 缺少 col 列

        Example:
            >>> df = pd.DataFrame({"adj_close": [100.0, 110.0, 121.0]})
            >>> pf = PriceFactor(df)
            >>> _ = pf.init_panel()
            >>> pf.rolling_return(2, col="r_daily").round(4).tolist()
            [nan, nan, 0.1906]
        """
        work = self._sorted_work()
        out = self._roll(work, work[col], window, "sum", min_periods=min_periods)
        return self._align(out, name or f"mom_{window}d")

    def rolling_volatility(
        self,
        window: int = 22,
        *,
        col: str = "rx_daily",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算过去 window 交易日的滚动收益率标准差

        Args:
            window: 滚动窗口交易日数, 默认 22
            col: 输入单日对数收益列名, 默认 "rx_daily"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 f"dvol_{window}d"

        Returns:
            pd.Series: 原索引滚动波动率序列

        Raises:
            KeyError: 缺少 col 列

        Example:
            >>> df = pd.DataFrame({"adj_close": [100.0, 102.0, 100.0, 102.0]})
            >>> pf = PriceFactor(df)
            >>> _ = pf.init_panel()
            >>> pf.rolling_volatility(2, col="r_daily").notna().tolist()
            [False, False, True, True]
        """
        work = self._sorted_work()
        out = self._roll(work, work[col], window, "std", min_periods=min_periods)
        return self._align(out, name or f"dvol_{window}d")

    def downside_volatility(
        self,
        window: int = 22,
        *,
        col: str = "rx_daily",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算负收益半方差开方的下行波动率

        Args:
            window: 滚动窗口交易日数, 默认 22
            col: 输入单日对数收益列名, 默认 "rx_daily"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 f"downside_dvol_{window}d"

        Returns:
            pd.Series: 原索引下行波动率序列

        Raises:
            KeyError: 缺少 col 列

        Example:
            >>> df = pd.DataFrame({"adj_close": [100.0, 98.0, 100.0]})
            >>> pf = PriceFactor(df)
            >>> _ = pf.init_panel()
            >>> bool(pf.downside_volatility(2, col="r_daily").iloc[-1] > 0)
            True
        """
        work = self._sorted_work()
        neg_sq = pd.Series(
            np.minimum(work[col].to_numpy(dtype=float), 0.0) ** 2, index=work.index
        )
        mean_sq = self._roll(work, neg_sq, window, "mean", min_periods=min_periods)
        return self._align(
            np.sqrt(mean_sq.clip(lower=0.0)), name or f"downside_dvol_{window}d"
        )

    def gk_volatility(
        self,
        window: int = 22,
        *,
        col: str = "gk_var",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """基于日度 Garman-Klass 方差计算滚动日尺度波动率

        Args:
            window: 滚动窗口交易日数, 默认 22
            col: 日度 GK 方差列名, 默认 "gk_var"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 f"gk_vol_{window}d"

        Returns:
            pd.Series: 原索引滚动 GK 波动率序列

        Raises:
            KeyError: 缺少 gk_var 列

        Example:
            >>> df = pd.DataFrame({
            ...     "open": [10.0, 10.0],
            ...     "high": [11.0, 11.0],
            ...     "low": [9.0, 9.0],
            ...     "close": [10.0, 10.0],
            ... })
            >>> pf = PriceFactor(df)
            >>> _ = pf.init_panel()
            >>> bool(pf.gk_volatility(2).iloc[-1] > 0)
            True
        """
        work = self._sorted_work()
        mean_var = self._roll(work, work[col], window, "mean", min_periods=min_periods)
        return self._align(
            np.sqrt(mean_var.clip(lower=0.0)), name or f"gk_vol_{window}d"
        )

    def ewma_volatility(
        self,
        alpha: float = 0.06,
        *,
        col: str = "rx_daily",
        name: str = "ewma_vol",
    ) -> pd.Series:
        """按股票计算平方收益的指数加权移动平均波动率

        Args:
            alpha: 平滑系数, 默认 0.06
            col: 输入单日对数收益列名, 默认 "rx_daily"
            name: 输出列名, 默认 "ewma_vol"

        Returns:
            pd.Series: 原索引 EWMA 波动率序列

        Raises:
            KeyError: 缺少 col 列

        Example:
            >>> df = pd.DataFrame({"adj_close": [100.0, 102.0, 104.0]})
            >>> pf = PriceFactor(df)
            >>> _ = pf.init_panel()
            >>> bool(pf.ewma_volatility(col="r_daily").iloc[-1] > 0)
            True
        """
        work = self._sorted_work()
        sq = pd.Series(work[col].to_numpy(dtype=float) ** 2, index=work.index)
        if "ticker" in work.columns:
            ewm_var = sq.groupby(work["ticker"], sort=False).transform(
                lambda s: s.ewm(alpha=alpha, adjust=False).mean()
            )
        else:
            ewm_var = sq.ewm(alpha=alpha, adjust=False).mean()
        return self._align(np.sqrt(ewm_var.clip(lower=1e-8)), name)

    def cross_sectional_dispersion(
        self,
        window: int = 5,
        *,
        col: str = "rx_daily",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算每日横截面收益率标准差的滚动均值

        Args:
            window: 滚动平滑窗口交易日数, 默认 5
            col: 输入收益率列名, 默认 "rx_daily"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 f"cs_disp_{window}d"

        Returns:
            pd.Series: 原索引横截面离散度序列

        Raises:
            KeyError: 面板缺少日期或 col 列

        Example:
            >>> df = pd.DataFrame({
            ...     "date": ["2024-01-02", "2024-01-02"],
            ...     "ticker": ["A", "B"],
            ...     "rx_daily": [0.0, 0.02],
            ... })
            >>> pf = PriceFactor(df)
            >>> _ = pf.init_panel()
            >>> pf.cross_sectional_dispersion(1).round(6).tolist()
            [0.014142, 0.014142]
        """
        work = self._sorted_work()
        key_col = "day_idx" if "day_idx" in work.columns else "date"
        r = work[col]
        valid = r.notna()
        if "in_index" in work.columns:
            valid &= work["in_index"].to_numpy(dtype=bool)
        daily_std = r.loc[valid].groupby(work.loc[valid, key_col]).std().sort_index()
        mp = window if min_periods is None else min_periods
        rolled = daily_std.rolling(window=window, min_periods=mp).mean()
        out = work[key_col].map(rolled)
        return self._align(out, name or f"cs_disp_{window}d")
