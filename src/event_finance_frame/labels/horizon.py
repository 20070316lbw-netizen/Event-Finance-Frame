"""日频前视终点收益率, 未来实现波动率与可结算收益标签工具"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["HorizonLabel"]


class HorizonLabel:
    """日频前视标签计算器, 按全局交易日历对齐到期日与未来窗口

    处理流程:
        初始化: 拷贝输入数据, 构建全局连续交易日历 day_idx (优先使用传入 calendar, 否则取数据自身日期),
                按 (ticker, _day_idx) 稳定排序并记录原始行索引 _orig_index 与异常日列名 anomaly_col
        内部辅助:
            _to_work(): 取输入列/序列并对齐到内部排序, 自动把异常日屏蔽为 NaN
            _lead(): 按 _day_idx 严格向前取未来第 step 个交易日的值 (停牌缺日不跨天硬拉, 直接得 NaN)
            _align_series() / _align_frame(): 把计算结果还原到原始行索引返回

    方法:
        label_end(horizon): 计算计划到期交易日
        is_complete(horizon): 判断样本在全局交易日历内是否已完整到期
        future_return(horizon): 计算未来 horizon 个交易日的简单收益率
        future_excess_return(benchmark, horizon): 计算相对基准指数的未来超额简单收益率
        future_cum_return(ret, horizon): 要求连续无停牌无异常, 累计未来对数收益率
        future_realized_vol(var, horizon): 累计未来连续方差并开方得未来实现波动率
        settled_return(r_daily, horizon): 计算可结算总收益 (首次遇到缺失或异常日即退出持有现金)
    """

    def __init__(
        self,
        data: pd.DataFrame,
        calendar: pd.DataFrame | None = None,
        *,
        anomaly_col: str | None = "is_corp_action_anomaly",
    ) -> None:
        self._orig_index = data.index
        work = data.copy()
        work["date"] = pd.to_datetime(work["date"])
        self._has_ticker = "ticker" in work.columns

        if calendar is not None:
            cal = calendar.copy()
            cal["date"] = pd.to_datetime(cal["date"])
            if "is_open" in cal.columns:
                cal = cal.loc[cal["is_open"]].copy()
            cal = cal[["date"]].drop_duplicates().sort_values("date").reset_index(drop=True)
            cal["day_idx"] = np.arange(1, len(cal) + 1, dtype=np.int32)
            self.calendar = cal
            day_map = pd.Series(cal["day_idx"].to_numpy(), index=cal["date"])
            work["_day_idx"] = work["date"].map(day_map)
        elif "day_idx" in work.columns:
            work["_day_idx"] = work["day_idx"].to_numpy()
            self.calendar = (
                work[["date", "day_idx"]]
                .drop_duplicates()
                .sort_values("day_idx")
                .reset_index(drop=True)
            )
        else:
            dates = np.sort(work["date"].unique())
            self.calendar = pd.DataFrame(
                {"date": dates, "day_idx": np.arange(1, len(dates) + 1, dtype=np.int32)}
            )
            day_map = pd.Series(self.calendar["day_idx"].to_numpy(), index=dates)
            work["_day_idx"] = work["date"].map(day_map)

        sort_cols = ["ticker", "_day_idx"] if self._has_ticker else ["_day_idx"]
        self.data = work.sort_values(sort_cols, kind="mergesort")
        self.anomaly_col = (
            anomaly_col if anomaly_col and anomaly_col in self.data.columns else None
        )
        self._max_day_idx = (
            int(self.calendar["day_idx"].max()) if len(self.calendar) else 0
        )

    def _align_series(self, s: pd.Series, name: str) -> pd.Series:
        """将内部排序后的序列还原到输入数据的原始索引并命名"""
        out = s.reindex(self._orig_index) if not s.index.equals(self._orig_index) else s
        return out.rename(name)

    def _align_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """将内部排序后的 DataFrame 还原到输入数据的原始索引"""
        return df.reindex(self._orig_index) if not df.index.equals(self._orig_index) else df

    def _to_work(self, s: pd.Series | str) -> pd.Series:
        """取出目标列或外部序列并对齐到内部索引, 同时屏蔽异常日为 NaN"""
        raw = self.data[s] if isinstance(s, str) else s.reindex(self.data.index)
        if self.anomaly_col is not None:
            return raw.mask(self.data[self.anomaly_col].to_numpy(dtype=bool))
        return raw

    def _lead(self, s: pd.Series, step: int) -> pd.Series:
        """按交易日索引 _day_idx 严格向前取未来第 step 个交易日的值, 停牌缺日返回 NaN"""
        d = self.data["_day_idx"].to_numpy()
        valid = ~pd.isna(d)
        if self._has_ticker:
            t = self.data["ticker"].to_numpy()
            key = pd.MultiIndex.from_arrays([t, d])
            base = pd.Series(s.to_numpy()[valid], index=key[valid])
            target = pd.MultiIndex.from_arrays([t, d + step])
            return pd.Series(base.reindex(target).to_numpy(), index=self.data.index)
        base = pd.Series(s.to_numpy()[valid], index=d[valid])
        return pd.Series(base.reindex(d + step).to_numpy(), index=self.data.index)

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
            >>> HorizonLabel(df).label_end(1).iloc[0]
            Timestamp('2025-03-10 00:00:00')
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        end_map = pd.Series(
            self.calendar["date"].shift(-horizon).to_numpy(),
            index=self.calendar["day_idx"],
        )
        out = self.data["_day_idx"].map(end_map)
        return self._align_series(out, name or f"label_end_{horizon}d")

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
            >>> HorizonLabel(df).is_complete(1).tolist()
            [True, False]
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        flag = (self.data["_day_idx"] + horizon) <= self._max_day_idx
        return self._align_series(flag.fillna(False).astype(bool), name or f"is_complete_{horizon}d")

    def future_return(
        self,
        horizon: int = 1,
        *,
        col: str = "adj_close",
        name: str | None = None,
    ) -> pd.Series:
        """计算未来 horizon 个交易日的简单收益率

        Args:
            horizon: 正整数交易日数, 默认 1
            col: 价格列名, 默认 "adj_close"
            name: 自定义列名, 默认 f"future_return_{horizon}d"

        Returns:
            pd.Series: 原索引未来简单收益率序列

        Raises:
            ValueError: horizon 非正
            KeyError: 缺少价格列

        Example:
            >>> df = pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "ticker": "A", "adj_close": [100.0, 110.0]})
            >>> HorizonLabel(df).future_return(1).round(6).tolist()
            [0.1, nan]
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        px = self.data[col]
        fut = self._lead(px, horizon)
        return self._align_series(fut / px - 1.0, name or f"future_return_{horizon}d")

    def future_excess_return(
        self,
        benchmark: pd.DataFrame,
        horizon: int = 1,
        *,
        col: str = "adj_close",
        benchmark_col: str = "close",
        name: str | None = None,
    ) -> pd.Series:
        """计算未来 horizon 个交易日个股相对基准指数的超额简单收益率

        Args:
            benchmark: 基准指数 DataFrame, 含 date 与 benchmark_col 列
            horizon: 正整数交易日数, 默认 1
            col: 个股价格列名, 默认 "adj_close"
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
            >>> HorizonLabel(px).future_excess_return(sp, 1).round(6).tolist()
            [0.05, nan]
        """
        stock_ret = self.future_return(horizon, col=col)
        end = self.label_end(horizon)
        bench = benchmark.assign(date=pd.to_datetime(benchmark["date"])).set_index("date")[
            benchmark_col
        ]
        dates = self.data["date"].reindex(self._orig_index)
        b_start = dates.map(bench)
        b_end = end.map(bench)
        return (stock_ret - (b_end / b_start - 1.0)).rename(
            name or f"excess_return_{horizon}d"
        )

    def future_cum_return(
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
            >>> HorizonLabel(df).future_cum_return(horizon=2).round(4).tolist()
            [0.03, nan, nan]
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        clean_ret = self._to_work(ret)
        total = np.zeros(len(self.data), dtype=np.float64)
        valid = np.ones(len(self.data), dtype=bool)
        for k in range(1, horizon + 1):
            r_k = self._lead(clean_ret, k).to_numpy(dtype=float)
            ok_k = np.isfinite(r_k)
            valid &= ok_k
            total += np.where(ok_k, r_k, 0.0)
        out = pd.Series(np.where(valid, total, np.nan), index=self.data.index)
        return self._align_series(out, name or f"y_{horizon}d")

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
            >>> HorizonLabel(df).future_realized_vol(horizon=2).round(4).tolist()
            [0.02, nan, nan]
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        clean_var = self._to_work(var)
        total = np.zeros(len(self.data), dtype=np.float64)
        valid = np.ones(len(self.data), dtype=bool)
        for k in range(1, horizon + 1):
            v_k = self._lead(clean_var, k).to_numpy(dtype=float)
            ok_k = np.isfinite(v_k)
            valid &= ok_k
            total += np.where(ok_k, np.maximum(v_k, 0.0), 0.0)
        out = pd.Series(
            np.where(valid, np.sqrt(np.maximum(total, 1e-8)), np.nan),
            index=self.data.index,
        )
        return self._align_series(out, name or f"fut_vol_{horizon}d")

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
            estimated_exit, period_complete

        Raises:
            ValueError: horizon 非正

        Example:
            >>> df = pd.DataFrame({"date": pd.date_range("2024-01-02", periods=3), "ticker": "A", "r_daily": [0.0, np.log(1.1), np.nan]})
            >>> out = HorizonLabel(df).settled_return(horizon=2)
            >>> round(float(out["settled_ret_2d"].iloc[0]), 4), bool(out["estimated_exit"].iloc[0])
            (0.1, True)
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        clean_r = self._to_work(r_daily)
        fut_r = np.zeros(len(self.data), dtype=np.float64)
        valid = np.ones(len(self.data), dtype=bool)
        for k in range(1, horizon + 1):
            r_k = self._lead(clean_r, k).to_numpy(dtype=float)
            valid &= np.isfinite(r_k)
            fut_r += np.where(valid, r_k, 0.0)

        complete = (
            (self.data["_day_idx"] + horizon) <= self._max_day_idx
        ).fillna(False).to_numpy(dtype=bool)
        res = pd.DataFrame(
            {
                f"ret_tot_{horizon}d": np.where(complete & valid, np.expm1(fut_r), np.nan),
                f"settled_ret_{horizon}d": np.where(complete, np.expm1(fut_r), np.nan),
                "estimated_exit": complete & ~valid,
                "period_complete": complete,
            },
            index=self.data.index,
        )
        return self._align_frame(res)
