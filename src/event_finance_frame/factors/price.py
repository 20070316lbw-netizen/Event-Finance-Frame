"""日频量价与横截面因子工具"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import pandas as pd

__all__ = ["ANOMALY_RET_THRESHOLD", "PriceFactor"]

ANOMALY_RET_THRESHOLD = 1.2


class PriceFactor:
    """日频量价与横截面因子计算器, 按需懒计算并缓存收益率等公共前置序列

    处理流程:
        初始化: 拷贝输入数据, 映射全局连续交易日 _day_idx (优先使用传入 calendar), 按 (ticker, _day_idx) 稳定排序
        内部辅助:
            _shift(): 按 _day_idx 严格交易日错位 (停牌缺日不跨天硬拉, 直接得 NaN)
            _roll(): 按股票分组做滚动聚合 (sum / std / mean)
            _mask_anomaly(): 把 anomaly_col 标记的疑似未复权异常日屏蔽为 NaN
            _align(): 把计算结果按初始化时的原始行索引 _orig_index 对齐返回

    缓存属性 (cached_property):
        close: 价格序列 (默认 adj_close)
        ret: 个股单日对数收益率
        mkt_ret: 有效股票池等权市场日对数收益率
        rx: 个股相对市场基准的单日超额对数收益率
        gk_var: 单日 Garman-Klass 区间方差

    方法:
        anomaly(): 标记绝对对数收益超过阈值的疑似未复权异常日
        momentum(): 按交易日历错位计算价格动量
        cum_return(): 滚动累计对数收益率
        volatility(): 滚动收益率标准差
        downside_volatility(): 负收益半方差开方的下行波动率
        gk_volatility(): 滚动 Garman-Klass 日尺度波动率
        ewma_volatility(): 平方收益的 EWMA 波动率
        cross_sectional_dispersion(): 每日横截面超额收益标准差的滚动均值
    """

    def __init__(
        self,
        data: pd.DataFrame,
        calendar: pd.DataFrame | None = None,
        *,
        price_col: str = "adj_close",
        anomaly_col: str | None = "is_corp_action_anomaly",
    ) -> None:
        self._orig_index = data.index
        self.price_col = price_col

        work = data.copy()
        self._has_ticker = "ticker" in work.columns
        self._has_date = "date" in work.columns

        if self._has_date:
            work["date"] = pd.to_datetime(work["date"])
            if calendar is not None:
                cal = calendar.copy()
                cal["date"] = pd.to_datetime(cal["date"])
                if "is_open" in cal.columns:
                    cal = cal.loc[cal["is_open"]].copy()
                cal = cal[["date"]].drop_duplicates().sort_values("date")
                day_map = pd.Series(
                    np.arange(1, len(cal) + 1, dtype=np.int32), index=cal["date"]
                )
                work["_day_idx"] = work["date"].map(day_map)
            elif "day_idx" in work.columns:
                work["_day_idx"] = work["day_idx"].to_numpy()
            else:
                dates = np.sort(work["date"].unique())
                day_map = pd.Series(
                    np.arange(1, len(dates) + 1, dtype=np.int32), index=dates
                )
                work["_day_idx"] = work["date"].map(day_map)

        sort_cols = (
            ["ticker", "_day_idx"]
            if self._has_ticker and self._has_date
            else (["_day_idx"] if self._has_date else [])
        )
        if sort_cols:
            work = work.sort_values(sort_cols, kind="mergesort")

        self.data = work
        self.anomaly_col = (
            anomaly_col if anomaly_col and anomaly_col in work.columns else None
        )

    def _align(self, s: pd.Series, name: str) -> pd.Series:
        """将内部排序后的序列还原到输入数据的原始索引并命名"""
        out = s.reindex(self._orig_index) if not s.index.equals(self._orig_index) else s
        return out.rename(name)

    def _shift(self, s: pd.Series, periods: int) -> pd.Series:
        """按交易日索引 _day_idx 严格向后平移 periods 个交易日, 停牌缺日返回 NaN"""
        if periods == 0:
            return s.copy()
        if self._has_date:
            d = self.data["_day_idx"].to_numpy()
            if self._has_ticker:
                t = self.data["ticker"].to_numpy()
                key = pd.MultiIndex.from_arrays([t, d])
                valid = ~pd.isna(d)
                base = pd.Series(s.to_numpy()[valid], index=key[valid])
                target = pd.MultiIndex.from_arrays([t, d - periods])
                vals = base.reindex(target).to_numpy()
                return pd.Series(vals, index=self.data.index)
            valid = ~pd.isna(d)
            base = pd.Series(s.to_numpy()[valid], index=d[valid])
            vals = base.reindex(d - periods).to_numpy()
            return pd.Series(vals, index=self.data.index)
        if self._has_ticker:
            return s.groupby(self.data["ticker"], sort=False).shift(periods)
        return s.shift(periods)

    def _roll(
        self, s: pd.Series, window: int, agg: str, min_periods: int | None = None
    ) -> pd.Series:
        """按股票分组 (若有 ticker 列) 执行滚动窗口聚合"""
        mp = window if min_periods is None else min_periods
        if self._has_ticker:
            rolled = s.groupby(self.data["ticker"], sort=False).rolling(
                window=window, min_periods=mp
            )
            return pd.Series(getattr(rolled, agg)().to_numpy(), index=self.data.index)
        return getattr(s.rolling(window=window, min_periods=mp), agg)()

    def _mask_anomaly(self, s: pd.Series) -> pd.Series:
        """将异常日标记为 True 的行屏蔽为 NaN"""
        if self.anomaly_col is None:
            return s
        return s.mask(self.data[self.anomaly_col].to_numpy(dtype=bool))

    @cached_property
    def close(self) -> pd.Series:
        """原始价格序列 (默认为 adj_close)"""
        return self.data[self.price_col]

    @cached_property
    def ret(self) -> pd.Series:
        """个股单日对数收益率, 停牌缺日或价格非正时为 NaN"""
        px = self.close
        prev = self._shift(px, 1)
        valid = (px > 0) & (prev > 0)
        raw = pd.Series(
            np.where(valid, np.log(px / prev), np.nan),
            index=self.data.index,
            name="r_daily",
        )
        return self._mask_anomaly(raw)

    @cached_property
    def mkt_ret(self) -> pd.Series:
        """按交易日计算的有效股票池等权市场日对数收益率"""
        r = self.ret
        if not self._has_date:
            return r.rename("mkt_r_daily")
        valid = r.notna()
        if "in_index" in self.data.columns:
            valid &= self.data["in_index"].to_numpy(dtype=bool)
        daily = r.loc[valid].groupby(self.data.loc[valid, "_day_idx"]).mean()
        return self.data["_day_idx"].map(daily).rename("mkt_r_daily")

    @cached_property
    def rx(self) -> pd.Series:
        """个股相对等权市场基准的单日超额对数收益率"""
        if "rx_daily" in self.data.columns:
            return self._mask_anomaly(self.data["rx_daily"]).rename("rx_daily")
        return (self.ret - self.mkt_ret).rename("rx_daily")

    @cached_property
    def gk_var(self) -> pd.Series:
        """单日 Garman-Klass 区间方差估计量"""
        if "gk_var" in self.data.columns:
            return self.data["gk_var"]
        o = self.data["open"]
        h = self.data["high"]
        lo = self.data["low"]
        c = self.data["close"]
        valid = (o > 0) & (c > 0) & (lo > 0) & (h >= lo)
        raw = 0.5 * np.log(h / lo) ** 2 - (2.0 * np.log(2.0) - 1.0) * np.log(c / o) ** 2
        return pd.Series(
            np.where(valid, np.maximum(raw, 0.0), np.nan),
            index=self.data.index,
            name="gk_var",
        )

    def anomaly(self, threshold: float = ANOMALY_RET_THRESHOLD) -> pd.Series:
        """标记绝对对数收益超过阈值的疑似未复权企业行为异常日

        Args:
            threshold: 绝对对数收益阈值, 默认 1.2

        Returns:
            pd.Series: 原索引布尔序列 is_corp_action_anomaly

        Raises:
            KeyError: 缺少价格列

        Example:
            >>> df = pd.DataFrame({"adj_close": [10.0, 50.0]})
            >>> PriceFactor(df).anomaly().tolist()
            [False, True]
        """
        px = self.close
        prev = self._shift(px, 1)
        valid = (px > 0) & (prev > 0)
        raw_ret = np.where(valid, np.log(px / prev), np.nan)
        flag = pd.Series(
            valid.to_numpy() & (np.abs(raw_ret) > threshold), index=self.data.index
        )
        return self._align(flag, "is_corp_action_anomaly")

    def momentum(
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
            >>> df = pd.DataFrame({"date": pd.date_range("2024-01-02", periods=3), "ticker": "A", "adj_close": [100.0, 110.0, 121.0]})
            >>> PriceFactor(df).momentum(1, skip=1).round(6).tolist()
            [nan, nan, 0.1]
        """
        out = self._shift(self.close, skip) / self._shift(self.close, skip + window) - 1.0
        label = name or (f"price_mom_{window}d" if skip == 0 else f"price_mom_{window}_{skip}")
        return self._align(out, label)

    def cum_return(
        self,
        window: int = 21,
        *,
        use_excess: bool = True,
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算过去 window 交易日的滚动累计对数收益率

        Args:
            window: 滚动窗口交易日数, 默认 21
            use_excess: True 使用超额收益 rx, False 使用原始收益 ret
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 f"mom_{window}d"

        Returns:
            pd.Series: 原索引累计收益率序列

        Raises:
            ValueError: window 非正

        Example:
            >>> df = pd.DataFrame({"adj_close": [100.0, 110.0, 121.0]})
            >>> PriceFactor(df).cum_return(2, use_excess=False).round(4).tolist()
            [nan, nan, 0.1906]
        """
        base = self.rx if use_excess else self.ret
        out = self._roll(base, window, "sum", min_periods=min_periods)
        return self._align(out, name or f"mom_{window}d")

    def volatility(
        self,
        window: int = 22,
        *,
        use_excess: bool = True,
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算过去 window 交易日的滚动收益率标准差

        Args:
            window: 滚动窗口交易日数, 默认 22
            use_excess: True 使用超额收益 rx, False 使用原始收益 ret
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 f"dvol_{window}d"

        Returns:
            pd.Series: 原索引滚动波动率序列

        Raises:
            ValueError: window 非正

        Example:
            >>> df = pd.DataFrame({"adj_close": [100.0, 102.0, 100.0, 102.0]})
            >>> PriceFactor(df).volatility(2, use_excess=False).notna().tolist()
            [False, False, True, True]
        """
        base = self.rx if use_excess else self.ret
        out = self._roll(base, window, "std", min_periods=min_periods)
        return self._align(out, name or f"dvol_{window}d")

    def downside_volatility(
        self,
        window: int = 22,
        *,
        use_excess: bool = True,
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算负收益半方差开方的下行波动率

        Args:
            window: 滚动窗口交易日数, 默认 22
            use_excess: True 使用超额收益 rx, False 使用原始收益 ret
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 f"downside_dvol_{window}d"

        Returns:
            pd.Series: 原索引下行波动率序列

        Raises:
            ValueError: window 非正

        Example:
            >>> df = pd.DataFrame({"adj_close": [100.0, 98.0, 100.0]})
            >>> PriceFactor(df).downside_volatility(2, use_excess=False).iloc[-1] > 0
            np.True_
        """
        base = self.rx if use_excess else self.ret
        neg_sq = pd.Series(
            np.minimum(base.to_numpy(dtype=float), 0.0) ** 2, index=self.data.index
        )
        mean_sq = self._roll(neg_sq, window, "mean", min_periods=min_periods)
        return self._align(np.sqrt(mean_sq.clip(lower=0.0)), name or f"downside_dvol_{window}d")

    def gk_volatility(
        self,
        window: int = 22,
        *,
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """基于日度 Garman-Klass 方差计算滚动日尺度波动率

        Args:
            window: 滚动窗口交易日数, 默认 22
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 f"gk_vol_{window}d"

        Returns:
            pd.Series: 原索引滚动 GK 波动率序列

        Raises:
            KeyError: 缺少 OHLC 列

        Example:
            >>> df = pd.DataFrame({"open": [10.0, 10.0], "high": [11.0, 11.0], "low": [9.0, 9.0], "close": [10.0, 10.0]})
            >>> PriceFactor(df).gk_volatility(2).iloc[-1] > 0
            np.True_
        """
        mean_var = self._roll(self.gk_var, window, "mean", min_periods=min_periods)
        return self._align(np.sqrt(mean_var.clip(lower=0.0)), name or f"gk_vol_{window}d")

    def ewma_volatility(
        self,
        alpha: float = 0.06,
        *,
        use_excess: bool = True,
        name: str = "ewma_vol",
    ) -> pd.Series:
        """按股票计算平方收益的指数加权移动平均波动率

        Args:
            alpha: 平滑系数, 默认 0.06
            use_excess: True 使用超额收益 rx, False 使用原始收益 ret
            name: 输出列名, 默认 "ewma_vol"

        Returns:
            pd.Series: 原索引 EWMA 波动率序列

        Raises:
            ValueError: alpha 不在 (0, 1] 区间

        Example:
            >>> df = pd.DataFrame({"adj_close": [100.0, 102.0, 104.0]})
            >>> PriceFactor(df).ewma_volatility(use_excess=False).iloc[-1] > 0
            np.True_
        """
        base = self.rx if use_excess else self.ret
        sq = pd.Series(base.to_numpy(dtype=float) ** 2, index=self.data.index)
        if self._has_ticker:
            ewm_var = sq.groupby(self.data["ticker"], sort=False).transform(
                lambda s: s.ewm(alpha=alpha, adjust=False).mean()
            )
        else:
            ewm_var = sq.ewm(alpha=alpha, adjust=False).mean()
        return self._align(np.sqrt(ewm_var.clip(lower=1e-8)), name)

    def cross_sectional_dispersion(
        self,
        window: int = 5,
        *,
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算每日横截面超额收益标准差的滚动均值

        Args:
            window: 滚动平滑窗口交易日数, 默认 5
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 f"cs_disp_{window}d"

        Returns:
            pd.Series: 原索引横截面离散度序列

        Raises:
            KeyError: 面板缺少 date 列

        Example:
            >>> df = pd.DataFrame({"date": ["2024-01-02", "2024-01-02"], "ticker": ["A", "B"], "rx_daily": [0.0, 0.02]})
            >>> PriceFactor(df).cross_sectional_dispersion(1).round(6).tolist()
            [0.014142, 0.014142]
        """
        r = self.rx
        valid = r.notna()
        if "in_index" in self.data.columns:
            valid &= self.data["in_index"].to_numpy(dtype=bool)
        daily_std = (
            r.loc[valid].groupby(self.data.loc[valid, "_day_idx"]).std().sort_index()
        )
        mp = window if min_periods is None else min_periods
        rolled = daily_std.rolling(window=window, min_periods=mp).mean()
        out = self.data["_day_idx"].map(rolled)
        return self._align(out, name or f"cs_disp_{window}d")
