"""高频 HAR 多尺度波动率, 跳跃, 半方差与隔夜结构因子工具"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["HarFactor"]


class HarFactor:
    """基于已初始化高频统计表的多尺度 HAR 因子计算器

    处理流程:
        初始化: 拷贝并按 (ticker, day_idx/date) 稳定排序, 不在内部擅自修改原表列值
        内部辅助:
            _roll_sum(): 按 (col, window, min_periods) 缓存分组滚动和, 避免重复计算
            _align(): 把结果按原始索引 _orig_index 对齐返回

    方法:
        realized_vol(): 日尺度已实现波动率 (1=日, 5=周, 22=月)
        total_vol(): 日尺度总波动率 (含隔夜方差)
        jump_vol(): 日尺度跳跃波动率
        jump_ratio(): 窗口内跳跃方差占已实现方差的比例
        semivariance_asym(): 下行与上行实现半方差之差占已实现方差的非对称度
        overnight_share(): 隔夜方差占总方差的比例
        vol_of_vol(): 日度高频波动率的滚动标准差
        ewma_total_vol(): 高频总方差的 EWMA 波动率
    """

    def __init__(self, panel_df: pd.DataFrame) -> None:
        self._orig_index = panel_df.index
        self._has_ticker = "ticker" in panel_df.columns
        sort_cols = [c for c in ("ticker", "day_idx", "date") if c in panel_df.columns]
        if "day_idx" in sort_cols and "date" in sort_cols:
            sort_cols.remove("date")
        self.data = (
            panel_df.sort_values(sort_cols, kind="mergesort")
            if sort_cols
            else panel_df.copy()
        )
        self._roll_cache: dict[tuple[str, int, int], pd.Series] = {}

    def _align(self, s: pd.Series, name: str) -> pd.Series:
        """将内部排序后的序列还原到输入数据的原始索引并命名"""
        out = s.reindex(self._orig_index) if not s.index.equals(self._orig_index) else s
        return out.rename(name)

    def _roll_sum(
        self, col: str, window: int, min_periods: int | None = None
    ) -> pd.Series:
        """按股票分组计算指定列的滚动和, 并按 (col, window, min_periods) 缓存复用"""
        mp = window if min_periods is None else min_periods
        key = (col, window, mp)
        if key not in self._roll_cache:
            s = self.data[col]
            if self._has_ticker:
                rolled = s.groupby(self.data["ticker"], sort=False).rolling(
                    window=window, min_periods=mp
                )
                self._roll_cache[key] = pd.Series(
                    rolled.sum().to_numpy(), index=self.data.index
                )
            else:
                self._roll_cache[key] = s.rolling(window=window, min_periods=mp).sum()
        return self._roll_cache[key]

    def realized_vol(
        self,
        window: int = 1,
        *,
        col: str = "rv_ex_5m",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算日尺度已实现波动率 (window=1 为日度, 5 为周度, 22 为月度)

        Args:
            window: 滚动窗口交易日数, 默认 1
            col: 输入方差列名, 默认 "rv_ex_5m"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 har_rv_d / har_rv_w / har_rv_m 或 har_rv_{window}d

        Returns:
            pd.Series: 原索引日尺度波动率序列

        Raises:
            KeyError: 输入面板缺少 col 列

        Example:
            >>> df = pd.DataFrame({"rv_ex_5m": [0.0004] * 5})
            >>> float(HarFactor(df).realized_vol(5).iloc[-1].round(4))
            0.02
        """
        tag = {1: "d", 5: "w", 22: "m"}.get(window, f"{window}d")
        if window == 1:
            out = np.sqrt(self.data[col].clip(lower=0.0))
        else:
            s = self._roll_sum(col, window, min_periods=min_periods)
            out = np.sqrt((s / float(window)).clip(lower=0.0))
        return self._align(out, name or f"har_rv_{tag}")

    def total_vol(
        self,
        window: int = 1,
        *,
        col: str = "tot_var_ex",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算日尺度总波动率 (含隔夜方差)

        Args:
            window: 滚动窗口交易日数, 默认 1
            col: 总方差列名, 默认 "tot_var_ex"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 har_tot_d / har_tot_w / har_tot_m 或 har_tot_{window}d

        Returns:
            pd.Series: 原索引日尺度总波动率序列

        Raises:
            KeyError: 输入面板缺少 col 列

        Example:
            >>> df = pd.DataFrame({"tot_var_ex": [0.0004] * 5})
            >>> float(HarFactor(df).total_vol(5).iloc[-1].round(4))
            0.02
        """
        tag = {1: "d", 5: "w", 22: "m"}.get(window, f"{window}d")
        return self.realized_vol(
            window, col=col, min_periods=min_periods, name=name or f"har_tot_{tag}"
        )

    def jump_vol(
        self,
        window: int = 5,
        *,
        col: str = "jump_ex_5m",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算日尺度跳跃波动率

        Args:
            window: 滚动窗口交易日数, 默认 5
            col: 跳跃方差列名, 默认 "jump_ex_5m"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 har_jump_w / har_jump_m 或 har_jump_{window}d

        Returns:
            pd.Series: 原索引跳跃波动率序列

        Raises:
            KeyError: 输入面板缺少 col 列

        Example:
            >>> df = pd.DataFrame({"jump_ex_5m": [0.0001] * 2})
            >>> float(HarFactor(df).jump_vol(2).iloc[-1].round(4))
            0.01
        """
        tag = {1: "d", 5: "w", 22: "m"}.get(window, f"{window}d")
        return self.realized_vol(
            window, col=col, min_periods=min_periods, name=name or f"har_jump_{tag}"
        )

    def jump_ratio(
        self,
        window: int = 5,
        *,
        jump_col: str = "jump_ex_5m",
        rv_col: str = "rv_ex_5m",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算窗口内跳跃方差占已实现方差的比例

        Args:
            window: 滚动窗口交易日数, 默认 5
            jump_col: 跳跃方差列名, 默认 "jump_ex_5m"
            rv_col: 已实现方差列名, 默认 "rv_ex_5m"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 jump_ratio_w / jump_ratio_m 或 jump_ratio_{window}d

        Returns:
            pd.Series: 原索引跳跃占比序列

        Raises:
            KeyError: 输入面板缺少必需列

        Example:
            >>> df = pd.DataFrame({"jump_ex_5m": [0.0001, 0.0001], "rv_ex_5m": [0.0004, 0.0004]})
            >>> float(HarFactor(df).jump_ratio(2).iloc[-1])
            0.25
        """
        tag = {5: "w", 22: "m"}.get(window, f"{window}d")
        j = self._roll_sum(jump_col, window, min_periods=min_periods)
        r = self._roll_sum(rv_col, window, min_periods=min_periods)
        return self._align(j / r.clip(lower=1e-12), name or f"jump_ratio_{tag}")

    def semivariance_asym(
        self,
        window: int = 5,
        *,
        neg_col: str = "rs_neg_ex",
        pos_col: str = "rs_pos_ex",
        rv_col: str = "rv_ex_5m",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算下行与上行实现半方差之差占已实现方差的非对称度

        Args:
            window: 滚动窗口交易日数, 默认 5
            neg_col: 负实现半方差列名, 默认 "rs_neg_ex"
            pos_col: 正实现半方差列名, 默认 "rs_pos_ex"
            rv_col: 已实现方差列名, 默认 "rv_ex_5m"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 rs_asym_w 或 rs_asym_{window}d

        Returns:
            pd.Series: 原索引半方差非对称度序列

        Raises:
            KeyError: 输入面板缺少必需列

        Example:
            >>> df = pd.DataFrame({"rs_neg_ex": [0.0003, 0.0003], "rs_pos_ex": [0.0001, 0.0001], "rv_ex_5m": [0.0004, 0.0004]})
            >>> round(float(HarFactor(df).semivariance_asym(2).iloc[-1]), 4)
            0.5
        """
        tag = {5: "w", 22: "m"}.get(window, f"{window}d")
        rn = self._roll_sum(neg_col, window, min_periods=min_periods)
        rp = self._roll_sum(pos_col, window, min_periods=min_periods)
        rv = self._roll_sum(rv_col, window, min_periods=min_periods)
        return self._align((rn - rp) / rv.clip(lower=1e-12), name or f"rs_asym_{tag}")

    def overnight_share(
        self,
        window: int = 5,
        *,
        ov_col: str = "ov_var_ex",
        tot_col: str = "tot_var_ex",
        min_periods: int | None = None,
        name: str | None = None,
    ) -> pd.Series:
        """计算隔夜方差占总方差的比例

        Args:
            window: 滚动窗口交易日数, 默认 5
            ov_col: 隔夜方差列名, 默认 "ov_var_ex"
            tot_col: 总方差列名, 默认 "tot_var_ex"
            min_periods: 最小有效观测数, 默认等于 window
            name: 自定义列名, 默认 ov_share_w / ov_share_m 或 ov_share_{window}d

        Returns:
            pd.Series: 原索引隔夜方差占比序列

        Raises:
            KeyError: 输入面板缺少必需列

        Example:
            >>> df = pd.DataFrame({"ov_var_ex": [0.0001, 0.0001], "tot_var_ex": [0.0005, 0.0005]})
            >>> float(HarFactor(df).overnight_share(2).iloc[-1])
            0.2
        """
        tag = {5: "w", 22: "m"}.get(window, f"{window}d")
        ov = self._roll_sum(ov_col, window, min_periods=min_periods)
        tot = self._roll_sum(tot_col, window, min_periods=min_periods)
        return self._align(ov / tot.clip(lower=1e-12), name or f"ov_share_{tag}")

    def vol_of_vol(
        self,
        window: int = 22,
        *,
        col: str = "tot_var_ex",
        min_periods: int | None = 15,
        name: str | None = None,
    ) -> pd.Series:
        """计算日度高频波动率的滚动标准差

        Args:
            window: 滚动窗口交易日数, 默认 22
            col: 日度总方差列名, 默认 "tot_var_ex"
            min_periods: 最小有效观测数, 默认 15
            name: 自定义列名, 默认 f"vol_of_vol_{window}d"

        Returns:
            pd.Series: 原索引波动率的波动率序列

        Raises:
            KeyError: 输入面板缺少 col 列

        Example:
            >>> df = pd.DataFrame({"tot_var_ex": [0.0001, 0.0004, 0.0001]})
            >>> HarFactor(df).vol_of_vol(2, min_periods=2).notna().tolist()
            [False, True, True]
        """
        mp = window if min_periods is None else min_periods
        har_d = np.sqrt(self.data[col].clip(lower=0.0))
        if self._has_ticker:
            rolled = har_d.groupby(self.data["ticker"], sort=False).rolling(
                window=window, min_periods=mp
            )
            out = pd.Series(rolled.std().to_numpy(), index=self.data.index)
        else:
            out = har_d.rolling(window=window, min_periods=mp).std()
        return self._align(out, name or f"vol_of_vol_{window}d")

    def ewma_total_vol(
        self,
        alpha: float = 0.06,
        *,
        col: str = "tot_var_ex",
        name: str = "rv_ewma",
    ) -> pd.Series:
        """计算高频总方差的指数加权移动平均波动率

        Args:
            alpha: 平滑系数, 默认 0.06
            col: 日度总方差列名, 默认 "tot_var_ex"
            name: 输出列名, 默认 "rv_ewma"

        Returns:
            pd.Series: 原索引 EWMA 高频总波动率序列

        Raises:
            KeyError: 输入面板缺少 col 列

        Example:
            >>> df = pd.DataFrame({"tot_var_ex": [0.0004, 0.0004]})
            >>> HarFactor(df).ewma_total_vol().round(4).tolist()
            [0.02, 0.02]
        """
        s = self.data[col]
        if self._has_ticker:
            ewm_var = s.groupby(self.data["ticker"], sort=False).transform(
                lambda x: x.ewm(alpha=alpha, adjust=False).mean()
            )
        else:
            ewm_var = s.ewm(alpha=alpha, adjust=False).mean()
        return self._align(np.sqrt(ewm_var.clip(lower=1e-8)), name)
