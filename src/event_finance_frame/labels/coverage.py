"""终点覆盖, 路径安全与假突破标签工具"""

from __future__ import annotations

import pandas as pd

__all__ = ["CoverageLabel"]


class CoverageLabel:
    """基于预测区间上下界 [lower, upper] 的终点覆盖, 路径安全与假突破标签计算器

    处理流程:
        初始化: 保存预测下界 lower, 上界 upper, 并预计算两者均非空的有效性掩码 _bounds_ok
        各方法基于同一组区间对输入序列做逐点布尔判断, 任一输入缺失时返回 pandas 可空布尔 <NA>

    方法:
        terminal_covered(terminal): 持有期终点收益是否落在闭区间 [lower, upper] 内
        path_safe(path_min, path_max): 持有期全路径极值是否始终保持在闭区间 [lower, upper] 内
        whipsaw(terminal, path_min, path_max): 是否为 "途中越界, 终点回到区间内" 的假突破样本
        summary(terminal, path_min, path_max): 一次性返回 terminal_covered, path_safe 与 whipsaw 三列宽表
    """

    def __init__(self, lower: pd.Series, upper: pd.Series) -> None:
        self.lower = lower
        self.upper = upper
        self._bounds_ok = lower.notna() & upper.notna()

    def terminal_covered(
        self,
        terminal: pd.Series,
        *,
        name: str = "terminal_covered",
    ) -> pd.Series:
        """判断持有期终点收益是否落在闭区间 [lower, upper] 内

        Args:
            terminal: 持有期终点累计收益序列 (如 y_5d)
            name: 输出列名, 默认 "terminal_covered"

        Returns:
            pd.Series: 可空布尔序列, 边界或终点缺失时为 NA

        Raises:
            ValueError: 索引无法对齐

        Example:
            >>> CoverageLabel(pd.Series([-0.02]), pd.Series([0.02])).terminal_covered(pd.Series([0.01])).tolist()
            [True]
        """
        ok = self._bounds_ok & terminal.notna()
        out = (terminal.ge(self.lower) & terminal.le(self.upper)).astype("boolean").where(ok)
        return out.rename(name)

    def path_safe(
        self,
        path_min: pd.Series,
        path_max: pd.Series,
        *,
        name: str = "path_safe",
    ) -> pd.Series:
        """判断持有期全路径极值是否始终保持在闭区间 [lower, upper] 内

        Args:
            path_min: 持有期路径最低累计收益序列
            path_max: 持有期路径最高累计收益序列
            name: 输出列名, 默认 "path_safe"

        Returns:
            pd.Series: 可空布尔序列, 边界或极值缺失时为 NA

        Raises:
            ValueError: 索引无法对齐

        Example:
            >>> CoverageLabel(pd.Series([-0.02]), pd.Series([0.02])).path_safe(pd.Series([-0.03]), pd.Series([0.02])).tolist()
            [False]
        """
        ok = self._bounds_ok & path_min.notna() & path_max.notna()
        out = (path_min.ge(self.lower) & path_max.le(self.upper)).astype("boolean").where(ok)
        return out.rename(name)

    def whipsaw(
        self,
        terminal: pd.Series,
        path_min: pd.Series,
        path_max: pd.Series,
        *,
        name: str = "whipsaw",
    ) -> pd.Series:
        """判断路径中途越界但终点回到区间内的假突破样本

        Args:
            terminal: 持有期终点累计收益序列
            path_min: 持有期路径最低累计收益序列
            path_max: 持有期路径最高累计收益序列
            name: 输出列名, 默认 "whipsaw"

        Returns:
            pd.Series: 可空布尔序列

        Raises:
            ValueError: 索引无法对齐

        Example:
            >>> CoverageLabel(pd.Series([-0.02]), pd.Series([0.02])).whipsaw(pd.Series([0.01]), pd.Series([-0.03]), pd.Series([0.02])).tolist()
            [True]
        """
        term = self.terminal_covered(terminal)
        safe = self.path_safe(path_min, path_max)
        ok = term.notna() & safe.notna()
        return (term & ~safe).where(ok).rename(name)

    def summary(
        self,
        terminal: pd.Series,
        path_min: pd.Series,
        path_max: pd.Series,
    ) -> pd.DataFrame:
        """一次性返回 terminal_covered, path_safe 与 whipsaw 三列标签

        Args:
            terminal: 持有期终点累计收益序列
            path_min: 持有期路径最低累计收益序列
            path_max: 持有期路径最高累计收益序列

        Returns:
            pd.DataFrame: 沿用 lower 索引的三列宽表

        Raises:
            ValueError: 索引无法对齐

        Example:
            >>> CoverageLabel(pd.Series([-0.02]), pd.Series([0.02])).summary(pd.Series([0.01]), pd.Series([-0.03]), pd.Series([0.02])).iloc[0].tolist()
            [True, False, True]
        """
        term = self.terminal_covered(terminal)
        safe = self.path_safe(path_min, path_max)
        ok = term.notna() & safe.notna()
        return pd.DataFrame(
            {
                "terminal_covered": term,
                "path_safe": safe,
                "whipsaw": (term & ~safe).where(ok),
            },
            index=self.lower.index,
        )
