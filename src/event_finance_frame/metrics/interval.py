"""预测区间评估指标与区间评价器"""

from __future__ import annotations

import numpy as np
import pandas as pd


def interval_score(
    y: np.ndarray | pd.Series,
    lower: np.ndarray | pd.Series,
    upper: np.ndarray | pd.Series,
    alpha: float = 0.10,
) -> np.ndarray:
    """计算 Gneiting & Raftery (2007) Interval Score (与 Winkler Score 等价)

    满足恒等式 IS_alpha = (2 / alpha) * (pinball(alpha/2) + pinball(1 - alpha/2))

    Args:
        y: 真实观测值序列
        lower: 预测区间下界序列
        upper: 预测区间上界序列
        alpha: 名义错失率 (90% 区间对应 0.10), 默认 0.10

    Returns:
        np.ndarray: 逐样本 Interval Score 数组, 越低越好

    Raises:
        ValueError: alpha 不在 (0, 1) 内

    Example:
        >>> interval_score(np.array([0.0, 0.15]), np.array([-0.1, -0.1]), np.array([0.1, 0.1]), 0.10).round(6).tolist()
        [0.2, 1.2]
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha 必须在 (0, 1) 内")
    y_arr = np.asarray(y, dtype=np.float64)
    lo_arr = np.asarray(lower, dtype=np.float64)
    hi_arr = np.asarray(upper, dtype=np.float64)
    penalty = (2.0 / alpha) * (
        np.maximum(lo_arr - y_arr, 0.0) + np.maximum(y_arr - hi_arr, 0.0)
    )
    return (hi_arr - lo_arr) + penalty


def evaluate_intervals(
    df: pd.DataFrame,
    alpha: float = 0.10,
) -> dict[str, float]:
    """汇总预测区间的覆盖率, 宽度, Interval Score 与重排前后分位数交叉率

    Args:
        df: 包含列 actual, lower, median, upper 的 DataFrame
            若包含 raw_lower, raw_median, raw_upper 列则单独统计重排前交叉率及最小分位间隔
        alpha: 名义错失率, 默认 0.10

    Returns:
        dict[str, float]: 包含 n_obs, picp, lower_breach, upper_breach,
        mpiw, interval_score, median_mae, crossing_rate, post_crossing_rate,
        min_raw_lo_gap, min_raw_hi_gap

    Raises:
        KeyError: 缺少 actual, lower, median 或 upper 列

    Example:
        >>> test_df = pd.DataFrame({
        ...     "actual": [0.0, 0.2],
        ...     "lower": [-0.1, -0.1],
        ...     "median": [0.0, 0.0],
        ...     "upper": [0.1, 0.1],
        ... })
        >>> evaluate_intervals(test_df, alpha=0.10)["picp"]
        0.5
    """
    y = df["actual"].to_numpy(dtype=np.float64)
    lo = df["lower"].to_numpy(dtype=np.float64)
    med = df["median"].to_numpy(dtype=np.float64)
    hi = df["upper"].to_numpy(dtype=np.float64)

    post_crossing = float(np.mean((lo > med) | (med > hi) | (lo > hi)))
    if {"raw_lower", "raw_median", "raw_upper"}.issubset(df.columns):
        r_lo = df["raw_lower"].to_numpy(dtype=np.float64)
        r_med = df["raw_median"].to_numpy(dtype=np.float64)
        r_hi = df["raw_upper"].to_numpy(dtype=np.float64)
        crossing = float(np.mean((r_lo > r_med) | (r_med > r_hi) | (r_lo > r_hi)))
        min_lo_gap = float(np.min(r_med - r_lo))
        min_hi_gap = float(np.min(r_hi - r_med))
    else:
        crossing = post_crossing
        min_lo_gap = float(np.min(med - lo))
        min_hi_gap = float(np.min(hi - med))

    covered = (y >= lo) & (y <= hi)
    return {
        "n_obs": float(len(y)),
        "picp": float(np.mean(covered)),
        "lower_breach": float(np.mean(y < lo)),
        "upper_breach": float(np.mean(y > hi)),
        "mpiw": float(np.mean(hi - lo)),
        "interval_score": float(np.mean(interval_score(y, lo, hi, alpha=alpha))),
        "median_mae": float(np.mean(np.abs(y - med))),
        "crossing_rate": crossing,
        "post_crossing_rate": post_crossing,
        "min_raw_lo_gap": min_lo_gap,
        "min_raw_hi_gap": min_hi_gap,
    }


def path_interval_score(
    path_min: np.ndarray | pd.Series,
    path_max: np.ndarray | pd.Series,
    lower: np.ndarray | pd.Series,
    upper: np.ndarray | pd.Series,
    alpha: float = 0.10,
) -> np.ndarray:
    """计算路径惩罚区间得分 PathIS, 对路径下破与上破施加 (2 / alpha) 线性惩罚

    Args:
        path_min: 持有期路径最小值序列
        path_max: 持有期路径最大值序列
        lower: 预测区间下界序列
        upper: 预测区间上界序列
        alpha: 名义错失率, 默认 0.10

    Returns:
        np.ndarray: 逐样本路径区间得分数组, 越低越好

    Raises:
        ValueError: alpha 不在 (0, 1) 内

    Example:
        >>> path_interval_score(np.array([-0.05]), np.array([0.05]), np.array([-0.1]), np.array([0.1]), 0.10).round(4).tolist()
        [0.2]
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha 必须在 (0, 1) 内")
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    p_min = np.asarray(path_min, dtype=np.float64)
    p_max = np.asarray(path_max, dtype=np.float64)
    penalty = (2.0 / alpha) * (
        np.maximum(lo - p_min, 0.0) + np.maximum(p_max - hi, 0.0)
    )
    return (hi - lo) + penalty


class IntervalMetrics:
    """按行评价预测区间。输入为等长的一维数组，Series 的索引须一致。

    处理流程:
        初始化: 校验 alpha 在 (0, 1) 内，将 lower 与 upper 转为等长一维有限浮点数组，
        并校验 lower <= upper。若 lower 为 pd.Series，则记录其索引用于后续输入对齐校验。
        评价方法: 默认按行计算指标后对全部样本取均值 (reduction="mean")，
        传 reduction="none" 时返回逐行数组。调用前需统一筛除缺失值与无穷值。

    属性:
        alpha (float): 名义错失率，目标覆盖率为 1 - alpha。
        index (pd.Index | None): lower 为 pd.Series 时保留的索引，否则为 None。
        lower (np.ndarray): 预测区间下界的一维浮点数组。
        upper (np.ndarray): 预测区间上界的一维浮点数组。

    方法:
        width(reduction="mean"): 计算区间宽度 upper - lower。
        coverage(actual, reduction="mean"): 计算终点是否落入闭区间 [lower, upper]。
        coverage_error(actual): 计算总体覆盖率与目标覆盖率 1 - alpha 的绝对差。
        winkler(actual, reduction="mean"): 计算 Gneiting & Raftery Interval / Winkler Score。
        path_coverage(path_min, path_max, reduction="mean"): 计算全路径极值是否始终位于区间内。
        path_score(path_min, path_max, reduction="mean"): 计算路径惩罚区间得分 PathIS。
    """

    def __init__(self, lower, upper, alpha: float = 0.10):
        """初始化预测区间评价器并校验上下界与名义错失率。

        Args:
            lower: 预测区间下界，一维等长序列 (数组、列表或 pd.Series)，不可含 NaN/Inf。
            upper: 预测区间上界，一维等长序列，不可含 NaN/Inf；若与 lower 同为
                pd.Series 则索引须一致，且逐行满足 lower <= upper。
            alpha: 名义错失率 (如 90% 区间对应 0.10)，须满足 0 < alpha < 1，默认 0.10。

        Raises:
            ValueError: alpha 不在 (0, 1) 内、上下界索引不一致、维度不为 1、
                长度不一致、存在缺失值或无穷值，或存在 lower > upper。

        Example:
            >>> m = IntervalMetrics([-0.1, -0.2], [0.1, 0.2], alpha=0.10)
            >>> round(m.width(), 6)
            0.3
        """
        if not 0 < alpha < 1:
            raise ValueError("alpha 必须在 (0, 1) 内")
        self.alpha = alpha
        self.index = lower.index if isinstance(lower, pd.Series) else None
        self.lower = np.asarray(lower, dtype=float)
        self.upper = self._values(upper)
        if np.any(self.lower > self.upper):
            raise ValueError("区间下界不能大于上界")

    def _values(self, values):
        """校验并将输入序列转换为与 lower 等长、有限的一维浮点数组。

        Args:
            values: 待校验的一维序列。当实例记录了 lower 的 Series 索引且
                values 也为 pd.Series 时，会校验两者索引是否完全一致。

        Returns:
            np.ndarray: 校验通过的一维 float64 数组，形状与 self.lower 相同。

        Raises:
            ValueError: Series 索引不一致、维度不为 1、形状与 self.lower 不一致，
                或 values / self.lower 中存在 NaN 或无穷值。
        """
        if (
            isinstance(values, pd.Series)
            and self.index is not None
            and not values.index.equals(self.index)
        ):
            raise ValueError("输入索引不一致")
        arr = np.asarray(values, dtype=float)
        if arr.ndim != 1 or arr.shape != self.lower.shape:
            raise ValueError("输入必须是等长的一维数组")
        if not np.isfinite(arr).all() or not np.isfinite(self.lower).all():
            raise ValueError("请先统一筛除缺失值和无穷值")
        return arr

    @staticmethod
    def _reduce(values, reduction):
        """内部不访问 self 元素的方法，按指定方式聚合逐行指标数组。

        Args:
            values: 逐行指标数组 (数值或布尔类型)。
            reduction: 聚合方式，支持 "mean" (返回均值，空数组返回 np.nan)
                或 "none" (原样返回逐行数组)。

        Returns:
            float | np.ndarray: reduction="mean" 时返回 float 标量或 np.nan；
                reduction="none" 时原样返回 values。

        Raises:
            ValueError: reduction 不是 "mean" 或 "none"。
        """
        if reduction == "none":
            return values
        if reduction == "mean":
            return float(values.mean()) if values.size else np.nan
        raise ValueError("reduction 仅支持 mean 或 none")

    def width(self, reduction="mean"):
        """计算预测区间宽度 upper - lower。

        Args:
            reduction: 聚合方式，"mean" 返回平均宽度 (MPIW)，"none" 返回逐行宽度数组。
                默认 "mean"。

        Returns:
            float | np.ndarray: 平均区间宽度 (空数组时为 np.nan) 或逐行宽度数组。

        Raises:
            ValueError: reduction 不是 "mean" 或 "none"。

        Example:
            >>> IntervalMetrics([-1.0, 0.0], [1.0, 2.0]).width()
            2.0
        """
        return self._reduce(self.upper - self.lower, reduction)

    def coverage(self, actual, reduction="mean"):
        """计算实际值是否落入预测闭区间 [lower, upper]。

        Args:
            actual: 真实观测值序列，一维且与 lower 等长，不可含 NaN/Inf；
                若与 lower 同为 pd.Series 则索引须一致。
            reduction: 聚合方式，"mean" 返回总体覆盖率 (PICP)，"none" 返回逐行布尔命中数组。
                默认 "mean"。

        Returns:
            float | np.ndarray: 总体覆盖率 (空数组时为 np.nan) 或逐行布尔数组。

        Raises:
            ValueError: actual 校验未通过，或 reduction 不是 "mean" 或 "none"。

        Example:
            >>> IntervalMetrics([-1.0, 0.0], [1.0, 2.0]).coverage([0.0, 3.0])
            0.5
        """
        y = self._values(actual)
        return self._reduce((self.lower <= y) & (y <= self.upper), reduction)

    def coverage_error(self, actual):
        """先计算总体覆盖率，再取与目标覆盖率的绝对差。

        目标覆盖率由初始化时的 alpha 决定，为 1 - alpha。

        Args:
            actual: 真实观测值序列，一维且与 lower 等长，不可含 NaN/Inf；
                若与 lower 同为 pd.Series 则索引须一致。

        Returns:
            float: |coverage(actual) - (1 - alpha)|，空数组时为 np.nan。

        Raises:
            ValueError: actual 校验未通过。

        Example:
            >>> round(IntervalMetrics([-1.0, 0.0], [1.0, 2.0], alpha=0.10).coverage_error([0.0, 3.0]), 6)
            0.4
        """
        return abs(self.coverage(actual) - (1 - self.alpha))

    def winkler(self, actual, reduction="mean"):
        """计算 Gneiting & Raftery Interval Score (与 Winkler Score 等价)。

        内部调用 interval_score，得分越低越好。

        Args:
            actual: 真实观测值序列，一维且与 lower 等长，不可含 NaN/Inf；
                若与 lower 同为 pd.Series 则索引须一致。
            reduction: 聚合方式，"mean" 返回平均得分，"none" 返回逐行得分数组。
                默认 "mean"。

        Returns:
            float | np.ndarray: 平均 Winkler / Interval Score (空数组时为 np.nan) 或逐行得分数组。

        Raises:
            ValueError: actual 校验未通过，或 reduction 不是 "mean" 或 "none"。

        Example:
            >>> round(IntervalMetrics([-0.1, -0.1], [0.1, 0.1], alpha=0.10).winkler([0.0, 0.15]), 6)
            0.7
        """
        scores = interval_score(
            self._values(actual), self.lower, self.upper, self.alpha
        )
        return self._reduce(scores, reduction)

    def path_coverage(self, path_min, path_max, reduction="mean"):
        """判断持有期全路径极值是否始终落入预测闭区间 [lower, upper]。

        当且仅当 lower <= path_min 且 path_max <= upper 时记为覆盖。

        Args:
            path_min: 持有期路径最小值序列，一维等长且不含 NaN/Inf；
                若与 lower 同为 pd.Series 则索引须一致。
            path_max: 持有期路径最大值序列，一维等长且不含 NaN/Inf；
                若与 lower 同为 pd.Series 则索引须一致。
            reduction: 聚合方式，"mean" 返回全路径覆盖率，"none" 返回逐行布尔数组。
                默认 "mean"。

        Returns:
            float | np.ndarray: 全路径覆盖率 (空数组时为 np.nan) 或逐行布尔数组。

        Raises:
            ValueError: path_min 或 path_max 校验未通过，或 reduction 不是 "mean" 或 "none"。

        Example:
            >>> IntervalMetrics([-1.0, 0.0], [1.0, 2.0]).path_coverage([-0.5, -0.5], [0.5, 1.5])
            0.5
        """
        low, high = self._values(path_min), self._values(path_max)
        return self._reduce((self.lower <= low) & (high <= self.upper), reduction)

    def path_score(self, path_min, path_max, reduction="mean"):
        """计算路径惩罚区间得分 PathIS。

        内部调用 path_interval_score，对路径下破 lower 与上破 upper 施加 (2 / alpha) 线性惩罚，
        得分越低越好。

        Args:
            path_min: 持有期路径最小值序列，一维等长且不含 NaN/Inf；
                若与 lower 同为 pd.Series 则索引须一致。
            path_max: 持有期路径最大值序列，一维等长且不含 NaN/Inf；
                若与 lower 同为 pd.Series 则索引须一致。
            reduction: 聚合方式，"mean" 返回平均得分，"none" 返回逐行得分数组。
                默认 "mean"。

        Returns:
            float | np.ndarray: 平均 PathIS (空数组时为 np.nan) 或逐行得分数组。

        Raises:
            ValueError: path_min 或 path_max 校验未通过，或 reduction 不是 "mean" 或 "none"。

        Example:
            >>> round(IntervalMetrics([-0.1], [0.1], alpha=0.10).path_score([-0.05], [0.05]), 6)
            0.2
        """
        scores = path_interval_score(
            self._values(path_min),
            self._values(path_max),
            self.lower,
            self.upper,
            self.alpha,
        )
        return self._reduce(scores, reduction)
