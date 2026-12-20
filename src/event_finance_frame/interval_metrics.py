"""共享的分位数损失, 预测区间评估和日均损失差检验"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm


def pinball_loss(
    y: np.ndarray | pd.Series,
    q: np.ndarray | pd.Series,
    tau: float,
) -> np.ndarray:
    """计算指定分位点 tau 的 Pinball Loss (弹球损失)

    Args:
        y: 真实观测值序列
        q: 模型预测的 tau 分位数序列
        tau: 分位数水平, 需在 (0, 1) 内

    Returns:
        np.ndarray: 逐样本非负损失数组, 单位与 y 一致

    Raises:
        ValueError: tau 不在 (0, 1) 内

    Example:
        >>> pinball_loss(np.array([0.1, -0.1]), np.array([0.0, 0.0]), 0.5).tolist()
        [0.05, 0.05]
    """
    if not (0.0 < tau < 1.0):
        raise ValueError("tau 必须在 (0, 1) 内")
    diff = np.asarray(y, dtype=np.float64) - np.asarray(q, dtype=np.float64)
    return np.maximum(tau * diff, (tau - 1.0) * diff)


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


def conditional_coverage_table(
    df: pd.DataFrame,
    regime_col: str,
    alpha: float = 0.10,
) -> pd.DataFrame:
    """按给定状态分组计算条件覆盖率, 上下越界率, 区间宽度与 Interval Score

    Args:
        df: 包含 actual, lower, median, upper 与 regime_col 的 DataFrame
        regime_col: 分组状态列名
        alpha: 名义错失率, 默认 0.10

    Returns:
        pd.DataFrame: 按 regime_col 分组汇总后的评估指标表

    Raises:
        KeyError: 缺少指定分组列或区间列

    Example:
        >>> frame = pd.DataFrame({
        ...     "regime": ["Low", "High"],
        ...     "actual": [0.0, 0.2],
        ...     "lower": [-0.1, -0.1],
        ...     "median": [0.0, 0.0],
        ...     "upper": [0.1, 0.1],
        ... })
        >>> len(conditional_coverage_table(frame, "regime"))
        2
    """
    rows = []
    for state, grp in df.groupby(regime_col, observed=True, sort=False):
        stats = evaluate_intervals(grp, alpha=alpha)
        stats[regime_col] = state
        rows.append(stats)
    out = pd.DataFrame(rows)
    cols = [regime_col] + [c for c in out.columns if c != regime_col]
    return out[cols]


def dm_hac_test(
    loss_a: pd.Series,
    loss_b: pd.Series,
    max_lag: int = 5,
) -> dict[str, float]:
    """对每日截面平均损失序列差做带 Newey-West HAC 修正的 Diebold-Mariano 检验

    检验假设 H0: E[loss_a - loss_b] = 0
    dm_stat < 0 表示模型 A 平均损失显著低于模型 B

    Args:
        loss_a: 模型 A 的逐样本损失序列, 需包含 date 索引层级或按日期对齐
        loss_b: 模型 B 的逐样本损失序列, 索引与 loss_a 一致
        max_lag: Bartlett 核最大滞后阶数, 5 日重叠标签默认取 5

    Returns:
        dict[str, float]: 包含 mean_diff, dm_stat, p_value, n_days

    Raises:
        ValueError: 索引无法按日期分组或有效交易日数少于 10 天

    Example:
        >>> dates = pd.date_range("2024-01-01", periods=30, freq="B")
        >>> a = pd.Series(np.ones(30) * 0.1, index=dates)
        >>> b = pd.Series(np.ones(30) * 0.2 + np.linspace(-0.01, 0.01, 30), index=dates)
        >>> dm_hac_test(a, b, max_lag=5)["dm_stat"] < -5.0
        True
    """
    if isinstance(loss_a.index, pd.MultiIndex) and "date" in loss_a.index.names:
        daily_a = loss_a.groupby(level="date").mean()
        daily_b = loss_b.groupby(level="date").mean()
    else:
        daily_a = loss_a.groupby(loss_a.index).mean()
        daily_b = loss_b.groupby(loss_b.index).mean()

    diff = (daily_a - daily_b).dropna().sort_index().to_numpy(dtype=np.float64)
    n = len(diff)
    if n < 10:
        raise ValueError("有效交易日数不足 10 天, 无法执行 DM-HAC 检验")

    mean_diff = float(np.mean(diff))
    centered = diff - mean_diff
    gamma0 = float(np.dot(centered, centered) / n)
    lrv = gamma0
    lags = min(max_lag, n - 1)
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        cov = float(np.dot(centered[lag:], centered[:-lag]) / n)
        lrv += 2.0 * weight * cov

    se = np.sqrt(max(lrv, 1e-18) / n)
    stat = mean_diff / se
    p_val = float(2.0 * norm.sf(abs(stat)))
    return {
        "mean_diff": mean_diff,
        "dm_stat": float(stat),
        "p_value": p_val,
        "n_days": float(n),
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


def mcs_test(
    loss_df: pd.DataFrame,
    *,
    block_len: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """执行 Hansen-Lunde-Nason 模型置信集 (MCS) 圆块自助法检验

    Args:
        loss_df: 日度损失宽表, 行为交易日, 列为各候选模型
        block_len: 圆块自助法块长, 默认 5
        n_boot: 自助法重抽样次数, 默认 1000
        seed: 随机数种子, 默认 42

    Returns:
        pd.DataFrame: 按日均损失升序排列的结果表, 含 candidate, daily_mean_loss, p_mcs, in_90, in_95

    Raises:
        ValueError: 候选模型数不足 2 个

    Example:
        >>> df = pd.DataFrame({"a": [0.1] * 20, "b": np.linspace(0.2, 0.3, 20)})
        >>> mcs_test(df, n_boot=100)["candidate"].iloc[0]
        'a'
    """
    clean = loss_df.dropna().sort_index()
    names = list(clean.columns)
    mat = clean.to_numpy(dtype=np.float64)
    t_days, m_cand = mat.shape
    if m_cand < 2:
        raise ValueError("至少需要 2 个候选模型")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(t_days / block_len))
    starts = rng.integers(0, t_days, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)
    boot_idx = (
        (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :t_days]
        % t_days
    )
    boot_mean = mat[boot_idx].mean(axis=1)

    active = list(range(m_cand))
    p_vals = np.ones(m_cand, dtype=np.float64)
    running_p = 0.0
    while len(active) > 1:
        sub_l = mat[:, active]
        sub_b = boot_mean[:, active]
        l_bar = sub_l.mean(axis=0)
        d_bar = l_bar - l_bar.mean()
        d_boot = (sub_b - sub_b.mean(axis=1, keepdims=True)) - d_bar[None, :]
        se = np.sqrt(np.maximum(np.mean(d_boot**2, axis=0), 1e-18))
        t_stats = d_bar / se
        t_max = float(np.max(t_stats))
        t_boot_max = np.max(d_boot / se[None, :], axis=1)
        running_p = max(running_p, float(np.mean(t_boot_max >= t_max)))
        worst = active.pop(int(np.argmax(t_stats)))
        p_vals[worst] = running_p

    return (
        pd.DataFrame(
            {
                "candidate": names,
                "daily_mean_loss": mat.mean(axis=0),
                "p_mcs": p_vals,
                "in_90": p_vals >= 0.10,
                "in_95": p_vals >= 0.05,
            }
        )
        .sort_values("daily_mean_loss")
        .reset_index(drop=True)
    )


def dq_test(
    hit: np.ndarray | pd.Series,
    width: np.ndarray | pd.Series,
    *,
    n_lags: int = 4,
    alpha: float = 0.10,
) -> dict[str, float]:
    """对日度覆盖率残差序列执行 Engle-Manganelli 动态分位数 (DQ) 检验

    Args:
        hit: 日度覆盖率序列 (或 0/1 命中指示序列)
        width: 对应日度区间宽度序列
        n_lags: 滞后阶数, 默认 4
        alpha: 名义错失率, 默认 0.10

    Returns:
        dict[str, float]: 包含 dq_stat, p_value, df

    Raises:
        ValueError: 序列长度不足以构造滞后项

    Example:
        >>> rng = np.random.default_rng(0)
        >>> h = rng.normal(0.9, 0.02, 100)
        >>> w = np.ones(100) * 0.1
        >>> dq_test(h, w)["df"]
        6.0
    """
    h = np.asarray(hit, dtype=np.float64) - (1.0 - alpha)
    w = np.asarray(width, dtype=np.float64)
    if len(h) <= n_lags:
        raise ValueError("序列长度不足以构造滞后项")
    cols = [np.ones(len(h) - n_lags)]
    for lag in range(1, n_lags + 1):
        cols.append(h[n_lags - lag : len(h) - lag])
    cols.append(w[n_lags:])
    x_mat = np.column_stack(cols)
    y_vec = h[n_lags:]
    beta = np.linalg.lstsq(x_mat, y_vec, rcond=None)[0]
    y_hat = x_mat @ beta
    stat = float(np.dot(y_hat, y_hat) / max(float(np.var(y_vec, ddof=1)), 1e-12))
    df = float(x_mat.shape[1])
    return {"dq_stat": stat, "p_value": float(1.0 - chi2.cdf(stat, df=df)), "df": df}
