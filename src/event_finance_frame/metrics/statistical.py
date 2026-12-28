"""条件覆盖率汇总与预测损失统计检验"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from .interval import evaluate_intervals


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
    boot_idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[
        :, :t_days
    ] % t_days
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


def nw_hac_mean(values: pd.Series | np.ndarray, *, max_lag: int = 5) -> dict[str, float]:
    """计算一维时间序列均值的 Newey-West Bartlett HAC 标准误, t 统计量及 95% 置信区间

    Args:
        values: 一维日度损失差或收益率序列, 忽略非有限值
        max_lag: Bartlett 核最大滞后阶数, 5 日重叠标签默认取 5

    Returns:
        dict[str, float]: 含 n, mean, se, ci_low, ci_high, t_stat, p_val, 少于 3 项时仅返回有效计数与均值, 其余为 NaN

    Raises:
        ValueError: 输入维度不为 1

    Example:
        >>> res = nw_hac_mean(np.array([0.01, 0.02, 0.015, 0.025, 0.02, 0.03]), max_lag=1)
        >>> res["t_stat"] > 0
        True
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("values 必须为一维序列")
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        m = float(np.mean(arr)) if n > 0 else float("nan")
        return {
            "n": float(n),
            "mean": m,
            "se": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "t_stat": float("nan"),
            "p_val": float("nan"),
        }
    lags = max(0, min(int(max_lag), n - 2))
    mean = float(np.mean(arr))
    centered = arr - mean
    gamma0 = float(np.dot(centered, centered)) / n
    lrv = gamma0
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        lrv += 2.0 * w * float(np.dot(centered[lag:], centered[:-lag])) / n
    if lrv <= 0.0:
        lrv = gamma0
    se = float(np.sqrt(max(lrv, 1e-24) / n))
    t_stat = mean / se
    p_val = float(2.0 * norm.sf(abs(t_stat)))
    return {
        "n": float(n),
        "mean": mean,
        "se": se,
        "ci_low": mean - 1.96 * se,
        "ci_high": mean + 1.96 * se,
        "t_stat": float(t_stat),
        "p_val": p_val,
    }


def bh_fdr(pvals: np.ndarray | list[float]) -> np.ndarray:
    """计算 Benjamini-Hochberg 多重检验错误发现率校正 q 值

    Args:
        pvals: 一维有限 p 值序列, 范围 [0, 1]

    Returns:
        np.ndarray: 与输入等长的单调校正 q 值数组

    Raises:
        ValueError: 输入为空

    Example:
        >>> bh_fdr([0.01, 0.04, 0.20]).round(4).tolist()
        [0.03, 0.06, 0.2]
    """
    p = np.asarray(pvals, dtype=np.float64)
    if p.size == 0:
        raise ValueError("pvals 不能为空")
    m = len(p)
    order = np.argsort(p)
    sorted_p = p[order]
    q = sorted_p * m / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def rolling_coverage_diagnostics(
    df: pd.DataFrame,
    covered: np.ndarray,
    width: np.ndarray,
    *,
    alpha: float,
    window: int = 63,
) -> tuple[float, float, float]:
    """按日等权计算滚动覆盖率 RMSE 和四阶动态分位数检验

    Args:
        df: 任意索引, date 列为交易日
        covered: 逐行覆盖标记, 与 df 顺序一致
        width: 逐行区间宽度, 单位与预测值相同, 输入须完整
        alpha: 错失概率, 在 (0, 1) 内
        window: 正整数交易日数, 默认 63

    Returns:
        tuple: 覆盖率 RMSE, DQ 统计量和 p 值, 不满窗口时 RMSE 为 NaN

    Raises:
        ValueError: 有效交易日不足 5 日

    Example:
        >>> d = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=8)})
        >>> round(rolling_coverage_diagnostics(d, np.ones(8), np.ones(8), alpha=0.1, window=5)[0], 2)
        0.1"""
    daily = (
        pd.DataFrame(
            {
                "date": pd.to_datetime(df["date"]).to_numpy(),
                "cov": covered.astype(np.float64),
                "w": width.astype(np.float64),
            }
        )
        .groupby("date", sort=True)
        .mean()
    )
    roll = daily["cov"].rolling(window, min_periods=window).mean().dropna()
    rmse = float(np.sqrt(np.mean((roll - (1.0 - alpha)) ** 2))) if len(roll) else float("nan")
    dq = dq_test(daily["cov"], daily["w"], n_lags=4, alpha=alpha)
    return rmse, float(dq["dq_stat"]), float(dq["p_value"])
