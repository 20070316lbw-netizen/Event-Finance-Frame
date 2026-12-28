"""区间与路径预测评价指标, HAC 均值检验, DM-HAC, MCS, BH-FDR 与动态分位数检验"""

from __future__ import annotations

import numpy as np
import pandas as pd

from event_finance_frame.metrics.interval import interval_score, path_interval_score
from event_finance_frame.metrics.statistical import (
    dm_hac_test,
    mcs_test,
    rolling_coverage_diagnostics,
)

from . import ALPHA


def _daily_loss_series(df: pd.DataFrame, loss: np.ndarray) -> pd.Series:
    """将逐行损失按交易日聚合为与 dm_hac_test / mcs_test 兼容的日序序列"""
    return pd.Series(loss, index=pd.to_datetime(df["date"])).groupby(level=0).mean().sort_index()


def pairwise_dm_row(
    df: pd.DataFrame,
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    *,
    label: str,
    max_lag: int = 5,
) -> dict[str, object]:
    """执行单对损失序列的日等权 DM-HAC 检验并返回字典摘要

    Args:
        df: 含 date 列的对齐数据框
        loss_a: 方案 A 逐行损失数组
        loss_b: 基准 B 逐行损失数组
        label: 对比描述标签
        max_lag: HAC 最大滞后阶数, 默认 5

    Returns:
        dict[str, object]: 含 comparison, row_diff, daily_diff, dm_stat, p_value, n_days

    Raises:
        ValueError: 样本交易日不足 10 天

    Example:
        >>> d = pd.DataFrame({"date": np.repeat(pd.date_range("2024-01-01", periods=12), 2)})
        >>> res = pairwise_dm_row(d, np.ones(24) * 0.1, np.ones(24) * 0.2, label="A vs B")
        >>> res["dm_stat"] < 0
        True
    """
    da = _daily_loss_series(df, loss_a)
    db = _daily_loss_series(df, loss_b)
    res = dm_hac_test(da, db, max_lag=max_lag)
    return {
        "comparison": label,
        "row_diff": float(np.mean(loss_a - loss_b)),
        "daily_diff": float(res["mean_diff"]),
        "dm_stat": float(res["dm_stat"]),
        "p_value": float(res["p_value"]),
        "n_days": int(res["n_days"]),
    }


def run_mcs(
    loss_dict: dict[str, pd.Series],
    *,
    block_len: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """运行 Hansen-Lunde-Nason MCS 检验并附带排名列

    Args:
        loss_dict: 候选名称到日度平均损失 Series 的映射字典
        block_len: 圆块自助法块长, 默认 5
        n_boot: 自助法重抽样次数, 默认 1000
        seed: 随机种子, 默认 42

    Returns:
        pd.DataFrame: 按 p_mcs 降序再按 daily_mean_loss 升序排列的 MCS 结果表

    Raises:
        ValueError: 候选数少于 2 个

    Example:
        >>> idx = pd.date_range("2024-01-01", periods=20)
        >>> out = run_mcs({"A": pd.Series(0.1, index=idx), "B": pd.Series(np.linspace(0.2, 0.3, 20), index=idx)}, n_boot=100)
        >>> out["candidate"].iloc[0]
        'A'
    """
    loss_df = pd.DataFrame(loss_dict)
    mcs = mcs_test(loss_df, block_len=block_len, n_boot=n_boot, seed=seed)
    mcs = mcs.sort_values(["p_mcs", "daily_mean_loss"], ascending=[False, True]).reset_index(drop=True)
    mcs.insert(0, "rank", np.arange(1, len(mcs) + 1))
    return mcs


def _vol_quintile_spread(
    df: pd.DataFrame,
    covered: np.ndarray,
    vol_col: str = "total_vol_22d",
) -> float:
    """计算按每日事前个股波动率五分位分组后的覆盖率极差 (max - min)"""
    if vol_col not in df.columns:
        return float("nan")
    tmp = pd.DataFrame(
        {
            "date": df["date"].to_numpy(),
            "vol": df[vol_col].to_numpy(dtype=np.float64),
            "cov": covered.astype(np.float64),
        }
    )
    tmp["q"] = tmp.groupby("date")["vol"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)
    )
    rates = tmp.groupby("q")["cov"].mean()
    return float(rates.max() - rates.min())


def eval_terminal_metrics(
    df: pd.DataFrame,
    lo_col: str,
    hi_col: str,
    *,
    alpha: float = ALPHA,
    vol_col: str = "total_vol_22d",
) -> tuple[dict[str, float], np.ndarray]:
    """全面评估终点区间的覆盖率, 分状态平衡度, 行/日均区间得分与动态稳定性

    Args:
        df: 包含 actual, date, filing_regime 与上下界列的 DataFrame
        lo_col: 下界列名
        hi_col: 上界列名
        alpha: 名义错失率, 默认 0.10
        vol_col: 事前波动率分组列名, 默认 "total_vol_22d"

    Returns:
        tuple[dict[str, float], np.ndarray]: 汇总指标字典与逐行 Interval Score 数组

    Raises:
        KeyError: 缺少必要列

    Example:
        >>> d = pd.DataFrame({
        ...     "date": pd.date_range("2024-01-01", periods=10),
        ...     "actual": [0.0] * 10,
        ...     "lo": [-0.1] * 10,
        ...     "hi": [0.1] * 10,
        ...     "filing_regime": [1] * 8 + [2, 0],
        ...     "total_vol_22d": np.linspace(0.01, 0.05, 10),
        ... })
        >>> met, _ = eval_terminal_metrics(d, "lo", "hi")
        >>> met["picp"] == 1.0
        True
    """
    y = df["actual"].to_numpy(dtype=np.float64)
    lo = df[lo_col].to_numpy(dtype=np.float64)
    hi = df[hi_col].to_numpy(dtype=np.float64)
    width = hi - lo
    covered = (y >= lo) & (y <= hi)
    is_row = interval_score(y, lo, hi, alpha=alpha)
    daily_is = float(_daily_loss_series(df, is_row).mean())
    roll_rmse, dq_stat, dq_p = rolling_coverage_diagnostics(df, covered, width, alpha=alpha)
    vol_spread = _vol_quintile_spread(df, covered, vol_col=vol_col)

    reg = df["filing_regime"].to_numpy()
    m0 = reg == 0
    m1 = reg == 1
    m2 = reg == 2
    post_cov = float(np.mean(covered[m0])) if np.any(m0) else float("nan")
    quiet_cov = float(np.mean(covered[m1])) if np.any(m1) else float("nan")
    due_cov = float(np.mean(covered[m2])) if np.any(m2) else float("nan")
    due_width = float(np.mean(width[m2])) if np.any(m2) else float("nan")

    metrics = {
        "n": len(y),
        "picp": float(np.mean(covered)),
        "lower_breach": float(np.mean(y < lo)),
        "upper_breach": float(np.mean(y > hi)),
        "mpiw": float(np.mean(width)),
        "row_is": float(np.mean(is_row)),
        "daily_is": daily_is,
        "rolling_cov_rmse": roll_rmse,
        "vol_q_spread": vol_spread,
        "post_cov": post_cov,
        "quiet_cov": quiet_cov,
        "due_cov": due_cov,
        "quiet_minus_due": quiet_cov - due_cov,
        "due_width": due_width,
        "dq_stat": dq_stat,
        "dq_p": dq_p,
    }
    return metrics, is_row


def eval_path_metrics(
    df: pd.DataFrame,
    lo_col: str,
    hi_col: str,
    *,
    ref_width: float,
    alpha: float = ALPHA,
    vol_col: str = "total_vol_22d",
) -> tuple[dict[str, float], np.ndarray]:
    """全面评估持有期全路径安全区间, 假突破率, 宽度比与 PathIS

    Args:
        df: 包含 actual, path_min_rx, path_max_rx, date, filing_regime 与上下界列的 DataFrame
        lo_col: 下界列名
        hi_col: 上界列名
        ref_width: 基准终点区间均宽, 用于计算 width_ratio
        alpha: 名义错失率, 默认 0.10
        vol_col: 事前波动率分组列名, 默认 "total_vol_22d"

    Returns:
        tuple[dict[str, float], np.ndarray]: 路径汇总指标字典与逐行 PathIS 数组

    Raises:
        KeyError: 缺少必要列

    Example:
        >>> d = pd.DataFrame({
        ...     "date": pd.date_range("2024-01-01", periods=10),
        ...     "actual": [0.0] * 10,
        ...     "path_min_rx": [-0.05] * 10,
        ...     "path_max_rx": [0.05] * 10,
        ...     "lo": [-0.1] * 10,
        ...     "hi": [0.1] * 10,
        ...     "filing_regime": [1] * 8 + [2, 0],
        ...     "total_vol_22d": np.linspace(0.01, 0.05, 10),
        ... })
        >>> met, _ = eval_path_metrics(d, "lo", "hi", ref_width=0.2)
        >>> met["path_cov"] == 1.0
        True
    """
    y = df["actual"].to_numpy(dtype=np.float64)
    pmin = df["path_min_rx"].to_numpy(dtype=np.float64)
    pmax = df["path_max_rx"].to_numpy(dtype=np.float64)
    lo = df[lo_col].to_numpy(dtype=np.float64)
    hi = df[hi_col].to_numpy(dtype=np.float64)
    width = hi - lo

    term_cov = (y >= lo) & (y <= hi)
    path_cov = (pmin >= lo) & (pmax <= hi)
    path_lo_breach = pmin < lo
    path_hi_breach = pmax > hi
    whipsaw_uncond = (~path_cov) & term_cov
    n_breach = int(np.sum(~path_cov))
    whipsaw_cond = float(np.sum(whipsaw_uncond) / n_breach) if n_breach > 0 else 0.0

    pis_row = path_interval_score(pmin, pmax, lo, hi, alpha=alpha)
    daily_pis = float(_daily_loss_series(df, pis_row).mean())
    roll_rmse, dq_stat, dq_p = rolling_coverage_diagnostics(df, path_cov, width, alpha=alpha)
    vol_spread = _vol_quintile_spread(df, path_cov, vol_col=vol_col)

    reg = df["filing_regime"].to_numpy()
    m0 = reg == 0
    m1 = reg == 1
    m2 = reg == 2
    post_cov = float(np.mean(path_cov[m0])) if np.any(m0) else float("nan")
    quiet_cov = float(np.mean(path_cov[m1])) if np.any(m1) else float("nan")
    due_cov = float(np.mean(path_cov[m2])) if np.any(m2) else float("nan")
    due_width = float(np.mean(width[m2])) if np.any(m2) else float("nan")
    mpiw = float(np.mean(width))

    metrics = {
        "n": len(y),
        "path_cov": float(np.mean(path_cov)),
        "path_breach": float(np.mean(~path_cov)),
        "path_lo_breach": float(np.mean(path_lo_breach)),
        "path_hi_breach": float(np.mean(path_hi_breach)),
        "term_cov": float(np.mean(term_cov)),
        "whipsaw_cond": whipsaw_cond,
        "whipsaw_uncond": float(np.mean(whipsaw_uncond)),
        "mpiw": mpiw,
        "width_ratio": mpiw / max(ref_width, 1e-12),
        "row_path_is": float(np.mean(pis_row)),
        "daily_path_is": daily_pis,
        "rolling_path_rmse": roll_rmse,
        "vol_q_path_spread": vol_spread,
        "post_path_cov": post_cov,
        "quiet_path_cov": quiet_cov,
        "due_path_cov": due_cov,
        "quiet_minus_due_path": quiet_cov - due_cov,
        "due_width": due_width,
        "dq_stat": dq_stat,
        "dq_p": dq_p,
    }
    return metrics, pis_row
