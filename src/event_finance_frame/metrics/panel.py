"""面板预测评估, 横截面排序与时间序列推断"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from .statistical import bh_fdr as adjust_finite


def newey_west_mean(
    values: pd.Series | np.ndarray,
    lags: int = 6,
) -> dict[str, float]:
    """计算时间序列均值的 Newey-West (1987) Bartlett HAC 标准误与 t 检验

    Args:
        values: 一维时间序列观测值
        lags: Bartlett 核最大滞后阶数, 5 日重叠样本默认取 6

    Returns:
        dict[str, float]: 包含 n, lags_used, mean, std, se, t_stat, p_val, win_rate

    Raises:
        ValueError: 输入不是一维序列

    Example:
        >>> res = newey_west_mean(np.array([0.01, 0.02, 0.015, 0.025, 0.02, 0.03]), lags=2)
        >>> res["t_stat"] > 0
        True
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError("values 必须为一维序列")
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        return {
            "n": float(n),
            "lags_used": 0.0,
            "mean": float(np.mean(arr)) if n > 0 else float("nan"),
            "std": float(np.std(arr, ddof=1)) if n > 1 else float("nan"),
            "se": float("nan"),
            "t_stat": float("nan"),
            "p_val": float("nan"),
            "win_rate": float(np.mean(arr > 0.0)) if n > 0 else float("nan"),
        }

    eff_lags = int(lags)
    if n < 100:
        eff_lags = min(eff_lags, max(2, n // 10))
    eff_lags = max(0, min(eff_lags, n - 2))

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    e = arr - mean
    gamma0 = float(np.dot(e, e)) / n
    omega = gamma0
    for lag in range(1, eff_lags + 1):
        weight = 1.0 - lag / (eff_lags + 1.0)
        gamma_l = float(np.dot(e[lag:], e[:-lag])) / n
        omega += 2.0 * weight * gamma_l

    if omega <= 0.0:
        omega = gamma0
    se = float(np.sqrt(max(omega, 1e-24) / n))
    t_stat = mean / se if se > 0.0 else float("nan")
    p_val = float(2.0 * sp_stats.t.sf(abs(t_stat), df=n - 1)) if np.isfinite(t_stat) else float("nan")
    return {
        "n": float(n),
        "lags_used": float(eff_lags),
        "mean": mean,
        "std": std,
        "se": se,
        "t_stat": t_stat,
        "p_val": p_val,
        "win_rate": float(np.mean(arr > 0.0)),
    }


def dm_hac_test(
    dates: pd.Series | np.ndarray,
    loss_a: np.ndarray | pd.Series,
    loss_b: np.ndarray | pd.Series,
    *,
    lags: int = 6,
) -> dict[str, float]:
    """对每日截面平均损失差序列执行带 Newey-West HAC 修正的 Diebold-Mariano 检验

    t_stat < 0 表示模型 A 损失显著低于基准 B

    Args:
        dates: 逐样本交易日序列
        loss_a: 模型 A 逐样本损失
        loss_b: 基准 B 逐样本损失
        lags: Bartlett 核最大滞后阶数, 默认 6

    Returns:
        dict[str, float]: 包含 mean_diff, dm_t, dm_p, n_days

    Raises:
        ValueError: 输入长度不一致

    Example:
        >>> d = np.repeat(pd.date_range("2025-01-02", periods=10), 2)
        >>> out = dm_hac_test(d, np.ones(20) * 0.1, np.ones(20) * 0.2, lags=1)
        >>> out["mean_diff"] < 0
        True
    """
    la = np.asarray(loss_a, dtype=float)
    lb = np.asarray(loss_b, dtype=float)
    if len(la) != len(lb) or len(la) != len(dates):
        raise ValueError("dates, loss_a, loss_b 长度必须一致")
    tmp = pd.DataFrame({"date": dates, "diff": la - lb}).dropna()
    daily = tmp.groupby("date", sort=True)["diff"].mean().to_numpy(dtype=float)
    nw = newey_west_mean(daily, lags=lags)
    return {
        "mean_diff": nw["mean"],
        "dm_t": nw["t_stat"],
        "dm_p": nw["p_val"],
        "n_days": nw["n"],
    }


def bh_fdr(p_values: pd.Series | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR 多重检验校正

    Args:
        p_values: 原始 p 值一维序列

    Returns:
        np.ndarray: 校正后 q 值数组, 保持原始顺序

    Raises:
        ValueError: 输入为空或维度不是一维

    Example:
        >>> bh_fdr(np.array([0.001, 0.04, 0.5])).round(3).tolist()
        [0.003, 0.06, 0.5]
    """
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("p_values 必须为非空一维数组")
    valid = np.isfinite(p)
    q_out = np.full(len(p), np.nan)
    if valid.any():
        q_out[valid] = adjust_finite(p[valid])
    return q_out


def cross_sectional_ic(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    *,
    lags: int = 6,
) -> tuple[dict[str, float], pd.DataFrame]:
    """计算逐日横截面 Spearman Rank IC, Pearson IC 及其 Newey-West 显著性

    Args:
        df: 含 date, pred_col, target_col 的面板数据框
        pred_col: 预测列名
        target_col: 目标列名
        lags: Newey-West 滞后阶数, 默认 6

    Returns:
        tuple[dict[str, float], pd.DataFrame]: 汇总指标与逐日 IC 序列

    Raises:
        KeyError: 缺少必要列

    Example:
        >>> d = pd.DataFrame({"date": ["2025-01-02"]*3, "p": [1,2,3], "y": [1,2,3]})
        >>> s, _ = cross_sectional_ic(d, "p", "y", lags=0)
        >>> round(s["rank_ic"], 4)
        1.0
    """
    sub = df[["date", pred_col, target_col]].dropna().copy()
    sub["_p_r"] = sub.groupby("date")[pred_col].rank()
    sub["_y_r"] = sub.groupby("date")[target_col].rank()

    def _dcorr(a_col: str, b_col: str) -> pd.Series:
        a = sub[a_col] - sub.groupby("date")[a_col].transform("mean")
        b = sub[b_col] - sub.groupby("date")[b_col].transform("mean")
        num = (a * b).groupby(sub["date"]).sum()
        den = np.sqrt((a * a).groupby(sub["date"]).sum() * (b * b).groupby(sub["date"]).sum())
        return num / den.where(den > 0.0)

    p_s = _dcorr(pred_col, target_col)
    r_s = _dcorr("_p_r", "_y_r")
    daily = pd.DataFrame({"date": p_s.index, "pearson_ic": p_s.values, "rank_ic": r_s.values}).sort_values("date")
    nw_p = newey_west_mean(daily["pearson_ic"].to_numpy(), lags=lags)
    nw_r = newey_west_mean(daily["rank_ic"].to_numpy(), lags=lags)
    summary = {
        "n_obs": float(len(sub)),
        "n_days": float(len(daily)),
        "pearson_ic": nw_p["mean"],
        "pearson_ic_t": nw_p["t_stat"],
        "pearson_ic_p": nw_p["p_val"],
        "rank_ic": nw_r["mean"],
        "rank_ic_std": nw_r["std"],
        "rank_icir": nw_r["mean"] / nw_r["std"] if nw_r["std"] > 0 else float("nan"),
        "rank_ic_t": nw_r["t_stat"],
        "rank_ic_p": nw_r["p_val"],
        "rank_ic_pos_rate": nw_r["win_rate"],
    }
    return summary, daily


def assign_quantiles(
    df: pd.DataFrame,
    signal_col: str,
    n_quantiles: int = 5,
) -> np.ndarray:
    """每日横截面按信号升序均匀分箱 (ticker 打破平局, 与 DuckDB ntile 一致)

    Args:
        df: 含 date, ticker, signal_col 的面板数据框
        signal_col: 排序信号列名
        n_quantiles: 分箱数 K, 默认 5

    Returns:
        np.ndarray: 1..K 整数分组编号数组

    Raises:
        ValueError: n_quantiles < 2

    Example:
        >>> d = pd.DataFrame({"date": ["2025-01-02"]*5, "ticker": list("ABCDE"), "s": [1,2,3,4,5]})
        >>> assign_quantiles(d, "s", 5).tolist()
        [1, 2, 3, 4, 5]
    """
    if n_quantiles < 2:
        raise ValueError("n_quantiles 必须至少为 2")
    work = df[["date", signal_col, "ticker"]].copy()
    work["_pos"] = np.arange(len(df))
    work = work.sort_values(["date", signal_col, "ticker"], kind="mergesort")
    pos = work.groupby("date", sort=False).cumcount().to_numpy()
    grp_n = work.groupby("date", sort=False)[signal_col].transform("count").to_numpy()
    base = grp_n // n_quantiles
    rem = grp_n % n_quantiles
    cutoff = rem * (base + 1)
    q_sorted = np.where(
        pos < cutoff,
        pos // (base + 1) + 1,
        rem + (pos - cutoff) // np.maximum(base, 1) + 1,
    )
    out = np.empty(len(df), dtype=np.int32)
    out[work["_pos"].to_numpy()] = np.clip(q_sorted, 1, n_quantiles)
    return out


def quantile_sort_summary(
    df: pd.DataFrame,
    signal_col: str,
    target_col: str,
    *,
    n_quantiles: int = 5,
    lags: int = 6,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """按预测信号每日分五组, 输出各组实际目标均值及 QK-Q1 单调分层检验

    Args:
        df: 含 date, ticker, signal_col, target_col 的面板数据框
        signal_col: 预测信号列名
        target_col: 真实实现目标列名
        n_quantiles: 分组数 K, 默认 5
        lags: Newey-West 滞后阶数, 默认 6

    Returns:
        tuple[pd.DataFrame, dict[str, float]]: 各组汇总表与多空差/比值/单调性摘要

    Raises:
        KeyError: 缺少必要列

    Example:
        >>> d = pd.DataFrame({
        ...     "date": np.repeat(pd.date_range("2025-01-02", periods=6), 5),
        ...     "ticker": list("ABCDE") * 6,
        ...     "p": [1,2,3,4,5]*6,
        ...     "y": [0.1,0.2,0.3,0.4,0.5]*6,
        ... })
        >>> qdf, sm = quantile_sort_summary(d, "p", "y", lags=1)
        >>> len(qdf) == 5 and sm["mono_rho"] > 0.99
        True
    """
    sub = df[["date", "ticker", signal_col, target_col]].dropna().copy()
    sub["bucket"] = assign_quantiles(sub, signal_col, n_quantiles)
    daily = (
        sub.groupby(["date", "bucket"], as_index=False)[target_col]
        .mean()
        .pivot(index="date", columns="bucket", values=target_col)
        .sort_index()
    )
    rows = []
    for q in range(1, n_quantiles + 1):
        nw = newey_west_mean(daily[q].to_numpy(), lags=lags)
        rows.append(
            {
                "bucket": q,
                "n_days": int(nw["n"]),
                "mean_val": nw["mean"],
                "se_val": nw["se"],
                "t_stat": nw["t_stat"],
                "p_val": nw["p_val"],
            }
        )
    q_df = pd.DataFrame(rows)
    spread_nw = newey_west_mean((daily[n_quantiles] - daily[1]).to_numpy(), lags=lags)
    q1_m = float(q_df.loc[q_df["bucket"] == 1, "mean_val"].iloc[0])
    qk_m = float(q_df.loc[q_df["bucket"] == n_quantiles, "mean_val"].iloc[0])
    ratio = qk_m / q1_m if abs(q1_m) > 1e-12 else float("nan")
    mono_rho = float(sp_stats.spearmanr(np.arange(1, n_quantiles + 1), q_df["mean_val"]).statistic)
    summary = {
        "q1_mean": q1_m,
        "qk_mean": qk_m,
        "spread_mean": spread_nw["mean"],
        "spread_t": spread_nw["t_stat"],
        "spread_p": spread_nw["p_val"],
        "spread_win_rate": spread_nw["win_rate"],
        "qk_over_q1": ratio,
        "mono_rho": mono_rho,
    }
    return q_df, summary


def oos_r2(y: np.ndarray, y_hat: np.ndarray, y_bench: np.ndarray | float) -> float:
    """计算相对指定基准的样本外解释方差比 R2_OOS

    Args:
        y: 真实目标数组
        y_hat: 模型预测数组
        y_bench: 基准预测标量或数组

    Returns:
        float: 1 - MSE(y, y_hat) / MSE(y, y_bench)

    Raises:
        ValueError: 数组长度不匹配

    Example:
        >>> round(oos_r2(np.array([1.0, 2.0]), np.array([1.0, 2.0]), 1.5), 4)
        1.0
    """
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(y_hat, dtype=float)
    b_arr = np.asarray(y_bench, dtype=float)
    if len(y_arr) != len(p_arr):
        raise ValueError("y 与 y_hat 长度必须一致")
    mse_m = float(np.mean((y_arr - p_arr) ** 2))
    mse_b = float(np.mean((y_arr - b_arr) ** 2))
    return 1.0 - mse_m / mse_b if mse_b > 0.0 else float("nan")


def qlike_loss(var_true: np.ndarray, var_hat: np.ndarray, *, eps: float = 1e-10) -> np.ndarray:
    """计算波动率方差预测的 QLIKE 非对称损失 (Patton 2011 稳健损失)

    Args:
        var_true: 真实已实现方差数组
        var_hat: 预测条件方差数组
        eps: 下界截断防止零除, 默认 1e-10

    Returns:
        np.ndarray: 逐样本非负 QLIKE 损失数组, 越低越好

    Raises:
        ValueError: 数组长度不匹配

    Example:
        >>> qlike_loss(np.array([0.01]), np.array([0.01])).round(6).tolist()
        [0.0]
    """
    vt = np.maximum(np.asarray(var_true, dtype=float), eps)
    vh = np.maximum(np.asarray(var_hat, dtype=float), eps)
    if len(vt) != len(vh):
        raise ValueError("var_true 与 var_hat 长度必须一致")
    ratio = vt / vh
    return ratio - np.log(ratio) - 1.0
