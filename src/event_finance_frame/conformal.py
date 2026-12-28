"""按实际结算日更新的滚动共形校准工具 (NormCQR / Event-Mondrian / ACI / 路径上确界 / ABM)"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = ["ConformalCalibrator"]


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """计算一维非负加权数组的精确经验分位数"""
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    total_w = float(cum_w[-1])
    if total_w <= 0.0:
        return float(np.quantile(values, q))
    cdf = (cum_w - 0.5 * w_sorted) / total_w
    return float(np.interp(q, cdf, v_sorted))


def _prepare_base(
    oof: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    keys = ["date", "ticker"] if "ticker" in oof.columns else ["date"]
    out = oof.sort_values(keys).reset_index(drop=True)
    raw_mat = np.sort(
        out[["raw_lower", "raw_median", "raw_upper"]].to_numpy(dtype=np.float64),
        axis=1,
    )
    q05 = raw_mat[:, 0]
    q50 = raw_mat[:, 1]
    q95 = raw_mat[:, 2]
    out["lower"] = q05
    out["median"] = q50
    out["upper"] = q95

    y = out["actual"].to_numpy(dtype=np.float64)
    w = np.maximum(q95 - q05, 1e-4)
    dates_ns = pd.to_datetime(out["date"]).to_numpy(dtype="datetime64[ns]")
    end_ns = pd.to_datetime(out["label_end"]).to_numpy(dtype="datetime64[ns]")
    return out, q05, q95, y, w, dates_ns, end_ns


def _run_rolling_conformal(
    q05: np.ndarray,
    q95: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    dates_ns: np.ndarray,
    end_ns: np.ndarray,
    *,
    mode: str,
    alpha: float = 0.10,
    window_days: int = 63,
    decay: float = 0.96,
    gamma: float = 0.02,
    alpha_history: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    scale = np.ones_like(w) if mode == "additive" else w
    s_lo = (q05 - y) / scale
    s_hi = (y - q95) / scale

    unique_days, day_starts, day_counts = np.unique(
        dates_ns, return_index=True, return_counts=True
    )
    day_ends = day_starts + day_counts
    settled = np.flatnonzero(np.isfinite(y) & ~np.isnat(end_ns))
    settled = settled[np.argsort(end_ns[settled], kind="stable")]
    end_days, starts, counts = np.unique(
        end_ns[settled], return_index=True, return_counts=True
    )
    boundaries = np.append(starts, len(settled))
    s_lo, s_hi = s_lo[settled], s_hi[settled]

    cal_lo = q05.copy()
    cal_hi = q95.copy()
    target_tail = alpha / 2.0
    alpha_lo_t = target_tail
    alpha_hi_t = target_tail
    settled_up_to = 0

    for d_idx, cur_day in enumerate(unique_days):
        while settled_up_to < len(end_days) and end_days[settled_up_to] < cur_day:
            if mode == "aci":
                ix = settled[boundaries[settled_up_to] : boundaries[settled_up_to + 1]]
                err_lo = float(np.mean(y[ix] < cal_lo[ix]))
                err_hi = float(np.mean(y[ix] > cal_hi[ix]))
                alpha_lo_t = float(
                    np.clip(alpha_lo_t + gamma * (target_tail - err_lo), 0.005, 0.25)
                )
                alpha_hi_t = float(
                    np.clip(alpha_hi_t + gamma * (target_tail - err_hi), 0.005, 0.25)
                )
            settled_up_to += 1

        st = int(day_starts[d_idx])
        en = int(day_ends[d_idx])
        if alpha_history is not None:
            alpha_history[st:en] = (alpha_lo_t, alpha_hi_t)
        if settled_up_to > 0:
            win_start_day = max(0, settled_up_to - window_days)
            buf_s = boundaries[win_start_day]
            buf_e = boundaries[settled_up_to]
            pool_lo = s_lo[buf_s:buf_e]
            pool_hi = s_hi[buf_s:buf_e]

            if mode == "ew_norm":
                day_idx_arr = np.arange(win_start_day, settled_up_to)
                day_w = decay ** (settled_up_to - 1 - day_idx_arr)
                sizes = counts[win_start_day:settled_up_to]
                per_obs_w = np.repeat(day_w / sizes, sizes)
                adj_lo = _weighted_quantile(pool_lo, per_obs_w, 1.0 - target_tail)
                adj_hi = _weighted_quantile(pool_hi, per_obs_w, 1.0 - target_tail)
            elif mode == "aci":
                adj_lo = float(np.quantile(pool_lo, 1.0 - alpha_lo_t))
                adj_hi = float(np.quantile(pool_hi, 1.0 - alpha_hi_t))
            else:
                adj_lo = float(np.quantile(pool_lo, 1.0 - target_tail))
                adj_hi = float(np.quantile(pool_hi, 1.0 - target_tail))

            cal_lo[st:en] = q05[st:en] - adj_lo * scale[st:en]
            cal_hi[st:en] = q95[st:en] + adj_hi * scale[st:en]

        cal_hi[st:en] = np.maximum(cal_hi[st:en], cal_lo[st:en] + 1e-4)
    return cal_lo, cal_hi


def _settlement_index(cal: ConformalCalibrator, valid_mask: np.ndarray):
    """构建按实际结算日排序的样本指针与每日起点边界"""
    settled = np.flatnonzero(valid_mask & ~np.isnat(cal.end_ns))
    settled = settled[np.argsort(cal.end_ns[settled], kind="stable")]
    end_days, starts, counts = np.unique(
        cal.end_ns[settled], return_index=True, return_counts=True
    )
    bounds = np.append(starts, len(settled))
    return settled, end_days, bounds, counts


class ConformalCalibrator:
    """基于实际结算日滚动窗口的终点与路径共形校准器"""

    def __init__(
        self,
        oof: pd.DataFrame,
        *,
        alpha: float = 0.10,
        window_days: int = 63,
    ) -> None:
        self.alpha = float(alpha)
        self.window_days = int(window_days)
        (
            self.data,
            self.q05,
            self.q95,
            self.y,
            self.w,
            self.dates_ns,
            self.end_ns,
        ) = _prepare_base(oof)
        self.unique_days, self.day_starts, self.day_counts = np.unique(
            self.dates_ns, return_index=True, return_counts=True
        )
        self.day_ends = self.day_starts + self.day_counts

    def norm_cqr(
        self,
        *,
        mode: str = "pooled",
        group_col: str | None = None,
        min_group_size: int = 100,
        decay: float = 0.96,
        gamma: float = 0.02,
        prefix: str = "pool",
    ) -> pd.DataFrame:
        """执行终点尺度归一化共形校准 (支持 Pooled, EW, ACI 与 Mondrian 分组)

        Args:
            mode: 校准模式, 可选 "pooled", "ew_norm", "aci", "additive", 默认 "pooled"
            group_col: 分组列名 (如 "filing_regime"), 非空时执行 Mondrian 分层校准
            min_group_size: 分组窗口最小样本量, 不足时回退至全局池, 默认 100
            decay: ew_norm 模式日度指数衰减系数, 默认 0.96
            gamma: aci 模式步长, 默认 0.02
            prefix: 输出列名前缀, 输出 f"{prefix}_lower" 与 f"{prefix}_upper"

        Returns:
            pd.DataFrame: 与 self.data 索引对齐的两列校准区间表

        Raises:
            KeyError: 指定的 group_col 不在输入面板中

        Example:
            >>> df = pd.DataFrame({
            ...     "date": pd.date_range("2024-01-02", periods=3),
            ...     "label_end": pd.date_range("2024-01-03", periods=3),
            ...     "actual": [0.0, 0.01, -0.01],
            ...     "raw_lower": [-0.02, -0.02, -0.02],
            ...     "raw_median": [0.0, 0.0, 0.0],
            ...     "raw_upper": [0.02, 0.02, 0.02],
            ... })
            >>> list(ConformalCalibrator(df).norm_cqr().columns)
            ['pool_lower', 'pool_upper']
        """
        if group_col is None:
            cal_lo, cal_hi = _run_rolling_conformal(
                self.q05,
                self.q95,
                self.y,
                self.w,
                self.dates_ns,
                self.end_ns,
                mode=mode,
                alpha=self.alpha,
                window_days=self.window_days,
                decay=decay,
                gamma=gamma,
            )
            return pd.DataFrame(
                {f"{prefix}_lower": cal_lo, f"{prefix}_upper": cal_hi},
                index=self.data.index,
            )

        groups = self.data[group_col].to_numpy()
        uniq_groups = np.unique(groups[~pd.isna(groups)])
        s_lo = (self.q05 - self.y) / self.w
        s_hi = (self.y - self.q95) / self.w

        settled = np.flatnonzero(np.isfinite(self.y) & ~np.isnat(self.end_ns))
        settled = settled[np.argsort(self.end_ns[settled], kind="stable")]
        end_days, starts, _ = np.unique(
            self.end_ns[settled], return_index=True, return_counts=True
        )
        bounds = np.append(starts, len(settled))
        s_lo_s = s_lo[settled]
        s_hi_s = s_hi[settled]
        grp_s = groups[settled]

        cal_lo = self.q05.copy()
        cal_hi = self.q95.copy()
        q_level = 1.0 - self.alpha / 2.0
        ptr = 0

        for d_idx, cur_day in enumerate(self.unique_days):
            while ptr < len(end_days) and end_days[ptr] < cur_day:
                ptr += 1
            st = int(self.day_starts[d_idx])
            en = int(self.day_ends[d_idx])
            if ptr > 0:
                bs = bounds[max(0, ptr - self.window_days)]
                be = bounds[ptr]
                lo_win = s_lo_s[bs:be]
                hi_win = s_hi_s[bs:be]
                g_win = grp_s[bs:be]
                c_lo_glob = float(np.quantile(lo_win, q_level))
                c_hi_glob = float(np.quantile(hi_win, q_level))

                cur_g = groups[st:en]
                for g_val in uniq_groups:
                    day_m = cur_g == g_val
                    if not np.any(day_m):
                        continue
                    win_m = g_win == g_val
                    if int(win_m.sum()) >= min_group_size:
                        c_lo = float(np.quantile(lo_win[win_m], q_level))
                        c_hi = float(np.quantile(hi_win[win_m], q_level))
                    else:
                        c_lo, c_hi = c_lo_glob, c_hi_glob
                    ix = st + np.flatnonzero(day_m)
                    cal_lo[ix] = self.q05[ix] - c_lo * self.w[ix]
                    cal_hi[ix] = self.q95[ix] + c_hi * self.w[ix]

            cal_hi[st:en] = np.maximum(cal_hi[st:en], cal_lo[st:en] + 1e-4)

        return pd.DataFrame(
            {f"{prefix}_lower": cal_lo, f"{prefix}_upper": cal_hi},
            index=self.data.index,
        )

    def path_supremum(
        self,
        *,
        group_col: str | None = None,
        min_group_size: int = 100,
        min_col: str = "path_min_rx",
        max_col: str = "path_max_rx",
        prefix: str = "path",
    ) -> pd.DataFrame:
        """执行路径上确界共形校准 (支持 Pooled 与 Mondrian 分组)

        Args:
            group_col: 可选分组列名, 非空时执行分组路径上确界校准
            min_group_size: 分组窗口最小样本量, 不足时回退至全局池, 默认 100
            min_col: 路径下界列名, 默认 "path_min_rx"
            max_col: 路径上界列名, 默认 "path_max_rx"
            prefix: 输出列名前缀, 默认 "path"

        Returns:
            pd.DataFrame: 与 self.data 索引对齐的两列路径安全区间表

        Raises:
            KeyError: 缺少路径极值列或分组列

        Example:
            >>> df = pd.DataFrame({
            ...     "date": pd.date_range("2024-01-02", periods=3),
            ...     "label_end": pd.date_range("2024-01-03", periods=3),
            ...     "actual": [0.0, 0.01, -0.01],
            ...     "path_min_rx": [-0.01, -0.01, -0.02],
            ...     "path_max_rx": [0.01, 0.02, 0.01],
            ...     "raw_lower": [-0.02, -0.02, -0.02],
            ...     "raw_median": [0.0, 0.0, 0.0],
            ...     "raw_upper": [0.02, 0.02, 0.02],
            ... })
            >>> list(ConformalCalibrator(df).path_supremum().columns)
            ['path_lower', 'path_upper']
        """
        p_min = self.data[min_col].to_numpy(dtype=np.float64)
        p_max = self.data[max_col].to_numpy(dtype=np.float64)
        s_sup = np.maximum((self.q05 - p_min) / self.w, (p_max - self.q95) / self.w)

        settled = np.flatnonzero(
            np.isfinite(p_min) & np.isfinite(p_max) & ~np.isnat(self.end_ns)
        )
        settled = settled[np.argsort(self.end_ns[settled], kind="stable")]
        end_days, starts, _ = np.unique(
            self.end_ns[settled], return_index=True, return_counts=True
        )
        bounds = np.append(starts, len(settled))
        s_sup_s = s_sup[settled]

        groups = self.data[group_col].to_numpy() if group_col is not None else None
        uniq_groups = (
            np.unique(groups[~pd.isna(groups)]) if groups is not None else None
        )
        grp_s = groups[settled] if groups is not None else None

        cal_lo = self.q05.copy()
        cal_hi = self.q95.copy()
        q_level = 1.0 - self.alpha
        ptr = 0

        for d_idx, cur_day in enumerate(self.unique_days):
            while ptr < len(end_days) and end_days[ptr] < cur_day:
                ptr += 1
            st = int(self.day_starts[d_idx])
            en = int(self.day_ends[d_idx])
            if ptr > 0:
                bs = bounds[max(0, ptr - self.window_days)]
                be = bounds[ptr]
                sup_win = s_sup_s[bs:be]
                c_glob = float(np.quantile(sup_win, q_level))

                if groups is None:
                    cal_lo[st:en] = self.q05[st:en] - c_glob * self.w[st:en]
                    cal_hi[st:en] = self.q95[st:en] + c_glob * self.w[st:en]
                else:
                    g_win = grp_s[bs:be]
                    cur_g = groups[st:en]
                    for g_val in uniq_groups:
                        day_m = cur_g == g_val
                        if not np.any(day_m):
                            continue
                        win_m = g_win == g_val
                        c_val = (
                            float(np.quantile(sup_win[win_m], q_level))
                            if int(win_m.sum()) >= min_group_size
                            else c_glob
                        )
                        ix = st + np.flatnonzero(day_m)
                        cal_lo[ix] = self.q05[ix] - c_val * self.w[ix]
                        cal_hi[ix] = self.q95[ix] + c_val * self.w[ix]

            cal_hi[st:en] = np.maximum(cal_hi[st:en], cal_lo[st:en] + 1e-4)

        return pd.DataFrame(
            {f"{prefix}_lower": cal_lo, f"{prefix}_upper": cal_hi},
            index=self.data.index,
        )

    def abm_reflection(
        self,
        lower: pd.Series | np.ndarray,
        upper: pd.Series | np.ndarray,
        *,
        prefix: str = "abm",
    ) -> pd.DataFrame:
        """基于高斯反射近似将终点区间按 kappa = z_{1-a/4} / z_{1-a/2} 对称扩张

        Args:
            lower: 基准终点区间下界序列
            upper: 基准终点区间上界序列
            prefix: 输出列名前缀, 默认 "abm"

        Returns:
            pd.DataFrame: 与 self.data 索引对齐的两列 ABM 反射区间表

        Raises:
            ValueError: alpha 不在 (0, 1) 内

        Example:
            >>> df = pd.DataFrame({
            ...     "date": ["2024-01-02"], "label_end": ["2024-01-03"], "actual": [0.0],
            ...     "raw_lower": [-0.1], "raw_median": [0.0], "raw_upper": [0.1],
            ... })
            >>> cal = ConformalCalibrator(df)
            >>> round(float(cal.abm_reflection(cal.q05, cal.q95)["abm_upper"].iloc[0]), 4)
            0.1192
        """
        kappa = float(
            norm.ppf(1.0 - self.alpha / 4.0) / norm.ppf(1.0 - self.alpha / 2.0)
        )
        lo = np.asarray(lower, dtype=np.float64)
        hi = np.asarray(upper, dtype=np.float64)
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        return pd.DataFrame(
            {f"{prefix}_lower": mid - kappa * half, f"{prefix}_upper": mid + kappa * half},
            index=self.data.index,
        )

    def weighted_group_cqr(
        self,
        *,
        group_col: str = "filing_regime",
        min_group_size: int = 100,
        decay: float = 0.96,
        prefix: str = "em_ew",
    ) -> pd.DataFrame:
        """执行 Event-Mondrian 分层与指数日衰减相结合的终点共形校准

        Args:
            group_col: 分组列, 默认 filing_regime, min_group_size 默认为 100 行, 不足时使用全池
            decay: 按结算日衰减的权重比, 默认 0.96
            prefix: 输出列前缀, 默认 em_ew

        Returns:
            pd.DataFrame: 与 self.data 同索引, 列为前缀加 _lower 和 _upper, 单位同收益
            忽略未结算和无效历史标签, 无历史时使用原始边界

        Raises:
            KeyError: 找不到所需的分组或路径列

        Example:
            >>> df = pd.DataFrame(dict(date=["2024-01-02"], label_end=["2024-01-03"],
            ...     raw_lower=[-1.], raw_median=[0.], raw_upper=[1.], actual=[0.],
            ...     filing_regime=[1], path_min_rx=[-0.1], path_max_rx=[0.1]))
            >>> ConformalCalibrator(df).weighted_group_cqr().shape
            (1, 2)
        """
        s_lo = (self.q05 - self.y) / self.w
        s_hi = (self.y - self.q95) / self.w
        groups = self.data[group_col].to_numpy()
        uniq_groups = np.unique(groups[~pd.isna(groups)])

        settled, end_days, bounds, _ = _settlement_index(self, np.isfinite(self.y))
        s_lo_s = s_lo[settled]
        s_hi_s = s_hi[settled]
        grp_s = groups[settled]
        end_s = self.end_ns[settled]

        cal_lo = self.q05.copy()
        cal_hi = self.q95.copy()
        q_level = 1.0 - self.alpha / 2.0
        ptr = 0

        for d_idx, cur_day in enumerate(self.unique_days):
            while ptr < len(end_days) and end_days[ptr] < cur_day:
                ptr += 1
            st = int(self.day_starts[d_idx])
            en = int(self.day_ends[d_idx])
            if ptr > 0:
                win_start_day = max(0, ptr - self.window_days)
                bs = bounds[win_start_day]
                be = bounds[ptr]
                lo_win = s_lo_s[bs:be]
                hi_win = s_hi_s[bs:be]
                g_win = grp_s[bs:be]
                day_win = end_s[bs:be]

                # 给每个已结算日按距离赋予相同总权重再乘时间衰减
                _, inv, day_cnt = np.unique(day_win, return_inverse=True, return_counts=True)
                n_win_days = len(day_cnt)
                day_w = decay ** (n_win_days - 1 - np.arange(n_win_days))
                obs_w_glob = day_w[inv] / day_cnt[inv]
                c_lo_glob = _weighted_quantile(lo_win, obs_w_glob, q_level)
                c_hi_glob = _weighted_quantile(hi_win, obs_w_glob, q_level)

                cur_g = groups[st:en]
                for g_val in uniq_groups:
                    day_m = cur_g == g_val
                    if not np.any(day_m):
                        continue
                    win_m = g_win == g_val
                    if int(win_m.sum()) >= min_group_size:
                        g_days = day_win[win_m]
                        _, g_inv, g_cnt = np.unique(
                            g_days, return_inverse=True, return_counts=True
                        )
                        n_gd = len(g_cnt)
                        gw = (decay ** (n_gd - 1 - np.arange(n_gd)))[g_inv] / g_cnt[g_inv]
                        c_lo = _weighted_quantile(lo_win[win_m], gw, q_level)
                        c_hi = _weighted_quantile(hi_win[win_m], gw, q_level)
                    else:
                        c_lo, c_hi = c_lo_glob, c_hi_glob
                    ix = st + np.flatnonzero(day_m)
                    cal_lo[ix] = self.q05[ix] - c_lo * self.w[ix]
                    cal_hi[ix] = self.q95[ix] + c_hi * self.w[ix]

            cal_hi[st:en] = np.maximum(cal_hi[st:en], cal_lo[st:en] + 1e-4)

        return pd.DataFrame(
            {f"{prefix}_lower": cal_lo, f"{prefix}_upper": cal_hi},
            index=self.data.index,
        )


    def path_asymmetric(
        self,
        *,
        group_col: str | None = None,
        min_group_size: int = 100,
        min_col: str = "path_min_rx",
        max_col: str = "path_max_rx",
        prefix: str = "ps_asym",
    ) -> pd.DataFrame:
        """执行非对称双边路径上确界共形校准, 分别校准下路径和上路径并于 1 - alpha/2 分位合并

        Args:
            group_col: 默认 None 使用全池, min_group_size 默认为 100 行, 不足时使用全池
            min_col, max_col: 路径极值列, 默认 path_min_rx 和 path_max_rx
            prefix: 输出列前缀, 默认 ps_asym

        Returns:
            pd.DataFrame: 与 self.data 同索引, 列为前缀加 _lower 和 _upper, 单位同收益
            忽略未结算和无效历史标签, 无历史时使用原始边界

        Raises:
            KeyError: 找不到所需的分组或路径列

        Example:
            >>> df = pd.DataFrame(dict(date=["2024-01-02"], label_end=["2024-01-03"],
            ...     raw_lower=[-1.], raw_median=[0.], raw_upper=[1.], actual=[0.],
            ...     filing_regime=[1], path_min_rx=[-0.1], path_max_rx=[0.1]))
            >>> ConformalCalibrator(df).path_asymmetric().shape
            (1, 2)
        """
        p_min = self.data[min_col].to_numpy(dtype=np.float64)
        p_max = self.data[max_col].to_numpy(dtype=np.float64)
        s_lo = (self.q05 - p_min) / self.w
        s_hi = (p_max - self.q95) / self.w

        settled, end_days, bounds, _ = _settlement_index(
            self, np.isfinite(p_min) & np.isfinite(p_max)
        )
        s_lo_s = s_lo[settled]
        s_hi_s = s_hi[settled]

        groups = self.data[group_col].to_numpy() if group_col is not None else None
        uniq_groups = np.unique(groups[~pd.isna(groups)]) if groups is not None else None
        grp_s = groups[settled] if groups is not None else None

        cal_lo = self.q05.copy()
        cal_hi = self.q95.copy()
        q_level = 1.0 - self.alpha / 2.0
        ptr = 0

        for d_idx, cur_day in enumerate(self.unique_days):
            while ptr < len(end_days) and end_days[ptr] < cur_day:
                ptr += 1
            st = int(self.day_starts[d_idx])
            en = int(self.day_ends[d_idx])
            if ptr > 0:
                bs = bounds[max(0, ptr - self.window_days)]
                be = bounds[ptr]
                lo_win = s_lo_s[bs:be]
                hi_win = s_hi_s[bs:be]
                c_lo_glob = float(np.quantile(lo_win, q_level))
                c_hi_glob = float(np.quantile(hi_win, q_level))

                if groups is None:
                    cal_lo[st:en] = self.q05[st:en] - c_lo_glob * self.w[st:en]
                    cal_hi[st:en] = self.q95[st:en] + c_hi_glob * self.w[st:en]
                else:
                    g_win = grp_s[bs:be]
                    cur_g = groups[st:en]
                    for g_val in uniq_groups:
                        day_m = cur_g == g_val
                        if not np.any(day_m):
                            continue
                        win_m = g_win == g_val
                        if int(win_m.sum()) >= min_group_size:
                            c_lo = float(np.quantile(lo_win[win_m], q_level))
                            c_hi = float(np.quantile(hi_win[win_m], q_level))
                        else:
                            c_lo, c_hi = c_lo_glob, c_hi_glob
                        ix = st + np.flatnonzero(day_m)
                        cal_lo[ix] = self.q05[ix] - c_lo * self.w[ix]
                        cal_hi[ix] = self.q95[ix] + c_hi * self.w[ix]

            cal_hi[st:en] = np.maximum(cal_hi[st:en], cal_lo[st:en] + 1e-4)

        return pd.DataFrame(
            {f"{prefix}_lower": cal_lo, f"{prefix}_upper": cal_hi},
            index=self.data.index,
        )


    def path_aci(
        self,
        *,
        gamma: float = 0.02,
        min_col: str = "path_min_rx",
        max_col: str = "path_max_rx",
        prefix: str = "aci_ps",
    ) -> pd.DataFrame:
        """执行路径上确界自适应共形推断 (ACI_PS_Sym), 按已结算路径越界率在线更新目标水平

        Args:
            gamma: 自适应步长, 默认 0.02
            min_col, max_col: 路径极值列, 默认 path_min_rx 和 path_max_rx
            prefix: 输出列前缀, 默认 aci_ps

        Returns:
            pd.DataFrame: 与 self.data 同索引, 列为前缀加 _lower 和 _upper, 单位同收益
            忽略未结算和无效历史标签, 无历史时使用原始边界

        Raises:
            KeyError: 找不到所需的分组或路径列

        Example:
            >>> df = pd.DataFrame(dict(date=["2024-01-02"], label_end=["2024-01-03"],
            ...     raw_lower=[-1.], raw_median=[0.], raw_upper=[1.], actual=[0.],
            ...     filing_regime=[1], path_min_rx=[-0.1], path_max_rx=[0.1]))
            >>> ConformalCalibrator(df).path_aci().shape
            (1, 2)
        """
        p_min = self.data[min_col].to_numpy(dtype=np.float64)
        p_max = self.data[max_col].to_numpy(dtype=np.float64)
        s_sup = np.maximum((self.q05 - p_min) / self.w, (p_max - self.q95) / self.w)

        settled, end_days, bounds, _ = _settlement_index(
            self, np.isfinite(p_min) & np.isfinite(p_max)
        )
        s_sup_s = s_sup[settled]

        cal_lo = self.q05.copy()
        cal_hi = self.q95.copy()
        alpha_t = self.alpha
        ptr = 0

        for d_idx, cur_day in enumerate(self.unique_days):
            while ptr < len(end_days) and end_days[ptr] < cur_day:
                ix = settled[bounds[ptr] : bounds[ptr + 1]]
                err_path = float(
                    np.mean((p_min[ix] < cal_lo[ix]) | (p_max[ix] > cal_hi[ix]))
                )
                alpha_t = float(
                    np.clip(alpha_t + gamma * (self.alpha - err_path), 0.01, 0.40)
                )
                ptr += 1

            st = int(self.day_starts[d_idx])
            en = int(self.day_ends[d_idx])
            if ptr > 0:
                bs = bounds[max(0, ptr - self.window_days)]
                be = bounds[ptr]
                c_sup = float(np.quantile(s_sup_s[bs:be], 1.0 - alpha_t))
                cal_lo[st:en] = self.q05[st:en] - c_sup * self.w[st:en]
                cal_hi[st:en] = self.q95[st:en] + c_sup * self.w[st:en]

            cal_hi[st:en] = np.maximum(cal_hi[st:en], cal_lo[st:en] + 1e-4)

        return pd.DataFrame(
            {f"{prefix}_lower": cal_lo, f"{prefix}_upper": cal_hi},
            index=self.data.index,
        )


    def weighted_group_path(
        self,
        *,
        group_col: str = "filing_regime",
        min_group_size: int = 100,
        decay: float = 0.96,
        min_col: str = "path_min_rx",
        max_col: str = "path_max_rx",
        prefix: str = "em_ew_ps",
    ) -> pd.DataFrame:
        """执行 Event-Mondrian 与指数日衰减相结合的路径上确界校准

        Args:
            group_col: 分组列, 默认 filing_regime, min_group_size 默认为 100 行, 不足时使用全池
            decay: 按结算日衰减的权重比, 默认 0.96
            min_col, max_col: 路径极值列, 默认 path_min_rx 和 path_max_rx
            prefix: 输出列前缀, 默认 em_ew_ps

        Returns:
            pd.DataFrame: 与 self.data 同索引, 列为前缀加 _lower 和 _upper, 单位同收益
            忽略未结算和无效历史标签, 无历史时使用原始边界

        Raises:
            KeyError: 找不到所需的分组或路径列

        Example:
            >>> df = pd.DataFrame(dict(date=["2024-01-02"], label_end=["2024-01-03"],
            ...     raw_lower=[-1.], raw_median=[0.], raw_upper=[1.], actual=[0.],
            ...     filing_regime=[1], path_min_rx=[-0.1], path_max_rx=[0.1]))
            >>> ConformalCalibrator(df).weighted_group_path().shape
            (1, 2)
        """
        p_min = self.data[min_col].to_numpy(dtype=np.float64)
        p_max = self.data[max_col].to_numpy(dtype=np.float64)
        s_sup = np.maximum((self.q05 - p_min) / self.w, (p_max - self.q95) / self.w)

        settled, end_days, bounds, _ = _settlement_index(
            self, np.isfinite(p_min) & np.isfinite(p_max)
        )
        s_sup_s = s_sup[settled]
        groups = self.data[group_col].to_numpy()
        uniq_groups = np.unique(groups[~pd.isna(groups)])
        grp_s = groups[settled]
        end_s = self.end_ns[settled]

        cal_lo = self.q05.copy()
        cal_hi = self.q95.copy()
        q_level = 1.0 - self.alpha
        ptr = 0

        for d_idx, cur_day in enumerate(self.unique_days):
            while ptr < len(end_days) and end_days[ptr] < cur_day:
                ptr += 1
            st = int(self.day_starts[d_idx])
            en = int(self.day_ends[d_idx])
            if ptr > 0:
                bs = bounds[max(0, ptr - self.window_days)]
                be = bounds[ptr]
                sup_win = s_sup_s[bs:be]
                g_win = grp_s[bs:be]
                day_win = end_s[bs:be]

                _, inv, day_cnt = np.unique(day_win, return_inverse=True, return_counts=True)
                n_win_days = len(day_cnt)
                day_w = decay ** (n_win_days - 1 - np.arange(n_win_days))
                c_glob = _weighted_quantile(sup_win, day_w[inv] / day_cnt[inv], q_level)

                cur_g = groups[st:en]
                for g_val in uniq_groups:
                    day_m = cur_g == g_val
                    if not np.any(day_m):
                        continue
                    win_m = g_win == g_val
                    if int(win_m.sum()) >= min_group_size:
                        g_days = day_win[win_m]
                        _, g_inv, g_cnt = np.unique(
                            g_days, return_inverse=True, return_counts=True
                        )
                        n_gd = len(g_cnt)
                        gw = (decay ** (n_gd - 1 - np.arange(n_gd)))[g_inv] / g_cnt[g_inv]
                        c_val = _weighted_quantile(sup_win[win_m], gw, q_level)
                    else:
                        c_val = c_glob
                    ix = st + np.flatnonzero(day_m)
                    cal_lo[ix] = self.q05[ix] - c_val * self.w[ix]
                    cal_hi[ix] = self.q95[ix] + c_val * self.w[ix]

            cal_hi[st:en] = np.maximum(cal_hi[st:en], cal_lo[st:en] + 1e-4)

        return pd.DataFrame(
            {f"{prefix}_lower": cal_lo, f"{prefix}_upper": cal_hi},
            index=self.data.index,
        )
