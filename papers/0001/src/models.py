"""统一多模型季度扩展窗口训练与预测器 (参数模型, 线性分位数, LightGBM 与混合模型)"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from event_finance_frame.models.quantile import (
    fit_huber_triplet,
    fit_lgbm_triplet,
    student_t_quantiles,
)
from event_finance_frame.validation.windows import quarter_windows

from . import (
    ALPHA,
    F_BASE,
    F_DAILY,
    F_FULL,
    F_HF,
    HAR_CORE_FEATURES,
    WARMUP_START,
)


def fit_predict_expanding(
    df: pd.DataFrame,
    model_names: list[str],
    *,
    target_col: str = "label_5d",
    end_col: str = "label_end_date",
    horizon: int = 5,
    alpha: float = ALPHA,
    min_start: str = WARMUP_START,
    feature_override: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """按季度扩展窗口严格无泄漏训练多类模型并生成样本外三分位数预测

    Args:
        df: 完整面板数据框, 按 date, ticker 排序
        model_names: 待运行模型名称列表, 如 B0_Hist, B5_Base, M2_Filing, M3_Filing, DP_Filing
        target_col: 目标收益列名, 默认 "label_5d"
        end_col: 标签结算日列名, 默认 "label_end_date"
        horizon: 持有期交易日数, 默认 5
        alpha: 名义错失率, 默认 0.10
        min_start: 首次拟合截止日和预测起点, 后续按季初重训, 默认 WARMUP_START
        feature_override: 可选特征列覆盖字典, 用于替换默认特征矩阵

    Returns:
        pd.DataFrame: 仅包含预测期有效样本的长表, 含 model, ticker, date, label_end,
        filing_regime, total_vol_22d, actual, path_min_rx, path_max_rx,
        raw_lower, raw_median, raw_upper

    Raises:
        AssertionError: 训练集最大结算日不严格早于测试集最小交易日
        ValueError: 模型名称未定义或特征列缺失

    Example:
        >>> import pandas as pd
        >>> cols = {c: [0.01, 0.02, 0.01, 0.03] for c in F_FULL}
        >>> cols.update({
        ...     "ticker": ["A", "A", "B", "B"],
        ...     "date": pd.to_datetime(["2023-03-01", "2023-03-02", "2023-04-03", "2023-04-04"]),
        ...     "label_end_date": pd.to_datetime(["2023-03-08", "2023-03-09", "2023-04-11", "2023-04-12"]),
        ...     "label_5d": [0.0, 0.01, -0.01, 0.02],
        ...     "path_min_rx": [-0.01, -0.01, -0.02, -0.01],
        ...     "path_max_rx": [0.01, 0.02, 0.01, 0.03],
        ...     "filing_regime": [1, 1, 2, 0],
        ... })
        >>> out = fit_predict_expanding(pd.DataFrame(cols), ["B0_Hist"])
        >>> set(["raw_lower", "raw_median", "raw_upper"]).issubset(out.columns)
        True
    """
    taus = (alpha / 2.0, 0.50, 1.0 - alpha / 2.0)
    dates = pd.to_datetime(df["date"])
    ends = pd.to_datetime(df[end_col])
    valid_target = df[target_col].notna() & ends.notna()
    windows = quarter_windows(dates, min_start=min_start)

    feat_map = {
        "B3_Daily": F_DAILY,
        "M1_Daily": F_DAILY,
        "B4_HF": F_HF,
        "B5_Base": F_BASE,
        "M2_Base": F_BASE,
        "DP_Base": F_BASE,
        "B5_Filing": F_FULL,
        "M2_Filing": F_FULL,
        "DP_Filing": F_FULL,
    }
    if feature_override:
        feat_map.update(feature_override)

    need_names = set(model_names)
    if "M3_Base" in need_names:
        need_names.update(["B5_Base", "M2_Base"])
    if "M3_Filing" in need_names:
        need_names.update(["B5_Filing", "M2_Filing"])

    # 预先抽取必要特征数组, 避免季度循环内重复切片 DataFrame
    used_feats = sorted(
        {c for name in need_names if name in feat_map for c in feat_map[name]}
    )
    arr_cache = {c: df[c].to_numpy(dtype=np.float64) for c in used_feats}
    y_all = df[target_col].to_numpy(dtype=np.float64)
    pmin_all = df["path_min_rx"].to_numpy(dtype=np.float64)
    pmax_all = df["path_max_rx"].to_numpy(dtype=np.float64)
    ewma_all = df["excess_vol_ewma"].to_numpy(dtype=np.float64)
    har_mat = (
        df[HAR_CORE_FEATURES].to_numpy(dtype=np.float64)
        if "B2_HAR_t" in need_names
        else None
    )
    fvol_all = (
        df["fut_vol_5d"].to_numpy(dtype=np.float64)
        if "B2_HAR_t" in need_names
        else None
    )

    def _mat(cols: list[str], mask: np.ndarray) -> np.ndarray:
        return np.column_stack([arr_cache[c][mask] for c in cols])

    pred_store: dict[str, np.ndarray] = {
        name: np.full((len(df), 3), np.nan, dtype=np.float64) for name in need_names
    }
    eval_mask_all = np.zeros(len(df), dtype=bool)
    valid_np = valid_target.to_numpy(dtype=bool)

    for q_start, q_test_raw in windows:
        te_mask = q_test_raw & valid_np
        if not np.any(te_mask):
            continue
        tr_mask = valid_np & (ends < q_start).to_numpy(dtype=bool)
        assert ends[tr_mask].max() < dates[te_mask].min(), (
            f"季度 {q_start.date()} 存在结算泄漏"
        )
        eval_mask_all |= te_mask
        y_tr = y_all[tr_mask]

        if "B0_Hist" in need_names:
            tr_dates = np.sort(dates[tr_mask].unique())
            cutoff_252 = tr_dates[-min(252, len(tr_dates))]
            m252 = tr_mask & (dates >= cutoff_252).to_numpy(dtype=bool)
            qs = np.quantile(y_all[m252], taus)
            pred_store["B0_Hist"][te_mask] = qs[None, :]

        if "B1_EWMA_t" in need_names:
            sig_tr = np.maximum(ewma_all[tr_mask] * np.sqrt(horizon), 1e-4)
            sig_te = np.maximum(ewma_all[te_mask] * np.sqrt(horizon), 1e-4)
            pred_store["B1_EWMA_t"][te_mask] = student_t_quantiles(
                y_tr / sig_tr, sig_te, taus
            )

        if "B2_HAR_t" in need_names:
            assert har_mat is not None and fvol_all is not None
            fv_ok = tr_mask & np.isfinite(fvol_all)
            vol_pipe = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            vol_pipe.fit(har_mat[fv_ok], np.log(np.maximum(fvol_all[fv_ok], 1e-6)))
            sig_tr = np.clip(np.exp(vol_pipe.predict(har_mat[tr_mask])), 1e-4, 1.0)
            sig_te = np.clip(np.exp(vol_pipe.predict(har_mat[te_mask])), 1e-4, 1.0)
            pred_store["B2_HAR_t"][te_mask] = student_t_quantiles(
                y_tr / sig_tr, sig_te, taus
            )

        for lin_name in ("B3_Daily", "B4_HF", "B5_Base", "B5_Filing"):
            if lin_name in need_names:
                cols = feat_map[lin_name]
                pred_store[lin_name][te_mask] = fit_huber_triplet(
                    _mat(cols, tr_mask), y_tr, _mat(cols, te_mask), taus
                )

        for tree_name in ("M1_Daily", "M2_Base", "M2_Filing"):
            if tree_name in need_names:
                cols = feat_map[tree_name]
                pred_store[tree_name][te_mask] = fit_lgbm_triplet(
                    _mat(cols, tr_mask), y_tr, _mat(cols, te_mask), taus
                )

        for dp_name in ("DP_Base", "DP_Filing"):
            if dp_name in need_names:
                cols = feat_map[dp_name]
                pred_store[dp_name][te_mask] = fit_lgbm_triplet(
                    _mat(cols, tr_mask),
                    y_tr,
                    _mat(cols, te_mask),
                    taus,
                    y_lower_tr=pmin_all[tr_mask],
                    y_upper_tr=pmax_all[tr_mask],
                )

    if "M3_Base" in model_names:
        pred_store["M3_Base"] = 0.5 * (
            pred_store["B5_Base"] + pred_store["M2_Base"]
        )
    if "M3_Filing" in model_names:
        pred_store["M3_Filing"] = 0.5 * (
            pred_store["B5_Filing"] + pred_store["M2_Filing"]
        )

    sub_df = df.loc[eval_mask_all].copy()
    frames = []
    for name in model_names:
        p = pred_store[name][eval_mask_all]
        frames.append(
            pd.DataFrame(
                {
                    "model": name,
                    "ticker": sub_df["ticker"].to_numpy(),
                    "date": pd.to_datetime(sub_df["date"]).to_numpy(),
                    "label_end": pd.to_datetime(sub_df[end_col]).to_numpy(),
                    "filing_regime": sub_df["filing_regime"].to_numpy(),
                    "total_vol_22d": sub_df["total_vol_22d"].to_numpy(dtype=np.float64),
                    "actual": sub_df[target_col].to_numpy(dtype=np.float64),
                    "path_min_rx": sub_df["path_min_rx"].to_numpy(dtype=np.float64),
                    "path_max_rx": sub_df["path_max_rx"].to_numpy(dtype=np.float64),
                    "raw_lower": p[:, 0],
                    "raw_median": p[:, 1],
                    "raw_upper": p[:, 2],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
