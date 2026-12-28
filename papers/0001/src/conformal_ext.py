"""终点区间与路径安全共形校准器 (严格按已结算交易日滚动更新, 含对称/非对称与 ACI/Event-Mondrian)"""

from __future__ import annotations

import pandas as pd

from event_finance_frame.conformal import ConformalCalibrator

from . import ALPHA, WINDOW_DAYS


def calibrate_terminal_all(
    oof: pd.DataFrame,
    *,
    alpha: float = ALPHA,
    window_days: int = WINDOW_DAYS,
    decay: float = 0.96,
    gamma: float = 0.02,
    group_col: str = "filing_regime",
    min_group_size: int = 100,
) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
    """对单模型原始分位数批量生成七种终点共形校准区间

    Args:
        oof: 包含 date, label_end, actual, raw_lower, raw_median, raw_upper 与分组列的 OOF 预测表
        alpha: 名义错失率, 默认 0.10
        window_days: 滚动已结算校准窗口交易日数, 默认 63
        decay: 指数加权日衰减系数, 默认 0.96
        gamma: ACI 在线学习步长, 默认 0.02
        group_col: Event-Mondrian 分组列名, 默认 "filing_regime"
        min_group_size: 分组窗口最小样本数阈值, 默认 100

    Returns:
        tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
        对齐后的基础列+全部校准上下界表, 以及方法名到 (lower_col, upper_col) 的映射字典

    Raises:
        KeyError: 缺少必要列

    Example:
        >>> df = pd.DataFrame({
        ...     "date": pd.date_range("2024-01-02", periods=3),
        ...     "label_end": pd.date_range("2024-01-03", periods=3),
        ...     "actual": [0.0, 0.01, -0.01],
        ...     "raw_lower": [-0.02, -0.02, -0.02],
        ...     "raw_median": [0.0, 0.0, 0.0],
        ...     "raw_upper": [0.02, 0.02, 0.02],
        ...     "filing_regime": [1, 1, 2],
        ... })
        >>> _, col_map = calibrate_terminal_all(df)
        >>> list(col_map.keys())[:3]
        ['Raw', 'Split_Add', 'Pooled_NormCQR']
    """
    cal = ConformalCalibrator(oof, alpha=alpha, window_days=window_days)
    base = cal.data.copy()
    parts = [
        cal.norm_cqr(mode="additive", prefix="add"),
        cal.norm_cqr(mode="pooled", prefix="pool"),
        cal.norm_cqr(mode="ew_norm", decay=decay, prefix="ew"),
        cal.norm_cqr(mode="aci", gamma=gamma, prefix="aci"),
        cal.norm_cqr(group_col=group_col, min_group_size=min_group_size, prefix="em"),
        cal.weighted_group_cqr(
            group_col=group_col,
            min_group_size=min_group_size,
            decay=decay,
            prefix="em_ew",
        ),
    ]
    out = pd.concat([base, *parts], axis=1)
    col_map = {
        "Raw": ("lower", "upper"),
        "Split_Add": ("add_lower", "add_upper"),
        "Pooled_NormCQR": ("pool_lower", "pool_upper"),
        "EW_NormCQR": ("ew_lower", "ew_upper"),
        "ACI_NormCQR": ("aci_lower", "aci_upper"),
        "EM_NormCQR": ("em_lower", "em_upper"),
        "EM_EW_NormCQR": ("em_ew_lower", "em_ew_upper"),
    }
    return out, col_map


def calibrate_path_all(
    oof: pd.DataFrame,
    *,
    alpha: float = ALPHA,
    window_days: int = WINDOW_DAYS,
    decay: float = 0.96,
    gamma: float = 0.02,
    group_col: str = "filing_regime",
    min_group_size: int = 100,
) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
    """对单模型批量生成八种路径安全区间 (终点基线, ABM 反射, 对称/非对称路径上确界, ACI 与 Event-Mondrian)

    Args:
        oof: 包含终点预测与 path_min_rx, path_max_rx 的 OOF 预测表
        alpha: 名义错失率, 默认 0.10
        window_days: 滚动已结算校准窗口交易日数, 默认 63
        decay: 指数加权日衰减系数, 默认 0.96
        gamma: ACI 在线学习步长, 默认 0.02
        group_col: Event-Mondrian 分组列名, 默认 "filing_regime"
        min_group_size: 分组窗口最小样本数阈值, 默认 100

    Returns:
        tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
        包含全部路径区间列的 DataFrame 与方法名到 (lower_col, upper_col) 映射

    Raises:
        KeyError: 缺少 path_min_rx 或 path_max_rx 列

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
        ...     "filing_regime": [1, 1, 2],
        ... })
        >>> _, col_map = calibrate_path_all(df)
        >>> "Pooled_PS_Asym" in col_map
        True
    """
    cal = ConformalCalibrator(oof, alpha=alpha, window_days=window_days)
    base = cal.data.copy()
    term_df = cal.norm_cqr(mode="pooled", prefix="term")
    abm_df = cal.abm_reflection(
        term_df["term_lower"], term_df["term_upper"], prefix="abm"
    )
    parts = [
        term_df,
        abm_df,
        cal.path_supremum(prefix="ps_sym"),
        cal.path_asymmetric(prefix="ps_asym"),
        cal.path_aci(gamma=gamma, prefix="aci_ps"),
        cal.path_supremum(
            group_col=group_col, min_group_size=min_group_size, prefix="em_ps_sym"
        ),
        cal.path_asymmetric(
            group_col=group_col, min_group_size=min_group_size, prefix="em_ps_asym"
        ),
        cal.weighted_group_path(
            group_col=group_col,
            min_group_size=min_group_size,
            decay=decay,
            prefix="em_ew_ps",
        ),
    ]
    out = pd.concat([base, *parts], axis=1)
    col_map = {
        "Terminal_NormCQR": ("term_lower", "term_upper"),
        "ABM_Reflection": ("abm_lower", "abm_upper"),
        "Pooled_PS_Sym": ("ps_sym_lower", "ps_sym_upper"),
        "Pooled_PS_Asym": ("ps_asym_lower", "ps_asym_upper"),
        "ACI_PS_Sym": ("aci_ps_lower", "aci_ps_upper"),
        "EM_PS_Sym": ("em_ps_sym_lower", "em_ps_sym_upper"),
        "EM_PS_Asym": ("em_ps_asym_lower", "em_ps_asym_upper"),
        "EM_EW_PS_Sym": ("em_ew_ps_lower", "em_ew_ps_upper"),
    }
    return out, col_map
