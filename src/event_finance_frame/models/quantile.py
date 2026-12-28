"""连续目标分位数回归"""

import numpy as np
from lightgbm import LGBMRegressor
from scipy import stats as sp_stats

from .linear.huber_quantile import HuberQuantileRegressor


def _fit_student_t_params(z_train: np.ndarray) -> tuple[float, float, float]:
    """在标准化残差上拟合 Student-t 分布参数 (超长样本确定性抽样加速)"""
    clean = z_train[np.isfinite(z_train)]
    if not len(clean):
        raise ValueError("缺少有效残差")
    if len(clean) > 60000:
        step = max(1, len(clean) // 60000)
        clean = clean[::step]
    df_t, loc_t, scale_t = sp_stats.t.fit(clean)
    df_t = float(np.clip(df_t, 2.2, 60.0))
    scale_t = float(max(scale_t, 1e-4))
    return df_t, float(loc_t), scale_t


def student_t_quantiles(
    z_train: np.ndarray, sigma_te: np.ndarray, taus: tuple[float, float, float]
) -> np.ndarray:
    """拟合标准化残差的 Student-t 分布, 按预测波动率缩放

    Args:
        z_train: 一维标准化残差, 忽略非有限值
        sigma_te: 一维条件波动率, 与收益同单位
        taus: 三个 (0, 1) 内的分位点

    Returns:
        ndarray: 每个波动率对应三列收益分位数, 缺失波动率产生 NaN

    Raises:
        ValueError: 无有效残差

    Example:
        >>> student_t_quantiles(np.arange(10.), np.ones(2), (0.05, 0.5, 0.95)).shape
        (2, 3)
    """
    df_t, loc_t, scale_t = _fit_student_t_params(z_train)
    q_z = sp_stats.t.ppf(list(taus), df=df_t, loc=loc_t, scale=scale_t)
    return sigma_te[:, None] * q_z[None, :]


def fit_huber_triplet(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    taus: tuple[float, float, float],
) -> np.ndarray:
    """在训练集上拟合三个分位数的 Huber 线性回归并预测测试集

    Args:
        x_tr, x_te: 训练与预测二维特征矩阵, 列顺序相同且无缺失
        y_tr: 与训练行对齐的一维有限目标
        taus: 三个 (0, 1) 内的分位点

    Returns:
        ndarray: 每个预测样本按 taus 顺序返回三列, 单位与对应目标相同, 小样本不额外补齐

    Raises:
        ValueError: 训练数据维度不匹配

    Example:
        >>> x = np.arange(20.).reshape(-1, 1)
        >>> fit_huber_triplet(x, x[:, 0], x[:2], (0.05, 0.5, 0.95)).shape
        (2, 3)
    """
    preds = np.empty((len(x_te), 3), dtype=np.float64)
    for j, tau in enumerate(taus):
        reg = HuberQuantileRegressor(
            alpha=float(tau), delta=0.005, l2=1e-3, max_iter=20
        )
        reg.fit(x_tr, y_tr)
        preds[:, j] = reg.predict(x_te)
    return preds


def fit_lgbm_triplet(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    taus: tuple[float, float, float],
    *,
    y_lower_tr: np.ndarray | None = None,
    y_upper_tr: np.ndarray | None = None,
) -> np.ndarray:
    """在训练集上拟合三个分位数的 LightGBM 回归器并预测测试集

    Args:
        x_tr, x_te: 训练与预测二维特征矩阵, 列顺序相同且无缺失
        y_tr: 与训练行对齐的一维有限目标
        taus: 三个 (0, 1) 内的分位点
        y_lower_tr, y_upper_tr: 可选上下尾目标, 默认使用 y_tr

    Returns:
        ndarray: 每个预测样本按 taus 顺序返回三列, 单位与对应目标相同, 小样本不额外补齐

    Raises:
        ValueError: 训练数据维度不匹配

    Example:
        >>> x = np.arange(20.).reshape(-1, 1)
        >>> fit_lgbm_triplet(x, x[:, 0], x[:2], (0.05, 0.5, 0.95)).shape
        (2, 3)
    """
    targets = [
        y_lower_tr if y_lower_tr is not None else y_tr,
        y_tr,
        y_upper_tr if y_upper_tr is not None else y_tr,
    ]
    preds = np.empty((len(x_te), 3), dtype=np.float64)
    for j, (tau, tgt) in enumerate(zip(taus, targets)):
        model = LGBMRegressor(
            objective="quantile",
            alpha=float(tau),
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=250,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(x_tr, tgt)
        preds[:, j] = model.predict(x_te)
    return preds
