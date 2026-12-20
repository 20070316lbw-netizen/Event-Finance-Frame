import numpy as np
import pandas as pd


def time_split(df, cutoff):
    """剔除标签跨越切分日的训练行

    Args:
        df: 任意索引, 含日期列 date 和标签结束日 label_end
        cutoff: 测试起始日, 含当天

    Returns:
        两个保留原索引及列的 DataFrame, 训练排除未知结束日, 测试允许未标注行

    Raises:
        KeyError: 缺少日期列

    Example:
        >>> df = pd.DataFrame({"date": ["2023-01-01"], "label_end": ["2023-01-05"]})
        >>> [len(x) for x in time_split(df, "2023-01-03")]
        [0, 0]
    """
    cutoff = pd.Timestamp(cutoff)
    dates = pd.to_datetime(df["date"])
    ends = pd.to_datetime(df["label_end"])
    return df.loc[(dates < cutoff) & (ends < cutoff)], df.loc[dates >= cutoff]


def split_xy(df, target, features=None):
    """提取单个目标的完整训练样本

    Args:
        df: 任意索引的面板
        target: 目标列名
        features: 特征列名序列, 默认所有 feature_ 前缀列

    Returns:
        (DataFrame, Series), 仅删除所选列存在缺失的行, 保留索引, 列名及单位,
        无完整行时返回空对象

    Raises:
        ValueError: 目标混入特征
        KeyError: 缺少指定列

    Example:
        >>> df = pd.DataFrame({"feature_x": [1, 2], "y": [3, None]})
        >>> x, y = split_xy(df, "y")
        >>> x.columns.tolist(), y.tolist()
        (['feature_x'], [3.0])
    """
    columns = list(df.filter(regex="^feature_")) if features is None else list(features)
    if target in columns:
        raise ValueError("目标列不能作为特征")
    rows = df[columns + [target]].dropna()
    return rows[columns], rows[target]


def order_quantiles(raw):
    """逐行重排三个分位点并保留原始预测

    Args:
        raw: 任意索引, 需含 raw_lower, raw_median, raw_upper, 三列同单位

    Returns:
        同索引 DataFrame, 保留原列并增加 lower, median, upper,
        任一预测缺失时该行三个重排列均为空

    Raises:
        KeyError: 缺少原始预测列

    Example:
        >>> raw = pd.DataFrame({"raw_lower":[3], "raw_median":[2], "raw_upper":[1]})
        >>> order_quantiles(raw)["lower"].tolist()
        [1]
    """
    result = raw.copy()
    values = raw[["raw_lower", "raw_median", "raw_upper"]]
    result[["lower", "median", "upper"]] = np.sort(
        values.where(values.notna().all(axis=1)).to_numpy(), axis=1
    )
    return result
