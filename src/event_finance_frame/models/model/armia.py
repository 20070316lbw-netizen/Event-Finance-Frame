"""简单的 ARMIA 模型"""

from __future__ import annotations

import numpy as np
import pandas as pd


class SimpleARMIA:
    def __init__(self) -> None:
        pass


def difference(
    x: np.ndarray | list | tuple,
    d: int,
):
    """做 d 阶差分，同时记下每一阶的最后一个值，用于之后还原

    顺序为将 x 的最后一个数据存入 lasts
    然后用np.diff(x) 计算相邻元素的差值

    返回差分后的序列和末尾的记录值
    """
    lasts = []

    for _ in range(d):
        lasts.append(x[-1])
        x = np.diff(x)

    return x, lasts


# def undifference(w_hat, lasts):
