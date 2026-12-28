import pandas as pd


def monitor_path(
    path: pd.DataFrame, lo: float, hi: float, minutes: int = 5
) -> tuple[pd.DataFrame, dict]:
    """按指定分钟间隔抽取路径, 保留隔夜点和收盘点并统计下穿

    Args:
        path: 单条按时间排序的完整路径, 索引为累计步号, step 为每日 0 到 78,
            cum_rx 为累计收益, 0 表示开盘, 其余每步 5 分钟
        lo, hi: 固定上下界, 单位与 cum_rx 相同
        minutes: 正的 5 分钟倍数, 默认 5

    Returns:
        抽样表保留原索引, 添加 touch (含等号), breach (严格越界), down_entry (进入下界外)
        字典记录间隔, 首次下穿步号 (未下穿为 NaN), 再次下穿数, 下穿点数,
        最长连续下穿点数和最大下穿深度, 不插补缺失

    Raises:
        KeyError: 缺少 step 或 cum_rx
        ValueError: 监控间隔无效

    Example:
        >>> d = pd.DataFrame({"step": [0, 1, 2], "cum_rx": [-2, 0, -3]})
        >>> monitor_path(d, -1, 1)[1]["reentries"]
        1
    """
    if minutes <= 0 or minutes % 5:
        raise ValueError("监控间隔应为 5 分钟的正整数倍")
    sampled = path[
        (path.step.astype(int) * 5 % minutes == 0) | (path.step == 78)
    ].copy()
    y = sampled.cum_rx
    below = y < lo
    sampled["touch"] = (y <= lo) | (y >= hi)
    sampled["breach"] = below | (y > hi)
    sampled["down_entry"] = below & ~below.shift(fill_value=False)
    return sampled, {
        "minutes": minutes,
        "first_lower": below[below].index.min(),
        "reentries": max(0, int(sampled.down_entry.sum()) - 1),
        "points": below.sum(),
        "longest": below.groupby((~below).cumsum()).sum().max(),
        "depth": max(0, lo - y.min()),
    }
