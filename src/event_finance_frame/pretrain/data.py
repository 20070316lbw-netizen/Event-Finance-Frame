"""收盘时点的多频行情, 本地导出后由各训练进程共享只读映射"""

from pathlib import Path

import numpy as np
import torch

LENGTHS = (24, 52, 126, 310)
LENGTH = sum(LENGTHS)
FEATURES = 5
SAMPLE = np.dtype(
    [
        ("ticker", "U16"),
        ("date", "datetime64[D]"),
        ("label_end", "datetime64[D]"),
        ("target", "f4", (5,)),
    ]
)


class MarketData:
    """以股票和交易日为样本, 支持用一批下标一次读取连续的三维张量"""

    def __init__(self, root, split="train"):
        root = Path(root)
        self.samples = np.load(root / f"{split}.npy", mmap_mode="r")
        self.x = np.memmap(
            root / f"{split}.f16",
            dtype=np.float16,
            mode="r",
            shape=(len(self.samples), LENGTH, FEATURES),
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, rows):
        x = self.x[rows].astype(np.float32)
        y = self.samples["target"][rows].copy()
        return torch.from_numpy(x), torch.from_numpy(y)


def _features(bars, scale):
    """按频率固定量纲, 收盘对前收及高低收对开盘的对数比, 成交量取对数"""
    o, h, low, c, v = bars
    prev = np.roll(c, 1, axis=1)
    prev[:, 0] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack(
            [
                np.log(c / prev) / scale,
                np.log(h / o) / scale,
                np.log(low / o) / scale,
                np.log(c / o) / scale,
                np.log1p(v) / 10,
            ],
            axis=-1,
        ).astype(np.float16)


def _periods(bars, group, scale):
    # 当前周期的编号同时等于它之前已经结束的周期数
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    ends = np.r_[starts[1:], len(group)] - 1
    o, h, low, c, v = bars
    values = _features(
        (
            o[:, starts],
            np.maximum.reduceat(h, starts, axis=1),
            np.minimum.reduceat(low, starts, axis=1),
            c[:, ends],
            np.add.reduceat(v, starts, axis=1),
        ),
        scale,
    )
    return values, np.searchsorted(starts, np.arange(len(group)), side="right") - 1


def _daily(db, tickers, horizon):
    from ..factors.price import ANOMALY_RET_THRESHOLD

    cal = db.sql("""
        select date, close from market_calendar left join sp500_index using(date)
        where is_open order by date
    """).df()
    dates = cal.date.to_numpy(dtype="datetime64[D]")
    price = db.execute(
        """
        select ticker, date, open, high, low, close, adj_close, volume
        from prices where ticker in (select unnest(?))
        and open > 0 and low > 0 and high > 0 and close > 0 and adj_close > 0
        """,
        [tickers.tolist()],
    ).df()
    price = price[price.date.isin(cal.date)]
    rows = np.searchsorted(tickers, price.ticker.to_numpy())
    cols = np.searchsorted(dates, price.date.to_numpy(dtype="datetime64[D]"))
    bars = np.full((5, len(tickers), len(dates)), np.nan)
    ratio = price.adj_close / price.close
    bars[:3, rows, cols] = (
        price[["open", "high", "low"]].to_numpy().T * ratio.to_numpy()
    )
    bars[3, rows, cols] = price.adj_close
    bars[4, rows, cols] = price.volume
    # 沿用项目的疑似未复权跳变口径, 历史或标签含该日均不训练
    abnormal = (
        np.abs(np.diff(np.log(bars[3]), axis=1, prepend=np.nan)) > ANOMALY_RET_THRESHOLD
    )
    bars[:, abnormal] = np.nan
    months = dates.astype("datetime64[M]")
    weeks = (dates.astype(int) + 3) // 7
    history = [
        _periods(bars, months, 0.1),
        _periods(bars, weeks, 0.04),
        (_features(bars, 0.02), np.arange(1, len(dates) + 1)),
    ]

    # 未来各收盘点相对 t 收盘的累计对数收益, 单位为百分点
    windows = np.lib.stride_tricks.sliding_window_view
    p = windows(bars[3], horizon + 1, axis=1)
    path = 100 * np.log(p[:, :, 1:] / p[:, :, :1])
    vol = np.sqrt(np.sum(np.diff(path, axis=-1, prepend=0) ** 2, axis=-1))
    index = cal.close.to_numpy()
    market = 100 * np.log(index[horizon:] / index[:-horizon])
    state = np.where(np.isfinite(market), np.digitize(market, [-1, 1]), np.nan)
    targets = np.stack(
        (
            path[:, :, -1],
            vol,
            path.min(-1),
            path.max(-1),
            np.broadcast_to(state, vol.shape),
        ),
        axis=-1,
    ).astype(np.float32)
    return dates, history, targets


def _minutes(db, anchors, start, stop):
    """用墙钟分钟定位, 同日缺口只保留掩码, 不借用前一日的行情"""
    import pandas as pd

    count = LENGTHS[-1]
    keys = pd.DataFrame(
        {
            "ticker": anchors["ticker"],
            "day": anchors["date"],
            "row_id": np.arange(len(anchors)),
        }
    )
    db.register("anchors", keys)
    raw = db.execute(
        """
        select row_id::integer as i, (hour(datetime)*60 + minute(datetime) - 650)::smallint as j,
               open::float as o, high::float as h, low::float as l, close::float as c, volume::float as v
        from bars_1m_in_index b join anchors a on b.ticker = a.ticker and b.datetime::date = a.day
        where datetime >= ? and datetime < ? and datetime::time >= time '10:50'
          and datetime::time < time '16:00'
          and open > 0 and low > 0 and high > 0 and close > 0 and volume >= 0
        """,
        [start, stop],
    ).fetchnumpy()
    bars = np.full((5, len(anchors), count), np.nan, dtype=np.float32)
    for a, name in zip(bars, "ohlcv"):
        a[raw["i"], raw["j"]] = raw[name]
    x = _features(bars, 0.001)
    # 分钟有缺口时以上一根可见收盘为基准, 第一根使用自身开盘
    close = bars[3]
    prev = np.maximum.accumulate(
        np.where(np.isfinite(close), np.arange(count), -1), axis=1
    )
    prev = np.roll(prev, 1, axis=1)
    prev[:, 0] = -1
    base = np.where(prev < 0, bars[0], np.take_along_axis(close, prev, axis=1))
    x[:, :, 0] = np.log(close / base) / 0.001
    return x


def prepare(
    root,
    *,
    daily_db="data/lab.duckdb",
    minute_db="data/minute_bars.duckdb",
    start="2022-03-07",
    through=None,
    valid_from="2025-01-01",
    test_from="2026-01-01",
    horizon=5,
    tickers=None,
):
    """只读扫描行情库, 按月写出固定 512 步输入和剔除跨界标签的样本索引

    Args:
        root: 输出目录, 每个非空分段生成 f16 行情与 npy 索引
        daily_db: 含 prices, market_calendar, sp500_index 的日频库
        minute_db: 含 bars_1m_in_index 的分钟库, 使用美东时间
        start: 首个预测日, 默认 2022-03-07
        through: 最晚允许的标签结束日, 默认取日频库末日
        valid_from: 验证首日, 默认 2025-01-01
        test_from: 留出首日, 默认 2026-01-01
        horizon: 未来交易日数, 默认 5
        tickers: 股票代码序列, 默认取分钟库全部历史成分

    Returns:
        各段样本数字典, 索引字段为 ticker, date, label_end, target
        target 依次为终点, 实现波动, 路径最低和最高 (均为百分点), 指数状态 (0/1/2)
        跳过低频历史不足, 缺标签或无盘中记录的样本, 分钟缺口为 NaN

    Raises:
        ValueError: 时间分段顺序错误, 期限非正或没有有效样本
        FileExistsError: 目标已有同名行情文件

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:  # doctest: +SKIP
        ...     prepare(folder, tickers=["AAPL"], start="2024-01-02", through="2024-01-09")
        {'train': 1}
    """
    from contextlib import ExitStack

    import duckdb

    if horizon < 1 or valid_from >= test_from:
        raise ValueError("需要 horizon >= 1 且 valid_from < test_from")
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    for name in ("train", "valid", "test"):
        if (root / f"{name}.npy").exists() or (root / f"{name}.f16").exists():
            raise FileExistsError(f"{root} 已有 {name} 样本, 请使用新目录")
    with ExitStack() as stack:
        minute = stack.enter_context(duckdb.connect(str(minute_db), read_only=True))
        if tickers is None:
            tickers = minute.sql(
                "select distinct ticker from bars_1m_in_index"
            ).fetchnumpy()["ticker"]
        symbols = np.unique(np.asarray(tickers, dtype=str))
        with duckdb.connect(str(daily_db), read_only=True) as db:
            dates, history, targets = _daily(db, symbols, horizon)
        boundaries = np.array([valid_from, test_from], dtype="datetime64[D]")
        segment = np.searchsorted(boundaries, dates, side="right")
        keep = (dates[:-horizon] >= np.datetime64(start)) & (
            segment[:-horizon] == segment[horizon:]
        )
        if through is not None:
            keep &= dates[horizon:] <= np.datetime64(through)
        for (_, ends), size in zip(history, LENGTHS):
            keep &= ends[:-horizon] >= size
        days = np.flatnonzero(keep)
        months = dates.astype("datetime64[M]")
        outputs, samples = {}, {}
        for month in np.unique(months[days]):
            subset = days[months[days] == month]
            t, s = np.nonzero(np.isfinite(targets[:, subset]).all(-1).T)
            t = subset[t]
            chunks = [
                values[s[:, None], ends[t, None] - np.arange(n, 0, -1)]
                for (values, ends), n in zip(history, LENGTHS)
            ]
            slow = np.concatenate(chunks, axis=1)
            ok = np.isfinite(slow).all((1, 2))
            if not ok.any():
                continue
            s, t, slow = s[ok], t[ok], slow[ok]
            rows = np.empty(len(s), dtype=SAMPLE)
            rows["ticker"], rows["date"] = symbols[s], dates[t]
            rows["label_end"], rows["target"] = dates[t + horizon], targets[s, t]
            fast = _minutes(
                minute, rows, month.item(), (month + np.timedelta64(1, "M")).item()
            )
            has_bar = np.isfinite(fast[:, :, 0]).any(1)
            for i, name in enumerate(("train", "valid", "test")):
                take = has_bar & (segment[t] == i)
                if not take.any():
                    continue
                if name not in outputs:
                    outputs[name] = stack.enter_context(
                        (root / f"{name}.f16").open("xb")
                    )
                    samples[name] = []
                np.concatenate([slow[take], fast[take]], axis=1).tofile(outputs[name])
                samples[name].append(rows[take])
        if not samples:
            raise ValueError("没有有效样本, 请检查历史长度, 日期和股票代码")
        counts = {}
        for name, parts in samples.items():
            rows = np.concatenate(parts)
            np.save(root / f"{name}.npy", rows)
            counts[name] = len(rows)
        return counts
