"""从项目根目录运行 .venv/bin/python devtools/compare_pretrained.py

复现 forecastbench/0004 的预览抽样, 五个模型均从 last.pt 重新推理
只读行情和权重, 不依赖之前生成的预测文件
"""

import numpy as np
import pandas as pd
import torch

from event_finance_frame.pretrain.data import LENGTHS, MarketData
from event_finance_frame.pretrain.model import FinanceTransformer

MODELS = ("dense_s", "moe_s", "dense_l", "moe_l", "ant_l")
BATCH_SIZE = 16


def _sample(data):
    # 每隔 5 个交易日抽 25 只股票, 所有模型共用同一份行号
    dates = data.samples["date"]
    rng = np.random.default_rng(42)
    return np.concatenate(
        [
            rng.choice(np.flatnonzero(dates == day), 25, replace=False)
            for day in np.unique(dates)[::5]
        ]
    )


@torch.inference_mode()
def _predict(name, data, rows):
    model = FinanceTransformer(name)
    checkpoint = torch.load(
        f"models/{name}-42/last.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.eval()

    batches = []
    for start in range(0, len(rows), BATCH_SIZE):
        x, _ = data[rows[start : start + BATCH_SIZE]]
        # 要做输入消融, 可以在这里修改当前批次的 x
        output = model(x)
        quantiles = output["returns"]
        vol = output["volatility"][:, None]
        batches.append(torch.cat([quantiles, vol], dim=1))

    return pd.DataFrame(
        torch.cat(batches).numpy(), columns=["q05", "q50", "q95", "vol"]
    )


def _rank_ic(score, actual, dates):
    # 先在每个交易日内分别排名, 再计算当日排名的相关系数, 最后按日等权
    predicted_rank = score.groupby(dates).rank()
    actual_rank = actual.groupby(dates).rank()
    return predicted_rank.groupby(dates).corr(actual_rank).mean()


def _main():
    torch.set_num_threads(5)
    data = MarketData("dist/kaggle", "test")
    rows = _sample(data)
    sample = data.samples[rows]
    dates = pd.Series(sample["date"])
    ret = pd.Series(sample["target"][:, 0])
    vol = pd.Series(sample["target"][:, 1])
    print(f"{dates.nunique()} 个交易日, {len(rows)} 个样本")

    # 输入按月、周、日、分钟排列, 日频第一列是对数收益除以 0.02
    daily_end = sum(LENGTHS[:3])
    daily = data.x[rows, daily_end - 20 : daily_end, 0].astype(float) * 2
    for days in (5, 20):
        historical_vol = pd.Series(np.linalg.norm(daily[:, -days:], axis=1))
        print(
            f"过去 {days} 日波动率 Rank IC = {_rank_ic(historical_vol, vol, dates):.4f}"
        )

    metrics, groups = {}, {}
    for name in MODELS:
        print(f"正在推理 {name}", flush=True)
        pred = _predict(name, data, rows)
        width = pred.q95 - pred.q05
        metrics[name] = {
            "收益IC": _rank_ic(pred.q50, ret, dates),
            "波动IC": _rank_ic(pred.vol, vol, dates),
            "宽度与波动IC": _rank_ic(width, vol, dates),
            "覆盖率": ret.between(pred.q05, pred.q95).mean(),
            "平均宽度(百分点)": width.mean(),
        }

        # 每天按预测波动率从小到大分五组, 每组五只, 统计真实未来五日波动率
        rank = pred.vol.groupby(dates).rank(method="first")
        group = (rank.astype(int) - 1) // 5 + 1
        groups[name] = vol.groupby(group).mean()

    print(pd.DataFrame(metrics).T.round(4).to_string())
    print("\n各组未来五日实现波动率均值(百分点)")
    print(pd.DataFrame(groups).T.round(2).to_string())


if __name__ == "__main__":
    _main()
