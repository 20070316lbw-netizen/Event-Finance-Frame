"""在项目根目录运行 python examples/backtest.py"""

from event_finance_frame.backtest import Context, Session
from event_finance_frame.config import CONFIG, load_yaml


def momentum(ctx: Context, top: int = 2):
    """选取当日动量最高的股票, 样本不足时保留剩余现金"""
    leaders = ctx.factors.dropna(subset=["mom_20d"]).nlargest(top, "mom_20d")
    ctx.signals = dict.fromkeys(leaders.ticker, 1 / top)


if __name__ == "__main__":
    config = load_yaml(CONFIG / "backtest.yaml")
    session = Session(config)
    strategy = config["strategy"]
    market = session.market
    execution = session.execution
    settlement = session.settlement
    factor = session.factor
    portfolio = session.portfolio
    recorder = session.recorder

    for step, ctx in enumerate(market):
        execution(ctx)
        settlement(ctx)
        factor(ctx)
        if step % strategy["every"] == 0:
            momentum(ctx, strategy["top"])
        portfolio(ctx)
        recorder(ctx)

    print(recorder.equity.tail())
    print(recorder.orders.status.value_counts())
