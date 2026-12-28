from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..config import DUCKDB_PATH, load_yaml
from ..factors.price import PriceFactor
from .trading import Account, Context, Execution, Portfolio, settlement


def _prices(start, end, tickers, warmup_days=90):
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        return con.execute(
            """
            SELECT date, ticker, open * adj_close / close AS open, adj_close AS close
            FROM prices
            WHERE date BETWEEN ? AND ? AND ticker IN (SELECT unnest(?))
        """,
            [
                pd.Timestamp(start) - pd.Timedelta(days=warmup_days),
                pd.Timestamp(end),
                tickers,
            ],
        ).df()


class Market:
    """按交易日分发同一价格口径的开盘和收盘截面"""

    def __init__(self, prices, account, start=None, end=None):
        self.account = account
        start = pd.Timestamp(start) if start is not None else None
        end = pd.Timestamp(end) if end is not None else None
        self.prices = prices.set_index("date").sort_index().loc[start:end]
        if self.prices.empty:
            raise ValueError("回测区间内没有行情")

    def __iter__(self):
        for date, bars in self.prices.groupby(level=0):
            yield Context(
                date, bars.set_index("ticker")[["open", "close"]], self.account
            )


class Factor:
    """只在初始化时批量计算, 循环中按当日行号取值"""

    def __init__(self, prices, specs):
        provider = PriceFactor(prices, price_col="close")
        methods = {
            "price_momentum": provider.price_momentum,
            "rolling_volatility": provider.rolling_volatility,
            "downside_volatility": provider.downside_volatility,
        }
        self.frame = prices[["ticker"]].copy()
        for spec in specs:
            method = methods[spec["method"]]
            params = {k: v for k, v in spec.items() if k != "method"}
            if params.get("window", 1) <= 0 or params.get("skip", 0) < 0:
                raise ValueError("窗口必须为正, skip 不能为负")
            series = method(**params)
            if series.name in self.frame:
                raise ValueError(f"重复因子名 {series.name}")
            self.frame[series.name] = series
        self.frame.index = prices.date

    def __call__(self, ctx: Context) -> None:
        ctx.factors = self.frame.loc[ctx.date : ctx.date].reset_index(drop=True)


class Recorder:
    """保留逐日净值和持仓快照, 订单状态随撮合更新"""

    def __init__(self):
        self._rows = {"equity": [], "positions": [], "orders": [], "fills": []}

    def __call__(self, ctx: Context) -> None:
        a = ctx.account
        self._rows["equity"].append(
            {"date": ctx.date, "cash": a.cash, "equity": a.equity}
        )
        for ticker, qty in a.positions.items():
            self._rows["positions"].append(
                {
                    "date": ctx.date,
                    "ticker": ticker,
                    "quantity": qty,
                    "close": a.marks[ticker],
                }
            )
        self._rows["orders"].extend(ctx.orders)
        self._rows["fills"].extend(ctx.fills)

    @property
    def equity(self):
        return pd.DataFrame(self._rows["equity"], columns=["date", "cash", "equity"])

    @property
    def positions(self):
        return pd.DataFrame(
            self._rows["positions"], columns=["date", "ticker", "quantity", "close"]
        )

    @property
    def orders(self):
        return pd.DataFrame(
            self._rows["orders"],
            columns=["order_id", "date", "ticker", "quantity", "status"],
        )

    @property
    def fills(self):
        return pd.DataFrame(
            self._rows["fills"],
            columns=["order_id", "date", "ticker", "quantity", "price", "fee"],
        )

    def to_duckdb(self, con: duckdb.DuckDBPyConnection, schema="backtest"):
        """将四张表写入指定 schema, 已有同名表时由 DuckDB 报错"""
        namespace = '"' + schema.replace('"', '""') + '"'
        con.execute("BEGIN")
        try:
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {namespace}")
            for name in self._rows:
                con.from_df(getattr(self, name)).create(f"{namespace}.{name}")
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise


class Session:
    """一次回测共用一组组件, 外部 prices 需要 date/ticker/open/close 同口径行情"""

    def __init__(self, config: dict, prices: pd.DataFrame | None = None):
        market = config.get("market", {})
        if prices is None:
            prices = _prices(**market)
        data = prices[["date", "ticker", "open", "close"]].copy()
        data["date"] = pd.to_datetime(data.date)
        if "tickers" in market:
            data = data[data.ticker.isin(market["tickers"])]
        data = data.sort_values(["date", "ticker"]).reset_index(drop=True)
        if data.duplicated(["date", "ticker"]).any():
            raise ValueError("同一股票同一天只能有一条行情")
        if not (np.isfinite(data.close) & (data.close > 0)).all():
            raise ValueError("收盘价必须为正且有限")
        data["day_idx"] = pd.factorize(data.date)[0]
        data["rx_daily"] = np.log(data.close).groupby(data.ticker).diff()
        account = config["account"]
        if set(account) != {"init_cash"} or not (0 < account["init_cash"] < np.inf):
            raise ValueError("account 仅支持正数 init_cash")
        if set(config.get("factors", {})) - {"price"}:
            raise ValueError("当前仅支持 price 因子组")
        self.account = Account(account["init_cash"])
        self.market = Market(data, self.account, market.get("start"), market.get("end"))
        self.factor = Factor(data, config.get("factors", {}).get("price", []))
        self.portfolio = Portfolio(**config.get("portfolio", {}))
        self.execution = Execution(self.portfolio, **config.get("execution", {}))
        self.settlement = settlement
        self.recorder = Recorder()

    @classmethod
    def from_yaml(cls, path: str | Path, prices: pd.DataFrame | None = None):
        """读取一次配置, 未传入行情时只读项目 lab.duckdb"""
        return cls(load_yaml(path), prices)
