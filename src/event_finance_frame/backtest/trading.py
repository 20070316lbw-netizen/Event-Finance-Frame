from collections import deque
from math import floor, isfinite

import pandas as pd


class Account:
    """跨日保存现金, 持仓数量和最近收盘价"""

    def __init__(self, cash: float):
        self.cash = cash
        self.equity = cash
        self.positions: dict[str, int] = {}
        self.marks: dict[str, float] = {}


class Context:
    """当日截面, signals 为完整目标权重, None 表示不调仓, 空字典表示清仓"""

    def __init__(self, date: pd.Timestamp, bars: pd.DataFrame, account: Account):
        self.date = date
        self.bars = bars
        self.account = account
        self.factors = pd.DataFrame()
        self.signals: dict[str, float] | None = None
        self.orders: list[dict] = []
        self.fills: list[dict] = []


class Portfolio:
    """收盘按净值和收盘价确定整股订单, 次日优先卖出"""

    def __init__(self, max_weight: float = 1, min_trade_value: float = 0):
        if not 0 <= max_weight <= 1 or min_trade_value < 0:
            raise ValueError("权重上限应在 [0, 1] 内, 最小交易额不能为负")
        self.max_weight = max_weight
        self.min_trade_value = min_trade_value
        self.pending: deque[dict] = deque()
        self.next_id = 1

    def __call__(self, ctx: Context) -> None:
        weights = ctx.signals
        if weights is None:
            return
        if (
            any(not 0 <= w <= 1 for w in weights.values())
            or sum(weights.values()) > 1 + 1e-10
        ):
            raise ValueError("仅支持非负权重, 总和不能超过 1")
        account = ctx.account
        for ticker in sorted(weights.keys() | account.positions.keys()):
            price = account.marks[ticker]
            weight = min(weights.get(ticker, 0), self.max_weight)
            target = floor(account.equity * weight / price)
            qty = target - account.positions.get(ticker, 0)
            if not qty or (target and abs(qty) * price < self.min_trade_value):
                continue
            order = {
                "order_id": self.next_id,
                "date": ctx.date,
                "ticker": ticker,
                "quantity": qty,
                "status": "pending",
            }
            self.next_id += 1
            ctx.orders.append(order)
            self.pending.append(order)


class Execution:
    """次日开盘撮合, 费率和单边滑点均用小数, 买单按可用资金等比例缩量"""

    def __init__(
        self, portfolio: Portfolio, commission: float = 0, slippage: float = 0
    ):
        if not (0 <= commission < 1 and 0 <= slippage < 1):
            raise ValueError("费率和滑点需在 [0, 1) 内")
        self.portfolio = portfolio
        self.commission = commission
        self.slippage = slippage

    def __call__(self, ctx: Context) -> None:
        buys = []
        cash = ctx.account.cash
        pending = self.portfolio.pending
        while pending and pending[0]["date"] < ctx.date:
            order = pending.popleft()
            ticker = order["ticker"]
            price = ctx.bars["open"].get(ticker)
            if pd.isna(price) or not isfinite(price) or price <= 0:
                order["status"] = "expired"
                continue
            qty = order["quantity"]
            if qty < 0:
                price *= 1 - self.slippage
                self._fill(ctx, order, qty, price)
                cash -= qty * price * (1 - self.commission)
            else:
                buys.append((order, price * (1 + self.slippage)))
        cost = sum(o["quantity"] * p for o, p in buys) * (1 + self.commission)
        scale = min(1, cash / cost) if cost else 0
        for order, price in buys:
            self._fill(ctx, order, floor(order["quantity"] * scale), price)

    def _fill(self, ctx, order, qty, price):
        if not qty:
            order["status"] = "rejected"
            return
        order["status"] = "filled" if qty == order["quantity"] else "partial"
        ctx.fills.append(
            {
                "order_id": order["order_id"],
                "date": ctx.date,
                "ticker": order["ticker"],
                "quantity": qty,
                "price": price,
                "fee": abs(qty) * price * self.commission,
            }
        )


def settlement(ctx: Context) -> None:
    """成交后更新现金和持仓, 缺行情沿用最近收盘价

    Args:
        ctx: 当日上下文, bars 以 ticker 为索引, close 与成交价同单位
    Returns:
        None, 原地更新 account, 空仓时净值等于现金
    Raises:
        KeyError: 缺少 close 列
    Example:
        >>> ctx = Context(pd.Timestamp("2025-01-02"), pd.DataFrame({"close": [5]}, index=["A"]), Account(100))
        >>> settlement(ctx)
        >>> ctx.account.equity
        100
    """
    account = ctx.account
    for fill in ctx.fills:
        ticker, qty = fill["ticker"], fill["quantity"]
        account.cash -= qty * fill["price"] + fill["fee"]
        shares = account.positions.get(ticker, 0) + qty
        if shares:
            account.positions[ticker] = shares
        else:
            del account.positions[ticker]
    account.marks.update(ctx.bars["close"].to_dict())
    account.equity = account.cash + sum(
        qty * account.marks[t] for t, qty in account.positions.items()
    )
