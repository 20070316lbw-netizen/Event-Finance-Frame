"""日频事件驱动回测执行引擎: Clock -> PITDataView -> Strategy -> Broker -> Portfolio"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from typing import Literal, Protocol

import pandas as pd

from event_finance_frame.broker import Broker, Fill, Order
from event_finance_frame.clock import Clock
from event_finance_frame.journal import BacktestJournal, RebalanceEvent
from event_finance_frame.pit import PITDataView
from event_finance_frame.portfolio import Portfolio

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "Strategy",
]


class Strategy(Protocol):
    """回测策略协议: 在交易日收盘基于 PITDataView 与当前 Portfolio 生成委托单"""

    def on_bar(self, pit: PITDataView, portfolio: Portfolio) -> Sequence[Order]: ...


@dataclass(frozen=True)
class BacktestResult:
    """回测运行结果汇总"""

    start_date: date
    end_date: date
    n_days: int
    portfolio: Portfolio
    equity_curve: pd.DataFrame
    fills: pd.DataFrame
    final_equity: float
    total_return: float
    events: tuple[RebalanceEvent, ...] = ()
    execution_price_col: Literal["adj_close", "close"] = "adj_close"


class BacktestEngine:
    """串行日频回测主循环引擎"""

    def __init__(
        self,
        *,
        clock: Clock,
        pit: PITDataView,
        broker: Broker,
        portfolio: Portfolio,
    ) -> None:
        if pit.clock is not clock:
            raise ValueError("pit.clock 必须与传入的 clock 为同一实例")
        self._clock = clock
        self._pit = pit
        self._broker = broker
        self._portfolio = portfolio
        self._starting_portfolio: Portfolio | None = None

    @property
    def clock(self) -> Clock:
        return self._clock

    @property
    def pit(self) -> PITDataView:
        return self._pit

    @property
    def broker(self) -> Broker:
        return self._broker

    @property
    def portfolio(self) -> Portfolio:
        return self._portfolio

    def run(
        self,
        strategy: Strategy | Callable[[PITDataView, Portfolio], Sequence[Order]],
        *,
        reset_clock: bool = False,
        journal: BacktestJournal | None = None,
    ) -> BacktestResult:
        """沿 Clock 逐日运行策略, 每次从引擎首次运行前的账本开始

        Args:
            strategy: on_bar(pit, portfolio) 策略或等价函数, 返回当日订单序列
            reset_clock: 默认从时钟当前日开始, 为 True 时从时钟起始日开始
            journal: 可选调仓日志, 使用前清空上次运行的记录

        Returns:
            BacktestResult: 运行区间、按交易日索引的净值、成交及累计收益率
            金额使用行情币种, 收益率为小数

        Raises:
            TypeError: 策略不可调用
            EventFinanceError: Broker 无法成交委托

        Example:
            >>> import duckdb
            >>> from event_finance_frame.calendar import TradingCalendar
            >>> with duckdb.connect(":memory:") as con:
            ...     clock = Clock(TradingCalendar(["2024-01-02"]))
            ...     pit = PITDataView(con, clock)
            ...     engine = BacktestEngine(clock=clock, pit=pit, broker=Broker(), portfolio=Portfolio(1000))
            ...     engine.run(lambda pit, portfolio: []).final_equity
            1000.0
        """
        invoke = getattr(strategy, "on_bar", strategy)
        if not callable(invoke):
            raise TypeError("strategy 必须实现 on_bar(pit, portfolio) 方法或本身为可调用对象")

        if self._starting_portfolio is None:
            self._starting_portfolio = deepcopy(self._portfolio)
        else:
            self._portfolio = deepcopy(self._starting_portfolio)
        if reset_clock:
            self._clock.reset()

        if journal is not None:
            journal.reset()

        start_run = getattr(strategy, "start_run", None)
        if start_run is not None:
            start_run(journal)

        start_dt = self._clock.now
        last_dt = start_dt
        n_days = 0
        price_col = self._broker.execution_price_col(self._pit)

        for d in self._clock:
            last_dt = d
            n_days += 1

            held_tickers = tuple(self._portfolio.positions)
            if price_col == "close":
                for ticker, shares, dividend in self._pit.price_actions(held_tickers):
                    self._portfolio._apply_price_action(ticker, shares, dividend)

            if journal is not None:
                cash_before = self._portfolio.cash
                positions_before = {
                    t: pos.quantity for t, pos in self._portfolio.positions.items()
                }

            day_fills: list[Fill] = [
                self._portfolio._settle_universe_exit(ticker, d)
                for ticker in self._pit.exited_unpriced(held_tickers)
            ]
            orders = invoke(self._pit, self._portfolio)
            if orders:
                day_fills.extend(
                    self._broker.execute(orders, pit=self._pit, portfolio=self._portfolio)
                )
            snap = self._portfolio.mark_to_market_pit(
                self._pit,
                price_col=price_col,
            )

            if journal is not None:
                # 围绕同一收盘价估值, 撮合前后的权益差额是当日交易成本
                equity_before = snap.equity + sum(
                    fill.commission + fill.slippage_cost for fill in day_fills
                )
                positions_after = {
                    t: pos.quantity for t, pos in self._portfolio.positions.items()
                }
                journal.record_bar(
                    pit=self._pit,
                    fills=day_fills,
                    cash_before=cash_before,
                    equity_before=equity_before,
                    positions_before=positions_before,
                    positions_after=positions_after,
                    snapshot_after=snap,
                )

        curve = self._portfolio.equity_curve()
        final_equity = (
            float(curve["equity"].iloc[-1]) if not curve.empty else self._portfolio.cash
        )
        total_return = (
            final_equity / self._portfolio.initial_cash - 1.0
            if self._portfolio.initial_cash > 0
            else 0.0
        )
        return BacktestResult(
            start_date=start_dt,
            end_date=last_dt,
            n_days=n_days,
            portfolio=self._portfolio,
            equity_curve=curve,
            fills=self._portfolio.fills_frame(),
            final_equity=final_equity,
            total_return=total_return,
            events=journal.events if journal is not None else (),
            execution_price_col=price_col,
        )
