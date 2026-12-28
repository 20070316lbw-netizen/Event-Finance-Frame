from pathlib import Path

import numpy as np
import pandas as pd

from event_finance_frame.db import get_duckdb

TEMP = Path(__file__).with_name("test.duckdb")


def join_by_calendar() -> pd.DataFrame:
    with get_duckdb() as conn:
        join_by_calendar = conn.execute("""
            WITH calendar AS (
                SELECT date
                FROM market_calendar
                WHERE is_open = TRUE
                  AND date BETWEEN '2023-01-01' AND '2023-12-31'
            ),

            tickers AS (
                SELECT DISTINCT ticker
                FROM prices
                WHERE date BETWEEN '2023-01-01' AND '2023-12-31'
            )

            SELECT
                c.date,
                t.ticker,
                p.adj_close

            FROM calendar AS c
            CROSS JOIN tickers AS t

            LEFT JOIN prices AS p
                ON c.date = p.date
                AND t.ticker = p.ticker

            ORDER BY c.date, t.ticker
        """).df()
    return join_by_calendar.set_index(["date", "ticker"])


def metric(raw_df: pd.DataFrame) -> pd.DataFrame:

    df = pd.DataFrame(index=raw_df.index)
    df["metric_r_daily"] = np.log(
        raw_df["adj_close"] / raw_df.groupby("ticker")["adj_close"].shift(1)
    )
    df["metric_mkt_r_daily"] = df.groupby("date")["metric_r_daily"].transform("mean")

    df["metric_rx_daily"] = df["metric_r_daily"] - df["metric_mkt_r_daily"]

    return df


def insert_metrics(raw_df: pd.DataFrame) -> pd.DataFrame: ...


if __name__ == "__main__":
    print(TEMP)
