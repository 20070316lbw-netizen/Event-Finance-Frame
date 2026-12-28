from pathlib import Path

import numpy as np
import pandas as pd

from event_finance_frame.config import ROOT
from event_finance_frame.db import get_duckdb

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

# print(join_by_calendar)

with get_duckdb(path=Path(ROOT / "devtools" / "test.duckdb"), read_only=False) as conn:
    conn.execute(
        """
        CREATE OR REPLACE TABLE temp_label (
            date DATE NOT NULL,
            ticker VARCHAR NOT NULL,

            metric_r_daily DOUBLE,
            metric_mkt_r_daily DOUBLE,
            metric_rx_daily DOUBLE,

            label_y_1d DOUBLE,
            label_y_2d DOUBLE,
            label_y_3d DOUBLE,
            label_y_4d DOUBLE,
            label_y_5d DOUBLE,

            label_path_min_rx DOUBLE,
            label_path_max_rx DOUBLE,
            label_end DATE,

            feature_mom_5d DOUBLE,
            feature_mom_20d DOUBLE,
            feature_vol_5d DOUBLE,
            feature_vol_20d DOUBLE,
            feature_downside_5d DOUBLE,
            feature_downside_20d DOUBLE,

            PRIMARY KEY (ticker, date)
        );
        """
    )


daily_df = join_by_calendar.set_index(["date", "ticker"])

df = pd.DataFrame(index=daily_df.index)

df["metric_r_daily"] = np.log(
    daily_df["adj_close"] / daily_df.groupby("ticker")["adj_close"].shift(1)
)

df["metric_mkt_r_daily"] = df.groupby("date")["metric_r_daily"].transform("mean")

df["metric_rx_daily"] = df["metric_r_daily"] - df["metric_mkt_r_daily"]

rx = df.groupby("ticker")["metric_rx_daily"]

cumulative = 0

for i in range(1, 6):
    cumulative = cumulative + rx.shift(-i)
    df[f"label_y_{i}d"] = cumulative

cols = [f"label_y_{i}d" for i in range(1, 6)]

df["label_path_min_rx"] = df[cols].min(axis=1, skipna=False)
df["label_path_max_rx"] = df[cols].max(axis=1, skipna=False)


df["feature_mom_5d"] = rx.transform(lambda x: x.rolling(5).sum())
df["feature_mom_20d"] = rx.transform(lambda x: x.rolling(20).sum())
df["feature_vol_5d"] = rx.transform(lambda x: x.rolling(5).std())
df["feature_vol_20d"] = rx.transform(lambda x: x.rolling(20).std())

# 截至当日收盘, 跑赢市场的日子记为 0, 缺失日保留为空
downside_sq = df["metric_rx_daily"].clip(upper=0).pow(2)
for window in (5, 20):
    mean_sq = downside_sq.groupby("ticker").rolling(window).mean().droplevel(0)
    df[f"feature_downside_{window}d"] = np.sqrt(mean_sq)

rows = df.reset_index()

rows["label_end"] = rows.groupby("ticker")["date"].shift(-5)

with get_duckdb(path=ROOT / "devtools" / "test.duckdb", read_only=False) as conn:
    conn.execute("""
        INSERT INTO temp_label BY NAME
        SELECT * FROM rows
    """)

    print(conn.execute("SELECT * FROM temp_label ORDER BY date, ticker").df())
