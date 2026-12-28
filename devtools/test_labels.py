

from event_finance_frame.db import get_duckdb
from event_finance_frame.labels import excess_return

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

df = excess_return.excess_log_return(join_by_calendar)

print(df)
