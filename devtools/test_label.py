from event_finance_frame.db.operation import get_duckdb
from event_finance_frame.label import _end_date as end_date
from event_finance_frame.label import label_future_return

with get_duckdb(read_only=True) as conn:
    calendar = conn.execute(
        "SELECT date, is_open FROM market_calendar ORDER BY date"
    ).df()
    prices = conn.execute(
        "SELECT date, ticker, adj_close FROM prices ORDER BY date, ticker"
    ).df()

df = end_date(prices, calendar=calendar, horizon=5)
label = label_future_return(df=prices, calendar=calendar, horizon=1)

print(label)
