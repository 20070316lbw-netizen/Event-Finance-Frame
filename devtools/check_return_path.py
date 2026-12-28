"""
flowchart TD
    A[DuckDB 读取原始行情] --> B[计算截面去均值对数收益率]
    B --> C[构造未来收益路径标签 Y]
    B --> D[构造历史行情特征 X]
    E[历史财报披露日期] --> F[构造财报周期特征 X]
    C --> G[合并研究面板]
    D --> G
    F --> G
    G --> H[按时间划分训练集与测试集]
    H --> I[训练 LightGBM]
    I --> J[样本外预测与评价]
"""

from event_finance_frame.label import demeaned_log_return, future_return_path, label_end

from event_finance_frame.db.operation import get_duckdb

with get_duckdb(read_only=True) as conn:
    calendar = conn.execute("SELECT date, is_open FROM market_calendar").df()
    df = conn.execute(
        """
    SELECT
        date, ticker, adj_close
    FROM prices
    WHERE date BETWEEN
        '2025-01-01' AND '2025-12-31'
    ORDER BY ticker, date
        """
    ).df()

df["rx_daily"] = demeaned_log_return(df, calendar)
terminal, low, high = future_return_path(df, calendar, horizon=5)
end = label_end(df, calendar, horizon=5)
labels = {s.name: s for s in (terminal, low, high, end)}
print(df.assign(**labels).head(10).to_string(index=False))
