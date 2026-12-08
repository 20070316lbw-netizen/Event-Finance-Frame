from datetime import date

import pandas as pd
from loguru import logger

from event_finance_frame.config import DDL, TEST_DB
from event_finance_frame.db.operation import copy_df, get_pgsql, read_sql

logger.info(f"开始对 eff_test 做测试: {TEST_DB}")

# ---- 1. 建表: 读取 prices.sql 并执行 ----
with get_pgsql(TEST_DB, read_only=False) as conn:
    conn.execute(read_sql(DDL / "prices.sql"))
logger.info("建表完成")

# ---- 2. 造数据: 列名要和表字段一致 ----
df = pd.DataFrame(
    [
        {
            "date": date(2024, 1, 2),
            "ticker": "AAPL",
            "open": 187.15,
            "high": 188.44,
            "low": 183.89,
            "close": 185.64,
            "adj_close": 184.29,
            "volume": 82488700,
        },
        {
            "date": date(2024, 1, 3),
            "ticker": "AAPL",
            "open": 184.22,
            "high": 185.88,
            "low": 183.43,
            "close": 184.25,
            "adj_close": 182.91,
            "volume": 58414500,
        },
        {
            "date": date(2024, 1, 2),
            "ticker": "MSFT",
            "open": 373.86,
            "high": 375.90,
            "low": 366.77,
            "close": 370.87,
            "adj_close": 368.12,
            "volume": 25258600,
        },
        {
            "date": date(2024, 1, 3),
            "ticker": "MSFT",
            "open": 369.01,
            "high": 373.26,
            "low": 368.51,
            "close": 370.60,
            "adj_close": 367.85,
            "volume": None,
        },  # 故意留一个空值
    ]
)
print(df["volume"].dtype)
df["volume"] = df["volume"].astype("Int64")

# ---- 3. 写入 ----
with get_pgsql(TEST_DB, read_only=False) as conn:
    copy_df(conn, df, "prices")
logger.info(f"写入 {len(df)} 行完成")

# ---- 4. 读回来验证 ----
with get_pgsql(TEST_DB) as conn:  # 默认只读
    rows = conn.execute(
        "SELECT ticker, date, close, volume FROM prices ORDER BY ticker, date"
    ).fetchall()
for row in rows:
    logger.info(row)
