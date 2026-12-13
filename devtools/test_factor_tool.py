from __future__ import annotations

from pathlib import Path

import pandas as pd

from event_finance_frame.config import PARQUET_DIR

if Path(PARQUET_DIR / "mom_test.parquet").exists():
    df = pd.read_parquet(PARQUET_DIR / "mom_test.parquet")
    print(df)
else:
    from event_finance_frame.db import get_duckdb
    from event_finance_frame.factors.mom.family import Momentum
    from event_finance_frame.factors.tools import Factor

    with get_duckdb(read_only=True) as conn:
        path = (
            Factor(conn)
            .sql("""
                SELECT date, ticker, adj_close
                FROM prices
                WHERE ticker IN ('AAPL', 'MSFT')
            """)
            .apply(Momentum(12, 1))
            .save(
                "mom_test",
                query="""
                    SELECT *
                    FROM factors
                    WHERE date >= '2022-01-01'
                """,
            )
        )

    print(path)
