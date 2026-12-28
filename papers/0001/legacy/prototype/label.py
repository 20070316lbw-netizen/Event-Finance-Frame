from pathlib import Path

import pandas as pd
from loguru import logger

from event_finance_frame.db import get_duckdb

TEMP = Path(__file__).with_name("test.duckdb")


def build_labels(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    labels = pd.DataFrame(index=df.index)
    rx = df.groupby("ticker")["metric_rx_daily"]

    cumulative = 0
    for i in range(1, horizon + 1):
        cumulative = cumulative + rx.shift(-i)
        labels[f"label_y_{i}d"] = cumulative

    cols = [f"label_y_{i}d" for i in range(1, horizon + 1)]
    labels["label_path_min_rx"] = labels[cols].min(axis=1, skipna=False)
    labels["label_path_max_rx"] = labels[cols].max(axis=1, skipna=False)
    dates = df.index.get_level_values("date").to_series(index=df.index)
    labels["label_end"] = dates.groupby("ticker").shift(-horizon)

    return labels


def insert_labels(labels: pd.DataFrame) -> None:
    rows = labels.reset_index()
    with get_duckdb(path=TEMP, read_only=False) as conn:
        conn.execute("""
            INSERT INTO temp_label BY NAME
            SELECT * FROM rows
        """)
    return logger.success(f"写入 [labels] {len(rows)} 行")
