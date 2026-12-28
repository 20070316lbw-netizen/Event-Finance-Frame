from pathlib import Path

import pandas as pd

TEMP = Path(__file__).with_name("test.duckdb")


def features(raw_df: pd.DataFrame) -> pd.DataFrame: ...


def insert_features(df: pd.DataFrame) -> None: ...
