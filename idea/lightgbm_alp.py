"""使用 lightgbm 自带的分位数损失函数做尝试"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import pandas as pd
from event_finance_frame.label import future_excess_return

from event_finance_frame.config import DUCKDB_PATH, PARQUET_DIR
from event_finance_frame.db import get_duckdb


def prepare_dataset(
    *,
    db_path: str | Path = DUCKDB_PATH,
    factor_path: str | Path = PARQUET_DIR / "mom.parquet",
    horizon: int = 21,
    split_date: str = "2025-01-01",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """构造无前视偏差的训练与测试因子数据集及未来超额收益率标签

    从 DuckDB 关联行情, PIT 标普 500 成分股与因子 Parquet
    先在完整行情面板上计算 t 到 t+horizon 的相对标普 500 超额收益,
    再过滤 PIT 成分股并按 label_end < split_date 做防泄漏切分

    Args:
        db_path: DuckDB 数据库路径, 默认 config.DUCKDB_PATH
        factor_path: 因子 Parquet 文件路径, 必需列 date, ticker, 默认 mom.parquet
        horizon: 预测未来交易日数, 默认 21
        split_date: 样本外测试集起始日期 (含), 格式 YYYY-MM-DD, 默认 "2025-01-01"

    Returns:
        tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        依次为 X_train, y_train, X_test, y_test
        均以 (date, ticker) 为 MultiIndex, 仅保留因子与超额收益非空行
        其中 y 的 name 为 "excess_return", 单位为小数

    Raises:
        FileNotFoundError: 数据库或因子 Parquet 文件不存在
        duckdb.Error: 查询所需表或列缺失
        ValueError: 日期参数无法解析或存在重复主键

    Example:
        >>> from datetime import date
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as tmp:
        ...     base = Path(tmp)
        ...     db = base / "lab.duckdb"
        ...     pq = base / "mom.parquet"
        ...     with get_duckdb(db, read_only=False) as conn:
        ...         _ = conn.execute("CREATE TABLE market_calendar(date DATE, is_open BOOLEAN)")
        ...         _ = conn.execute("CREATE TABLE sp500_index(date DATE, close DOUBLE)")
        ...         _ = conn.execute("CREATE TABLE universe(snapshot_date DATE, ticker VARCHAR)")
        ...         _ = conn.execute("CREATE TABLE prices(date DATE, ticker VARCHAR, adj_close DOUBLE)")
        ...         _ = conn.executemany(
        ...             "INSERT INTO market_calendar VALUES (?, TRUE)",
        ...             [(date(2024, 1, 2),), (date(2024, 1, 3),), (date(2024, 1, 4),), (date(2024, 1, 5),)],
        ...         )
        ...         _ = conn.executemany(
        ...             "INSERT INTO sp500_index VALUES (?, ?)",
        ...             [(date(2024, 1, 2), 100.0), (date(2024, 1, 3), 105.0), (date(2024, 1, 4), 105.0), (date(2024, 1, 5), 110.25)],
        ...         )
        ...         _ = conn.execute("INSERT INTO universe VALUES ('2024-01-01', 'A')")
        ...         _ = conn.executemany(
        ...             "INSERT INTO prices VALUES (?, 'A', ?)",
        ...             [(date(2024, 1, 2), 10.0), (date(2024, 1, 3), 11.0), (date(2024, 1, 4), 12.0), (date(2024, 1, 5), 13.2)],
        ...         )
        ...     pd.DataFrame({
        ...         "date": [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)],
        ...         "ticker": ["A", "A", "A", "A"],
        ...         "mom_1m": [0.1, 0.2, 0.3, 0.4],
        ...     }).to_parquet(pq, index=False)
        ...     X_tr, y_tr, X_te, y_te = prepare_dataset(db_path=db, factor_path=pq, horizon=1, split_date="2024-01-04")
        ...     len(X_tr), len(X_te), round(float(y_tr.iloc[0]), 6), round(float(y_te.iloc[0]), 6)
        (1, 1, 0.05, 0.05)
    """
    with get_duckdb(db_path, read_only=True) as conn:
        calendar = conn.execute(
            "SELECT date, is_open FROM market_calendar ORDER BY date"
        ).df()
        sp500 = conn.execute("SELECT date, close FROM sp500_index ORDER BY date").df()
        panel = conn.execute(
            """
            WITH snap_dates AS (
                SELECT DISTINCT snapshot_date FROM universe
            ),
            day_snap AS (
                SELECT mc.date, s.snapshot_date
                FROM market_calendar AS mc
                ASOF JOIN snap_dates AS s
                  ON mc.date >= s.snapshot_date
                WHERE mc.is_open
                  AND mc.date >= (SELECT min(date) FROM sp500_index)
            ),
            pit AS (
                SELECT ds.date, u.ticker
                FROM day_snap AS ds
                JOIN universe AS u
                  ON u.snapshot_date = ds.snapshot_date
            ),
            factors AS (
                SELECT CAST(date AS DATE) AS date, ticker, * EXCLUDE (date, ticker)
                FROM read_parquet(?)
                WHERE CAST(date AS DATE) >= (SELECT min(date) FROM sp500_index)
            )
            SELECT
                p.date,
                p.ticker,
                p.adj_close,
                f.* EXCLUDE (date, ticker),
                pit.ticker IS NOT NULL AS in_sp500
            FROM prices AS p
            JOIN factors AS f USING (date, ticker)
            LEFT JOIN pit USING (date, ticker)
            ORDER BY p.date, p.ticker
            """,
            [str(factor_path)],
        ).df()

    factor_cols = [
        c for c in panel.columns if c not in {"date", "ticker", "adj_close", "in_sp500"}
    ]

    # 先在完整行情上算标签, 防止成分股调出后平仓日价格被提前过滤
    panel["excess_return"] = future_excess_return(
        panel, sp500, calendar, horizon=horizon
    )

    open_days = pd.to_datetime(calendar.loc[calendar["is_open"], "date"]).sort_values()
    end_map = pd.Series(open_days.array, index=open_days).shift(-horizon)
    panel["label_end"] = pd.to_datetime(panel["date"]).map(end_map)

    valid = panel.loc[panel["in_sp500"]].dropna(subset=[*factor_cols, "excess_return"])
    split_ts = pd.Timestamp(split_date)
    train = valid.loc[valid["label_end"] < split_ts].set_index(["date", "ticker"])
    test = valid.loc[valid["date"] >= split_ts].set_index(["date", "ticker"])

    return (
        train[factor_cols],
        train["excess_return"],
        test[factor_cols],
        test["excess_return"],
    )


def train_lgb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """分位数回归

    Args:
        X_train: 历史行情构造因子, 索引为 (date, ticker)
        y_train: 历史样本对应未来超额收益率
        X_test: 测试集因子, 索引为 (date, ticker)
        y_test: 测试期间实际未来超额收益率

    Returns:
        pd.DataFrame: 沿用 y_test 索引, 包含列 actual, lower, median, upper, width
    """
    models = {}

    for alpha in [0.05, 0.50, 0.95]:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            random_state=42,
            verbosity=-1,
        )

        model.fit(X_train, y_train)

        models[alpha] = model

    result = pd.DataFrame(
        {
            "actual": y_test,
            "lower": models[0.05].predict(X_test),
            "median": models[0.50].predict(X_test),
            "upper": models[0.95].predict(X_test),
        }
    )
    result["width"] = result["upper"] - result["lower"]

    return result


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = prepare_dataset()
    result = train_lgb(X_train, y_train, X_test, y_test)
    coverage = (
        (result["actual"] >= result["lower"]) & (result["actual"] <= result["upper"])
    ).mean()
    print(f"train: {len(X_train)}, test: {len(X_test)}")
    print(f"90% 覆盖率: {coverage:.4f}, 平均宽度: {result['width'].mean():.4f}")
    print(result.head())
