from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from event_finance_frame import factors
from event_finance_frame.db.operation import get_duckdb
from event_finance_frame.factors import (
    TD_PER_MONTH,
    Factor,
    FactorSpec,
    build_filing_features,
)


def _seed_prices(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "CREATE TABLE prices (date DATE, ticker VARCHAR, adj_close DOUBLE, volume BIGINT)"
    )
    conn.executemany(
        "INSERT INTO prices VALUES (?, ?, ?, ?)",
        [
            (date(2024, 1, 3), "MSFT", 200.0, 20),
            (date(2024, 1, 2), "AAPL", 100.0, 10),
            (date(2024, 1, 3), "AAPL", 110.0, 15),
            (date(2024, 1, 2), "MSFT", 190.0, 25),
        ],
    )


def test_factors_package_exports() -> None:
    expected = {"TD_PER_MONTH", "Factor", "FactorSpec", "build_filing_features"}
    assert expected.issubset(set(factors.__all__))
    for name in expected:
        assert hasattr(factors, name)
    assert TD_PER_MONTH == 21
    assert issubclass(FactorSpec, object)
    assert callable(build_filing_features)


def test_factor_sql_sorts_validates_duplicates_and_resets_frames(
    duck_conn: duckdb.DuckDBPyConnection,
) -> None:
    _seed_prices(duck_conn)

    factor = Factor(duck_conn).sql("SELECT date, ticker, adj_close FROM prices")
    assert factor.data is not None
    assert factor.data.index.names == ["date", "ticker"]
    assert factor.data.index.is_monotonic_increasing
    assert factor.data.index.tolist() == [
        (pd.Timestamp("2024-01-02"), "AAPL"),
        (pd.Timestamp("2024-01-02"), "MSFT"),
        (pd.Timestamp("2024-01-03"), "AAPL"),
        (pd.Timestamp("2024-01-03"), "MSFT"),
    ]

    factor.apply(lambda df: (df["adj_close"] * 2).rename("doubled"))
    assert len(factor.frames) == 1

    # 再次调用 sql() 应清空之前的 frames
    factor.sql("SELECT date, ticker, adj_close FROM prices WHERE ticker = 'AAPL'")
    assert factor.frames == []
    assert factor.data is not None
    assert len(factor.data) == 2

    # 主键重复时应报错
    duck_conn.execute("CREATE TABLE dup_prices (date DATE, ticker VARCHAR, adj_close DOUBLE)")
    duck_conn.executemany(
        "INSERT INTO dup_prices VALUES (?, ?, ?)",
        [
            (date(2024, 1, 2), "AAPL", 100.0),
            (date(2024, 1, 2), "AAPL", 101.0),
        ],
    )
    with pytest.raises(ValueError):
        Factor(duck_conn).sql("SELECT date, ticker, adj_close FROM dup_prices")


def test_factor_apply_supports_variants_subset_inf_and_validation(
    duck_conn: duckdb.DuckDBPyConnection,
    tmp_path: Path,
) -> None:
    _seed_prices(duck_conn)

    # 未先调用 sql() 直接 apply 报错
    with pytest.raises(RuntimeError, match="sql"):
        Factor(duck_conn).apply(lambda df: df["adj_close"].rename("x"))

    factor = Factor(duck_conn).sql("SELECT date, ticker, adj_close FROM prices")

    # 1. 返回单个带名 Series, 支持 **kwargs 和 inf -> NaN
    def single_factor(df: pd.DataFrame, *, scale: float) -> pd.Series:
        out = df["adj_close"] * scale
        out.iloc[0] = np.inf
        out.iloc[-1] = -np.inf
        return out.rename("scaled")

    # 2. 返回 Series 列表
    def list_factors(df: pd.DataFrame) -> list[pd.Series]:
        return [
            (df["adj_close"] + 1).rename("plus_one"),
            (df["adj_close"] - 1).rename("minus_one"),
        ]

    # 3. 返回原始索引子集的 DataFrame, 缺失主键在 save() 中应保留为 NULL
    def subset_frame(df: pd.DataFrame) -> pd.DataFrame:
        sub = df.iloc[[0, 2]]
        return pd.DataFrame({"only_aapl": sub["adj_close"] / 10}, index=sub.index)

    factor.apply(single_factor, scale=0.5).apply(list_factors).apply(subset_frame)

    pq_path = factor.save("mixed", parquet_dir=tmp_path)
    out = duck_conn.read_parquet(str(pq_path)).df()
    assert out.columns.tolist() == [
        "date",
        "ticker",
        "scaled",
        "plus_one",
        "minus_one",
        "only_aapl",
    ]
    assert len(out) == 4
    assert pd.isna(out.loc[0, "scaled"])
    assert pd.isna(out.loc[3, "scaled"])
    assert out.loc[1, "scaled"] == pytest.approx(95.0)
    assert out.loc[0, "only_aapl"] == pytest.approx(10.0)
    assert pd.isna(out.loc[1, "only_aapl"])
    assert out.loc[2, "only_aapl"] == pytest.approx(11.0)
    assert pd.isna(out.loc[3, "only_aapl"])

    # 错误分支校验
    with pytest.raises(ValueError, match="Series"):
        factor.apply(lambda df: df["adj_close"].rename(None))
    with pytest.raises(ValueError, match="Series"):
        factor.apply(lambda df: [])
    with pytest.raises(ValueError, match="Series"):
        factor.apply(lambda df: [123])

    bad_idx_names = pd.Series([1.0], index=pd.MultiIndex.from_tuples([(1, "A")], names=["d", "t"]), name="x")
    with pytest.raises(ValueError, match="date, ticker"):
        factor.apply(lambda df: bad_idx_names)

    dup_idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-02"), "AAPL"), (pd.Timestamp("2024-01-02"), "AAPL")],
        names=["date", "ticker"],
    )
    with pytest.raises(ValueError, match="date, ticker"):
        factor.apply(lambda df: pd.Series([1.0, 2.0], index=dup_idx, name="dup_idx"))

    extra_idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-09"), "NVDA")],
        names=["date", "ticker"],
    )
    with pytest.raises(ValueError, match="原始面板之外"):
        factor.apply(lambda df: pd.Series([1.0], index=extra_idx, name="extra"))

    # 列名无效, 与主键冲突, 大小写不敏感重名
    with pytest.raises(ValueError, match="因子名无效或重复"):
        factor.apply(lambda df: pd.Series(1.0, index=df.index, name="   "))
    with pytest.raises(ValueError, match="因子名无效或重复"):
        factor.apply(lambda df: pd.Series(1.0, index=df.index, name="DATE"))
    with pytest.raises(ValueError, match="因子名无效或重复"):
        factor.apply(lambda df: pd.Series(1.0, index=df.index, name="SCALED"))
    with pytest.raises(ValueError, match="因子名无效或重复"):
        factor.apply(
            lambda df: [
                pd.Series(1.0, index=df.index, name="dup_col"),
                pd.Series(2.0, index=df.index, name="DUP_COL"),
            ]
        )

    # 零列 DataFrame
    with pytest.raises(ValueError, match="没有因子列"):
        factor.apply(lambda df: pd.DataFrame(index=df.index))


def test_factor_save_readonly_db_overwrite_and_failure_protection(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "lab.duckdb"
    pq_dir = tmp_path / "parquet"

    with get_duckdb(db_path, read_only=False) as wconn:
        _seed_prices(wconn)

    with get_duckdb(db_path, read_only=True) as rconn:
        # 未 sql() 或未 apply() 时 save() 报错
        with pytest.raises(RuntimeError, match="sql"):
            Factor(rconn).save("empty", parquet_dir=pq_dir)
        with pytest.raises(RuntimeError, match="apply"):
            Factor(rconn).sql("SELECT date, ticker, adj_close FROM prices").save(
                "empty", parquet_dir=pq_dir
            )

        factor = (
            Factor(rconn)
            .sql("SELECT date, ticker, adj_close, volume FROM prices")
            .apply(lambda df: (df["adj_close"] * 2).rename("f1"))
        )

        # 自定义 query 含尾部分号, 在只读库上正常写出并排序
        out_path = factor.save(
            "alpha",
            query="SELECT * FROM factors WHERE ticker = 'AAPL';",
            parquet_dir=pq_dir,
        )
        assert out_path == pq_dir / "alpha.parquet"
        rel = rconn.read_parquet(str(out_path))
        assert rel.columns == ["date", "ticker", "f1"]
        rows = rel.fetchall()
        assert rows == [
            (pd.Timestamp("2024-01-02").to_pydatetime(), "AAPL", 200.0),
            (pd.Timestamp("2024-01-03").to_pydatetime(), "AAPL", 220.0),
        ]

        # 导出 SQL 报错时不得破坏已有 Parquet, 且临时视图已释放
        with pytest.raises(duckdb.Error):
            factor.save(
                "alpha",
                query="SELECT nonexistent_col FROM factors",
                parquet_dir=pq_dir,
            )
        assert rconn.read_parquet(str(out_path)).fetchall() == rows
        remaining = {row[0] for row in rconn.execute("SHOW TABLES").fetchall()}
        assert not any(name.startswith("_base_") for name in remaining)

        # 再次保存到同名类别时覆盖旧文件
        Factor(rconn).sql("SELECT date, ticker, adj_close FROM prices").apply(
            lambda df: (df["adj_close"] + 5).rename("f2")
        ).save("alpha", parquet_dir=pq_dir)
        rel2 = rconn.read_parquet(str(out_path))
        assert rel2.columns == ["date", "ticker", "f2"]
        assert len(rel2.fetchall()) == 4
