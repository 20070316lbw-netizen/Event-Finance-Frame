from pathlib import Path

import duckdb
import pandas as pd


def save_table(
    con: duckdb.DuckDBPyConnection,
    name: str,
    df: pd.DataFrame,
    *,
    csv_dir: Path,
    save_csv: bool = True,
) -> None:
    """将结果 DataFrame 同时写入 DuckDB 表与 CSV 文件

    Args:
        con: 可写 DuckDB 连接
        name: 表名及 CSV 文件主干名
        df: 待保存的数据框
        csv_dir: CSV 输出目录
        save_csv: 是否同步导出 CSV, 默认 True

    Returns:
        None

    Raises:
        duckdb.Error: DuckDB 写入失败

    Example:
        >>> import duckdb
        >>> with duckdb.connect(":memory:") as c:
        ...     save_table(c, "tmp_tbl", pd.DataFrame({"x": [1]}), csv_dir=Path("."), save_csv=False)
    """
    con.register("_tmp_save_df", df)
    try:
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_save_df")
    finally:
        con.unregister("_tmp_save_df")
    if save_csv:
        csv_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_dir / f"{name}.csv", index=False)
