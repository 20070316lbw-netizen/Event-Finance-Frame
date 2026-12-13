"""将 FRED 的 SP500 日收盘指数写入 DuckDB"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from urllib.request import urlopen

import duckdb
import pandas as pd
from lxml import html

from event_finance_frame.config import DDL

__all__ = ["load_sp500_index"]

_FRED_TABLE = "https://fred.stlouisfed.org/data/SP500"


def _download_observations() -> pd.DataFrame:
    with urlopen(_FRED_TABLE, timeout=30) as response:
        page = html.fromstring(response.read())

    rows = [
        (row.findtext("th"), row.findtext("td"))
        for row in page.xpath('//table[@id="data-table-observations"]/tbody/tr')
    ]
    # 页面把超过首屏表格的观测值放在 extra-rows 中
    extra = page.xpath('normalize-space(//div[@id="extra-rows"])')
    rows.extend(row.strip().split("|") for row in extra.split("#")[1:])
    return pd.DataFrame(rows, columns=["DATE", "SP500"])


def load_sp500_index(
    conn: duckdb.DuckDBPyConnection,
    *,
    start: str = "2022-01-01",
    end: str | None = None,
    csv_path: str | Path | None = None,
) -> int:
    r"""按日期写入标普 500 价格指数的收盘点位, 同一日期可重复导入

    Args:
        conn: 可写的 DuckDB 连接
        start: 起始日期 (含), 默认 "2022-01-01", 格式 YYYY-MM-DD
        end: 结束日期 (含), 默认 None 表示数据源末尾, 格式 YYYY-MM-DD
        csv_path: 可选 FRED CSV 文件路径, 默认 None 表示联网下载
            CSV 使用普通行索引, 列为 observation_date 或 DATE, 以及 SP500

    Returns:
        int: 本次写入或更新的交易日数, 缺失日期或点位直接跳过
        sp500_index 表包含 date (交易日) 和 close (指数点位)

    Raises:
        ValueError: 日期无效或所选区间无有效收盘点位
        OSError: 下载失败或无法读取本地 CSV
        duckdb.Error: 写入失败

    Example:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory, duckdb.connect() as conn:
        ...     path = Path(directory) / "SP500.csv"
        ...     _ = path.write_text("observation_date,SP500\n2024-01-02,4742.83\n")
        ...     load_sp500_index(conn, csv_path=path)
        1
    """
    first_day = date.fromisoformat(start)
    last_day = date.fromisoformat(end) if end is not None else None
    if last_day is not None and last_day < first_day:
        raise ValueError("end 必须不早于 start")

    if csv_path is None:
        raw = _download_observations()
    else:
        raw = pd.read_csv(csv_path, na_values=".")

    index_rows = raw.rename(
        columns={"observation_date": "date", "DATE": "date", "SP500": "close"}
    ).loc[:, ["date", "close"]]
    index_rows["date"] = pd.to_datetime(index_rows["date"]).dt.date
    index_rows["close"] = pd.to_numeric(index_rows["close"], errors="coerce")
    selected = index_rows["date"].ge(first_day) & index_rows["close"].gt(0)
    if last_day is not None:
        selected &= index_rows["date"].le(last_day)
    index_rows = index_rows.loc[selected].drop_duplicates("date", keep="last")
    if index_rows.empty:
        raise ValueError("指定区间内没有 SP500 收盘点位")

    conn.execute((DDL / "sp500_index.sql").read_text(encoding="utf-8"))
    conn.execute(
        """
        INSERT INTO sp500_index (date, close)
        SELECT date, close FROM index_rows
        ON CONFLICT (date) DO UPDATE SET close = excluded.close
        """
    )
    return len(index_rows)
