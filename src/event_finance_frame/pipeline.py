"""统一数据更新流水线入口, 串联各数据源入库接口"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb

from event_finance_frame.config import COMPANY_FACTS_ZIP, DUCKDB_PATH, MINUTE_BARS_DB
from event_finance_frame.db.operation import get_duckdb
from event_finance_frame.sources import (
    DEFAULT_MIN_FILED,
    download_sp500_sources,
    load_daily_prices,
    load_filing_calendar,
    load_minute_bars,
    load_sp500_index,
    load_universe_snapshot,
)

__all__ = ["run_pipeline"]

_MARKET_TIMEZONE = ZoneInfo("America/New_York")


def _latest_universe_tickers(conn: duckdb.DuckDBPyConnection) -> list[str]:
    has_universe = conn.execute(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_catalog = current_database()
          AND table_schema = 'main'
          AND table_name = 'universe'
        """
    ).fetchone()
    if not has_universe:
        return []
    rows = conn.execute(
        """
        SELECT ticker
        FROM universe
        WHERE snapshot_date = (SELECT max(snapshot_date) FROM universe)
        ORDER BY ticker
        """
    ).fetchall()
    return [str(row[0]) for row in rows]


def run_pipeline(
    *,
    db_path: str | Path = DUCKDB_PATH,
    minute_db_path: str | Path = MINUTE_BARS_DB,
    facts_zip: str | Path | None = COMPANY_FACTS_ZIP,
    refresh_sp500_cache: bool = False,
    update_universe: bool = True,
    update_prices: bool = True,
    update_sp500_index: bool = True,
    update_filing_calendar: bool = True,
    update_minute_bars: bool = True,
    daily_start: date | str = date(2010, 1, 1),
    sp500_start: str = "2022-01-01",
    sp500_csv: str | Path | None = None,
    min_filed: date | None = DEFAULT_MIN_FILED,
    minute_api_key: str | None = None,
    progress: bool = False,
) -> dict[str, object]:
    r"""按顺序执行各数据源抓取与 DuckDB 入库更新

    Args:
        db_path: 日频研究库路径, 默认 config.DUCKDB_PATH
        minute_db_path: 分钟行情库路径, 默认 config.MINUTE_BARS_DB
        facts_zip: SEC companyfacts.zip 本地路径, 为 None 时跳过财报日历入库
        refresh_sp500_cache: 是否先联网刷新 data/sp500 历史缓存, 默认 False
        update_universe: 是否抓取最新标普 500 成分快照写入 universe, 默认 True
        update_prices: 是否增量抓取 Yahoo 日频行情写入 prices 并刷新日历, 默认 True
        update_sp500_index: 是否抓取 FRED 标普 500 指数写入 sp500_index, 默认 True
        update_filing_calendar: 是否从 facts_zip 更新 filing_calendar, 默认 True
        update_minute_bars: 是否检查并增量更新分钟行情库, 默认 True
        daily_start: 日频行情首次回填起点(含), 默认 2010-01-01
        sp500_start: 标普 500 指数起始日期, 默认 2022-01-01
        sp500_csv: 可选本地 FRED 指数 CSV 路径, 默认 None 表示联网下载
        min_filed: 财报日历最小披露日期(含), 默认 2021-01-01
        minute_api_key: HF 分钟行情密钥, 默认读取环境变量
        progress: 是否显示 Yahoo 日频下载进度条, 默认 False

    Returns:
        dict[str, object]: 各启用阶段的执行统计字典

    Raises:
        FileNotFoundError: 启用 update_filing_calendar 时缺少 facts_zip
        OSError: 网络请求失败或超时
        ValueError: 日期参数或数据源格式无效
        duckdb.Error: 数据库读写失败

    Example:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     base = Path(directory)
        ...     csv_path = base / "SP500.csv"
        ...     _ = csv_path.write_text("observation_date,SP500\n2024-01-02,4742.83\n")
        ...     res = run_pipeline(
        ...         db_path=base / "lab.duckdb",
        ...         update_universe=False,
        ...         update_prices=False,
        ...         update_filing_calendar=False,
        ...         update_minute_bars=False,
        ...         sp500_csv=csv_path,
        ...     )
        ...     res["sp500_index"]
        1
    """
    today = datetime.now(_MARKET_TIMEZONE).date()
    results: dict[str, object] = {}

    if refresh_sp500_cache:
        download_sp500_sources()
        results["sp500_cache"] = True

    tickers: list[str] | None = None
    need_lab_write = (
        update_universe
        or update_prices
        or update_sp500_index
        or update_filing_calendar
    )

    if need_lab_write:
        with get_duckdb(db_path, read_only=False) as lab_conn:
            if update_universe:
                snapshot = load_universe_snapshot(lab_conn, snapshot_date=today)
                results["snapshot_date"] = today.isoformat()
                results["universe"] = len(snapshot)
                tickers = snapshot["ticker"].tolist()

            if update_prices:
                if tickers is None:
                    tickers = _latest_universe_tickers(lab_conn)
                inserted = load_daily_prices(
                    lab_conn,
                    tickers,
                    start=daily_start,
                    end=today,
                    progress=progress,
                )
                results["daily_rows"] = inserted

            if update_sp500_index:
                results["sp500_index"] = load_sp500_index(
                    lab_conn,
                    start=sp500_start,
                    csv_path=sp500_csv,
                )

            if update_filing_calendar and facts_zip is not None:
                results["filing_calendar"] = load_filing_calendar(
                    lab_conn,
                    zip_path=facts_zip,
                    min_filed=min_filed,
                )

            if tickers is None and update_minute_bars:
                tickers = _latest_universe_tickers(lab_conn)

            if str(db_path) != ":memory:":
                lab_conn.execute("CHECKPOINT")
    elif update_minute_bars and str(db_path) != ":memory:" and Path(db_path).exists():
        with get_duckdb(db_path, read_only=True) as lab_conn:
            tickers = _latest_universe_tickers(lab_conn)

    if update_minute_bars:
        with get_duckdb(minute_db_path, read_only=False) as minute_conn:
            minute_result = load_minute_bars(
                minute_conn,
                tickers or None,
                through=today,
                api_key=minute_api_key,
                only_changed=True,
            )
            if str(minute_db_path) != ":memory:":
                minute_conn.execute("CHECKPOINT")
        results["minute"] = minute_result

    return results


if __name__ == "__main__":
    print(run_pipeline())
