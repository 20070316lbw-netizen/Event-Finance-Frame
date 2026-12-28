from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
SCRIPTS = ROOT / "scripts"
CHECKPOINTS = ROOT / "checkpoints"
LOGS = ROOT / "logs"
SRC = ROOT / "src" / "event_finance_frame"
DB = ROOT / "src" / "event_finance_frame" / "db"
DDL = DB / "ddl"
INSERT = DB / "insert"
MACRO = DB / "macro"
VIEW = DB / "view"
SOURCES = SRC / "sources"
DATA = ROOT / "data"
DUCKDB_PATH = DATA / "lab.duckdb"
PARQUET_DIR = DATA / "parquet"
MINUTE_BARS_DB = DATA / "minute_bars.duckdb"
STOCKS_CSV_DIR = (
    DATA / "stocks_csv"
)  # Dolt 导出的原始 CSV 目录 (ohlcv/dividend/split/symbol)
SP500_DIR = DATA / "sp500"  # 标普500 历史成分与 CIK 映射的本地缓存
COMPANY_FACTS_ZIP = DATA / "companyfacts.zip"  # SEC Company Facts 归档
REUSED_TICKERS = DATA / "reused_tickers.csv"  # 代码复用 (诈尸) 切段名单

LOGGER_DIR = SRC / "logger"


def load_yaml(path: str | Path) -> dict:
    """读取 YAML 映射, 空文件返回空字典, 顶层非映射时抛出 TypeError"""
    import yaml

    with Path(path).open(encoding="utf-8") as file:
        values = yaml.safe_load(file)
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise TypeError("YAML 顶层需要键值映射")
    return values
