from event_finance_frame.config import LOGGER_DIR, TEST_DB
from event_finance_frame.db import get_pgsql
from event_finance_frame.db.tools import explain
from event_finance_frame.logger.tools.normal_setting import file_logger

QUERY = """
SELECT end_date, val, filed
FROM fundamental_instant
WHERE cik = '0000001000'
  AND tag = 'Assets'
  AND filed <= '2020-06-30'
ORDER BY filed DESC
LIMIT 1
"""

with (
    file_logger(LOGGER_DIR / "index_test.log"),
    get_pgsql(TEST_DB, read_only=False) as conn,
):
    explain(conn, QUERY, label="A0: 强制全表扫描")
    explain(conn, QUERY, label="B: 加上 pit 索引")
