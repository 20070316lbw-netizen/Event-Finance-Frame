"""SQLite 回测任务队列与运行状态持久化"""

from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from event_finance_frame.ai.artifacts import validate_artifact_dir
from event_finance_frame.ai.errors import AIPluginError, AIPluginErrorCode

__all__ = [
    "EnqueueOutcome",
    "RunRecord",
    "RunStore",
]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL UNIQUE,
    request_fingerprint TEXT NOT NULL,
    request_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    dataset_id TEXT NOT NULL,
    dataset_sha256 TEXT NOT NULL,
    preset_id TEXT NOT NULL,
    requested_start_date TEXT NOT NULL,
    requested_end_date TEXT NOT NULL,
    actual_start_date TEXT NOT NULL,
    actual_end_date TEXT NOT NULL,
    n_trading_days INTEGER NOT NULL,
    frozen_config_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    worker_pid INTEGER,
    child_pid INTEGER,
    artifact_dir TEXT,
    error_code TEXT,
    error_message TEXT,
    error_hint TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_status_created ON runs (status, created_at);
CREATE INDEX IF NOT EXISTS idx_runs_created_desc ON runs (created_at DESC);
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_process_tree(pid: int) -> None:
    if not _pid_alive(pid):
        return
    try:
        pgid = os.getpgid(pid)
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.05)
    try:
        pgid = os.getpgid(pid)
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    request_id: str
    request_fingerprint: str
    request_json: str
    status: str
    dataset_id: str
    dataset_sha256: str
    preset_id: str
    requested_start_date: str
    requested_end_date: str
    actual_start_date: str
    actual_end_date: str
    n_trading_days: int
    frozen_config_json: str
    created_at: str
    started_at: str | None
    finished_at: str | None
    worker_pid: int | None
    child_pid: int | None
    artifact_dir: str | None
    error_code: str | None
    error_message: str | None
    error_hint: str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> RunRecord:
        return cls(**dict(row))


@dataclass(frozen=True)
class EnqueueOutcome:
    record: RunRecord
    deduplicated: bool


class RunStore:
    """基于 SQLite (WAL + 短事务) 的本地回测任务存储"""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @contextmanager
    def _connect(self, *, immediate: bool = False):
        con = sqlite3.connect(
            str(self._db_path),
            timeout=10.0,
            isolation_level=None,
        )
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA busy_timeout = 5000")
            con.execute("PRAGMA journal_mode = WAL")
            con.execute("PRAGMA synchronous = NORMAL")
            if immediate:
                con.execute("BEGIN IMMEDIATE")
            yield con
            if immediate:
                con.execute("COMMIT")
        except Exception:
            if immediate and con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def _init_schema(self) -> None:
        with self._connect(immediate=True) as con:
            for stmt in _SCHEMA_SQL.strip().split(";"):
                sql = stmt.strip()
                if sql:
                    con.execute(sql)

    def enqueue_run(
        self,
        *,
        request_id: str,
        request_fingerprint: str,
        request_payload: dict[str, Any],
        dataset_id: str,
        dataset_sha256: str,
        preset_id: str,
        requested_start_date: str,
        requested_end_date: str,
        actual_start_date: str,
        actual_end_date: str,
        n_trading_days: int,
        frozen_payload: dict[str, Any],
        max_queued_runs: int,
    ) -> EnqueueOutcome:
        request_json = json.dumps(request_payload, ensure_ascii=False, sort_keys=True)
        frozen_json = json.dumps(frozen_payload, ensure_ascii=False, sort_keys=True)
        now_iso = _utc_now_iso()
        new_run_id = f"run-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"

        with self._connect(immediate=True) as con:
            existing = con.execute(
                "SELECT * FROM runs WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if existing is not None:
                rec = RunRecord.from_row(existing)
                if rec.request_fingerprint != request_fingerprint:
                    raise AIPluginError(
                        AIPluginErrorCode.REQUEST_ID_CONFLICT,
                        f"request_id={request_id!r} 已绑定不同的回测参数",
                        hint="主动复跑或提交不同参数时, 请使用新的 request_id。",
                        details={"existing_run_id": rec.run_id, "existing_status": rec.status},
                        capability="RunStore.enqueue_run",
                    )
                return EnqueueOutcome(record=rec, deduplicated=True)

            queued_cnt = con.execute(
                "SELECT count(*) FROM runs WHERE status IN ('queued', 'running')"
            ).fetchone()[0]
            if int(queued_cnt) >= max_queued_runs:
                raise AIPluginError(
                    AIPluginErrorCode.QUEUE_FULL,
                    f"本地回测队列已满 (当前排队/运行 {queued_cnt}, 上限 {max_queued_runs})",
                    hint="请等待现有回测完成后再提交新任务。",
                    capability="RunStore.enqueue_run",
                )

            con.execute(
                """
                INSERT INTO runs (
                    run_id, request_id, request_fingerprint, request_json, status,
                    dataset_id, dataset_sha256, preset_id,
                    requested_start_date, requested_end_date,
                    actual_start_date, actual_end_date, n_trading_days,
                    frozen_config_json, created_at
                ) VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_run_id,
                    request_id,
                    request_fingerprint,
                    request_json,
                    dataset_id,
                    dataset_sha256,
                    preset_id,
                    requested_start_date,
                    requested_end_date,
                    actual_start_date,
                    actual_end_date,
                    int(n_trading_days),
                    frozen_json,
                    now_iso,
                ),
            )
            created = con.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (new_run_id,),
            ).fetchone()
            assert created is not None
            return EnqueueOutcome(record=RunRecord.from_row(created), deduplicated=False)

    def claim_next_run(self, worker_pid: int) -> RunRecord | None:
        """短事务领取下一个 queued 任务 (保证全局严格串行)"""
        now_iso = _utc_now_iso()
        with self._connect(immediate=True) as con:
            active = con.execute(
                "SELECT 1 FROM runs WHERE status = 'running' LIMIT 1"
            ).fetchone()
            if active is not None:
                return None

            candidate = con.execute(
                """
                SELECT run_id FROM runs
                WHERE status = 'queued'
                ORDER BY created_at ASC, rowid ASC
                LIMIT 1
                """
            ).fetchone()
            if candidate is None:
                return None

            run_id = str(candidate["run_id"])
            con.execute(
                """
                UPDATE runs
                SET status = 'running',
                    started_at = ?,
                    worker_pid = ?,
                    child_pid = NULL
                WHERE run_id = ? AND status = 'queued'
                """,
                (now_iso, int(worker_pid), run_id),
            )
            claimed = con.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return RunRecord.from_row(claimed) if claimed is not None else None

    def set_child_pid(self, run_id: str, child_pid: int | None) -> None:
        with self._connect(immediate=True) as con:
            con.execute(
                "UPDATE runs SET child_pid = ? WHERE run_id = ?",
                (int(child_pid) if child_pid is not None else None, run_id),
            )

    def mark_succeeded(self, run_id: str, artifact_dir: str | Path) -> RunRecord:
        now_iso = _utc_now_iso()
        with self._connect(immediate=True) as con:
            con.execute(
                """
                UPDATE runs
                SET status = 'succeeded',
                    finished_at = ?,
                    child_pid = NULL,
                    artifact_dir = ?,
                    error_code = NULL,
                    error_message = NULL,
                    error_hint = NULL
                WHERE run_id = ?
                """,
                (now_iso, str(artifact_dir), run_id),
            )
            row = con.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            assert row is not None
            return RunRecord.from_row(row)

    def mark_failed(
        self,
        run_id: str,
        *,
        error_code: str,
        error_message: str,
        error_hint: str | None = None,
    ) -> RunRecord:
        now_iso = _utc_now_iso()
        with self._connect(immediate=True) as con:
            con.execute(
                """
                UPDATE runs
                SET status = 'failed',
                    finished_at = ?,
                    child_pid = NULL,
                    error_code = ?,
                    error_message = ?,
                    error_hint = ?
                WHERE run_id = ?
                """,
                (now_iso, error_code, error_message, error_hint, run_id),
            )
            row = con.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            assert row is not None
            return RunRecord.from_row(row)

    def get_run(self, run_id: str) -> RunRecord:
        with self._connect(immediate=False) as con:
            row = con.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise AIPluginError(
                AIPluginErrorCode.RUN_NOT_FOUND,
                f"未找到运行记录: {run_id!r}",
                hint="请检查 run_id 是否正确, 或调用 eff_list_runs 查看最近运行。",
                capability="RunStore.get_run",
            )
        return RunRecord.from_row(row)

    def list_runs(
        self,
        *,
        limit: int = 20,
        status: str | None = None,
        preset_id: str | None = None,
        dataset_id: str | None = None,
    ) -> list[RunRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if preset_id is not None:
            clauses.append("preset_id = ?")
            params.append(preset_id)
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM runs {where_sql} ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(int(limit))
        with self._connect(immediate=False) as con:
            rows = con.execute(sql, params).fetchall()
        return [RunRecord.from_row(r) for r in rows]

    def count_queued(self) -> int:
        with self._connect(immediate=False) as con:
            row = con.execute("SELECT count(*) FROM runs WHERE status = 'queued'").fetchone()
            return int(row[0]) if row is not None else 0

    def recover_on_worker_startup(self, runs_dir: str | Path) -> dict[str, int]:
        """Worker 启动时清理残留子进程、按产物发布状态恢复中断的 running 记录并保留 queued"""
        runs_root = Path(runs_dir)
        runs_root.mkdir(parents=True, exist_ok=True)

        with self._connect(immediate=False) as con:
            interrupted_rows = con.execute(
                "SELECT * FROM runs WHERE status = 'running'"
            ).fetchall()
        interrupted = [RunRecord.from_row(r) for r in interrupted_rows]

        for rec in interrupted:
            if rec.child_pid is not None and rec.child_pid != os.getpid():
                _terminate_process_tree(rec.child_pid)

        # 清理未发布的临时目录
        for entry in runs_root.iterdir():
            if entry.is_dir() and entry.name.startswith(".tmp-"):
                shutil.rmtree(entry, ignore_errors=True)

        recovered_succeeded = 0
        marked_interrupted = 0
        now_iso = _utc_now_iso()

        if interrupted:
            with self._connect(immediate=True) as con:
                for rec in interrupted:
                    final_dir = runs_root / rec.run_id
                    if validate_artifact_dir(final_dir):
                        con.execute(
                            """
                            UPDATE runs
                            SET status = 'succeeded',
                                finished_at = COALESCE(finished_at, ?),
                                child_pid = NULL,
                                artifact_dir = ?,
                                error_code = NULL,
                                error_message = NULL,
                                error_hint = NULL
                            WHERE run_id = ? AND status = 'running'
                            """,
                            (now_iso, str(final_dir), rec.run_id),
                        )
                        recovered_succeeded += 1
                    else:
                        con.execute(
                            """
                            UPDATE runs
                            SET status = 'failed',
                                finished_at = ?,
                                child_pid = NULL,
                                error_code = ?,
                                error_message = ?,
                                error_hint = ?
                            WHERE run_id = ? AND status = 'running'
                            """,
                            (
                                now_iso,
                                str(AIPluginErrorCode.RUN_INTERRUPTED),
                                "工作进程异常退出, 本次运行在产物发布完成前中断",
                                "请使用新的 request_id 重新提交本次回测。",
                                rec.run_id,
                            ),
                        )
                        marked_interrupted += 1

        return {
            "recovered_succeeded": recovered_succeeded,
            "marked_interrupted": marked_interrupted,
        }
