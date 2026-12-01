"""本地串行回测工作进程: 领取队列任务、隔离执行子进程、原子发布产物"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any, Self

from loguru import logger

from event_finance_frame.ai.artifacts import validate_artifact_dir
from event_finance_frame.ai.config import RuntimeLimits, resolve_state_dir
from event_finance_frame.ai.errors import AIPluginErrorCode
from event_finance_frame.ai.store import RunRecord, RunStore

__all__ = [
    "RunWorker",
    "ensure_worker_running",
    "is_worker_running",
    "main",
]


def _configure_logging() -> None:
    logger.remove()
    logger.add(sys.stderr, level="WARNING")


def _terminate_process_group(proc: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=3.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def is_worker_running(state_dir: str | Path | None = None) -> bool:
    """非阻塞检查是否已有工作进程持有 worker.lock"""
    root = resolve_state_dir(state_dir)
    lock_path = root / "worker.lock"
    if not lock_path.exists():
        return False
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def ensure_worker_running(
    state_dir: str | Path | None = None,
    *,
    limits: RuntimeLimits | None = None,
) -> bool:
    """如工作进程未运行, 拉起脱离式后台 worker (返回是否新启动)"""
    root = resolve_state_dir(state_dir)
    root.mkdir(parents=True, exist_ok=True)
    if is_worker_running(root):
        return False

    cfg = limits or RuntimeLimits()
    log_path = root / "worker.log"
    cmd = [
        sys.executable,
        "-m",
        "event_finance_frame.ai.worker",
        "--state-dir",
        str(root),
        "--idle-timeout",
        str(cfg.worker_idle_timeout_seconds),
        "--run-timeout",
        str(cfg.run_timeout_seconds),
    ]
    with log_path.open("a", encoding="utf-8") as log_f:
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=log_f,
            start_new_session=True,
            close_fds=True,
        )
    return True


class RunWorker:
    """单机串行回测工作进程"""

    def __init__(
        self,
        state_dir: str | Path | None = None,
        *,
        limits: RuntimeLimits | None = None,
        executor_cmd: Sequence[str] | None = None,
        idle_timeout_seconds: float | None = None,
    ) -> None:
        self._state_dir = resolve_state_dir(state_dir)
        self._runs_dir = self._state_dir / "runs"
        self._limits = limits or RuntimeLimits()
        self._executor_cmd = (
            list(executor_cmd)
            if executor_cmd is not None
            else [sys.executable, "-m", "event_finance_frame.ai.executor"]
        )
        self._idle_timeout_seconds = idle_timeout_seconds
        self._store = RunStore(self._state_dir / "runs.sqlite3")
        self._lock_file: IO[str] | None = None
        self._started = False
        self._stop_requested = False

    @property
    def state_dir(self) -> Path:
        return self._state_dir

    @property
    def store(self) -> RunStore:
        return self._store

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def start(self) -> dict[str, int]:
        """获取 worker 互斥锁并恢复上次中断任务"""
        if self._started:
            return {"recovered_succeeded": 0, "marked_interrupted": 0}
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self._state_dir / "worker.lock"
        fp = lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fp.close()
            raise RuntimeError(f"已有另一个 eff-worker 正在运行 ({lock_path})") from exc

        fp.seek(0)
        fp.truncate()
        fp.write(f"{os.getpid()}\n")
        fp.flush()
        self._lock_file = fp
        self._started = True
        return self._store.recover_on_worker_startup(self._runs_dir)

    def close(self) -> None:
        if self._lock_file is not None:
            try:
                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self._lock_file.close()
            except OSError:
                pass
            self._lock_file = None
        self._started = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def _run_claimed(self, rec: RunRecord) -> None:
        tmp_dir = self._runs_dir / f".tmp-{rec.run_id}-{uuid.uuid4().hex[:6]}"
        final_dir = self._runs_dir / rec.run_id
        tmp_dir.mkdir(parents=True, exist_ok=True)

        frozen = json.loads(rec.frozen_config_json)
        spec_payload = {
            "run_id": rec.run_id,
            "request_id": rec.request_id,
            "preset_id": rec.preset_id,
            "requested_start_date": rec.requested_start_date,
            "requested_end_date": rec.requested_end_date,
            "actual_start_date": rec.actual_start_date,
            "actual_end_date": rec.actual_end_date,
            "n_trading_days": rec.n_trading_days,
            "dataset_snapshot": frozen["dataset_snapshot"],
            "effective_config": frozen["effective_config"],
            "factor_bundle": frozen.get("factor_bundle"),
            "factor_bundle_sha256": frozen.get("factor_bundle_sha256"),
            "engine_info": frozen["engine_info"],
            "tmp_dir": str(tmp_dir),
        }
        spec_path = tmp_dir / "spec.json"
        spec_path.write_text(
            json.dumps(spec_payload, ensure_ascii=False),
            encoding="utf-8",
        )

        cmd = [*self._executor_cmd, "--spec-file", str(spec_path)]
        log_path = self._state_dir / "worker.log"
        proc: subprocess.Popen[Any] | None = None
        try:
            with log_path.open("a", encoding="utf-8") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=log_f,
                    start_new_session=True,
                )
            self._store.set_child_pid(rec.run_id, proc.pid)

            deadline = time.monotonic() + self._limits.run_timeout_seconds
            while True:
                ret = proc.poll()
                if ret is not None:
                    break
                if time.monotonic() >= deadline:
                    _terminate_process_group(proc)
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    self._store.mark_failed(
                        rec.run_id,
                        error_code=str(AIPluginErrorCode.RUN_TIMEOUT),
                        error_message=(
                            f"回测执行超过单次运行时长上限 {self._limits.run_timeout_seconds} 秒"
                        ),
                        error_hint="请缩短回测日期区间或降低调仓频率后重试。",
                    )
                    return
                time.sleep(0.05)

            if ret == 0:
                spec_path.unlink(missing_ok=True)
                (tmp_dir / "error.json").unlink(missing_ok=True)
                if not validate_artifact_dir(tmp_dir):
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    self._store.mark_failed(
                        rec.run_id,
                        error_code=str(AIPluginErrorCode.RUN_FAILED),
                        error_message="执行子进程返回成功但未产出完整的回测文件",
                        error_hint="请检查 worker.log 获取详细诊断信息。",
                    )
                    return
                if final_dir.exists():
                    shutil.rmtree(final_dir, ignore_errors=True)
                os.replace(tmp_dir, final_dir)
                self._store.mark_succeeded(rec.run_id, final_dir)
                return

            err_code = str(AIPluginErrorCode.RUN_FAILED)
            err_msg = f"回测子进程异常退出 (exit_code={ret})"
            err_hint = "请检查数据快照与参数配置, 或查看 .eff_ai/worker.log。"
            err_file = tmp_dir / "error.json"
            if err_file.is_file():
                try:
                    err_data = json.loads(err_file.read_text(encoding="utf-8"))
                    if isinstance(err_data, dict):
                        err_code = str(err_data.get("code") or err_code)
                        err_msg = str(err_data.get("message") or err_msg)
                        err_hint = err_data.get("hint") or err_hint
                except (OSError, json.JSONDecodeError):
                    pass
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._store.mark_failed(
                rec.run_id,
                error_code=err_code,
                error_message=err_msg,
                error_hint=err_hint,
            )
        except Exception as exc:  # noqa: BLE001
            if proc is not None and proc.poll() is None:
                _terminate_process_group(proc)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._store.mark_failed(
                rec.run_id,
                error_code=str(AIPluginErrorCode.RUN_FAILED),
                error_message=f"工作进程调度失败: {type(exc).__name__}: {exc}",
                error_hint="请检查工作进程日志并重新提交。",
            )

    def process_one(self) -> bool:
        """领取并执行一个 queued 任务; 无任务时返回 False"""
        if not self._started:
            self.start()
        rec = self._store.claim_next_run(os.getpid())
        if rec is None:
            return False
        self._run_claimed(rec)
        return True

    def run_forever(self, *, poll_interval: float = 0.2) -> None:
        """持续轮询执行队列, 支持空闲自动退出"""
        self.start()
        idle_since: float | None = None
        try:
            while not self._stop_requested:
                did_work = self.process_one()
                if did_work:
                    idle_since = None
                    continue
                if self._idle_timeout_seconds is not None:
                    now = time.monotonic()
                    if idle_since is None:
                        idle_since = now
                    elif now - idle_since >= self._idle_timeout_seconds:
                        # 退出前再做一次检查, 防止临界提交遗漏
                        if self._store.count_queued() == 0:
                            break
                        idle_since = None
                time.sleep(poll_interval)
        finally:
            self.close()


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    parser = argparse.ArgumentParser(description="Event-Finance-Frame 本地串行回测工作进程")
    parser.add_argument("--state-dir", type=Path, default=None, help="AI 插件状态目录 (默认 .eff_ai)")
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        help="无任务空闲退出秒数 (不传则常驻运行)",
    )
    parser.add_argument(
        "--run-timeout",
        type=float,
        default=RuntimeLimits().run_timeout_seconds,
        help="单次运行超时秒数",
    )
    parser.add_argument("--once", action="store_true", help="处理完当前排队任务后立即退出")
    args = parser.parse_args(argv)

    limits = RuntimeLimits(run_timeout_seconds=float(args.run_timeout))
    worker = RunWorker(
        state_dir=args.state_dir,
        limits=limits,
        idle_timeout_seconds=args.idle_timeout,
    )

    def _handle_signal(signum: int, frame: Any) -> None:
        worker.request_stop()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        worker.start()
    except RuntimeError:
        return 0

    try:
        if args.once:
            while worker.process_one():
                pass
        else:
            worker.run_forever()
    finally:
        worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
