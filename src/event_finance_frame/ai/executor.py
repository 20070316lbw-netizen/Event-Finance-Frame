"""独立回测执行子进程入口: 读取冻结 spec 并产出回测文件"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from event_finance_frame.ai.artifacts import sanitize_json, write_run_artifacts
from event_finance_frame.ai.config import (
    DatasetSnapshot,
    SnapshotRegistry,
    build_backtest_run_config,
)
from event_finance_frame.ai.errors import AIPluginError, AIPluginErrorCode
from event_finance_frame.db.operation import get_duckdb
from event_finance_frame.runner import run_backtest_from_config

__all__ = [
    "execute_frozen_run",
    "main",
]


def _configure_logging() -> None:
    logger.remove()
    logger.add(sys.stderr, level="WARNING")


def execute_frozen_run(spec: dict[str, Any]) -> None:
    """按冻结参数执行回测并写入临时产物目录"""
    snapshot = DatasetSnapshot.from_dict(spec["dataset_snapshot"])
    cfg = build_backtest_run_config(
        db_path=snapshot.db_path,
        start_date=spec["actual_start_date"],
        end_date=spec["actual_end_date"],
        effective_config=spec["effective_config"],
        factor_bundle_data=spec.get("factor_bundle"),
    )
    with get_duckdb(path=Path(snapshot.db_path), read_only=True) as connection:
        SnapshotRegistry.verify_snapshot(snapshot)
        result, metrics = run_backtest_from_config(cfg, connection=connection, write_log=False)

    write_run_artifacts(
        spec["tmp_dir"],
        run_id=spec["run_id"],
        request_id=spec["request_id"],
        preset_id=spec["preset_id"],
        requested_start_date=spec["requested_start_date"],
        requested_end_date=spec["requested_end_date"],
        actual_start_date=spec["actual_start_date"],
        actual_end_date=spec["actual_end_date"],
        n_trading_days=int(spec["n_trading_days"]),
        effective_config=spec["effective_config"],
        factor_bundle=spec.get("factor_bundle"),
        factor_bundle_sha256=spec.get("factor_bundle_sha256"),
        dataset_snapshot=spec["dataset_snapshot"],
        engine_info=spec["engine_info"],
        result=result,
        metrics=metrics,
    )


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    parser = argparse.ArgumentParser(description="执行单次冻结参数的回测子进程")
    parser.add_argument("--spec-file", type=Path, required=True, help="冻结参数 JSON 文件路径")
    args = parser.parse_args(argv)

    spec_path: Path = args.spec_file
    tmp_dir = spec_path.parent
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        tmp_dir = Path(spec["tmp_dir"])
        execute_frozen_run(spec)
        return 0
    except AIPluginError as exc:
        err_payload = exc.to_dict()
        (tmp_dir / "error.json").write_text(
            json.dumps(sanitize_json(err_payload), ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        err_payload = {
            "code": str(AIPluginErrorCode.RUN_FAILED),
            "message": f"{type(exc).__name__}: {exc}",
            "hint": "请检查数据快照完整性与回测参数配置。",
        }
        try:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            (tmp_dir / "error.json").write_text(
                json.dumps(sanitize_json(err_payload), ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass
        print(f"[RUN_FAILED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
