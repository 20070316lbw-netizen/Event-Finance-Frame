"""AI 插件 (运行模块、SQLite 队列、后台 Worker、产物分页与 MCP stdio) 完整测试"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import duckdb
import pandas as pd
import pytest
import yaml

from event_finance_frame.ai import (
    AIPluginError,
    AIPluginErrorCode,
    BacktestService,
    RuntimeLimits,
    RunWorker,
)
from event_finance_frame.ai import worker as worker_module
from event_finance_frame.ai.artifacts import REQUIRED_ARTIFACTS, validate_artifact_dir
from event_finance_frame.calendar import load_calendar
from event_finance_frame.config import CONFIG, DDL
from event_finance_frame.db.operation import read_sql
from event_finance_frame.runner import load_backtest_config, run_backtest_from_config


def _create_test_duckdb(db_path: Path, *, periods: int = 325) -> tuple[str, str]:
    """创建包含 5 只标普模拟标的、支持 mom_12_1 预热的小型 DuckDB 测试库"""
    dates = pd.bdate_range("2023-01-02", periods=periods)
    con = duckdb.connect(str(db_path))
    try:
        con.execute(read_sql(DDL / "prices.sql"))
        con.execute(read_sql(DDL / "universe.sql"))

        rows: list[tuple[str, str, float, float, float, float, float, int]] = []
        for idx, ts in enumerate(dates):
            d = ts.date().isoformat()
            # 构造不同动量特征的 5 条价格曲线 (后期发生反转以便 mom_12_1 与 mom_blend 产生区分)
            p_aaa = 100.0 * (1.0018 ** idx)
            p_bbb = 100.0 * (1.0012 ** idx) if idx < 260 else 100.0 * (1.0012 ** 260) * (1.004 ** (idx - 260))
            p_ccc = 100.0 * (1.0022 ** min(idx, 240)) * (0.996 ** max(0, idx - 240))
            p_ddd = 80.0 * (0.9995 ** idx)
            p_eee = 60.0 + 0.05 * idx + (2.0 if idx % 7 == 0 else -1.0)
            for ticker, px in (
                ("AAA", p_aaa),
                ("BBB", p_bbb),
                ("CCC", p_ccc),
                ("DDD", p_ddd),
                ("EEE", p_eee),
            ):
                rows.append((d, ticker, px, px * 1.01, px * 0.99, px, px, 10_000))

        con.executemany(
            "INSERT INTO prices (date, ticker, open, high, low, close, adj_close, volume) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        load_calendar(con)

        univ_date = dates[0].date().isoformat()
        con.executemany(
            "INSERT INTO universe VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (univ_date, "AAA", "0000000001", "Alpha Corp", "NASDAQ", None, "Technology"),
                (univ_date, "BBB", "0000000002", "Beta Inc", "NYSE", None, "Financials"),
                (univ_date, "CCC", "0000000003", "Gamma Co", "NYSE", None, "Industrials"),
                (univ_date, "DDD", "0000000004", "Delta Ltd", "NASDAQ", None, "Energy"),
                (univ_date, "EEE", "0000000005", "Epsilon LLC", "NYSE", None, "Health Care"),
            ],
        )
    finally:
        con.close()

    return dates[0].date().isoformat(), dates[-1].date().isoformat()


@pytest.fixture()
def ai_env(tmp_path: Path):
    db_path = tmp_path / "mini_lab.duckdb"
    cov_start, cov_end = _create_test_duckdb(db_path)
    state_dir = tmp_path / "ai_state"
    service = BacktestService(state_dir=state_dir, auto_start_worker=False)
    snap = service.registry.register_snapshot("mini-sp500", db_path, description="Test snapshot")
    return {
        "db_path": db_path,
        "state_dir": state_dir,
        "service": service,
        "snapshot": snap,
        "cov_start": cov_start,
        "cov_end": cov_end,
    }


def test_parity_with_existing_runner_all_presets(ai_env):
    service: BacktestService = ai_env["service"]
    state_dir: Path = ai_env["state_dir"]
    db_path: Path = ai_env["db_path"]

    # 2024-01-06 为周六, 2024-03-24 为周日, 顺带验证非交易日起止日对齐
    req_start = "2024-01-06"
    req_end = "2024-03-24"

    base_cfg = load_backtest_config(CONFIG / "mom_equal_weight.yaml")

    for idx, (preset_id, overrides) in enumerate(
        [
            ("mom_12_1", {"top_k": 2, "rebalance_freq": "monthly", "initial_cash": 50_000}),
            ("mom_blend", {"top_k": 2, "rebalance_freq": "monthly", "commission_rate": 0.001}),
            ("equal_weight_all", {"rebalance_freq": "monthly", "slippage_bps": 10.0}),
        ]
    ):
        sub = service.submit_backtest(
            request_id=f"parity-{idx}",
            dataset_id="mini-sp500",
            preset_id=preset_id,
            start_date=req_start,
            end_date=req_end,
            overrides=overrides,
        )
        assert sub["status"] == "queued"
        assert sub["estimated_seconds"] > 0
        assert sub["requested_range"] == {"start_date": req_start, "end_date": req_end}
        assert sub["actual_range"]["start_date"] == "2024-01-08"
        assert sub["actual_range"]["end_date"] == "2024-03-22"

        with RunWorker(state_dir=state_dir) as worker:
            assert worker.process_one() is True

        run_info = service.get_run(sub["run_id"])
        assert run_info["status"] == "succeeded"
        summary = run_info["summary"]
        assert "warnings" not in summary
        assert "available_artifacts" not in summary
        assert "warnings" in run_info
        assert run_info["available_artifacts"] == ["equity_curve", "fills", "rebalances"]

        if preset_id == "equal_weight_all":
            assert run_info["effective_config"]["top_k"] is None
            ref_cfg = replace(
                base_cfg,
                data=replace(
                    base_cfg.data,
                    db_path=str(db_path),
                    start_date="2024-01-08",
                    end_date="2024-03-22",
                ),
                strategy=replace(
                    base_cfg.strategy,
                    name="equal_weight_all",
                    factor_config=None,
                    factor_bundle=None,
                    rebalance_freq=overrides.get("rebalance_freq", base_cfg.strategy.rebalance_freq),
                ),
                broker=replace(
                    base_cfg.broker,
                    slippage_bps=overrides.get("slippage_bps", base_cfg.broker.slippage_bps),
                ),
            )
            ref_res, ref_m = run_backtest_from_config(ref_cfg, write_log=False)
        else:
            ref_cfg = load_backtest_config(
                CONFIG / "mom_equal_weight.yaml",
                factor_config_override=f"{preset_id}.yaml",
            )
            ref_cfg = replace(
                ref_cfg,
                data=replace(
                    ref_cfg.data,
                    db_path=str(db_path),
                    start_date="2024-01-08",
                    end_date="2024-03-22",
                ),
                strategy=replace(
                    ref_cfg.strategy,
                    top_k=overrides.get("top_k", ref_cfg.strategy.top_k),
                    rebalance_freq=overrides.get("rebalance_freq", ref_cfg.strategy.rebalance_freq),
                ),
                broker=replace(
                    ref_cfg.broker,
                    commission_rate=overrides.get("commission_rate", ref_cfg.broker.commission_rate),
                ),
                portfolio=replace(
                    ref_cfg.portfolio,
                    initial_cash=overrides.get("initial_cash", ref_cfg.portfolio.initial_cash),
                ),
            )
            ref_res, ref_m = run_backtest_from_config(ref_cfg, write_log=False)

        assert summary["start_date"] == ref_m.start_date.isoformat()
        assert summary["end_date"] == ref_m.end_date.isoformat()
        assert summary["n_days"] == ref_m.n_days
        assert summary["final_equity"] == pytest.approx(ref_m.final_equity, rel=1e-9, abs=1e-6)
        assert summary["total_return"] == pytest.approx(ref_m.total_return, rel=1e-9, abs=1e-9)
        assert summary["sharpe_ratio"] == pytest.approx(ref_m.sharpe_ratio, rel=1e-9, abs=1e-9)
        assert summary["max_drawdown"] <= 0.0
        assert summary["max_drawdown"] == pytest.approx(ref_m.max_drawdown, rel=1e-9, abs=1e-9)
        assert summary["n_trades"] == ref_m.n_trades
        assert summary["n_trades"] > 0

        # 核对产物曲线与成交行数一致
        eq_page = service.read_artifact(sub["run_id"], "equity_curve", limit=500)
        assert eq_page["count"] == len(ref_res.equity_curve)
        assert eq_page["items"][-1]["equity"] == pytest.approx(ref_m.final_equity, abs=1e-5)

        fills_page = service.read_artifact(sub["run_id"], "fills", limit=500)
        assert fills_page["count"] == len(ref_res.fills)
        assert fills_page["total_rows"] == len(ref_res.fills)
        assert "order_id" not in fills_page["items"][0]


def test_zero_fills_warning_and_artifact_read(ai_env):
    service: BacktestService = ai_env["service"]
    state_dir: Path = ai_env["state_dir"]

    # 仅使用最开头 5 天, mom_12_1 预热不足 -> 零成交但净值正常产出并标注 NO_FILLS
    sub = service.submit_backtest(
        request_id="zero-fills-01",
        dataset_id="mini-sp500",
        preset_id="mom_12_1",
        start_date="2023-01-02",
        end_date="2023-01-06",
    )
    with RunWorker(state_dir=state_dir) as worker:
        assert worker.process_one() is True

    info = service.get_run(sub["run_id"])
    assert info["status"] == "succeeded"
    assert info["summary"]["n_trades"] == 0
    assert any(w["code"] == "NO_FILLS" for w in info["warnings"])

    eq = service.read_artifact(sub["run_id"], "equity_curve")
    fills = service.read_artifact(sub["run_id"], "fills")
    assert eq["count"] == 5
    assert fills["count"] == 0


def test_validation_errors_and_idempotency(ai_env):
    service: BacktestService = ai_env["service"]

    # 1. 未知 override
    with pytest.raises(AIPluginError) as exc_info:
        service.submit_backtest(
            request_id="bad-1",
            dataset_id="mini-sp500",
            preset_id="mom_12_1",
            start_date="2024-01-08",
            end_date="2024-02-08",
            overrides={"unknown_param": 1},
        )
    assert exc_info.value.code == AIPluginErrorCode.INVALID_REQUEST

    # 2. equal_weight_all 不接受 top_k
    with pytest.raises(AIPluginError) as exc_info:
        service.submit_backtest(
            request_id="bad-2",
            dataset_id="mini-sp500",
            preset_id="equal_weight_all",
            start_date="2024-01-08",
            end_date="2024-02-08",
            overrides={"top_k": 10},
        )
    assert exc_info.value.code == AIPluginErrorCode.INVALID_REQUEST

    # 3. bool / NaN / 非法数值校验
    for bad_overrides in (
        {"top_k": True},
        {"initial_cash": 0},
        {"initial_cash": float("nan")},
        {"commission_rate": -0.01},
        {"slippage_bps": 10_000},
    ):
        with pytest.raises(AIPluginError) as exc_info:
            service.submit_backtest(
                request_id="bad-val",
                dataset_id="mini-sp500",
                preset_id="mom_12_1",
                start_date="2024-01-08",
                end_date="2024-02-08",
                overrides=bad_overrides,
            )
        assert exc_info.value.code == AIPluginErrorCode.INVALID_REQUEST

    # 4. 超出快照范围
    with pytest.raises(AIPluginError) as exc_info:
        service.submit_backtest(
            request_id="bad-range",
            dataset_id="mini-sp500",
            preset_id="mom_12_1",
            start_date="2020-01-01",
            end_date="2024-02-08",
        )
    assert exc_info.value.code == AIPluginErrorCode.INVALID_REQUEST

    # 5. 纯周末区间 NO_TRADING_DAYS
    with pytest.raises(AIPluginError) as exc_info:
        service.submit_backtest(
            request_id="weekend-only",
            dataset_id="mini-sp500",
            preset_id="mom_12_1",
            start_date="2024-01-06",
            end_date="2024-01-07",
        )
    assert exc_info.value.code == AIPluginErrorCode.NO_TRADING_DAYS

    # 6. 幂等重发 (省略 overrides 与 {} 等价, 100000 与 100000.0 等价) vs 冲突
    first = service.submit_backtest(
        request_id="idem-01",
        dataset_id="mini-sp500",
        preset_id="mom_12_1",
        start_date="2024-01-08",
        end_date="2024-02-08",
    )
    assert first["deduplicated"] is False

    second = service.submit_backtest(
        request_id="idem-01",
        dataset_id="mini-sp500",
        preset_id="mom_12_1",
        start_date="2024-01-08",
        end_date="2024-02-08",
        overrides={},
    )
    assert second["deduplicated"] is True
    assert second["run_id"] == first["run_id"]

    with pytest.raises(AIPluginError) as conflict:
        service.submit_backtest(
            request_id="idem-01",
            dataset_id="mini-sp500",
            preset_id="mom_blend",
            start_date="2024-01-08",
            end_date="2024-02-08",
        )
    assert conflict.value.code == AIPluginErrorCode.REQUEST_ID_CONFLICT

    # 7. 未就绪读产物 -> RESULT_NOT_READY; 不存在的 run_id -> RUN_NOT_FOUND
    with pytest.raises(AIPluginError) as not_ready:
        service.read_artifact(first["run_id"], "equity_curve")
    assert not_ready.value.code == AIPluginErrorCode.RESULT_NOT_READY

    with pytest.raises(AIPluginError) as not_found:
        service.get_run("run-does-not-exist")
    assert not_found.value.code == AIPluginErrorCode.RUN_NOT_FOUND


def test_queue_full_and_tampered_snapshot(tmp_path: Path):
    db_path = tmp_path / "mini.duckdb"
    _create_test_duckdb(db_path)
    state_dir = tmp_path / "state"
    svc = BacktestService(
        state_dir=state_dir,
        limits=RuntimeLimits(max_queued_runs=2),
        auto_start_worker=False,
    )
    svc.registry.register_snapshot("mini", db_path)

    queued = svc.submit_backtest(
        request_id="q1",
        dataset_id="mini",
        preset_id="mom_12_1",
        start_date="2024-01-08",
        end_date="2024-02-08",
    )
    svc.submit_backtest(
        request_id="q2",
        dataset_id="mini",
        preset_id="mom_blend",
        start_date="2024-01-08",
        end_date="2024-02-08",
    )
    with pytest.raises(AIPluginError) as q_err:
        svc.submit_backtest(
            request_id="q3",
            dataset_id="mini",
            preset_id="equal_weight_all",
            start_date="2024-01-08",
            end_date="2024-02-08",
        )
    assert q_err.value.code == AIPluginErrorCode.QUEUE_FULL

    # 数据更新后, 排队的旧运行和引用同一版本的新请求都不能读成新版
    with duckdb.connect(str(db_path)) as con:
        con.execute("UPDATE prices SET adj_close = adj_close + 1 WHERE date = (SELECT max(date) FROM prices)")
        con.execute("CHECKPOINT")
    with RunWorker(state_dir=state_dir) as worker:
        assert worker.process_one() is True
    queued_result = svc.get_run(queued["run_id"])
    assert queued_result["status"] == "failed"
    assert queued_result["error"]["code"] == "DATA_UNAVAILABLE"

    with pytest.raises(AIPluginError) as data_err:
        svc.submit_backtest(
            request_id="q4",
            dataset_id="mini",
            preset_id="mom_12_1",
            start_date="2024-01-08",
            end_date="2024-02-08",
        )
    assert data_err.value.code == AIPluginErrorCode.DATA_UNAVAILABLE


def test_polling_an_interrupted_run_starts_worker_recovery(ai_env, monkeypatch):
    service = ai_env["service"]
    state_dir = ai_env["state_dir"]
    sub = service.submit_backtest(
        request_id="restore-on-poll",
        dataset_id="mini-sp500",
        preset_id="equal_weight_all",
        start_date="2024-01-08",
        end_date="2024-02-08",
    )
    assert service.store.claim_next_run(9999).run_id == sub["run_id"]

    def restart_worker(state_dir, *, limits):
        with RunWorker(state_dir=state_dir, limits=limits):
            return True

    monkeypatch.setattr(worker_module, "ensure_worker_running", restart_worker)
    resumed = BacktestService(state_dir=state_dir)
    info = resumed.get_run(sub["run_id"], wait_seconds=1)
    assert info["status"] == "failed"
    assert info["error"]["code"] == "RUN_INTERRUPTED"


def test_same_start_benchmark_comparison_includes_initial_cash():
    run = {"2024-01-02": 990.0, "2024-01-03": 990.0}
    bench = {day: 1000.0 for day in run}
    comparison = BacktestService._excess_metrics(
        run, bench, run_initial_cash=1000.0, bench_initial_cash=1000.0
    )
    assert comparison["cumulative_excess_return"] == -0.01
    assert comparison["yearly"][0]["excess_return"] == -0.01


def test_concurrent_claim_serial_and_recovery(ai_env):
    service: BacktestService = ai_env["service"]
    state_dir: Path = ai_env["state_dir"]

    r1 = service.submit_backtest(
        request_id="c1",
        dataset_id="mini-sp500",
        preset_id="mom_12_1",
        start_date="2024-01-08",
        end_date="2024-02-15",
    )
    r2 = service.submit_backtest(
        request_id="c2",
        dataset_id="mini-sp500",
        preset_id="mom_blend",
        start_date="2024-01-08",
        end_date="2024-02-15",
    )

    # 多线程并发领取, 全局严格串行只能有一个被领取
    claimed_ids: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(4)

    def _claim(pid: int) -> None:
        barrier.wait()
        rec = service.store.claim_next_run(pid)
        if rec is not None:
            with lock:
                claimed_ids.append(rec.run_id)

    threads = [threading.Thread(target=_claim, args=(1000 + i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert claimed_ids == [r1["run_id"]]

    # 模拟异常中断后重启恢复: r1 无完整产物 -> RUN_INTERRUPTED, r2 仍为 queued
    runs_dir = state_dir / "runs"
    stale_tmp = runs_dir / f".tmp-{r1['run_id']}-stale"
    stale_tmp.mkdir(parents=True, exist_ok=True)
    with RunWorker(state_dir=state_dir) as worker:
        # start() 内部执行 recover_on_worker_startup
        assert not stale_tmp.exists()
        r1_after_recover = service.get_run(r1["run_id"])
        assert r1_after_recover["status"] == "failed"
        assert r1_after_recover["error"]["code"] == "RUN_INTERRUPTED"
        assert service.get_run(r2["run_id"])["status"] == "queued"

        # r2 继续被正常执行完成
        assert worker.process_one() is True
        r2_done = service.get_run(r2["run_id"])
        assert r2_done["status"] == "succeeded"

    # 模拟产物已原子改名到 runs/<run_id>/ 但数据库仍停留在 running 时的补记恢复
    r3 = service.submit_backtest(
        request_id="c3",
        dataset_id="mini-sp500",
        preset_id="equal_weight_all",
        start_date="2024-01-08",
        end_date="2024-02-15",
    )
    claimed_r3 = service.store.claim_next_run(9999)
    assert claimed_r3 is not None and claimed_r3.run_id == r3["run_id"]
    # 借用 r2 已发布的完整产物目录复制到 r3 目录
    r2_dir = runs_dir / r2["run_id"]
    r3_dir = runs_dir / r3["run_id"]
    assert validate_artifact_dir(r2_dir)
    r3_dir.mkdir(parents=True, exist_ok=True)
    for fname in REQUIRED_ARTIFACTS:
        (r3_dir / fname).write_bytes((r2_dir / fname).read_bytes())

    with RunWorker(state_dir=state_dir):
        r3_recovered = service.get_run(r3["run_id"])
        assert r3_recovered["status"] == "succeeded"


def test_worker_timeout_enforcement(tmp_path: Path):
    db_path = tmp_path / "mini.duckdb"
    _create_test_duckdb(db_path)
    state_dir = tmp_path / "state"
    limits = RuntimeLimits(run_timeout_seconds=0.4)
    svc = BacktestService(state_dir=state_dir, limits=limits, auto_start_worker=False)
    svc.registry.register_snapshot("mini", db_path)

    sub = svc.submit_backtest(
        request_id="timeout-01",
        dataset_id="mini",
        preset_id="mom_12_1",
        start_date="2024-01-08",
        end_date="2024-02-08",
    )

    # 使用会睡眠超过超时时间的自定义执行脚本测试强制终止
    sleeper_script = tmp_path / "slow_exec.py"
    sleeper_script.write_text("import time\ntime.sleep(5)\n", encoding="utf-8")

    with RunWorker(
        state_dir=state_dir,
        limits=limits,
        executor_cmd=[sys.executable, str(sleeper_script)],
    ) as worker:
        assert worker.process_one() is True

    info = svc.get_run(sub["run_id"])
    assert info["status"] == "failed"
    assert info["error"]["code"] == "RUN_TIMEOUT"


def test_auto_spawn_worker_and_wait_seconds(tmp_path: Path):
    db_path = tmp_path / "mini.duckdb"
    _create_test_duckdb(db_path)
    state_dir = tmp_path / "auto_state"
    limits = RuntimeLimits(worker_idle_timeout_seconds=1.2)
    svc = BacktestService(state_dir=state_dir, limits=limits, auto_start_worker=True)
    svc.registry.register_snapshot("mini", db_path)

    sub = svc.submit_backtest(
        request_id="auto-01",
        dataset_id="mini",
        preset_id="mom_12_1",
        start_date="2024-01-08",
        end_date="2024-03-22",
        overrides={"top_k": 2},
    )
    info = svc.get_run(sub["run_id"], wait_seconds=15.0)
    assert info["status"] == "succeeded"
    assert info["summary"]["n_trades"] > 0

    # 等待空闲超时后后台 worker 自动退出, 避免测试残留进程
    time.sleep(1.8)


def test_artifact_pagination_and_filters(ai_env):
    service: BacktestService = ai_env["service"]
    state_dir: Path = ai_env["state_dir"]

    sub = service.submit_backtest(
        request_id="page-01",
        dataset_id="mini-sp500",
        preset_id="mom_blend",
        start_date="2024-01-08",
        end_date="2024-03-22",
        overrides={"top_k": 2, "rebalance_freq": "monthly"},
    )
    with RunWorker(state_dir=state_dir) as worker:
        assert worker.process_one() is True

    run_id = sub["run_id"]

    # 全量对比 pagination (limit=2)
    for kind in ("equity_curve", "fills", "rebalances"):
        full = service.read_artifact(run_id, kind, limit=500)
        collected: list[dict] = []
        cursor = None
        while True:
            page = service.read_artifact(run_id, kind, cursor=cursor, limit=2)
            assert page["total_rows"] == len(full["items"])
            collected.extend(page["items"])
            if not page["has_more"]:
                assert page["next_cursor"] is None
                break
            cursor = page["next_cursor"]
            assert cursor is not None
        assert collected == full["items"]
        assert len(collected) > 2

    # 按 ticker 和日期筛选 rebalances
    reb_aaa = service.read_artifact(
        run_id,
        "rebalances",
        ticker="AAA",
        start_date="2024-01-08",
        end_date="2024-02-29",
    )
    assert reb_aaa["count"] >= 1
    assert reb_aaa["total_rows"] == reb_aaa["count"]
    assert all(item["ticker"] == "AAA" for item in reb_aaa["items"])
    assert all("2024-01-08" <= item["date"] <= "2024-02-29" for item in reb_aaa["items"])

    # equity_curve 不允许 ticker 筛选
    with pytest.raises(AIPluginError) as eq_ticker_err:
        service.read_artifact(run_id, "equity_curve", ticker="AAA")
    assert eq_ticker_err.value.code == AIPluginErrorCode.INVALID_REQUEST

    # 游标绑定筛选条件校验
    p1 = service.read_artifact(run_id, "fills", limit=1)
    assert p1["next_cursor"] is not None
    with pytest.raises(AIPluginError) as cursor_mismatch:
        service.read_artifact(run_id, "fills", ticker="AAA", cursor=p1["next_cursor"], limit=1)
    assert cursor_mismatch.value.code == AIPluginErrorCode.INVALID_REQUEST


def test_list_factor_operators_exposes_params_and_lookback():
    payload = BacktestService.list_factor_operators()
    assert payload["count"] >= 41
    names = {op["name"] for op in payload["operators"]}
    assert {"mom_12_1", "vol_60", "high_52w", "roe", "book_to_market"} <= names
    assert payload["combine_methods"] == ["rank_weighted", "raw_weighted", "zscore_weighted"]
    assert payload["neutralize_modes"] == ["none", "sub_industry"]

    mom = next(op for op in payload["operators"] if op["name"] == "mom_12_1")
    assert mom["source"] == "log_returns"
    assert mom["lookback_default"] == 252
    assert mom["params"] == []  # 只剩服务端注入的输入面板/内部列, 不暴露

    base = next(op for op in payload["operators"] if op["name"] == "mom_base")
    assert base["lookback_default"] is None  # 必填 window, 无默认值时无法推算回看
    base_params = {p["name"]: p for p in base["params"]}
    assert base_params["window"]["required"] is True
    assert base_params["skip"]["default"] == 0
    assert base_params["skip"]["type"] == "int"
    assert "col" not in base_params

    vol = next(op for op in payload["operators"] if op["name"] == "vol_base")
    assert vol["params"][0]["name"] == "window"
    assert vol["params"][0]["default"] == 20
    assert vol["params"][0]["type"] == "int"


def test_compare_runs_metrics_config_diff_and_guard(ai_env):
    service: BacktestService = ai_env["service"]
    state_dir: Path = ai_env["state_dir"]

    def _run(
        request_id: str,
        preset_id: str,
        overrides: dict,
        start: str = "2024-01-06",
        end: str = "2024-03-24",
    ) -> str:
        sub = service.submit_backtest(
            request_id=request_id,
            dataset_id="mini-sp500",
            preset_id=preset_id,
            start_date=start,
            end_date=end,
            overrides=overrides,
        )
        with RunWorker(state_dir=state_dir) as worker:
            assert worker.process_one() is True
        info = service.get_run(sub["run_id"])
        assert info["status"] == "succeeded"
        return sub["run_id"]

    rid_k2 = _run("cmp-1", "mom_12_1", {"top_k": 2})
    rid_k3 = _run("cmp-2", "mom_12_1", {"top_k": 3})
    rid_blend = _run("cmp-3", "mom_blend", {"top_k": 2})

    res = service.compare_runs([rid_k2, rid_k3, rid_blend])
    assert res["baseline_run_id"] == rid_k2
    assert res["comparable"] is True
    assert res["comparability_notes"] == []
    assert [item["run_id"] for item in res["runs"]] == [rid_k2, rid_k3, rid_blend]
    # 基线自身不出现在差值里, 其余每个 run 都有完整指标差值
    assert set(res["deltas_vs_baseline"]) == {rid_k3, rid_blend}
    for row in res["deltas_vs_baseline"].values():
        assert "total_return" in row
        assert "sharpe_ratio" in row

    # 配置差异只列出真正不同的字段, 且包含因子组合差异
    diff_fields = {item["field"] for item in res["config_diff"]}
    assert "top_k" in diff_fields
    assert "factor_bundle" in diff_fields
    assert "commission_rate" not in diff_fields
    top_k_values = next(
        item["values"] for item in res["config_diff"] if item["field"] == "top_k"
    )
    assert top_k_values == {rid_k2: 2, rid_k3: 3, rid_blend: 2}

    # 因子组合差异必须带算子参数, 否则看不出同名不同窗口的两次实验
    bundle_values = next(
        item["values"] for item in res["config_diff"] if item["field"] == "factor_bundle"
    )
    assert set(bundle_values) == {rid_k2, rid_k3, rid_blend}
    assert bundle_values[rid_k2]["factors"][0]["params"] == {}
    blend_factors = {f["name"]: f for f in bundle_values[rid_blend]["factors"]}
    assert set(blend_factors) == {"mom_12_1", "mom_6_1", "mom_base"}
    assert blend_factors["mom_base"]["params"] == {"window": 20, "skip": 5}

    assert set(res["best_by"]) == {
        "total_return",
        "cagr",
        "sharpe_ratio",
        "max_drawdown",
        "annualized_volatility",
    }
    candidate_ids = {rid_k2, rid_k3, rid_blend}
    for item in res["best_by"].values():
        assert item["run_id"] in candidate_ids
    # 最大回撤按"越接近 0 越好"取 max
    mdd_best = res["best_by"]["max_drawdown"]["run_id"]
    mdd_value = next(
        item["summary"]["max_drawdown"] for item in res["runs"] if item["run_id"] == mdd_best
    )
    assert mdd_value == max(item["summary"]["max_drawdown"] for item in res["runs"])

    # 显式指定 baseline
    res2 = service.compare_runs([rid_k2, rid_k3], baseline_run_id=rid_k3)
    assert res2["baseline_run_id"] == rid_k3
    assert set(res2["deltas_vs_baseline"]) == {rid_k2}

    # 绩效基准: 用无因子等权 run 作为 benchmark, 不要求它出现在 run_ids 里
    rid_bench = _run("cmp-bench", "equal_weight_all", {"rebalance_freq": "monthly"})
    res_bench = service.compare_runs([rid_k2, rid_blend], benchmark_run_id=rid_bench)
    assert res_bench["benchmark"]["run_id"] == rid_bench
    assert res_bench["benchmark"]["preset_id"] == "equal_weight_all"
    for item in res_bench["runs"]:
        excess = item["excess_vs_benchmark"]
        assert excess["common_trading_days"] > 0
        assert set(excess["yearly"][0]) == {
            "year",
            "portfolio_return",
            "benchmark_return",
            "excess_return",
        }
        assert excess["tracking_error"] >= 0.0
        if excess["tracking_error"] > 0.0:
            assert excess["information_ratio"] is not None

    # 基准自身参与对比时, 超额收益与跟踪误差必须为 0
    res_self = service.compare_runs([rid_k2, rid_bench], benchmark_run_id=rid_bench)
    self_excess = res_self["runs"][1]["excess_vs_benchmark"]
    assert self_excess["tracking_error"] == 0.0
    assert self_excess["information_ratio"] is None
    assert all(year["excess_return"] == 0.0 for year in self_excess["yearly"])

    with pytest.raises(AIPluginError) as exc_info:
        service.compare_runs([rid_k2, rid_k3], benchmark_run_id="missing-bench")
    assert exc_info.value.code == AIPluginErrorCode.RUN_NOT_FOUND

    # 区间不同 -> 不可比, 并给出原因
    rid_short = _run("cmp-4", "mom_12_1", {"top_k": 2}, start="2024-02-01")
    res3 = service.compare_runs([rid_k2, rid_short])
    assert res3["comparable"] is False
    assert res3["comparability_notes"]
    assert rid_short in res3["comparability_notes"][0]

    # 未完成的 run 不能参与对比
    queued = service.submit_backtest(
        request_id="cmp-queued",
        dataset_id="mini-sp500",
        preset_id="mom_12_1",
        start_date="2024-01-08",
        end_date="2024-02-08",
        overrides={"top_k": 2},
    )
    with pytest.raises(AIPluginError) as exc_info:
        service.compare_runs([rid_k2, queued["run_id"]])
    assert exc_info.value.code == AIPluginErrorCode.RESULT_NOT_READY
    with RunWorker(state_dir=state_dir) as worker:
        assert worker.process_one() is True

    # 入参校验
    with pytest.raises(AIPluginError) as exc_info:
        service.compare_runs([rid_k2])
    assert exc_info.value.code == AIPluginErrorCode.INVALID_REQUEST
    with pytest.raises(AIPluginError) as exc_info:
        service.compare_runs([rid_k2, rid_k2])
    assert exc_info.value.code == AIPluginErrorCode.INVALID_REQUEST
    with pytest.raises(AIPluginError) as exc_info:
        service.compare_runs([rid_k2, rid_k3], baseline_run_id="not-in-list")
    assert exc_info.value.code == AIPluginErrorCode.INVALID_REQUEST
    with pytest.raises(AIPluginError) as exc_info:
        service.compare_runs([rid_k2, "missing-run"])
    assert exc_info.value.code == AIPluginErrorCode.RUN_NOT_FOUND


def test_mcp_stdio_end_to_end(tmp_path: Path):
    pytest.importorskip("mcp")
    import anyio
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    db_path = tmp_path / "mini.duckdb"
    _create_test_duckdb(db_path)
    state_dir = tmp_path / "mcp_state"
    svc = BacktestService(state_dir=state_dir, auto_start_worker=False)
    svc.registry.register_snapshot("mini-mcp", db_path, description="MCP E2E snapshot")

    async def _run_mcp_flow() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "event_finance_frame.ai.mcp_server",
                "--state-dir",
                str(state_dir),
            ],
        )
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
                await session.initialize()

                tools_res = await session.list_tools()
                names = {t.name for t in tools_res.tools}
                assert names == {
                    "eff_backtest_catalog",
                    "eff_preview_factor",
                    "eff_submit_backtest",
                    "eff_get_run",
                    "eff_read_artifact",
                    "eff_list_runs",
                    "eff_list_factors",
                    "eff_compare_runs",
                }

                factors = await session.call_tool("eff_list_factors", {})
                assert not factors.is_error
                assert factors.structured_content["count"] >= 42
                assert any(
                    op["name"] == "mom_base" and op["params"]
                    for op in factors.structured_content["operators"]
                )
                assert any(
                    op["name"] == "expr" and op["params"][0]["type"] == "expr_tree"
                    for op in factors.structured_content["operators"]
                )

                cat = await session.call_tool("eff_backtest_catalog", {})
                assert not cat.is_error
                assert cat.structured_content is not None
                assert cat.structured_content["datasets"][0]["dataset_id"] == "mini-mcp"
                assert "factors" in cat.structured_content
                assert any(
                    p["preset_id"] == "custom_factor" and p["requires_factor_bundle"] is True
                    for p in cat.structured_content["presets"]
                )
                assert json.loads(cat.content[0].text) == cat.structured_content

                expr_bundle = {
                    "schema_version": 1,
                    "name": "vol_adj_mom_20_5",
                    "combine": "raw_weighted",
                    "factors": [
                        {
                            "name": "expr",
                            "alias": "vol_adj_20_5",
                            "weight": 1.0,
                            "params": {
                                "expr": {
                                    "op": "lag",
                                    "periods": 5,
                                    "input": {
                                        "op": "div",
                                        "left": {
                                            "op": "rolling_sum",
                                            "window": 20,
                                            "input": {"op": "log_return"},
                                        },
                                        "right": {
                                            "op": "rolling_std",
                                            "window": 20,
                                            "input": {"op": "log_return"},
                                        },
                                    },
                                }
                            },
                        }
                    ],
                }
                prev_ok = await session.call_tool(
                    "eff_preview_factor",
                    {
                        "dataset_id": "mini-mcp",
                        "as_of": "2024-01-08",
                        "factor_bundle": expr_bundle,
                    },
                )
                assert not prev_ok.is_error
                assert prev_ok.structured_content["required_lookback"] == 25
                assert prev_ok.structured_content["coverage"]["composite"]["valid_count"] > 0

                prev_bad = await session.call_tool(
                    "eff_preview_factor",
                    {
                        "dataset_id": "mini-mcp",
                        "as_of": "2024-01-08",
                        "factor_bundle": {
                            "name": "bad",
                            "factors": [
                                {
                                    "name": "expr",
                                    "params": {
                                        "expr": {
                                            "op": "rolling_std",
                                            "window": 1,
                                            "input": {"op": "log_return"},
                                        }
                                    },
                                }
                            ],
                        },
                    },
                )
                assert prev_bad.is_error is True
                assert prev_bad.structured_content["error"]["code"] == "INVALID_REQUEST"
                assert (
                    prev_bad.structured_content["error"]["details"]["field"]
                    == "factor_bundle.factors[0].params.expr.window"
                )

                sub_custom = await session.call_tool(
                    "eff_submit_backtest",
                    {
                        "request_id": "mcp-e2e-custom",
                        "dataset_id": "mini-mcp",
                        "preset_id": "custom_factor",
                        "start_date": "2024-01-08",
                        "end_date": "2024-03-22",
                        "overrides": {"top_k": 2},
                        "factor_bundle": expr_bundle,
                    },
                )
                assert not sub_custom.is_error
                assert (
                    sub_custom.structured_content["factor_bundle_sha256"]
                    == prev_ok.structured_content["factor_bundle_sha256"]
                )
                done_custom = await session.call_tool(
                    "eff_get_run",
                    {"run_id": sub_custom.structured_content["run_id"], "wait_seconds": 15},
                )
                assert not done_custom.is_error
                assert done_custom.structured_content["status"] == "succeeded"

                sub = await session.call_tool(
                    "eff_submit_backtest",
                    {
                        "request_id": "mcp-e2e-01",
                        "dataset_id": "mini-mcp",
                        "preset_id": "mom_12_1",
                        "start_date": "2024-01-08",
                        "end_date": "2024-03-22",
                        "overrides": {"top_k": 2},
                    },
                )
                assert not sub.is_error
                run_id = sub.structured_content["run_id"]

                done = await session.call_tool(
                    "eff_get_run",
                    {"run_id": run_id, "wait_seconds": 15},
                )
                assert not done.is_error
                assert done.structured_content["status"] == "succeeded"
                assert done.structured_content["summary"]["n_trades"] > 0

                sub2 = await session.call_tool(
                    "eff_submit_backtest",
                    {
                        "request_id": "mcp-e2e-02",
                        "dataset_id": "mini-mcp",
                        "preset_id": "mom_blend",
                        "start_date": "2024-01-08",
                        "end_date": "2024-03-22",
                        "overrides": {"top_k": 3},
                    },
                )
                assert not sub2.is_error
                run_id_2 = sub2.structured_content["run_id"]
                done2 = await session.call_tool(
                    "eff_get_run",
                    {"run_id": run_id_2, "wait_seconds": 15},
                )
                assert not done2.is_error
                assert done2.structured_content["status"] == "succeeded"

                cmp_res = await session.call_tool(
                    "eff_compare_runs",
                    {"run_ids": [run_id, run_id_2], "benchmark_run_id": run_id_2},
                )
                assert not cmp_res.is_error
                cmp_payload = cmp_res.structured_content
                assert cmp_payload["baseline_run_id"] == run_id
                assert len(cmp_payload["runs"]) == 2
                assert cmp_payload["comparable"] is True
                assert run_id_2 in cmp_payload["deltas_vs_baseline"]
                assert cmp_payload["benchmark"]["run_id"] == run_id_2
                # 基准自身相对自己的超额为 0
                assert cmp_payload["runs"][1]["excess_vs_benchmark"]["tracking_error"] == 0.0
                assert cmp_payload["runs"][0]["excess_vs_benchmark"]["common_trading_days"] > 0

                reb = await session.call_tool(
                    "eff_read_artifact",
                    {"run_id": run_id, "kind": "rebalances", "limit": 5},
                )
                assert not reb.is_error
                assert reb.structured_content["count"] > 0

                listed = await session.call_tool("eff_list_runs", {"limit": 10})
                assert not listed.is_error
                assert any(r["run_id"] == run_id for r in listed.structured_content["runs"])

                # 错误应返回结构化 isError=True 而非中断协议
                bad = await session.call_tool("eff_get_run", {"run_id": "missing-run"})
                assert bad.is_error is True
                assert bad.structured_content["error"]["code"] == "RUN_NOT_FOUND"

    try:
        anyio.run(_run_mcp_flow)
    finally:
        lock_file = state_dir / "worker.lock"
        if lock_file.is_file():
            pid_text = lock_file.read_text(encoding="utf-8").strip()
            if pid_text.isdigit():
                try:
                    os.kill(int(pid_text), signal.SIGTERM)
                except OSError:
                    pass


def test_cli_dsh_config_and_no_worker_runpy_warning(capsys):
    from event_finance_frame.ai.cli import main as cli_main

    rc = cli_main(["mcp-config", "--format", "dsh"])
    assert rc == 0
    captured = capsys.readouterr()
    parsed = yaml.safe_load(captured.out)
    assert isinstance(parsed, list)
    entry = parsed[0]["insert"][0]
    assert entry["name"] == "@deepseek-ai/dsh-mcp-client"
    assert entry["config"]["args"][-1] == "eff-mcp"

    proc = subprocess.run(
        [sys.executable, "-m", "event_finance_frame.ai.worker", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "RuntimeWarning" not in proc.stderr


def test_catalog_and_preview_factor_edge_cases(tmp_path: Path):
    db_path = tmp_path / "preview.duckdb"
    dates = pd.bdate_range("2023-01-02", periods=90)
    con = duckdb.connect(str(db_path))
    try:
        con.execute(read_sql(DDL / "prices.sql"))
        con.execute(read_sql(DDL / "universe.sql"))
        rows: list[tuple[str, str, float, float, float, float, float, int]] = []
        for idx, ts in enumerate(dates):
            d = ts.date().isoformat()
            px_map = {
                "AAA": 100.0 * (1.002 ** idx),
                "BBB": 100.0 * (1.005 if idx % 2 == 0 else 0.998) ** max(1, idx // 2),
                "CCC": 80.0 + 0.2 * idx + (1.5 if idx % 3 == 0 else -0.5),
                "ZERO": 50.0,  # 零波动标
            }
            for t, px in px_map.items():
                rows.append((d, t, px, px * 1.01, px * 0.99, px, px, 10_000))
        con.executemany(
            "INSERT INTO prices (date, ticker, open, high, low, close, adj_close, volume) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        load_calendar(con)
        univ_date = dates[0].date().isoformat()
        con.executemany(
            "INSERT INTO universe VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (univ_date, "AAA", "0000000001", "Alpha", "NASDAQ", None, "Tech"),
                (univ_date, "BBB", "0000000002", "Beta", "NYSE", None, "Tech"),
                (univ_date, "CCC", "0000000003", "Gamma", "NYSE", None, "Finance"),
                (univ_date, "ZERO", "0000000004", "ZeroVol", "NYSE", None, "Utilities"),
            ],
        )
    finally:
        con.close()

    svc = BacktestService(state_dir=tmp_path / "state", auto_start_worker=False)
    svc.registry.register_snapshot("prev-snap", db_path)

    cat = svc.catalog()
    assert "factors" in cat
    assert cat["factors"]["limits"]["max_lookback"] == 504
    custom_preset = next(p for p in cat["presets"] if p["preset_id"] == "custom_factor")
    assert custom_preset["requires_factor_bundle"] is True
    assert custom_preset["factor_bundle"] is None

    # 1. 非交易日 as_of 被拒绝且指出字段
    with pytest.raises(AIPluginError) as bad_dt:
        svc.preview_factor(
            dataset_id="prev-snap",
            as_of="2023-01-07",
            factor_bundle={"name": "m", "factors": [{"name": "mom_base", "params": {"window": 20}}]},
        )
    assert bad_dt.value.code == AIPluginErrorCode.INVALID_REQUEST
    assert bad_dt.value.details == {"field": "as_of"}

    # 2. 预热不足 -> 全缺失并带 INSUFFICIENT_HISTORY 警告
    early = svc.preview_factor(
        dataset_id="prev-snap",
        as_of=dates[10].date().isoformat(),
        factor_bundle={
            "name": "mom_60_5",
            "combine": "raw_weighted",
            "factors": [{"name": "mom_base", "alias": "mom_60_5", "params": {"window": 60, "skip": 5}}],
        },
    )
    assert early["coverage"]["universe_size"] == 4
    assert early["coverage"]["composite"]["valid_count"] == 0
    assert {w["code"] for w in early["warnings"]} >= {"INSUFFICIENT_HISTORY", "NO_VALID_SCORES"}
    assert all(item["composite_score"] is None for item in early["items"])

    # 3. 零波动标的在 div(..., rolling_std(...)) 下记为 null 而不影响其他标的; tickers 筛选不影响覆盖率与综合分
    expr_bundle = {
        "name": "vol_adj_20_5",
        "combine": "zscore_weighted",
        "factors": [
            {
                "name": "expr",
                "alias": "vol_adj",
                "weight": 0.6,
                "params": {
                    "expr": {
                        "op": "lag",
                        "periods": 5,
                        "input": {
                            "op": "div",
                            "left": {"op": "rolling_sum", "window": 20, "input": {"op": "log_return"}},
                            "right": {"op": "rolling_std", "window": 20, "input": {"op": "log_return"}},
                        },
                    }
                },
            },
            {"name": "mom_base", "alias": "mom_20", "weight": 0.4, "params": {"window": 20, "skip": 0}},
        ],
    }
    as_of_ok = dates[-1].date().isoformat()
    full_prev = svc.preview_factor(dataset_id="prev-snap", as_of=as_of_ok, factor_bundle=expr_bundle)
    assert full_prev["coverage"]["universe_size"] == 4
    # AAA 的对数收益也是常数 (1.002**idx), 因此 AAA 和 ZERO 的样本标准差均为 0 -> 2 只 valid, 2 只 null
    assert full_prev["coverage"]["factors"]["vol_adj"]["valid_count"] == 2
    assert full_prev["coverage"]["composite"]["valid_count"] == 2
    assert any(w["code"] == "PARTIAL_MISSING" for w in full_prev["warnings"])

    by_ticker = {item["ticker"]: item for item in full_prev["items"]}
    assert by_ticker["ZERO"]["factor_values"]["vol_adj"] is None
    assert by_ticker["ZERO"]["composite_score"] is None
    assert by_ticker["BBB"]["composite_score"] is not None

    filtered = svc.preview_factor(
        dataset_id="prev-snap",
        as_of=as_of_ok,
        factor_bundle=expr_bundle,
        tickers=["ZERO", "BBB", "MISSING"],
    )
    assert filtered["coverage"] == full_prev["coverage"]
    assert any(w["code"] == "TICKERS_NOT_IN_UNIVERSE" for w in filtered["warnings"])
    assert filtered["total_matched"] == 2
    f_map = {item["ticker"]: item for item in filtered["items"]}
    assert f_map["BBB"]["composite_score"] == pytest.approx(by_ticker["BBB"]["composite_score"])
    assert f_map["ZERO"]["composite_score"] is None


def test_acceptance_custom_factor_preview_submit_compare_and_rebalance_match(ai_env):
    svc: BacktestService = ai_env["service"]
    state_dir: Path = ai_env["state_dir"]

    # 1. 发现 mom_base
    ops = {op["name"]: op for op in svc.catalog()["factors"]["operators"]}
    assert "mom_base" in ops
    mom_60_5_bundle = {
        "schema_version": 1,
        "name": "mom_60_5",
        "combine": "raw_weighted",
        "factors": [
            {
                "name": "mom_base",
                "alias": "mom_60_5",
                "weight": 1.0,
                "params": {"window": 60, "skip": 5},
            }
        ],
    }

    # 2. 预览 mom_60_5, 同口径对比 custom_factor(mom_60_5) 与 mom_12_1
    prev = svc.preview_factor(
        dataset_id="mini-sp500",
        as_of="2024-01-08",
        factor_bundle=mom_60_5_bundle,
    )
    assert prev["required_lookback"] == 65
    assert prev["coverage"]["composite"]["valid_count"] == 5

    s1 = svc.submit_backtest(
        request_id="acc1-60-5",
        dataset_id="mini-sp500",
        preset_id="custom_factor",
        start_date="2024-01-08",
        end_date="2024-03-22",
        overrides={"top_k": 2, "rebalance_freq": "monthly"},
        factor_bundle=mom_60_5_bundle,
    )
    s2 = svc.submit_backtest(
        request_id="acc1-12-1",
        dataset_id="mini-sp500",
        preset_id="mom_12_1",
        start_date="2024-01-08",
        end_date="2024-03-22",
        overrides={"top_k": 2, "rebalance_freq": "monthly"},
    )
    with RunWorker(state_dir=state_dir) as worker:
        while worker.process_one():
            pass

    cmp_res = svc.compare_runs([s1["run_id"], s2["run_id"]])
    assert cmp_res["comparable"] is True
    diff_fields = {d["field"] for d in cmp_res["config_diff"]}
    assert "factor_bundle" in diff_fields

    # 3. 抽查一笔入选记录, 核对同日预览与调仓记录的因子值与综合分一致
    rebs = svc.read_artifact(s1["run_id"], "rebalances", limit=100)["items"]
    selected_rec = next(r for r in rebs if r["selected"] is True)
    same_day_prev = svc.preview_factor(
        dataset_id="mini-sp500",
        as_of=selected_rec["date"],
        factor_bundle=mom_60_5_bundle,
        tickers=[selected_rec["ticker"]],
    )
    prev_item = same_day_prev["items"][0]
    assert prev_item["factor_values"]["mom_60_5"] == pytest.approx(
        selected_rec["factor_values"]["mom_60_5"], rel=1e-12
    )
    assert prev_item["composite_score"] == pytest.approx(
        selected_rec["composite_score"], rel=1e-12
    )


def test_acceptance_pit_isolation_across_two_snapshots(tmp_path: Path):
    """两份仅在较晚日期的行情与成分记录上有差异的快照, 在较早日期的预览与回测必须完全一致"""
    db_a = tmp_path / "snap_a.duckdb"
    db_b = tmp_path / "snap_b.duckdb"
    dates = pd.bdate_range("2023-09-01", periods=100)
    cutoff_idx = 79  # 截至第 80 个交易日两库完全相同, 之后在行情和成分股上同时制造差异
    cutoff_date = dates[cutoff_idx].date().isoformat()
    start_date = dates[60].date().isoformat()

    for db_path, diverge in ((db_a, False), (db_b, True)):
        con = duckdb.connect(str(db_path))
        try:
            con.execute(read_sql(DDL / "prices.sql"))
            con.execute(read_sql(DDL / "universe.sql"))
            rows: list[tuple[str, str, float, float, float, float, float, int]] = []
            for idx, ts in enumerate(dates):
                d = ts.date().isoformat()
                mult = 1.5 if (diverge and idx > cutoff_idx) else 1.0
                for t, base, rate in (
                    ("AAA", 100.0, 1.002),
                    ("BBB", 90.0, 1.001),
                    ("CCC", 80.0, 0.999),
                    ("DDD", 70.0, 1.003),
                ):
                    px = base * (rate ** idx) * mult
                    rows.append((d, t, px, px * 1.01, px * 0.99, px, px, 10_000))
                if diverge and idx > cutoff_idx:
                    px_new = 120.0 * (1.01 ** (idx - cutoff_idx))
                    rows.append((d, "ZZZ", px_new, px_new, px_new, px_new, px_new, 20_000))
            con.executemany(
                "INSERT INTO prices (date, ticker, open, high, low, close, adj_close, volume) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            load_calendar(con)
            univ_rows = [
                (dates[0].date().isoformat(), "AAA", "0000000001", "A", "NASDAQ", None, "Tech"),
                (dates[0].date().isoformat(), "BBB", "0000000002", "B", "NYSE", None, "Tech"),
                (dates[0].date().isoformat(), "CCC", "0000000003", "C", "NYSE", None, "Finance"),
                (dates[0].date().isoformat(), "DDD", "0000000004", "D", "NYSE", None, "Energy"),
            ]
            if diverge:
                late_univ = dates[cutoff_idx + 1].date().isoformat()
                univ_rows.extend(
                    [
                        (late_univ, "AAA", "0000000001", "A", "NASDAQ", None, "Tech"),
                        (late_univ, "ZZZ", "0000000099", "Z", "NASDAQ", None, "Tech"),
                    ]
                )
            con.executemany("INSERT INTO universe VALUES (?, ?, ?, ?, ?, ?, ?)", univ_rows)
        finally:
            con.close()

    svc = BacktestService(state_dir=tmp_path / "pit_state", auto_start_worker=False)
    svc.registry.register_snapshot("snap-a", db_a)
    svc.registry.register_snapshot("snap-b", db_b)

    bundle = {
        "name": "pit_expr_blend",
        "combine": "zscore_weighted",
        "factors": [
            {
                "name": "expr",
                "alias": "vol_adj",
                "weight": 0.7,
                "params": {
                    "expr": {
                        "op": "lag",
                        "periods": 2,
                        "input": {
                            "op": "div",
                            "left": {"op": "rolling_sum", "window": 10, "input": {"op": "log_return"}},
                            "right": {"op": "rolling_std", "window": 10, "input": {"op": "log_return"}},
                        },
                    }
                },
            },
            {"name": "mom_base", "alias": "mom_15", "weight": 0.3, "params": {"window": 15, "skip": 0}},
        ],
    }

    prev_a = svc.preview_factor(dataset_id="snap-a", as_of=cutoff_date, factor_bundle=bundle)
    prev_b = svc.preview_factor(dataset_id="snap-b", as_of=cutoff_date, factor_bundle=bundle)
    assert prev_a["coverage"] == prev_b["coverage"]
    assert prev_a["items"] == prev_b["items"]

    run_a = svc.submit_backtest(
        request_id="pit-a",
        dataset_id="snap-a",
        preset_id="custom_factor",
        start_date=start_date,
        end_date=cutoff_date,
        overrides={"top_k": 2, "rebalance_freq": "weekly"},
        factor_bundle=bundle,
    )
    run_b = svc.submit_backtest(
        request_id="pit-b",
        dataset_id="snap-b",
        preset_id="custom_factor",
        start_date=start_date,
        end_date=cutoff_date,
        overrides={"top_k": 2, "rebalance_freq": "weekly"},
        factor_bundle=bundle,
    )
    with RunWorker(state_dir=tmp_path / "pit_state") as worker:
        while worker.process_one():
            pass

    info_a = svc.get_run(run_a["run_id"])
    info_b = svc.get_run(run_b["run_id"])
    assert info_a["summary"] == info_b["summary"]
    assert svc.read_artifact(run_a["run_id"], "rebalances")["items"] == svc.read_artifact(
        run_b["run_id"], "rebalances"
    )["items"]


def test_acceptance_hash_idempotency_compare_same_name_and_legacy_manifest(ai_env):
    svc: BacktestService = ai_env["service"]
    state_dir: Path = ai_env["state_dir"]

    compact = {
        "name": "same_name",
        "combine": "raw_weighted",
        "factors": [{"name": "mom_base", "alias": "sig", "weight": 1, "params": {"window": 40}}],
    }
    explicit = {
        "schema_version": 1,
        "name": "same_name",
        "description": "",
        "combine": "raw_weighted",
        "winsorize": None,
        "neutralize": "none",
        "factors": [
            {"params": {"skip": 0, "window": 40}, "weight": 1.0, "alias": "sig", "name": "mom_base"}
        ],
    }
    prev = svc.preview_factor(dataset_id="mini-sp500", as_of="2024-01-08", factor_bundle=compact)
    sub1 = svc.submit_backtest(
        request_id="acc3-01",
        dataset_id="mini-sp500",
        preset_id="custom_factor",
        start_date="2024-01-08",
        end_date="2024-03-22",
        overrides={"top_k": 2},
        factor_bundle=compact,
    )
    assert sub1["factor_bundle_sha256"] == prev["factor_bundle_sha256"]

    # 展开默认值、打乱键序后以同一 request_id 重试 -> 命中幂等复用
    sub1_retry = svc.submit_backtest(
        request_id="acc3-01",
        dataset_id="mini-sp500",
        preset_id="custom_factor",
        start_date="2024-01-08",
        end_date="2024-03-22",
        overrides={"top_k": 2},
        factor_bundle=explicit,
    )
    assert sub1_retry["deduplicated"] is True
    assert sub1_retry["run_id"] == sub1["run_id"]

    # 改参复用同一 request_id -> REQUEST_ID_CONFLICT
    changed = {
        "name": "same_name",
        "combine": "raw_weighted",
        "factors": [
            {"name": "mom_base", "alias": "sig", "weight": 1.0, "params": {"window": 50, "skip": 0}}
        ],
    }
    with pytest.raises(AIPluginError) as conflict:
        svc.submit_backtest(
            request_id="acc3-01",
            dataset_id="mini-sp500",
            preset_id="custom_factor",
            start_date="2024-01-08",
            end_date="2024-03-22",
            overrides={"top_k": 2},
            factor_bundle=changed,
        )
    assert conflict.value.code == AIPluginErrorCode.REQUEST_ID_CONFLICT

    sub2 = svc.submit_backtest(
        request_id="acc3-02",
        dataset_id="mini-sp500",
        preset_id="custom_factor",
        start_date="2024-01-08",
        end_date="2024-03-22",
        overrides={"top_k": 2},
        factor_bundle=changed,
    )
    with RunWorker(state_dir=state_dir) as worker:
        while worker.process_one():
            pass

    info1 = svc.get_run(sub1["run_id"])
    assert info1["factor_bundle_sha256"] == prev["factor_bundle_sha256"]
    manifest1 = json.loads((state_dir / "runs" / sub1["run_id"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest1["factor_bundle_sha256"] == prev["factor_bundle_sha256"]

    # 取出 get_run 返回的 factor_bundle 以新 request_id 复跑 -> 结果一致
    rerun = svc.submit_backtest(
        request_id="acc3-rerun",
        dataset_id="mini-sp500",
        preset_id="custom_factor",
        start_date="2024-01-08",
        end_date="2024-03-22",
        overrides={"top_k": 2},
        factor_bundle=info1["factor_bundle"],
    )
    with RunWorker(state_dir=state_dir) as worker:
        while worker.process_one():
            pass
    assert svc.get_run(rerun["run_id"])["summary"] == info1["summary"]

    # 同名同权重不同算子参数的 compare_runs 必须列出 factor_bundle 差异
    cmp_res = svc.compare_runs([sub1["run_id"], sub2["run_id"]])
    bundle_diff = next(d for d in cmp_res["config_diff"] if d["field"] == "factor_bundle")
    assert bundle_diff["values"][sub1["run_id"]]["factors"][0]["params"]["window"] == 40
    assert bundle_diff["values"][sub2["run_id"]]["factors"][0]["params"]["window"] == 50

    # 模拟旧版历史 manifest.json (无 schema_version / factor_bundle_sha256 / neutralize, 含 output_name)
    legacy_sub = svc.submit_backtest(
        request_id="acc3-legacy",
        dataset_id="mini-sp500",
        preset_id="mom_12_1",
        start_date="2024-01-08",
        end_date="2024-03-22",
        overrides={"top_k": 2},
    )
    with RunWorker(state_dir=state_dir) as worker:
        while worker.process_one():
            pass
    legacy_manifest_path = state_dir / "runs" / legacy_sub["run_id"] / "manifest.json"
    legacy_manifest = json.loads(legacy_manifest_path.read_text(encoding="utf-8"))
    legacy_manifest.pop("factor_bundle_sha256", None)
    legacy_manifest["factor_bundle"] = {
        "combine": "raw_weighted",
        "description": "legacy",
        "factors": [
            {
                "alias": "mom_12_1",
                "name": "mom_12_1",
                "output_name": "mom_12_1",
                "params": {},
                "weight": 1.0,
            }
        ],
        "name": "mom_12_1",
    }
    legacy_manifest_path.write_text(json.dumps(legacy_manifest), encoding="utf-8")
    legacy_info = svc.get_run(legacy_sub["run_id"])
    assert legacy_info["factor_bundle_sha256"] is None
    cmp_legacy = svc.compare_runs([legacy_sub["run_id"], sub1["run_id"]])
    assert cmp_legacy["comparable"] is True
