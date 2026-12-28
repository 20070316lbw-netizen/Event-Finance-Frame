"""实验 0001 全流程一键复现脚本"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
ROOT_DIR = PAPER_DIR.parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

import audit_before_ppt
from src.benchmark import run_benchmark
from src.data import build_results_db
from src.exp_1_terminal_and_horizons import run_exp_1
from src.exp_2_path_conformal import run_exp_2
from src.exp_3_first_passage_survival import run_exp_3
from src.exp_4_placebo_and_robustness import run_exp_4
from src.exp_5_economic_value import run_exp_5
from src.make_latex_tables import generate_all_tables
from src.matched import run_matched
from src.permutation import permutation_controls

from event_finance_frame.db import get_duckdb
from src import RESULTS_DB


def main() -> None:
    """按顺序执行 0001 数据构建, 实验 1 至 5, R 论文图表绘制, LaTeX 制表与 PDF 编译

    Args:
        None

    Returns:
        None

    Raises:
        subprocess.CalledProcessError: R 绘图或 LaTeX 编译失败

    Example:
        >>> # uv run python papers/0001/run.py
        >>> True
        True
    """
    t0 = time.perf_counter()
    print("[1/8] 构建 0001 PIT 数据底座并审计样本边界...", flush=True)
    audit = build_results_db()
    print(
        f"  pit={audit['pit_panel_rows']}, complete={audit['complete_panel_rows']}, "
        f"eval={audit['eval_complete_rows']} ({audit['eval_trading_days']}d x {audit['eval_tickers']} tickers)",
        flush=True,
    )

    with get_duckdb(RESULTS_DB, read_only=False) as con:
        print("[2/8] 运行实验 1: 终点区间预测, 多期限衰减与校准 Pareto 前沿...", flush=True)
        r1 = run_exp_1(con)
        print(f"  Exp1: {r1}", flush=True)

        print("[3/8] 运行实验 2: 路径安全共形前沿, 直接路径建模与置信水平敏感性...", flush=True)
        r2 = run_exp_2(con)
        print(f"  Exp2: {r2}", flush=True)

        print("[4/8] 运行实验 3: 5 分钟精确首次触界, 监控敏感性, KM/ABM 与竞争风险...", flush=True)
        r3 = run_exp_3(con)
        print(f"  Exp3: {r3}", flush=True)

        print("[5/8] 运行实验 4: 八大类安慰剂, 严格截止日, 冻结切分与 2014-2021 历史验证...", flush=True)
        r4 = run_exp_4(con)
        print(f"  Exp4: {r4}", flush=True)

        print("[6/8] 运行实验 5: 五相位目标波动率组合与持有期内止损叠加回测...", flush=True)
        r5 = run_exp_5(con)
        print(f"  Exp5: {r5}", flush=True)

        permutation_controls(con)
        run_matched(con)
        run_benchmark(con)

    audit_before_ppt.main()
    if (ROOT_DIR / "data" / "companyfacts").is_dir():
        import companyfacts_audit
        from src.calendar_revision import audit
        companyfacts_audit.main()
        audit()
    print("[7/8] 生成英文论文级 R 图表与自动化 LaTeX 三线表...", flush=True)
    subprocess.run(
        ["Rscript", str(PAPER_DIR / "src" / "plot_figures.R")],
        cwd=ROOT_DIR,
        check=True,
    )
    generate_all_tables()

    print("[8/8] 编译英文投稿手稿 PDF...", flush=True)
    subprocess.run(
        ["bash", str(PAPER_DIR / "src" / "build_paper.sh")],
        cwd=PAPER_DIR / "paper",
        check=True,
    )
    print(f"全部流程复现完成, 总耗时 {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
