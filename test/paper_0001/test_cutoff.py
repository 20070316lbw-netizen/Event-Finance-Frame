"""截止日和输入文件的回归检查。"""

import json
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd
import pytest
import sec_snapshot
from src.horizons import FEATURES

from src import FILING_CUTOFF, RESULTS_DB, TABLES_DIR


def test_nested():
    assert [
        len(FEATURES[m])
        for m in ["Daily", "DailyMarketHF", "Base", "DailyClock", "BaseClock", "Filing"]
    ] == [15, 18, 39, 23, 47, 50]
    assert not any("intraday" in c for c in FEATURES["Daily"])
    for a, b in [
        ("Daily", "DailyMarketHF"),
        ("DailyMarketHF", "Base"),
        ("Base", "BaseClock"),
        ("BaseClock", "Filing"),
        ("Daily", "DailyClock"),
    ]:
        assert set(FEATURES[a]) < set(FEATURES[b])


def test_snapshot(tmp_path, monkeypatch):
    lab = tmp_path / "lab.duckdb"
    res = tmp_path / "r.duckdb"
    with duckdb.connect(str(lab)) as db:
        db.execute(
            "create table universe as select 'X' ticker, date '2020-01-01' snapshot_date, '0000123' cik"
        )
    with duckdb.connect(str(res)) as db:
        db.execute(
            "create table exp2_key_intervals as select 'X' ticker, date '2026-10-01' as date, date '2026-10-08' label_end, 2 filing_regime"
        )
    with ZipFile(tmp_path / "submissions.zip", "w") as z:
        a = {
            "form": ["10-K", "8-K"],
            "items": ["", "2.02,9.01"],
            "filingDate": ["2026-10-09", "2026-10-01"],
            "accessionNumber": ["late", "same"],
        }
        z.writestr("CIK0000000123.json", json.dumps({"filings": {"recent": a}}))
        a.update(
            form=["10-Q", "8-K"],
            filingDate=["2026-10-08", "2026-10-03"],
            accessionNumber=["q", "k"],
        )
        z.writestr("CIK0000000123-submissions-001.json", json.dumps(a))
    dest = tmp_path / "tables"
    dest.mkdir()
    for key, val in [("LAB_DB", lab), ("RESULTS_DB", res), ("TABLES_DIR", dest)]:
        monkeypatch.setattr(sec_snapshot, key, val)
    sec_snapshot.main()
    assert pd.read_csv(dest / "sec_snapshot_validation.csv").hits.tolist() == [1, 1]
    assert set(pd.read_parquet(tmp_path / "sec_snapshot.parquet").accession) == {
        "q",
        "k",
        "same",
    }


@pytest.mark.skipif(not RESULTS_DB.is_file(), reason="需要本地论文实验结果 results.duckdb")
def test_release():
    with duckdb.connect(str(RESULTS_DB), read_only=True) as db:
        for name, end in [
            ("complete_panel", "label_end_date"),
            ("exp1_oof_h5", "label_end"),
            ("exp2_dp_oof_h5", "label_end"),
            ("exp2_key_intervals", "label_end"),
        ]:
            assert (
                str(db.execute(f"select max({end})::date from {name}").fetchone()[0])
                == FILING_CUTOFF
            )
        assert db.execute(
            "select count(*),count(distinct (date,ticker)) from exp2_key_intervals join exp3_first_passage using(date,ticker)"
        ).fetchone() == (378509, 378509)
        for name in [
            "exp1_terminal_summary",
            "exp2_path_summary",
            "exp2_alpha_sensitivity",
            "exp5_path_risk_overlay",
        ]:
            assert db.execute(f"select min(n),max(n) from {name}").fetchone() == (
                378509,
                378509,
            )
    h = pd.read_csv(TABLES_DIR / "exp1_multi_horizon.csv")
    assert set(h.horizon) == {1, 5, 10, 21} and h.last_end.max() <= FILING_CUTOFF
    assert h.groupby("horizon").n.nunique().eq(1).all()
    assert h[h.horizon == 5].n.eq(378509).all()
    risk = pd.read_csv(TABLES_DIR / "matched_risk.csv")
    assert risk.groupby("model").size().eq(4).all()
    assert np.ptp(risk[risk.rule == "equal_width"].width) < 1e-9
    assert np.ptp(risk[risk.rule == "equal_stop_rate"].stop) < 1e-5
    assert risk[risk.rule == "equal_ES5"].ES_gap_bps.abs().max() < 1


def test_efron_tie_order():
    from lifelines import CoxPHFitter
    from src.cox_scores import daily_influence

    rng = np.random.default_rng(41)
    x = pd.DataFrame(rng.normal(size=(120, 3)), columns=list("abc"))
    times = rng.integers(1, 8, len(x))
    events = rng.random(len(x)) > 0.4
    dates = np.arange(len(x)) // 4
    fit = CoxPHFitter().fit(x.assign(dur=times, event=events), "dur", "event")
    delta = daily_influence(fit, x, times, events, dates)
    ix = rng.permutation(len(x))
    shuffled = daily_influence(fit, x.iloc[ix], times[ix], events[ix], dates[ix])
    np.testing.assert_allclose(delta, shuffled, atol=1e-12)
    np.testing.assert_allclose(delta.sum(0), 0, atol=1e-5)
