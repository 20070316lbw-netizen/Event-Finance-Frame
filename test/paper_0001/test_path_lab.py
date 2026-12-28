import duckdb
import numpy as np
import pandas as pd
import pytest
from live import _bars, _lookup
from src.path_lab import RESULTS_DB, _audit, _summary

from event_finance_frame.metrics.path import monitor_path


@pytest.mark.skipif(not RESULTS_DB.is_file(), reason="需要本地论文实验结果 results.duckdb")
def test_dates_and_baseline():
    with duckdb.connect(str(RESULTS_DB), read_only=True) as c:
        audit = _audit(c)
        assert audit.available_days.tolist() == [57, 63, 20, 21]
        assert audit.score.dt.strftime("%Y-%m-%d").tolist() == [
            "2023-07-03",
            "2022-12-19",
            "2022-10-18",
            "2022-08-19",
        ]
        old = c.table("exp2_key_intervals").df()
        assert (len(old), old.date.nunique(), old.ticker.nunique()) == (
            378509,
            816,
            507,
        )
        summary = _summary(old, ["m3_base_term", "m3_filing_em_ps"]).set_index(
            ["method", "group"]
        )
        base = summary.loc[("m3_base_term", "All")]
        assert base.returned_n == 30381
        assert round(base.terminal, 4) == 0.9003 and round(base.path, 4) == 0.8201
        filing = summary.loc["m3_filing_em_ps"]
        assert round(filing.loc["All", "path"], 4) == 0.8983
        assert round(filing.loc["All", "width"], 4) == 0.1464
        assert round(filing.loc["Event_Due", "path"], 4) == 0.9022


def test_touch():
    path = pd.DataFrame({"step": [0, 1, 2], "cum_rx": [-1, 1, -2]}, index=[1, 2, 3])
    sample, stats = monitor_path(path, -1, 1, 5)
    assert sample.touch.all() and sample.breach.tolist() == [False, False, True]
    assert stats["first_lower"] == 3


@pytest.mark.skipif(not RESULTS_DB.is_file(), reason="需要本地论文实验结果 results.duckdb")
def test_apple():
    row, hist, lo, hi = _lookup("AAPL", "2026-06-23", "M3_Filing", "term")
    assert hist.label_end.max() < row.date and hist.label_end.nunique() == 63
    path = _bars(row)
    assert path.cum_rx.idxmin() == 116
    np.testing.assert_allclose(
        [path.cum_rx.min(), path.cum_rx.iloc[-1]],
        [row.path_min_rx, row.actual],
        atol=1e-7,
    )
    for minutes, n in [(5, 395), (10, 200), (15, 135), (30, 70), (60, 40)]:
        sample, stats = monitor_path(path, lo, hi, minutes)
        assert len(sample) == n
        if minutes == 5:
            assert stats["first_lower"] == 82
            assert np.isclose(stats["depth"], lo - row.path_min_rx)


def test_midquarter_fit():
    from event_finance_frame.validation.windows import quarter_windows

    dates = pd.Series(pd.to_datetime(["2022-07-01", "2022-07-14", "2022-10-03"]))
    first, second = quarter_windows(dates, "2022-07-14")
    assert first[0] == dates[1] and first[1].tolist() == [False, True, False]
    assert second[0] == pd.Timestamp("2022-10-01")
