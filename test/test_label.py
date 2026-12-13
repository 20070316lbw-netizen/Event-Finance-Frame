from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from event_finance_frame.label import _end_date, label_future_return


def test_end_date_skips_closed_days_and_handles_unsorted_calendar() -> None:
    # 故意打乱日历顺序并包含休市日
    cal = pd.DataFrame(
        {
            "date": ["2024-01-08", "2024-01-06", "2024-01-05", "2024-01-07", "2024-01-04"],
            "is_open": [True, False, True, False, True],
        }
    )
    df = pd.DataFrame(
        {
            "date": ["2024-01-04", "2024-01-05", "2024-01-06", "2024-01-08", "2024-01-09"]
        }
    )

    h1 = _end_date(df, cal, horizon=1)
    assert h1.iloc[0] == pd.Timestamp("2024-01-05")
    assert h1.iloc[1] == pd.Timestamp("2024-01-08")  # 跳过周末 01-06 和 01-07
    assert pd.isna(h1.iloc[2])  # 休市日不在开盘日索引中
    assert pd.isna(h1.iloc[3])  # 超出日历末尾
    assert pd.isna(h1.iloc[4])  # 未知日期

    h2 = _end_date(df, cal, horizon=2)
    assert h2.iloc[0] == pd.Timestamp("2024-01-08")
    assert pd.isna(h2.iloc[1])


def test_label_future_return_isolates_tickers_preserves_index_and_handles_missing() -> None:
    cal = pd.DataFrame(
        {
            "date": [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5), date(2024, 1, 6)],
            "is_open": [True, True, True, True, False],
        }
    )
    # A 连续四个交易日; B 缺少 2024-01-03 行情, 模拟停牌/缺值
    df = pd.DataFrame(
        {
            "date": [
                "2024-01-02",
                "2024-01-03",
                "2024-01-04",
                "2024-01-05",
                "2024-01-02",
                "2024-01-04",
                "2024-01-05",
            ],
            "ticker": ["A", "A", "A", "A", "B", "B", "B"],
            "adj_close": [100.0, 110.0, 121.0, 133.1, 200.0, 220.0, 242.0],
            "close": [50.0, 60.0, 75.0, 90.0, 100.0, 110.0, 132.0],
        },
        index=[10, 20, 30, 40, 50, 60, 70],
    )

    ret1 = label_future_return(df, cal, horizon=1)
    assert ret1.name == "future_return"
    assert ret1.index.tolist() == [10, 20, 30, 40, 50, 60, 70]
    assert ret1.loc[10] == pytest.approx(0.1)
    assert ret1.loc[20] == pytest.approx(0.1)
    assert ret1.loc[30] == pytest.approx(0.1)
    assert pd.isna(ret1.loc[40])
    assert pd.isna(ret1.loc[50])  # B 在 2024-01-03 缺失目标日行情
    assert ret1.loc[60] == pytest.approx(0.1)
    assert pd.isna(ret1.loc[70])

    ret2 = label_future_return(df, cal, horizon=2, col="close")
    assert ret2.loc[10] == pytest.approx(0.5)   # 75 / 50 - 1
    assert ret2.loc[20] == pytest.approx(0.5)   # 90 / 60 - 1
    assert pd.isna(ret2.loc[30])
    assert ret2.loc[50] == pytest.approx(0.1)   # B: 110 / 100 - 1
    assert pd.isna(ret2.loc[60])


def test_label_future_return_date_types_and_empty_input() -> None:
    cal = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "is_open": [True, True],
        }
    )
    df_date = pd.DataFrame(
        {
            "date": [date(2024, 1, 2), pd.Timestamp("2024-01-03")],
            "ticker": ["AAPL", "AAPL"],
            "adj_close": [100.0, 105.0],
        }
    )
    out = label_future_return(df_date, cal, horizon=1)
    assert out.iloc[0] == pytest.approx(0.05)
    assert pd.isna(out.iloc[1])

    empty_df = pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns]"),
            "ticker": pd.Series(dtype="string"),
            "adj_close": pd.Series(dtype="float64"),
        },
        index=pd.Index([], name="row_id"),
    )
    empty_out = label_future_return(empty_df, cal, horizon=1)
    assert empty_out.empty
    assert empty_out.name == "future_return"
    assert empty_out.index.equals(empty_df.index)
