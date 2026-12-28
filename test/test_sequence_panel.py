import numpy as np
import pandas as pd

from event_finance_frame.metrics.point import daily_rank_ic
from event_finance_frame.preprocessing import consecutive_windows


def test_ticker_and_gap():
    panel = pd.DataFrame({"ticker": list("AAABBB"), "day_idx": [1, 2, 4, 5, 6, 7]})
    assert consecutive_windows(panel, 3).tolist() == [False] * 5 + [True]


def test_rank_ic():
    ic = daily_rank_ic([1, 1, 2, 2, 3], [1, 2, 1, 1, 2], [2, 1, 2, 1, 1])
    np.testing.assert_allclose(ic, [-1, np.nan, np.nan])
