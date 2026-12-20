import pandas as pd
import pytest

from event_finance_frame.metrics import evaluate_point
from event_finance_frame.models import linear
from event_finance_frame.preprocessing import split_xy, time_split


def test_split_excludes_overlapping_labels():
    dates = pd.bdate_range("2023-01-02", periods=5)
    df = pd.DataFrame({"date": dates, "label_end": dates.shift(2)})
    df.loc[4, "label_end"] = pd.NaT
    train, test = time_split(df, "2023-01-05")
    assert train.index.tolist() == [0]
    assert test.index.tolist() == [3, 4]


def test_multi_target_prediction_without_labels():
    df = pd.DataFrame(
        {
            "feature_a": [0, 1, 0, 1],
            "feature_b": [0, 0, 1, 1],
            "y": [1, 3, 4, None],
            "z": [None, 2, 3, 5],
            "label_end": [None] * 4,
        }
    )
    features = ["feature_a", "feature_b"]
    models = {
        target: linear.LinearRegression().fit(*split_xy(df, target))
        for target in ["y", "z"]
    }
    assert [models["y"].intercept_, *models["y"].coef_] == pytest.approx([1, 2, 3])
    x = pd.DataFrame({"feature_b": [2, None], "feature_a": [1, 3]}, index=[7, 4])
    complete = x[features].dropna()
    pred = pd.DataFrame(
        {name: model.predict(complete) for name, model in models.items()},
        index=complete.index,
    ).reindex(x.index)
    assert pred.index.equals(x.index)
    assert pred.loc[7].tolist() == pytest.approx([9, 8])
    assert pred.loc[4].isna().all()


def test_rank_ic_averages_days_and_ignores_constant_sections():
    model = linear.LinearRegression(fit_intercept=False).fit([[1], [2]], [1, 2])
    df = pd.DataFrame(
        {
            "date": [1, 1, 2, 2, 2, 3, 3],
            "x": [1, 2, 3, 3, 4, 1, 1],
            "y": [1, 2, 2, 2, 1, 1, 2],
        }
    )
    pred = model.predict(df[["x"]].to_numpy())
    score = pd.Series(evaluate_point(df.date, df.y, pred))
    assert score.ic_days == 2
    assert score.rank_ic == pytest.approx(0)
    assert score.n == 7
    assert score.mae == pytest.approx(6 / 7)
    assert pd.isna(evaluate_point(df.date, df.assign(y=None).y, pred)["r2"])


def test_reject_target_as_feature():
    with pytest.raises(ValueError):
        split_xy(pd.DataFrame({"y": [1]}), "y", features=["y"])
