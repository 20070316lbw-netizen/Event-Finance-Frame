import multiprocessing

import pandas as pd
import pytest

from event_finance_frame.models import baseline, kernel, linear, tree
from event_finance_frame.preprocessing import order_quantiles


def test_native_estimators():
    assert linear.Ridge(alpha=100).alpha == 100
    assert tree.LGBMRegressor(objective="quantile").objective == "quantile"
    assert baseline.DummyRegressor().fit([[0], [1]], [0, 2]).predict([[2]]).item() == 1
    assert linear.QuantileRegressor(quantile=0.9).quantile == 0.9
    x, y = [[0], [1], [2], [3]], [0, 1, 2, 3]
    for model in (
        linear.Lasso(alpha=0.01),
        linear.ElasticNet(alpha=0.01),
        linear.HuberRegressor(),
        tree.RandomForestRegressor(n_estimators=5, random_state=0),
        tree.ExtraTreesRegressor(n_estimators=5, random_state=0),
        tree.HistGradientBoostingRegressor(max_iter=5),
        kernel.KNeighborsRegressor(n_neighbors=2),
        kernel.KernelRidge(),
        kernel.SVR(),
    ):
        assert model.fit(x, y).predict(x).shape == (4,)


def test_quantiles_keep_raw_predictions_and_index():
    raw = pd.DataFrame(
        {"raw_lower": [0.9, None], "raw_median": [0.5, 0.5], "raw_upper": [0.1, 0.1]},
        index=[9, 4],
    )
    pred = order_quantiles(raw)
    assert pred.index.equals(raw.index)
    assert pred.loc[9].tolist() == pytest.approx([0.9, 0.5, 0.1, 0.1, 0.5, 0.9])
    assert pred.loc[4, ["lower", "median", "upper"]].isna().all()


def test_torch_training():
    # 隔离 Torch 与路线 C 的多线程 LightGBM 运行环境
    process = multiprocessing.get_context("spawn").Process(target=_check_networks)
    process.start()
    process.join()
    assert process.exitcode == 0


def _check_networks():
    from functools import partial

    import torch

    from event_finance_frame.loss import pinball_loss
    from event_finance_frame.models import neural
    from event_finance_frame.train import train_torch

    x = torch.tensor([[0.0], [1.0], [2.0]])
    y = torch.tensor([0.0, 1.0, 2.0])
    for build in (linear.torch_linear, neural.mlp, neural.deep_mlp):
        for loss in (torch.nn.MSELoss(), partial(pinball_loss, q=0.9)):
            torch.manual_seed(42)
            model = build(1)
            assert model(x).shape == (3, 1)
            before = model(x).detach()
            optimizer = torch.optim.Adam(model.parameters())
            train_torch(model, x, y, optimizer, loss, epochs=2, batch_size=2)
            assert not torch.equal(model(x), before)
    assert pinball_loss(torch.zeros(1), torch.ones(1), 0.9).item() == pytest.approx(0.9)
    with pytest.raises(ValueError):
        train_torch(model, x, y[:, None], optimizer, loss)
