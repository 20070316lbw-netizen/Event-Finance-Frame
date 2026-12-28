import duckdb
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from event_finance_frame.pretrain import (
    PRESETS,
    FinanceTransformer,
    MarketData,
    benchmark,
    multitask_loss,
    prepare,
    train,
)
from event_finance_frame.pretrain.model import _Experts
from event_finance_frame.pretrain.training import _Batches


@pytest.fixture
def market(tmp_path):
    daily = tmp_path / "daily.duckdb"
    minute = tmp_path / "minute.duckdb"
    with duckdb.connect(str(daily)) as db:
        db.execute("""
            create table market_calendar as
            select d::date as date, isodow(d) <= 5 as is_open
            from generate_series(date '2021-01-01', date '2024-01-22', interval 1 day) t(d);
            create table sp500_index as
            select date, 1000.0::double as close from market_calendar where is_open;
            create table prices as
            with px as (
                select date, 100 * exp(row_number() over(order by date) * 0.001) as c
                from sp500_index
            )
            select date, 'A' as ticker, c as open, c as high, c as low,
                   c as close, c as adj_close, 100 as volume from px
        """)
    with duckdb.connect(str(minute)) as db:
        db.execute("""
            create table bars_1m_in_index as
            select d::date + tm as datetime, 'A' as ticker, 100 as open,
                   101 as high, 99 as low, p as close, 100 as volume
            from generate_series(date '2023-12-18', date '2024-01-22', interval 1 day) t(d)
            cross join (values (time '10:49', 97), (time '10:50', 100),
                               (time '15:59', 101), (time '16:00', 110)) b(tm, p)
        """)
    return {
        "daily_db": daily,
        "minute_db": minute,
        "start": "2023-12-18",
        "valid_from": "2024-01-01",
        "test_from": "2024-01-15",
        "horizon": 2,
    }


def test_windows_targets_and_purge(market, tmp_path):
    assert prepare(tmp_path, **market) == {"train": 8, "valid": 8, "test": 4}
    data = MarketData(tmp_path)
    assert data.samples["label_end"].max() < np.datetime64("2024-01-01")
    val = MarketData(tmp_path, "valid")
    assert val.samples["date"].min() == np.datetime64("2024-01-01")
    assert val.samples["label_end"].max() < np.datetime64("2024-01-15")
    x, y = data[0]
    assert x.shape == (512, 5)
    # 上月 22 个交易日, 上周 5 个交易日, 日频和分钟频的首尾
    np.testing.assert_allclose(
        x[[23, 75, 201, 202, -1], 0],
        [0.22, 0.125, 0.05, 0, np.log(1.01) * 1000],
        rtol=1e-3,
    )
    assert x[203:-1].isnan().all()
    np.testing.assert_allclose(y, [0.2, np.sqrt(0.02), 0.1, 0.2, 1], rtol=1e-6)


def test_future_cannot_change_input(market, tmp_path):
    prepare(tmp_path, **market)
    with duckdb.connect(str(market["daily_db"])) as db:
        db.execute(
            "update prices set adj_close=adj_close*1.1 where date > '2023-12-18'"
        )
    prepare(tmp_path / "other", **market)
    x, y = MarketData(tmp_path)[0]
    other_x, other_y = MarketData(tmp_path / "other")[0]
    torch.testing.assert_close(x, other_x, equal_nan=True)
    assert other_y[0] > y[0]


@pytest.mark.parametrize("concentrated", [True, False])
def test_top_two_matches_explicit_experts(concentrated):
    # 极端时每个位置都进入同两个专家
    layer = _Experts(8)
    x = torch.randn(2, 512, 8)
    if concentrated:
        x = x[0, 0].expand_as(x)
    x.requires_grad_()
    out, _, _ = layer(x, torch.ones(x.shape[:2], dtype=torch.bool))
    logits = layer.router(x)
    weights, ids = (logits - logits.mean(1, keepdim=True)).softmax(-1).topk(2)
    gates = torch.zeros_like(x).scatter(
        -1, ids, weights / weights.sum(-1, keepdim=True)
    )
    ref = sum(
        (F.gelu(x @ layer.up[i]) @ layer.down[i]) * gates[:, :, i : i + 1]
        for i in range(8)
    )
    torch.testing.assert_close(out, ref)
    params = (x, *layer.parameters())
    actual = torch.autograd.grad(out.square().mean(), params)
    expected = torch.autograd.grad(ref.square().mean(), params)
    torch.testing.assert_close(actual, expected)


def test_presets():
    with torch.device("meta"):
        counts = {
            key: sum(p.numel() for p in FinanceTransformer(key).parameters())
            for key in PRESETS
        }
    assert counts == {
        "dense_s": 4_731_662,
        "moe_s": 14_181_134,
        "dense_l": 25_196_046,
        "moe_l": 75_560_462,
        "ant_l": 24_982_798,
    }


def test_mask_missing_and_quantiles(monkeypatch):
    monkeypatch.setitem(PRESETS, "tiny", (16, 1, True))
    net = FinanceTransformer("tiny")
    x = torch.randn(2, 512, 5)
    x[:, -3:] = torch.nan
    mask = torch.zeros(2, 512, dtype=torch.bool)
    mask[:, :30] = True
    mask[:, -1] = True
    out = net(x, mask)
    other = x.clone()
    other[:, :30] += 10
    torch.testing.assert_close(net(other, mask)["embedding"], out["embedding"])
    assert (out["returns"].diff() >= 0).all()
    assert (out["path"][:, 0] <= out["returns"][:, 0]).all()
    assert (out["path"][:, 1] >= out["returns"][:, -1]).all()
    losses = multitask_loss(out, x, torch.zeros(2, 5), mask)
    losses["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_batch_shards(market, tmp_path):
    from types import SimpleNamespace

    prepare(tmp_path, **market)
    data = MarketData(tmp_path)
    data.samples = data.samples.copy()
    data.samples["target"][:, 0] = np.arange(len(data))
    workers = [
        _Batches(data, 4, 42, SimpleNamespace(rank=r, world=2)) for r in range(2)
    ]
    seen = [w(i)[1][:, 0] for i in range(2) for w in workers]
    assert torch.cat(seen).sort().values.tolist() == list(range(len(data)))
    single = _Batches(data, 4, 42, SimpleNamespace(rank=0, world=1))
    for step in (0, 1):
        shards = [w(step) for w in workers]
        for parts, ref in zip(zip(*shards), single(step)):
            torch.testing.assert_close(torch.cat(parts), ref, equal_nan=True)


def test_benchmark_and_resume(market, tmp_path, monkeypatch):
    monkeypatch.setitem(PRESETS, "tiny", (16, 1, False))
    prepare(tmp_path, **market)
    kw = {
        "root": tmp_path,
        "device": "cpu",
        "model": "tiny",
        "batch_size": 2,
        "micro_batch": 1,
    }
    stats = benchmark(**kw, steps=1, warmup=1)
    assert stats["tokens_per_second"] > stats["valid_tokens_per_second"] > 0
    assert not list(tmp_path.rglob("*.pt"))
    kw["valid_steps"] = 1
    first = train(**kw, steps=1, output=tmp_path)
    resumed = train(**kw, steps=3, output=tmp_path, resume=first["checkpoint"])
    full = train(**kw, tokens=3072, output=tmp_path / "full")
    assert resumed["tokens"] == full["tokens"] == 3072
    assert resumed["valid"] == full["valid"]
    for key in ("model", "optimizer"):
        a, b = [
            torch.load(r["checkpoint"], weights_only=True)[key] for r in (resumed, full)
        ]
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_ant_l_multitask_gradients(monkeypatch):
    monkeypatch.setitem(PRESETS, "ant_l", (16, 3, False))
    model = FinanceTransformer("ant_l")
    x = torch.randn(2, 512, 5)
    x[:, -20:] = torch.nan
    mask = torch.rand(2, 512) < 0.15
    pred = model(x, mask)
    losses = multitask_loss(pred, x, torch.zeros(2, 5), mask)
    losses["loss"].backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
