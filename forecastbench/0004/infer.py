"""Run from project root, resume completed chunks on restart."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from event_finance_frame.pretrain.data import MarketData
from event_finance_frame.pretrain.model import FinanceTransformer

OUT = Path("dist/oos_2026")
NAMES = ("dense_s", "moe_s", "dense_l")


@torch.inference_mode()
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    data = MarketData("dist/kaggle", "test")
    dates = data.samples["date"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    models = {}
    for name in NAMES:
        net = FinanceTransformer(name)
        state = torch.load(
            f"models/{name}-42/last.pt", map_location="cpu", weights_only=True
        )
        net.load_state_dict(state["model"])
        models[name] = net.eval().to(device)
        del state
    rng = np.random.default_rng(42)
    preview = np.concatenate(
        [
            rng.choice(np.flatnonzero(dates == d), 25, replace=False)
            for d in np.unique(dates)[::5]
        ]
    )
    rest = np.setdiff1d(np.arange(len(data)), preview)
    rest = rest[dates[rest].argsort()]
    print(device, len(data), len(preview), flush=True)
    for i, rows in enumerate([preview, *np.array_split(rest, 100)]):
        path = OUT / f"chunk_{i:03}.parquet"
        if path.exists():
            continue
        sample = data.samples[rows]
        frame = pd.DataFrame({k: sample[k] for k in ("ticker", "date", "label_end")})
        frame[["ret", "vol", "low", "high", "state"]] = sample["target"]
        frame["mom20"] = data.x[rows, 182:202, 0].astype(float).sum(1) * 2
        for name, net in models.items():
            batches = []
            for start in range(0, len(rows), 32):
                x, _ = data[rows[start : start + 32]]
                p = net(x.to(device))
                batches.append(
                    torch.cat(
                        [
                            p["returns"],
                            p["volatility"][:, None],
                            p["path"],
                            p["state"].argmax(1, keepdim=True),
                        ],
                        1,
                    )
                    .cpu()
                    .numpy()
                )
            frame[
                [
                    name + "_" + k
                    for k in ("q05", "q50", "q95", "vol", "low", "high", "state")
                ]
            ] = np.vstack(batches)
            print(i, name, flush=True)
        assert np.isfinite(frame.select_dtypes("number")).all().all()
        tmp = path.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(path)


if __name__ == "__main__":
    run()
