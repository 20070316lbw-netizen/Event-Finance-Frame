"""Run as a single Kaggle notebook cell with the original private dataset."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from IPython.display import FileLink, display

root = Path("/kaggle/input/datasets/xfdxnm/kaggle-pretrain")
work = Path("/kaggle/working")
(wheel,) = root.glob("event_finance_frame-*.whl")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(wheel)],
    check=True,
)
from event_finance_frame.pretrain import benchmark, train

assert torch.cuda.device_count() == 2
cfg = {"model": "moe_l", "device": "cuda", "batch_size": 256, "seed": 42}
folder = work / "checkpoints" / "moe_l-42"
last = folder / "last.pt"
best = folder / "best.pt"
bench = work / "moe_l_speed.json"
rates = json.loads(bench.read_text()) if bench.exists() else {}
for m in [8, 16, 32, 64, 128]:
    if str(m) not in rates:
        try:
            r = benchmark(root, **cfg, micro_batch=m, warmup=3, steps=12)
        except Exception as e:
            if "out of memory" not in str(e).lower():
                raise
            break
        rates[str(m)] = r
        bench.write_text(json.dumps(rates, indent=2))
    r = rates[str(m)]
    print(
        m,
        r["valid_tokens_per_second"],
        r["peak_memory_gib"],
        r["hours_per_500m"],
        flush=True,
    )
    if (
        r["peak_memory_gib"]
        > 0.55 * torch.cuda.get_device_properties(0).total_memory / 2**30
    ):
        break
micro = int(max(rates, key=lambda k: rates[k]["valid_tokens_per_second"]))
print("selected", micro, flush=True)


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


step = load(last)["step"] if last.exists() else 0
score = load(best)["valid_loss"] if best.exists() else float("inf")
for end in [*range(250, 3815, 250), 3815]:
    if end <= step:
        continue
    result = train(
        root,
        **cfg,
        micro_batch=micro,
        steps=end,
        output=folder.parent,
        save_every=250,
        resume=last if last.exists() else None,
    )
    loss = result["valid"]["task_loss"]
    if loss < score:
        state = load(last)
        torch.save(
            {
                "model": state["model"],
                "config": state["config"],
                "step": end,
                "valid_loss": loss,
            },
            folder / "best.tmp",
        )
        (folder / "best.tmp").replace(best)
        score = loss
        del state
shutil.copy2(bench, folder / bench.name)
shutil.make_archive(str(work / "moe_l-42"), "zip", folder)
display(FileLink("moe_l-42.zip"))
