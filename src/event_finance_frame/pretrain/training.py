"""Notebook 入口, 预热测速与正式训练共享同一个优化步骤"""

import hashlib
import json
import math
import os
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .data import FEATURES, LENGTH, MarketData
from .model import FinanceTransformer, multitask_loss


class _Runtime:
    def __init__(self, kind, rank, work):
        self.kind = kind
        self.rank, self.world = rank, 1
        self.device = torch.device("cpu")
        if kind == "xla":
            import torch_xla
            import torch_xla.core.xla_model as xm
            import torch_xla.runtime as xr

            self.xla, self.xm = torch_xla, xm
            self.device = torch_xla.device()
            self.rank, self.world = xr.global_ordinal(), xr.world_size()
            if xr.device_type() != "TPU":
                raise RuntimeError("XLA 未连接到 TPU, 请检查 Notebook 加速器")
        elif kind == "tpu":
            dist.init_process_group(backend="tpu_dist")
            self.rank, self.world = dist.get_rank(), dist.get_world_size()
            self.device = torch.device("tpu")
        elif kind == "cuda":
            torch.cuda.set_device(rank)
            self.device = torch.device("cuda", rank)
            self.world = torch.cuda.device_count()
            if self.world > 1:
                dist.init_process_group(
                    "nccl",
                    init_method=(work / "group").as_uri(),
                    rank=rank,
                    world_size=self.world,
                )
        self.ddp = kind in ("cuda", "tpu") and self.world > 1
        self.scaler = torch.amp.GradScaler("cuda", enabled=kind == "cuda")

    def amp(self):
        if self.kind == "cpu":
            return nullcontext()
        dtype = torch.float16 if self.kind == "cuda" else torch.bfloat16
        return torch.autocast(self.kind, dtype=dtype)

    def update(self, opt):
        if self.kind == "xla":
            self.xm.optimizer_step(opt)
            self.xla.sync()
        else:
            self.scaler.step(opt)
            self.scaler.update()

    def sync(self):
        if self.kind == "xla":
            self.xla.sync(wait=True)
        elif self.kind == "tpu":
            torch.accelerator.synchronize()
        elif self.kind == "cuda":
            torch.cuda.synchronize()
        if self.ddp:
            dist.barrier()

    def metrics(self, totals, steps):
        scores = torch.stack(list(totals.values())) / (steps * self.world)
        if self.kind == "xla":
            scores = self.xm.all_reduce(self.xm.REDUCE_SUM, scores)
        elif self.ddp:
            dist.all_reduce(scores)
        values = scores.cpu().tolist()
        if not all(map(math.isfinite, values)):
            raise FloatingPointError("损失出现非有限值, 已停止训练")
        return dict(zip(totals, values))

    def save(self, path, state):
        tmp = path.with_suffix(".tmp")
        if self.kind == "xla":
            self.xm.save(state, str(tmp), global_master=True)
        elif self.rank == 0:
            torch.save(state, tmp)
        if self.rank == 0:
            tmp.replace(path)


class _Batches:
    """按轮打乱全体样本, 步号确定全局批次和掩码, 支持从任意整步重放"""

    def __init__(self, data, batch_size, seed, runtime):
        self.data, self.size, self.seed = data, batch_size, seed
        # 按连续的微批量切分, 改变设备数时, 专家均衡项仍由相同的样本组计算
        local = batch_size // runtime.world
        self.shard = slice(runtime.rank * local, (runtime.rank + 1) * local)
        self.epoch = -1

    def __call__(self, step):
        rng = np.random.default_rng([self.seed, step, 1])
        mask = rng.random((self.size, LENGTH), dtype=np.float32) < 0.15
        if self.data is None:
            x = rng.standard_normal((self.size, LENGTH, FEATURES), dtype=np.float32)
            y = rng.standard_normal((self.size, 5), dtype=np.float32)
            y[:, 4] = rng.integers(0, 3, self.size)
            x, y = torch.from_numpy(x[self.shard]), torch.from_numpy(y[self.shard])
        else:
            epoch, offset = divmod(step, max(1, len(self.data) // self.size))
            if epoch != self.epoch:
                self.epoch = epoch
                order = np.random.default_rng([self.seed, epoch]).permutation(
                    len(self.data)
                )
                self.order = (
                    np.resize(order, self.size) if len(order) < self.size else order
                )
            rows = self.order[offset * self.size : (offset + 1) * self.size]
            x, y = self.data[rows[self.shard]]
        return x, y, torch.from_numpy(mask[self.shard])


def _steps(net, opt, rt, batches, micro, start, count):
    train = opt is not None
    net.train(train)
    totals = {}
    with torch.set_grad_enabled(train):
        for step in range(start, start + count):
            x, y, mask = batches(step)
            accum = len(x) // micro
            if train:
                opt.zero_grad(set_to_none=True)
            for i in range(accum):
                part = slice(i * micro, (i + 1) * micro)
                inputs, labels, hidden = (v[part].to(rt.device) for v in (x, y, mask))
                sync_grad = not (train and rt.ddp and i < accum - 1)
                with nullcontext() if sync_grad else net.no_sync():
                    with rt.amp():
                        pred = net(inputs, hidden)
                        losses = multitask_loss(pred, inputs, labels, hidden)
                    if train:
                        rt.scaler.scale(losses["loss"] / accum).backward()
                losses["valid_fraction"] = (
                    torch.isfinite(inputs[:, :, 0]).float().mean()
                )
                for key, value in losses.items():
                    totals[key] = totals.get(key, 0) + value.detach() / accum
                if rt.kind == "xla" and (not train or i < accum - 1):
                    rt.xla.sync()
            if train:
                rt.update(opt)
    return rt.metrics(totals, count)


def _run(
    rt,
    *,
    root,
    model,
    batch_size,
    micro_batch,
    lr,
    seed,
    steps,
    warmup=0,
    output=None,
    save_every=250,
    resume=None,
    valid_steps=0,
):
    local = batch_size // rt.world
    micro = micro_batch
    if micro is None:
        micro = math.gcd(local, {"cpu": 4, "cuda": 8, "xla": 16, "tpu": 16}[rt.kind])
    if micro < 1 or batch_size % rt.world or local % micro:
        raise ValueError("全局 batch_size 必须是设备数乘 micro_batch 的正整数倍")
    torch.manual_seed(seed)
    raw = FinanceTransformer(model).to(rt.device)
    net = raw
    if rt.ddp:
        ids = [rt.rank] if rt.kind == "cuda" else None
        net = DistributedDataParallel(raw, device_ids=ids)
    opt = torch.optim.AdamW(raw.parameters(), lr=lr, foreach=False)
    train_data = MarketData(root) if root is not None else None
    batches = _Batches(train_data, batch_size, seed, rt)
    params = sum(p.numel() for p in raw.parameters())
    inactive = sum(
        6 * (block.ffn.up[0].numel() + block.ffn.down[0].numel())
        for block in raw.blocks
        if getattr(block, "sparse", False)
    )
    config = {
        "model": model,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "samples": len(train_data) if train_data else 0,
    }
    info = dict(
        **config,
        device=rt.kind,
        devices=rt.world,
        micro_batch=micro,
        parameters=params,
        active_parameters=params - inactive,
    )
    if rt.rank == 0:
        print(info, flush=True)

    if output is None:
        if warmup:
            _steps(net, opt, rt, batches, micro, 0, warmup)
        rt.sync()
        if rt.kind == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        stats = _steps(net, opt, rt, batches, micro, warmup, steps)
        rt.sync()
        elapsed = time.perf_counter() - start
        rate = steps * batch_size * LENGTH / elapsed
        info.update(
            steps=steps,
            warmup=warmup,
            seconds=elapsed,
            tokens_per_second=rate,
            valid_tokens_per_second=rate * stats["valid_fraction"],
            hours_per_500m=500_000_000 / rate / 3600,
            **stats,
        )
        if rt.kind == "cuda":
            info["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
        return info

    valid = (
        _Batches(MarketData(root, "valid"), batch_size, seed + 1, rt)
        if valid_steps
        else None
    )
    folder = Path(output) / f"{model}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / "last.pt"
    # 断点记录样本键和标签的摘要, 防止将同样行数的不同切分当成同一轮
    config["index_sha256"] = hashlib.sha256(train_data.samples).hexdigest()
    step = 0
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("断点的模型, 样本索引或训练设置不匹配")
        raw.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rt.scaler.load_state_dict(state["scaler"])
        step = state["step"]
        del state
        if step >= steps:
            raise ValueError("断点已达到目标总步数")
    elif last.exists():
        raise FileExistsError(f"{last} 已存在, 请传入 resume 或使用新目录")

    while step < steps:
        count = min(steps - step, save_every - step % save_every, 50 - step % 50)
        metrics = _steps(net, opt, rt, batches, micro, step, count)
        step += count
        row = {"step": step, "tokens": step * batch_size * LENGTH, "train": metrics}
        if step == steps or step % save_every == 0:
            if valid is not None:
                row["valid"] = _steps(net, None, rt, valid, micro, 0, valid_steps)
            rt.save(
                last,
                {
                    "config": config,
                    "step": step,
                    "model": raw.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": rt.scaler.state_dict(),
                },
            )
        if rt.rank == 0:
            with (folder / "metrics.jsonl").open("a") as log:
                print(json.dumps(row), file=log)
            status = f"{step}/{steps}  task_loss={metrics['task_loss']:.5f}"
            if "valid" in row:
                status += f"  valid={row['valid']['task_loss']:.5f}"
            print(status, flush=True)
    return dict(**info, **row, checkpoint=str(last))


def _worker(rank, kind, work, args):
    rt = _Runtime(kind, rank, work)
    try:
        result = _run(rt, **args)
        if rt.rank == 0:
            (work / "result.json").write_text(json.dumps(result))
    finally:
        if rt.ddp or rt.kind == "tpu":
            dist.destroy_process_group()


def _launch(device, **args):
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory).resolve()
        if device == "xla":
            import torch_xla

            torch_xla.launch(_worker, args=(device, work, args))
        elif device == "tpu":
            from torch.distributed.launcher.api import LaunchConfig, elastic_launch

            torch.tpu.distributed.set_tpu_launch_env()
            config = LaunchConfig(
                min_nodes=1,
                max_nodes=1,
                nproc_per_node=int(os.environ["WORLD_SIZE"]),
                rdzv_backend="c10d",
                rdzv_endpoint="localhost:0",
                max_restarts=0,
            )
            elastic_launch(config, _worker)(0, device, work, args)
        elif device == "cuda" and torch.cuda.device_count() > 1:
            torch.multiprocessing.spawn(
                _worker, (device, work, args), nprocs=torch.cuda.device_count()
            )
        elif device in ("cpu", "cuda"):
            _worker(0, device, work, args)
        else:
            raise ValueError("device 可选 xla, tpu, cuda, cpu")
        return json.loads((work / "result.json").read_text())


def benchmark(
    root=None,
    *,
    model="dense_s",
    device="xla",
    batch_size=256,
    micro_batch=None,
    lr=3e-4,
    seed=42,
    steps=200,
    warmup=10,
):
    """用独立随机初始化的模型做真实反向和 AdamW 更新, 不写训练断点

    Args:
        root: prepare 导出目录, 默认用合成数据只测计算流程
        model: dense_s, moe_s, dense_l 或 moe_l, 默认 dense_s
        device: 默认 xla 使用 PyTorch/XLA, tpu 使用 TorchTPU, cuda 使用全部可见 GPU, cpu 用于本地检查
        batch_size: 每步全局样本数, 默认 256
        micro_batch: 单设备单次前向样本数, 默认按设备选取可整除值
        lr: AdamW 学习率, 默认 0.0003
        seed: 初始化, 抽样和掩码种子, 默认 42
        steps: 计时的优化步数, 默认 200
        warmup: 不计入吞吐的预热步数, 默认 10

    Returns:
        字典, 含总参数量和每个位置激活参数量, 设备数, 耗时秒数, 每秒总位置数及非缺失位置数,
        5 亿位置预计小时数和平均任务损失, 合成数据的 samples 为 0

    Raises:
        ValueError: 步数或批量不合法
        FloatingPointError: 损失非有限

    Example:
        >>> stats = benchmark(device="cpu", batch_size=1, warmup=0, steps=1)  # doctest: +ELLIPSIS
        {'model': 'dense_s', ...}
        >>> stats["parameters"]
        4731662
    """
    if steps < 1 or warmup < 0 or batch_size < 1:
        raise ValueError("需要正的步数和批量, 预热步数不能为负")
    return _launch(
        device,
        root=root,
        model=model,
        batch_size=batch_size,
        micro_batch=micro_batch,
        lr=lr,
        seed=seed,
        steps=steps,
        warmup=warmup,
    )


def train(
    root,
    *,
    model="dense_s",
    device="xla",
    batch_size=256,
    micro_batch=None,
    lr=3e-4,
    seed=42,
    tokens=500_000_000,
    steps=None,
    output="checkpoints",
    save_every=250,
    resume=None,
    valid_steps=8,
):
    """从头训练或接续断点, 只读取训练和验证分段

    Args:
        root: prepare 导出目录, 必须有真实训练样本
        model: dense_s, moe_s, dense_l 或 moe_l, 默认 dense_s
        device: 默认 xla 使用 PyTorch/XLA, tpu 使用 TorchTPU, cuda 使用全部可见 GPU, cpu 用于本地检查
        batch_size: 全局批量, 默认 256, 须为设备数乘 micro_batch 的整数倍
        micro_batch: 单设备每次前向样本数, 默认自动选择并累积梯度
        lr: AdamW 学习率, 默认 0.0003
        seed: 模型和抽样种子, 默认 42
        tokens: 默认 5 亿个输入位置, 含分钟缺口, 向上取整到完整步
        steps: 指定时覆盖 tokens, 含已经训练的步数
        output: 默认写入 checkpoints 下的模型名与种子子目录
        save_every: 默认每 250 步及结束时保存 last.pt
        resume: 已有断点路径, 默认从零开始
        valid_steps: 每次存档时用固定的验证批次评估, 默认 8, 设为 0 跳过

    Returns:
        字典, 含累计步数, 位置数, 最后一个记录区间的训练指标, 验证指标和断点路径
        样本不足一批时循环取样, 正常训练每轮打乱并舍弃不足一批的尾部

    Raises:
        ValueError: 步数或批量不合法, 断点与设置不符
        FileExistsError: 输出目录已有同名断点且未指定续训
        FloatingPointError: 损失非有限

    Example:
        >>> from tempfile import TemporaryDirectory
        >>> from event_finance_frame.pretrain import prepare
        >>> with TemporaryDirectory() as root:  # doctest: +SKIP
        ...     _ = prepare(root, tickers=["AAPL"])
        ...     result = train(root, device="cpu", batch_size=1, steps=1, output=root)
        ...     assert result["tokens"] == 512
    """
    if (
        root is None
        or output is None
        or batch_size < 1
        or save_every < 1
        or valid_steps < 0
    ):
        raise ValueError("请提供真实数据目录和有效批量, 存档与验证设置")
    if steps is None:
        steps = math.ceil(tokens / (batch_size * LENGTH))
    if steps < 1:
        raise ValueError("目标步数必须为正")
    return _launch(
        device,
        root=root,
        model=model,
        batch_size=batch_size,
        micro_batch=micro_batch,
        lr=lr,
        seed=seed,
        steps=steps,
        output=output,
        save_every=save_every,
        resume=resume,
        valid_steps=valid_steps,
    )
