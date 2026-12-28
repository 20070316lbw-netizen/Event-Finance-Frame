"""相同注意力与预测头下对照全连接 FFN 和稀疏专家 FFN"""

import torch
import torch.nn.functional as F
from torch import nn

from ..loss import pinball_loss
from .data import FEATURES, LENGTH, LENGTHS

PRESETS = {
    "dense_s": (256, 6, False),
    "moe_s": (256, 6, True),
    "dense_l": (512, 8, False),
    "moe_l": (512, 8, True),
    "ant_l": (512, 6, False),
}


class _Experts(nn.Module):
    """按专家打包 Top-2 路由, 只补齐块尾, 不丢弃超出平均容量的路由"""

    def __init__(self, width):
        super().__init__()
        self.router = nn.Linear(width, 8, bias=False)
        self.up = nn.Parameter(torch.empty(8, width, 2 * width))
        self.down = nn.Parameter(torch.empty(8, 2 * width, width))
        for weight in (self.up, self.down):
            bound = weight.size(1) ** -0.5
            nn.init.uniform_(weight, -bound, bound)

    def forward(self, x, valid):
        b, n, d = x.shape
        # 消除整条序列共有的专家偏好, 只用该样本的有效历史
        logits = self.router(x).float()
        visible = valid.unsqueeze(-1)
        center = (logits * visible).sum(1, keepdim=True) / visible.sum(1, keepdim=True)
        probs = (logits - center).softmax(-1)
        scores, ids = probs.topk(2, dim=-1)
        scores = scores / scores.sum(-1, keepdim=True)
        assigned = (ids.reshape(-1, 1) == torch.arange(8, device=x.device)).long()
        counts = assigned.sum(0)

        # 专家各占整数块, 8 个专家向上取整最多多用 7 块, 图形状与路由分布无关
        size = max(128, 2 * b * n // 32)
        blocks = (2 * b * n + size - 1) // size + 7
        ends = ((counts + size - 1) // size).cumsum(0)
        block_id = torch.arange(blocks, device=x.device)
        owner = (block_id[:, None] >= ends[:-1]).sum(-1)
        start = F.pad(ends[:-1], (1, 0)) * size
        rank = assigned.cumsum(0) - 1
        slots = ((start + rank) * assigned).sum(-1)

        tokens = x.reshape(-1, d).repeat_interleave(2, dim=0)
        packed = x.new_zeros((blocks * size, d)).index_copy(0, slots, tokens)
        hidden = torch.bmm(packed.view(blocks, size, d), self.up.index_select(0, owner))
        out = torch.bmm(F.gelu(hidden), self.down.index_select(0, owner))
        routes = out.view(-1, d).index_select(0, slots).view(b, n, 2, d)
        mixed = (routes * scores.unsqueeze(-1)).sum(2)

        count = valid.float().sum().clamp_min(1)
        used = assigned.view(b, n, 2, 8).sum(2) * valid.unsqueeze(-1)
        usage = used.float().sum((0, 1)) / (2 * count)
        importance = (probs * valid.unsqueeze(-1)).sum((0, 1)) / count
        balance = 8 * (usage * importance).sum()
        return mixed, balance, usage.max()


class _Block(nn.Module):
    def __init__(self, width, sparse):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.norm2 = nn.LayerNorm(width)
        self.sparse = sparse
        self.ffn = (
            _Experts(width)
            if sparse
            else nn.Sequential(
                nn.Linear(width, width * 4, bias=False),
                nn.GELU(),
                nn.Linear(width * 4, width, bias=False),
            )
        )

    def forward(self, x, valid):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, 8, d // 8)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=valid[:, None, None, :]
        )
        x = x + self.out(attn.transpose(1, 2).reshape(b, n, d))
        z = self.norm2(x)
        if self.sparse:
            update, balance, peak_load = self.ffn(z, valid)
            return x + update, balance, peak_load
        return x + self.ffn(z), x.new_zeros(()), x.new_zeros(())


class FinanceTransformer(nn.Module):
    """从零初始化的多频双向编码器, 只在已知历史内部使用双向注意力"""

    def __init__(self, model="dense_s"):
        super().__init__()
        width, depth, sparse = PRESETS[model]
        self.input = nn.Linear(FEATURES, width)
        self.mask_token = nn.Parameter(torch.zeros(width))
        self.frequency = nn.Embedding(4, width)
        nn.init.normal_(self.frequency.weight, std=0.02)
        self.register_buffer(
            "freq",
            torch.arange(4).repeat_interleave(
                torch.tensor(LENGTHS), output_size=LENGTH
            ),
        )
        angles = torch.arange(LENGTH)[:, None] * 10000 ** (
            -torch.arange(0, width, 2) / width
        )
        self.register_buffer(
            "position", torch.stack((angles.sin(), angles.cos()), -1).flatten(1)
        )
        self.ant = model == "ant_l"
        if self.ant:
            from ..models.neural.ant import AntLayer

            self.blocks = nn.ModuleList(
                AntLayer(
                    width,
                    8,
                    8,
                    width * 4,
                    width // 4,
                    dropout=0.0,
                    use_cross_layer=i > 0,
                )
                for i in range(depth)
            )
        else:
            self.blocks = nn.ModuleList(_Block(width, sparse) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.reconstruct = nn.Linear(width, FEATURES)
        self.predict = nn.Linear(width, 9)

    def forward(self, x, mask=None):
        """编码历史, 对非缺失位置平均池化后同时预测四个未来目标

        Args:
            x: 浮点张量 [B, 512, 5], 月 24, 周 52, 日 126, 分钟 310, 段内从旧到新
                缺失分钟整行 NaN, 每条序列需有有效历史
            mask: 布尔张量 [B, 512], True 的内容不可见, 默认不遮盖

        Returns:
            字典含 embedding [B, D], reconstruction [B, 512, 5], returns [B, 3]
            (5%, 50%, 95% 分位), volatility [B], path [B, 2] (路径最小值 5% 和
            最大值 95% 分位), state [B, 3] 原始分数, balance 和 peak_load 标量
            收益, 波动和路径均为百分点, 重建只在有效的遮盖位置计分

        Raises:
            RuntimeError: 输入维度不匹配

        Example:
            >>> net = FinanceTransformer("dense_s")
            >>> net(torch.zeros(1, 512, 5))["returns"].shape
            torch.Size([1, 3])
        """
        valid = torch.isfinite(x[:, :, 0])
        z = self.input(torch.nan_to_num(x))
        if mask is not None:
            z = torch.where(mask.unsqueeze(-1), self.mask_token, z)
        z = z + self.position + self.frequency(self.freq)
        balance = peak_load = 0
        if self.ant:
            history = []
            for layer in self.blocks:
                z, _ = layer(z, history, key_padding_mask=~valid)
                history.append(z)
            balance = peak_load = z.new_zeros(())
        else:
            for block in self.blocks:
                z, cost, peak = block(z, valid)
                balance = balance + cost
                peak_load = peak_load + peak
        z = self.norm(z)
        pooled = (z * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        p = self.predict(pooled).float()
        # 用正的分位间距保证预测的路径区间包含终点区间
        mid = p[:, 0]
        low = mid - F.softplus(p[:, 1])
        high = mid + F.softplus(p[:, 2])
        return {
            "embedding": pooled,
            "reconstruction": self.reconstruct(z),
            "returns": torch.stack([low, mid, high], dim=1),
            "volatility": F.softplus(p[:, 3]),
            "path": torch.stack(
                [low - F.softplus(p[:, 4]), high + F.softplus(p[:, 5])], dim=1
            ),
            "state": p[:, 6:],
            "balance": balance / len(self.blocks),
            "peak_load": peak_load / len(self.blocks),
        }


def multitask_loss(pred, x, y, mask):
    """按任务平均后加权求和, 重建先在各样本被遮盖的有效位置取均值

    Args:
        pred: FinanceTransformer 输出字典
        x: 遮盖前输入 [B, 512, 5], 缺失分钟为 NaN
        y: 完整目标 [B, 5], 终点, 波动, 路径低高 (百分点) 和市场状态编号
        mask: 布尔张量 [B, 512], True 表示主动遮盖

    Returns:
        标量张量字典, loss 可直接反传, task_loss 不含均衡项, 另含各任务损失, 均衡项与逐层最忙专家份额均值
        没有有效遮盖时重建损失为零

    Raises:
        ValueError: 分位数预测与目标形状不匹配

    Example:
        >>> x, y = torch.zeros(1, 512, 5), torch.zeros(1, 5)
        >>> mask = torch.zeros(1, 512, dtype=torch.bool)
        >>> out = FinanceTransformer()(x, mask)
        >>> multitask_loss(out, x, y, mask)["reconstruction"].item()
        0.0
    """
    masked = mask & torch.isfinite(x[:, :, 0])
    error = F.huber_loss(
        pred["reconstruction"].float(), torch.nan_to_num(x), reduction="none"
    )
    recon = ((error.mean(-1) * masked).sum(1) / masked.sum(1).clamp_min(1)).mean()
    ret = (
        sum(
            pinball_loss(pred["returns"][:, i], y[:, 0], q)
            for i, q in enumerate((0.05, 0.5, 0.95))
        )
        / 3
    )
    vol = F.huber_loss(pred["volatility"], y[:, 1])
    path = (
        pinball_loss(pred["path"][:, 0], y[:, 2], 0.05)
        + pinball_loss(pred["path"][:, 1], y[:, 3], 0.95)
    ) / 2
    state = F.cross_entropy(pred["state"], y[:, 4].long())
    task_loss = 0.2 * (recon + ret + vol) + 0.25 * path + 0.15 * state
    return {
        "loss": task_loss + 0.01 * pred["balance"],
        "task_loss": task_loss,
        "reconstruction": recon,
        "returns": ret,
        "volatility": vol,
        "path": path,
        "state": state,
        "balance": pred["balance"],
        "peak_load": pred["peak_load"],
    }
