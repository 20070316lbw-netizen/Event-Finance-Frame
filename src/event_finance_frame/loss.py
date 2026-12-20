import torch


def pinball_loss(pred, target, q):
    """计算可反向传播的平均分位数损失

    Args:
        pred: 一维预测 Tensor
        target: 等长真实值 Tensor, 与预测同单位
        q: 分位点, 介于 0 和 1 之间

    Returns:
        标量 Tensor, 单位同目标, 空输入或缺失值产生 NaN

    Raises:
        ValueError: 分位点越界或形状不同

    Example:
        >>> pinball_loss(torch.zeros(2), torch.tensor([1., -1.]), 0.1).item()
        0.5
    """
    if not 0 < q < 1 or pred.shape != target.shape:
        raise ValueError("分位点应在 (0, 1) 内且预测与目标形状应一致")
    error = target - pred
    return torch.maximum(q * error, (q - 1) * error).mean()
