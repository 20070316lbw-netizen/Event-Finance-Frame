def mlp(n_features, hidden=16):
    """构建单隐层 ReLU 回归网络

    Args:
        n_features: 输入特征数, 正整数
        hidden: 隐层宽度, 默认 16

    Returns:
        torch.nn.Sequential, 输入 (样本数, 特征数), 输出 (样本数, 1), 不处理缺失值

    Raises:
        RuntimeError: 层维度为负

    Example:
        >>> mlp(6)[0].weight.shape
        torch.Size([16, 6])
    """
    from torch import nn

    return nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, 1))
