def deep_mlp(n_features, hidden=(64, 32), dropout=0.1):
    """构建多隐层 ReLU 回归网络, 每个隐层后接 Dropout

    Args:
        n_features: 输入特征数, 正整数
        hidden: 各隐层宽度, 默认 (64, 32)
        dropout: 隐层 Dropout 概率, 取值 [0, 1), 默认 0.1, 推理前需调用 eval()

    Returns:
        torch.nn.Sequential, 输入 (样本数, 特征数), 输出 (样本数, 1), 不处理缺失值

    Raises:
        RuntimeError: 层维度为负
        ValueError: dropout 不在 [0, 1] 内

    Example:
        >>> net = deep_mlp(6)
        >>> len(net), net[0].weight.shape, net[-1].out_features
        (7, torch.Size([64, 6]), 1)
    """
    from torch import nn

    layers = []
    width = n_features
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
        width = size
    return nn.Sequential(*layers, nn.Linear(width, 1))
