def torch_linear(n_features):
    """构建带截距的单输出线性层

    Args:
        n_features: 输入特征数, 正整数

    Returns:
        torch.nn.Linear, 输入 (样本数, 特征数), 输出 (样本数, 1), 不处理缺失值

    Raises:
        RuntimeError: 层维度为负

    Example:
        >>> torch_linear(6).weight.shape
        torch.Size([1, 6])
    """
    from torch import nn

    return nn.Linear(n_features, 1)
