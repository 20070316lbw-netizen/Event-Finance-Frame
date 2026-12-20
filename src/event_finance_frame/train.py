import torch


def train_torch(model, x, y, optimizer, loss_fn, epochs=15, batch_size=4096):
    """逐轮随机打乱行并更新单输出回归网络

    Args:
        model: 输出形状为 (样本数, 1) 的网络
        x: 二维浮点 Tensor, 每行一个样本
        y: 同行序的一维浮点 Tensor, 训练前需处理缺失值
        optimizer: 绑定到 model 的优化器
        loss_fn: 接收一维预测和目标并返回标量的损失函数
        epochs: 训练轮数, 默认 15
        batch_size: 每批样本数, 默认 4096, 尾批保留

    Returns:
        原地更新后的网络, 空输入不更新

    Raises:
        ValueError: 目标维度或样本数不匹配

    Example:
        >>> m = torch.nn.Linear(2, 1)
        >>> opt = torch.optim.SGD(m.parameters(), lr=0.01)
        >>> x, y = torch.ones(3, 2), torch.ones(3)
        >>> train_torch(m, x, y, opt, torch.nn.MSELoss(), epochs=1) is m
        True
    """
    if y.shape != (len(x),):
        raise ValueError("y 应为与 x 等长的一维 Tensor")
    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(x), device=x.device).split(batch_size):
            if not len(batch):
                continue
            pred = model(x[batch]).squeeze(1)
            loss = loss_fn(pred, y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model
