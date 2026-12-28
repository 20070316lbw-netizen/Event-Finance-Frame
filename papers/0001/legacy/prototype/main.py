import torch
from model import MLPModel

model = MLPModel(6)

X = torch.randn(100, 6)
pred = model(X)

print(X.shape)
print(pred.shape)
print(model)
