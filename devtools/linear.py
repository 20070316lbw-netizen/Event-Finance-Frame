import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from torch import nn

from event_finance_frame.config import ROOT
from event_finance_frame.db import get_duckdb

with get_duckdb(path=ROOT / "devtools" / "test.duckdb") as conn:
    df = conn.execute("SELECT * FROM temp_label").df()
print(df)

features = df.filter(regex="^feature_").columns.to_list()

torch.manual_seed(42)
to_model = nn.Linear(len(features), 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(to_model.parameters(), lr=0.2, momentum=0.9)

target = "label_path_min_rx"
df = df.dropna(subset=features + [target])
print(df)

train = df[df["label_end"] < "2023-10-01"]
test = df[df["label_end"] >= "2023-10-01"]

mean = train[features].mean()
std = train[features].std()

train = train.copy()
test = test.copy()
train[features] = (train[features] - mean) / std
test[features] = (test[features] - mean) / std

X_train = train[features]
to_X_train = torch.tensor(train[features].to_numpy(), dtype=torch.float32)
y_train = train[target]
to_y_train = torch.tensor(train[[target]].to_numpy(), dtype=torch.float32)

X_test = test[features]
to_X_test = torch.tensor(test[features].to_numpy(), dtype=torch.float32)
y_test = test[target]

model = LinearRegression()
model.fit(X_train, y_train)

sk_pred = model.predict(X_test)

for epoch in range(300):
    pred = to_model(to_X_train)
    loss = loss_fn(pred, to_y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 30 == 0:
        print(epoch, loss.item())

with torch.no_grad():
    torch_pred = to_model(to_X_test).squeeze(1).numpy()

print("sklearn:", r2_score(y_test, sk_pred))
print("PyTorch:", r2_score(y_test, torch_pred))
