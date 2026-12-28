"""用三个动量因子预测同一个五日收益标签的不同分位数"""

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


def _loss(y, prediction, q):
    error = y - prediction
    return np.maximum(q * error, (q - 1) * error).mean()


def _experiment(train, test, features, trees, leaves):
    print(f"\n树数 {trees}, 叶子上限 {leaves}")
    out = test[["date", "ticker", "y_5d"]].copy()
    y = out.y_5d
    for q, col in [(0.1, "q10"), (0.5, "q50"), (0.9, "q90")]:
        model = LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=trees,
            num_leaves=leaves,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
        )
        model.fit(train[features], train.y_5d)
        out[col] = model.predict(test[features])
        baseline = train.y_5d.quantile(q)
        print(
            col,
            f"实际值不高于预测的比例 {(y <= out[col]).mean():.2%}",
            f"平均损失 {_loss(y, out[col], q):.6f}",
            f"训练集固定分位数损失 {_loss(y, baseline, q):.6f}",
        )

    low = out.q10 > out.q50
    high = out.q50 > out.q90
    print(f"下界超过中位数 {low.sum()}, 中位数超过上界 {high.sum()}")
    print(f"原始区间覆盖率 {y.between(out.q10, out.q90).mean():.2%}")
    print(
        out[low].head(3).to_string(index=False)
        if low.any()
        else out.head(1).to_string(index=False)
    )

    # 保留中位数, 只把越过中位数的边界拉回到中位数
    lower = np.minimum(out.q10, out.q50)
    upper = np.maximum(out.q90, out.q50)
    print(f"修正后区间覆盖率 {y.between(lower, upper).mean():.2%}")
    return out


if __name__ == "__main__":
    panel = Path(__file__).resolve().parents[1] / "re/out/event_panel.parquet"
    features = ["mom_5d", "mom_21d", "mom_63d"]
    columns = ["date", "ticker", "in_index", "label_end", "y_5d", *features]
    data = pd.read_parquet(panel, columns=columns).dropna()
    data = data[data.in_index]
    train = data[data.label_end < "2025-01-01"]
    test = data[data.date >= "2025-01-01"]
    print(len(train), len(test), test.date.min(), test.date.max())
    regular = _experiment(train, test, features, 40, 15)
    complex_model = _experiment(train, test, features, 200, 63)
    small_train = train[train.date >= "2024-12-01"]
    print("小样本压力测试", len(small_train))
    stress = _experiment(small_train, test, features, 200, 63)
