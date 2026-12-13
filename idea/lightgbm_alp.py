"""使用 lightgbm 自带的分位数损失函数做尝试"""

from __future__ import annotations

import lightgbm as lgb
import pandas as pd


def train_lgb(X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """分位数回归

    Args:
        X_train: 历史行情构造因子
        X_test: 测试集因子
        y_train: 历史样本对应未来超额收益率
        y_test: 测试期间实际未来超额收益率
    """
    models = {}

    for alpha in [0.05, 0.50, 0.95]:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            random_state=42,
            verbosity=-1,
        )

        model.fit(X_train, y_train)

        models[alpha] = model

    result = pd.DataFrame(
        {
            "actual": y_test,
            "lower": models[0.05].predict(X_test),
            "median": models[0.50].predict(X_test),
            "upper": models[0.95].predict(X_test),
        }
    )
    result["width"] = result["upper"] - result["lower"]

    return result
