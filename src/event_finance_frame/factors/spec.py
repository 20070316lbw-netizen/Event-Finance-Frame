from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product  # 笛卡尔积工具...这个是什么其实我也不知道...不过用就对了
from typing import Any, Self

import pandas as pd

__all__ = ["TD_PER_MONTH", "FactorSpec"]

TD_PER_MONTH = 21


@dataclass(frozen=True)
class FactorSpec(ABC):
    def __call__(
        self,
        df: pd.DataFrame | pd.Series,
        *,
        col: str = "adj_close",
    ) -> pd.Series:
        """支持:
        (
            Factor(conn)
            .sql(query)
            .apply(Momentum(12, 1))
            .apply(Momentum(6, 1))
            .apply(test_family)
            .save("mom_test")
        )
        """
        return self.computer(df, col=col)

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def computer(
        self,
        df: pd.DataFrame | pd.Series,
        *,
        col: str = "adj_close",
    ) -> pd.Series: ...

    @classmethod
    def valid_params(cls, **params: Any) -> bool:
        return True

    @classmethod
    def grid(cls, **params: Iterable[Any]) -> list[Self]:
        """根据参数网格批量生成因子实例"""

        keys = params.keys()
        values = params.values()

        factors = []

        for combination in product(*values):
            kwargs = dict(zip(keys, combination, strict=True))

            if cls.valid_params(**kwargs):
                factors.append(cls(**kwargs))

        return factors

    @classmethod
    def family(cls, **params: Iterable[Any]):
        """支持:
        (
            Factor(conn)
            .sql(query)
            .apply(Momentum(12, 1))
            .apply(
                Momentum.family(
                    lookback=[3, 6, 9],
                    skip=[0, 1],
                )
            )
            .apply(test_family)
            .save("mom_test")
        )
        """
        specs = cls.grid(**params)

        def compute(
            df: pd.DataFrame | pd.Series,
            *,
            col: str = "adj_close",
        ) -> list[pd.Series]:
            return [spec(df, col=col) for spec in specs]

        return compute
