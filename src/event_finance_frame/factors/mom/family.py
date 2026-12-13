from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..spec import TD_PER_MONTH, FactorSpec
from .base import base_momfactor

__all__ = ["Momentum"]


@dataclass(frozen=True)
class Momentum(FactorSpec):
    lookback: int
    skip: int = 0

    def __post_init__(self):
        if not self.valid_params(
            lookback=self.lookback,
            skip=self.skip,
        ):
            raise ValueError("必须满足 lookback > skip >= 0")

    @classmethod
    def valid_params(
        cls,
        *,
        lookback: int,
        skip: int = 0,
    ) -> bool:
        return lookback > skip >= 0

    @property
    def name(self) -> str:
        if self.skip == 0:
            return f"mom_{self.lookback}m"

        return f"mom_{self.lookback}_{self.skip}"

    def computer(
        self,
        df: pd.DataFrame | pd.Series,
        *,
        col: str = "adj_close",
    ) -> pd.Series:

        window = (self.lookback - self.skip) * TD_PER_MONTH
        skip = self.skip * TD_PER_MONTH

        return base_momfactor(
            df,
            window=window,
            skip=skip,
            col=col,
        ).rename(self.name)
