"""Feature engineering pipeline for the trading model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd

from .indicators import compute_indicators


@dataclass
class FeatureEngineerConfig:
    target_horizon: int = 1
    target_column: str = "close"


def build_feature_matrix(ohlcv: pd.DataFrame, config: FeatureEngineerConfig) -> Tuple[pd.DataFrame, pd.Series]:
    """Build a feature matrix from OHLCV data.

    The current implementation computes a battery of technical indicators and
    uses them alongside lagged price information to predict whether the price
    will increase after ``target_horizon`` periods.
    """

    ohlcv = ohlcv.copy()
    indicators = compute_indicators(ohlcv)

    # Lagged price based features
    for lag in (1, 2, 3, 5, 10):
        indicators[f"close_lag_{lag}"] = ohlcv[config.target_column].shift(lag)
        indicators[f"return_lag_{lag}"] = ohlcv[config.target_column].pct_change(lag)

    # Target: whether price will go up after ``target_horizon`` periods
    future_price = ohlcv[config.target_column].shift(-config.target_horizon)
    target = (future_price > ohlcv[config.target_column]).astype(int)

    features = indicators.dropna()
    target = target.loc[features.index]
    return features, target
