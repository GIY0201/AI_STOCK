"""Trading strategy utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import pandas as pd


@dataclass
class SignalConfig:
    probability_threshold: float = 0.55


def generate_signals(model_proba: pd.Series, config: SignalConfig) -> pd.Series:
    """Generate trading signals based on predicted probabilities.

    A value of 1 indicates a buy signal, -1 a sell signal, and 0 a hold.
    """

    signals = pd.Series(0, index=model_proba.index)
    signals[model_proba >= config.probability_threshold] = 1
    signals[model_proba <= 1 - config.probability_threshold] = -1
    return signals


def backtest_signals(signals: pd.Series, returns: pd.Series) -> Dict[str, Any]:
    """Simple backtest assuming entry at close and daily rebalancing."""

    aligned_returns = returns.loc[signals.index]
    strategy_returns = aligned_returns * signals.shift(1).fillna(0)
    cumulative = (1 + strategy_returns).cumprod()
    total_return = cumulative.iloc[-1] - 1
    sharpe = strategy_returns.mean() / (strategy_returns.std() + 1e-9) * (252 ** 0.5)
    hit_rate = (strategy_returns > 0).mean()
    return {
        "total_return": float(total_return),
        "sharpe": float(sharpe),
        "hit_rate": float(hit_rate),
        "cumulative": cumulative,
    }
