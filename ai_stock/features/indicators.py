"""Technical indicator calculations used as model features."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_indicators(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute a broad set of technical indicators for the provided OHLCV data.

    Parameters
    ----------
    ohlcv:
        DataFrame indexed by time with columns ``open``, ``high``, ``low``,
        ``close`` and ``volume``.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing the indicators. The index is identical to the input
        OHLCV frame.
    """

    df = ohlcv.copy()
    indicators: Dict[str, pd.Series] = {}

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"].fillna(0)

    # Moving averages
    for window in (5, 10, 20, 50, 100, 200):
        indicators[f"sma_{window}"] = close.rolling(window).mean()
        indicators[f"ema_{window}"] = _ema(close, window)

    # Momentum indicators
    indicators["rsi_14"] = compute_rsi(close, period=14)
    indicators.update({
        f"roc_{period}": close.pct_change(periods=period)
        for period in (1, 2, 3, 5, 10, 20)
    })

    # MACD
    macd_line = _ema(close, 12) - _ema(close, 26)
    signal_line = _ema(macd_line, 9)
    indicators["macd"] = macd_line
    indicators["macd_signal"] = signal_line
    indicators["macd_hist"] = macd_line - signal_line

    # Bollinger Bands
    bb_window = 20
    sma = close.rolling(bb_window).mean()
    std = close.rolling(bb_window).std()
    indicators["bb_upper"] = sma + 2 * std
    indicators["bb_lower"] = sma - 2 * std
    indicators["bb_width"] = (indicators["bb_upper"] - indicators["bb_lower"]) / sma

    # Volume based
    indicators["volume_sma_20"] = volume.rolling(20).mean()
    indicators["volume_roc_5"] = volume.pct_change(5)

    # Volatility metrics
    indicators["true_range"] = compute_true_range(high, low, close)
    indicators["atr_14"] = indicators["true_range"].rolling(14).mean()
    indicators["volatility_20"] = close.pct_change().rolling(20).std()

    # Stochastic oscillator
    indicators.update(compute_stochastic_oscillator(high, low, close))

    # Normalise column order for reproducibility
    indicator_df = pd.DataFrame(indicators, index=df.index)
    return indicator_df


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)

    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean()

    rs = roll_up / roll_down.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr_components = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    return tr_components.max(axis=1)


def compute_stochastic_oscillator(high: pd.Series, low: pd.Series, close: pd.Series) -> Dict[str, pd.Series]:
    lowest_low = low.rolling(14).min()
    highest_high = high.rolling(14).max()
    stoch_k = 100 * (close - lowest_low) / (highest_high - lowest_low)
    stoch_d = stoch_k.rolling(3).mean()
    return {"stoch_k": stoch_k, "stoch_d": stoch_d}
