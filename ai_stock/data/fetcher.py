"""Utilities for fetching cryptocurrency market data.

This module currently relies on :mod:`yfinance` to pull historical OHLCV data
from Yahoo Finance. The function returns a pandas ``DataFrame`` indexed by
``Datetime`` with columns ``Open``, ``High``, ``Low``, ``Close``, ``Adj Close``
and ``Volume``. The helper also normalises the column names to lowercase so that
subsequent feature engineering steps can be consistent regardless of the data
provider.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import yfinance as yf


@dataclass
class MarketDataConfig:
    """Configuration describing the market data download parameters."""

    symbol: str
    start: Optional[str] = None
    end: Optional[str] = None
    interval: str = "1d"


def download_ohlcv(config: MarketDataConfig) -> pd.DataFrame:
    """Download OHLCV data for the provided ``symbol``.

    Parameters
    ----------
    config:
        Configuration specifying the symbol, date range and sampling interval.

    Returns
    -------
    pandas.DataFrame
        DataFrame indexed by ``Datetime``. The column names are normalised to
        lowercase and the dataframe is sorted by time in ascending order.
    """

    ticker = yf.Ticker(config.symbol)
    hist = ticker.history(start=config.start, end=config.end, interval=config.interval)
    if hist.empty:
        raise ValueError(
            "No data was returned for symbol %s. Please check the symbol name or the date range." % config.symbol
        )

    hist = hist.rename(columns=str.lower)
    hist.index = pd.to_datetime(hist.index)
    hist = hist.sort_index()
    return hist
