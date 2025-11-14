"""AI Stock trading package."""

from .data.fetcher import MarketDataConfig, download_ohlcv
from .features.feature_engineer import FeatureEngineerConfig, build_feature_matrix
from .models.trainer import TradingModel, TrainingConfig, train_model
from .strategy.signal import SignalConfig, backtest_signals, generate_signals

__all__ = [
    "MarketDataConfig",
    "download_ohlcv",
    "FeatureEngineerConfig",
    "build_feature_matrix",
    "TradingModel",
    "TrainingConfig",
    "train_model",
    "SignalConfig",
    "backtest_signals",
    "generate_signals",
]
