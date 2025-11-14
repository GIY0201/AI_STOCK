"""Command line interface for training and backtesting the trading model."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ai_stock.data.fetcher import MarketDataConfig, download_ohlcv
from ai_stock.features.feature_engineer import FeatureEngineerConfig, build_feature_matrix
from ai_stock.models.trainer import TradingModel, TrainingConfig, train_model
from ai_stock.strategy.signal import SignalConfig, backtest_signals, generate_signals


class CLIError(Exception):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a cryptocurrency trading model based on technical indicators.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Download data, train the model and run a backtest.")
    train_parser.add_argument("symbol", help="Yahoo Finance ticker symbol, e.g. BTC-USD")
    train_parser.add_argument("--start", dest="start", help="Start date YYYY-MM-DD")
    train_parser.add_argument("--end", dest="end", help="End date YYYY-MM-DD")
    train_parser.add_argument("--interval", dest="interval", default="1d", help="Sampling interval (default: 1d)")
    train_parser.add_argument("--horizon", dest="horizon", default=1, type=int, help="Target horizon in periods")
    train_parser.add_argument(
        "--model-path",
        dest="model_path",
        type=Path,
        default=Path("models/latest_model.joblib"),
        help="Where to store the fitted model",
    )
    train_parser.add_argument(
        "--threshold",
        dest="threshold",
        default=0.55,
        type=float,
        help="Probability threshold for generating signals",
    )

    infer_parser = subparsers.add_parser("infer", help="Run inference using a previously trained model.")
    infer_parser.add_argument("model_path", type=Path, help="Path to the saved model file")
    infer_parser.add_argument("data", type=Path, help="CSV file with OHLCV data")
    infer_parser.add_argument("--threshold", dest="threshold", default=0.55, type=float)

    return parser.parse_args()


def cmd_train(args: argparse.Namespace) -> None:
    market_config = MarketDataConfig(symbol=args.symbol, start=args.start, end=args.end, interval=args.interval)
    print(f"Downloading data for {market_config.symbol}...")
    ohlcv = download_ohlcv(market_config)

    feature_config = FeatureEngineerConfig(target_horizon=args.horizon)
    features, target = build_feature_matrix(ohlcv, feature_config)
    print(f"Feature matrix with shape {features.shape} and target distribution {target.value_counts(normalize=True).to_dict()}")

    training_config = TrainingConfig()
    model, reports = train_model(features, target, training_config)
    model_path = args.model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    print(f"Model saved to {model_path}")

    print("Cross-validation reports:")
    for fold, report in reports.items():
        print(f"=== {fold} ===")
        print(report)

    proba = model.predict_proba(features)[:, 1]
    proba_series = pd.Series(proba, index=features.index)
    signal_config = SignalConfig(probability_threshold=args.threshold)
    signals = generate_signals(proba_series, signal_config)

    returns = ohlcv["close"].pct_change()
    results = backtest_signals(signals, returns)

    print("Backtest summary:")
    for key, value in results.items():
        if isinstance(value, pd.Series):
            continue
        print(f"{key}: {value:.4f}")


def cmd_infer(args: argparse.Namespace) -> None:
    if not args.model_path.exists():
        raise CLIError(f"Model file {args.model_path} does not exist")
    model = TradingModel.load(str(args.model_path))
    ohlcv = pd.read_csv(args.data, index_col=0, parse_dates=True)

    feature_config = FeatureEngineerConfig()
    features, _ = build_feature_matrix(ohlcv, feature_config)
    proba = model.predict_proba(features)[:, 1]
    proba_series = pd.Series(proba, index=features.index)
    signal_config = SignalConfig(probability_threshold=args.threshold)
    signals = generate_signals(proba_series, signal_config)

    output = pd.DataFrame({"probability": proba_series, "signal": signals})
    print(output.tail(20).to_string())


def main() -> None:
    args = parse_args()
    if args.command == "train":
        cmd_train(args)
    elif args.command == "infer":
        cmd_infer(args)
    else:
        raise CLIError(f"Unknown command {args.command}")


if __name__ == "__main__":
    main()
