# Artificial-Neural-Network-based-Stock-Trading-System

## Layout

Documentation: [index](docs/README.md), [benchmark conclusions](docs/benchmark-summary.md), [package](docs/src/README.md), [plans](docs/plan/README.md).

- `src/trading_system/data/`: loading, chronological splits, context windows, scaling
- `src/trading_system/features/`: technical and full-market feature builders
- `src/trading_system/labels/`: shared label schema, breakout, forward-return, and oracle labels
- `src/trading_system/models/`: 3D model contract, registry, NumPy ANN, RNN, LSTM, GRU, Transformer
- `src/trading_system/artifacts/`: safe checksummed model and run serialization
- `src/trading_system/experiments/`: model-neutral static, walk-forward, and search runners
- `src/trading_system/pipelines/`: thin CLI/configuration wrappers
- `src/trading_system/backtest/`: positions, timing, fees, benchmarks, and advanced backtests
- `src/trading_system/trading/`: optional post-prediction OHLC rules and portfolio replay; [API and CLI](docs/src/trading/trading-module.md)
- `src/trading_system/visualization/`: interactive explorer for saved benchmarks and backtests; [dashboard](docs/src/visualization/visualization.md)
- `scripts/`: runnable entrypoints
- [Commands by domain](scripts/README.md), [tests by domain](tests/README.md)
- `scripts/pfe/`: grouped PFE entrypoints; [data/features guide](docs/src/pfe/README.md)
- `tests/pfe/`: PFE tests grouped by data domain
- `configs/data/{active,archive}/`: [current settings and immutable history](configs/data/README.md)
- `requirements/pfe/`: [isolated PFE runtime dependencies](requirements/pfe/README.md)
- `scripts/news_sentiment/`, `tests/news_sentiment/`: FNSPID, FinBERT and RSS; [guide](docs/src/news-sentiment/README.md)
- `scripts/data/`, `tests/data/`: market collection, cleaning and macro context; [guide](docs/src/data/README.md)
- `data/processed/`: local market datasets
- `data/derived/`: generated labels and derived tables
- `artifacts/`: grid-search outputs and persisted backtest runs
- `notebooks/`: exploratory notebooks

## Quick Start

Install deps from [requirements.txt](requirements.txt), then run scripts from repo root:

```bash
python scripts/data/market/download_market_data.py
python scripts/training/run_single_ticker.py
python scripts/training/run_walkforward.py
python scripts/training/run_gridsearch_walkforward.py
python scripts/training/run_model_comparison.py --device cpu
```

Run tests with development dependencies:

```bash
python -m pip install -e ".[dev]"
pytest
```

## Interactive dashboard

```bash
python -m pip install -e ".[visualization]"
python scripts/visualization/run_visualization.py
```

The Portfolio view combines strategy/Buy & Hold capital and drawdown, window KPIs,
and asset price charts with sourced buy/sell markers. Target signals remain distinct
from recorded fills. Compare Runs shows original metrics for up to eight runs;
the Apple-inspired theme uses the web app's colors. Filter models/seeds/folds and
export CSV or standalone HTML. The dashboard reads existing artifacts; it does not
train models or rerun strategies. Metrics-only benchmarks remain usable when dated
equity paths were not exported.

Use `--artifacts-root PATH` for a single study, `--headless` to suppress browser
launch, or `--list` to inspect the catalogue without Streamlit. See
[visualization documentation](docs/src/visualization/visualization.md) for supported formats and
the distinction between recorded metrics and displayed-window statistics.

## Validation and final test

Grid searches select parameters using validation only. After selection, only
the frozen winner is evaluated on final test. Static search retains the fitted
model and decision policy; walk-forward search retains the chosen retraining
configuration and records each deterministic ANN chunk seed.

Walk-forward search CSVs contain `val_*` metrics and a `selected` flag. Its JSON
report separates the validation ranking (`top`) from the winner's `final_test`.
Oracle labels are diagnostic-only and are not accepted by grid search.

Forward-return labels crossing split boundaries are excluded from training and
classification scoring. Their feature rows remain available as context, and
backtests retain the complete prediction interval. These integrity fixes mean
older scores are not directly comparable. Static and comparison runs can now
persist reloadable, checksummed artifacts and immutable manifests.

Current/frozen CAC40 and market-universe datasets are survivorship-biased for
historical evaluation. Their CLIs and manifests display this limitation.

## Adding another model

Register a factory returning `ProbabilisticSequenceClassifier`. It receives a
`ModelBuildContext`, consumes `(samples, context, features)` arrays, and returns
probabilities in `[Sell, Hold, Buy]` order. No runner branch is needed; feature
preparation, train-only scaling, thresholds, metrics, and backtest stay shared.

PyTorch architectures are optional:

```bash
python -m pip install -e ".[neural]"
python scripts/training/run_walkforward.py --model gru --device cpu \
  --model-config '{"hidden_size":64,"epochs":100}'
```

Fair multi-model, multi-seed comparison (five seeds by default):

```bash
python scripts/training/run_model_comparison.py \
  --data data/processed/cac40_daily.parquet \
  --models manual_ann,rnn,lstm,gru,transformer \
  --device cpu
```

Optional overfitting controls add compact regularized defaults, train-only feature
selection, learning-gap diagnostics, and a validation-only multi-seed stability
gate before final test:

```bash
python scripts/training/run_model_comparison.py \
  --data data/processed/cac40_daily.parquet \
  --models manual_ann,rnn,lstm,gru,transformer \
  --overfitting-control
```

See [docs/src/training/overfitting-control.md](docs/src/training/overfitting-control.md) for thresholds,
saved fields, and walk-forward usage.

The controlled breakout baseline can be configured without changing a preset:

```bash
python scripts/training/run_model_comparison.py \
  --label-method breakout \
  --label-window 20 \
  --label-buy-buffer 0.001 \
  --label-sell-buffer 0.001 \
  --label-alternating
```

Use `--no-label-alternating` to retain repeated same-side breakout actions.

The fixed-horizon forward-return baseline supports asymmetric thresholds:

```bash
python scripts/training/run_model_comparison.py \
  --label-method forward-return \
  --label-horizon 5 \
  --label-buy-threshold 0.005 \
  --label-sell-threshold 0.0075
```

Targets whose horizon crosses a split boundary are excluded from fitting and
classification metrics.

The volatility-adjusted M2 labeler emits persistent `Short`/`Flat`/`Long`
target positions. Its default `long-flat` mode is suitable for comparison with
buy and hold:

```bash
python scripts/training/run_model_comparison.py \
  --label-method volatility-position \
  --label-horizon 10 \
  --label-vol-window 20 \
  --label-long-threshold 1.0 \
  --label-short-threshold 1.5 \
  --label-exit-threshold 0.25 \
  --label-min-hold 5 \
  --label-cooldown 0 \
  --label-cost-bps 5 \
  --label-position-mode long-flat
```

Use `--label-position-mode long-short` to enable Short targets. Warm-up rows and
targets crossing a temporal split boundary are excluded from fitting and metrics.

The path-dependent triple-barrier labeler supports either every eligible row or
a causal symmetric CUSUM event filter:

```bash
python scripts/training/run_model_comparison.py \
  --label-method triple-barrier \
  --label-max-holding 10 \
  --label-vol-window 20 \
  --label-profit-barrier 1.0 \
  --label-stop-barrier 0.75 \
  --label-event-filter cusum \
  --label-cusum-threshold 0.5 \
  --label-cost-bps 5 \
  --label-between-events hold
```

`hold` emits action labels (`Sell/Hold/Buy`). `flat` and `carry` emit explicit
target positions (`Short/Flat/Long`). Each event records its first barrier,
realized return, event ID, and end date.

Choose the horizontal barrier scale with
`--label-volatility-estimator rolling_std|atr|bollinger` (comparison,
walk-forward, and walk-forward grid search):

- `rolling_std` (default): population standard deviation of daily percentage
  returns. Preserves the previous labeling behavior.
- `atr`: simple rolling mean of true range, divided by the current label price.
  Requires positive finite `high`, `low`, and `close` with `low <= close <= high`.
  OHLC is aligned to the label price using `price / close`, so raw OHLC can be
  used with `adj_close` without creating artificial split gaps.
- `bollinger`: normalized half-width of ±2σ price bands,
  `2 * rolling_std(price, ddof=0) / rolling_mean(price)`. Requires only the
  label price, not OHLC. These are event-centered symmetric barriers scaled
  by band width, not touches of moving Bollinger levels.

All three use `--label-vol-window`, historical data through the event's close,
and the same warmup. The scale is frozen at event entry; barrier touches remain
**close-based**, not intraday high/low touches. CUSUM continues to use daily
return volatility, independent of the barrier estimator. The estimated cost is
added after scaling. `barrier_scale` records the pre-multiplier, pre-cost width.
The estimator is saved in run configuration/label metadata and included in
configuration hashes; the comparison notebook reconstructs it automatically.
Old artifacts without the setting retain `rolling_std`.

For an estimator comparison, repeat the same benchmark with only
`--label-volatility-estimator` changed. Multiples of ATR, return volatility,
and Bollinger width are not numerically equivalent: first compare fixed settings,
then tune each estimator on validation only. Wider barriers are not a guarantee
of better learning or out-of-sample P&L.

See [repository structure](docs/src/repo-structure.md) for package ownership and dependency direction.

Optional fractional-differentiation feature: append `--fracdiff` to model
comparison, walk-forward, or walk-forward grid search. Order selection uses
training history only; `--fracdiff-order 0.5` chooses a fixed order instead.
Disabled by default. See [FracDiff configuration and diagnostics](docs/src/features/fracdiff.md).

Optional event sample weighting with Triple Barrier: append
`--sample-weighting net_return` (also `volatility` or `uniqueness`). Applies to
Manual ANN and the shared PyTorch trainer; disabled by default. See
[sample weighting and validation status](docs/src/features/sample-weighting.md).

Direct net-P&L/Sharpe position training is available for static loss comparison,
single-ticker walk-forward and walk-forward grid search. Cross-entropy remains
the default. Use `--loss-objective pnl|sharpe`; financial grid objectives include
`net_return` and `regularized_sharpe`. See [financial losses](docs/src/training/financial-loss.md).

Expanded inputs: `--feature-set expanded`, optionally
`--feature-groups technical,market,sector` for family ablations. Includes dated
fundamental ratios, local news/earnings sentiment, market context and sector-surge
signals, with train-only coverage selection. Historical sources are not bundled;
undated Yahoo firm snapshots are excluded. See [feature expansion](docs/src/features/feature-expansion.md)
and `scripts/data/context/enrich_feature_data.py --help`.

## Optional financial objectives

Optional position-objective comparison: `scripts/training/run_loss_comparison.py` supports
`--losses cross_entropy pnl sharpe`, with proportional transaction costs and
validation-only selection by default. All five architectures are supported.
The previous cross-entropy trainer and discrete backtest remain available unchanged;
the new report also compares every loss using the same continuous position decoder.
See [financial loss definitions, comparison and final-test protocol](docs/src/training/financial-loss.md).

## Optional purged cross-validation

Optional nested purged cross-validation: add `--cv-folds 3 --cv-gap-bars 5` to
`scripts/training/run_model_comparison.py` or `scripts/training/run_loss_comparison.py`. Selection
uses all outer folds/seeds; final test stays sealed unless `--cv-final-test` is
supplied. Omit these flags to retain the previous workflow. See
[purging, embargo semantics and comparison protocol](docs/src/training/purged-cv.md).

## Inspiration

This repository contains my personal implementation inspired by the paper  
[An Artificial Neural Network-based Stock Trading System Using Technical Analysis and Big Data Framework](https://arxiv.org/abs/1712.09592).

For the subsequent experiments, I also used and adapted methods from the research papers :
- [An Attention-Based Autoencoder Model with Gated Recurrent Unit for Stock Price Movement Prediction](https://doi.org/10.1007/s44196-026-01250-x)
- [Portfolio Optimization Using Deep Learning with Risk Aversion Utility Function](https://dx.doi.org/10.1016/j.frl.2025.106761)
- [FusionLSTM-CNF: a confidence-calibrated multi-modal late fusion framework for robust stock movement prediction under uncertainty](https://doi.org/10.1038/s41598-026-43381-3)
- [GAS-Norm: Score-Driven Adaptive Normalization for Non-Stationary Time Series Forecasting in Deep Learning](https://doi.org/10.1145/3627673.3679822)
- [STOCK PRICE PREDICTION USING A HYBRID LSTM-GNN MODEL: INTEGRATING TIME-SERIES AND GRAPH-BASED ANALYSIS](https://doi.org/10.48550/arXiv.2502.15813)
- [MASTER: Market-Guided Stock Transformer for Stock Price Forecasting](https://doi.org/10.48550/arXiv.2312.15235)
- [MCI-GRU: Stock Prediction Model Based on Multi-Head Cross-Attention and Improved GRU](https://doi.org/10.48550/arXiv.2410.20679)
- [Optimal trading with a trailing stop](https://doi.org/10.48550/arXiv.1701.03960)
- [A Fair Benchmark of Deep Models for Non-Stationary Stock Price Forecasting: RevTransLSTM-AR as a Complexity Probe (Article)](https://doi.org/10.1016/j.asoc.2026.116006) - 
[RevTransLSTM-AR (Github repository)](https://github.com/twcch/RevTransLSTM-AR)
- [StockMixer: A Simple Yet Strong MLP-Based Architecture for Stock Price Forecasting (Article)](https://www.google.com/url?sa=t&source=web&rct=j&opi=89978449&url=https://ojs.aaai.org/index.php/AAAI/article/view/28681/29322&ved=2ahUKEwjFreOKhJ6XAxViUaQEHR6XDocQFnoECA8QAQ&usg=AOvVaw3H-hDKo9GYaeDfaAaQ8MGk) - 
[StockMixer (Github repository)](https://github.com/SJTU-DMTai/StockMixer)


This is not an official reproduction of the original papers, but an independent implementation with my own design choices, code structure, and experiments.
