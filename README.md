# Deep Momentum Network: GP Changepoint Detection + PyTorch LSTM

**Standalone research implementation** of a deep momentum signal generator for multi-asset futures returns, inspired by Lim, Zohren & Roberts (2019) and Wood, Roberts & Zohren (2021). The package takes a user-provided daily return matrix and produces out-of-sample **position signals** in (-1, 1). It **does not include a backtester, brokerage interface, proprietary data, or transaction-cost model**.

## Research overview

1. **Data:** a wide CSV with ISO dates as rows, asset identifiers as columns, and daily *simple returns* as values (e.g. `0.01` means +1%). No built-in vendor API.
2. **Feature engineering:** five volatility-normalized returns at 1/21/63/126/252 trading-day horizons, plus three normalized MACD features (8,24), (16,48), (32,96). Prices are reconstructed from returns, winsorized using past EWM statistics, and features are clipped with rolling median/MAD. Optional 21/252-day log-price z-scores are implemented but disabled by default.
3. **Changepoint detection:** on each trailing lookback window, fit a Matérn-3/2 GP and a sigmoid-blended two-regime GP by L-BFGS-B with analytic derivatives accelerated by Numba. Export severity `nu` and relative location `gamma`. Compute multiple lookbacks independently (defaults for the signal pipeline: 21 and 126 days). Optional BIC penalty adjusts severity.
4. **Model:** a single pooled PyTorch LSTM maps 63-day feature sequences to signed positions via a linear head and `tanh`. Optional variable-selection network, ticker embeddings/hidden-state priming and causal temporal attention are present but disabled by default.
5. **Training:** directly optimize Sharpe of volatility-scaled captured returns; support the plain pooled Sharpe loss, per-trajectory SoftMin and portfolio-day-grouped SoftMin. A validation Sharpe selects configurations using random search or process-parallel successive halving. Default environment settings enable the portfolio-level SoftMin objective; see **Experiment reproducibility** below for the historical plain-Sharpe run.
6. **Walk-forward signals:** expanding training history, chronological 90/10 train/validation split, retrain per out-of-sample block, and online rolling-window prediction. Reward labels at the boundaries are purged to avoid using future returns across a split.

```text
wide daily returns CSV
  -> cleaned / winsorized price series
  -> 8 price momentum features ----+
  -> GP changepoints (nu, gamma) --+--> (dates, assets, features)
                                         -> 63-step LSTM -> tanh positions
                                         -> expanding walk-forward -> signals.csv
```

## Install

Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e '.[test]'
pytest -q
```

`torch`, `numpy`, `pandas`, `scipy`, `numba`, `joblib` and `pyarrow` are the core runtime dependencies. No private framework modules are imported. CPU-only execution is supported; GP fitting can be slow for large panels.

## Quick start

```bash
python examples/make_sample_data.py
# Synthetic demonstration only. The sample is too short for meaningful financial conclusions.
python -m dmn.cpd_cli --returns examples/sample_returns.csv --lookback 21 --output cache
python -m dmn.cpd_cli --returns examples/sample_returns.csv --lookback 126 --output cache
python -m dmn.cli --returns examples/sample_returns.csv --cpd-dir cache \
    --test-start 2003 --test-end 2005 --search-iterations 2 --n-jobs 1
```

**Note:** the tiny synthetic example is primarily for testing data/CPD wiring; depending on the training and validation sample lengths, no out-of-sample blocks may be trainable and positions can remain zero. For meaningful model training, provide years of real returns. GP precomputation with stride 1 is expensive; use `--stride 5` for a faster approximate demonstration.

To bypass the expensive CPD preprocessing, use `--no-cpd` (8 price features only). Output files: `outputs/signals.csv` and `outputs/training_diagnostics.csv`. A zero signal means no position or no trained model for that date; it is **not** a simulated P&L.

### Python API

```python
from dmn.data import load_returns
from dmn.signals import SignalConfig, generate_signals
import pandas as pd

returns = load_returns('my_returns.csv')
cpd = {l: (pd.read_parquet(f'cache/cpd_nu_{l}.parquet'),
           pd.read_parquet(f'cache/cpd_gamma_{l}.parquet')) for l in (21, 126)}
config = SignalConfig(test_start=2010, test_end=2026, block_years=4)
signals, diagnostics = generate_signals(returns, config, cpd)
```

## Historical research performance (previous framework experiment)

The following results are **transcribed from the supplied `LSTMreademe.md` experiment log**, not computed by this standalone repository. That run used a separate private backtesting framework, 81 futures, raw CPD at lookbacks **21 and 63** (not the current default 21 and 126), plain pooled Sharpe (`DMN_PORTFOLIO_LOSS=0`, `DMN_SOFTMIN_LAMBDA=0`), six seeds with the top three selected per block, a 10% portfolio volatility target, and a two-day execution lag. **All figures are gross of transaction costs**; this repository cannot reproduce the historical backtest without the original data and engine.

| Historical evaluation | Gross Sharpe | Annualized return | Annualized vol | Max drawdown |
|---|---:|---:|---:|---:|
| 1995 Q2–2025 Oct (top 3 of 6) | **1.817** | 21.50% | 11.06% | -17.05% |
| 2011–2025 Oct | **0.909** | 9.96% | 11.14% | -17.05% |
| 1995 Q2–2025 Oct (all six seeds) | 1.824 | 21.70% | 11.11% | -19.15% |

A passive equal-risk long benchmark on the same universe achieved gross Sharpe **0.842** over the full period and **0.513** for 2011 onward. The top-3 DMN achieved **0.883** in 2010–2015 versus **0.941** for passive long: the strategy did not outperform in every subperiod.

**Limitations:** the 1995–2010 experiment selected its universe using a 2010 eligibility cutoff, introducing historical universe look-ahead; the report notes materially weaker performance after 2010. Transaction costs were set to zero despite substantial turnover (reported annualized turnover 2,058× and ~2.9-day holding period). Results are research-only and should not be interpreted as net implementable returns. No performance claim is made for the current standalone implementation or its default portfolio-level SoftMin configuration.

## Experiment reproducibility and defaults

The historical experiment used 5-year OOS blocks beginning in 1995, six random seeds, 50 random hyperparameter draws per block, 63-step nonoverlapping trajectories, 300-epoch cap, and patience 25. It ran with **plain pooled Sharpe** and no optional attention/VSN. The current package defaults to 4-year blocks starting in 2010, a single seed, 50 draws, **portfolio-level SoftMin** and CPD 21/126; these are deliberately **not** described as reproducing the historical performance. The standalone pipeline generates a single-seed set of signals per invocation; reproducing the historical top-3 ensemble requires running multiple seeds and separately combining them by validation Sharpe.

`SIGMA_TGT` in the LSTM loss is 10% annualized, used as a risk normalization within the objective. The output `signals.csv` contains raw `tanh` positions, **not** scaled executable portfolio weights. The reward-lag convention is 2 days, following the historical framework; this is a training assumption, not an execution simulation.

Environment variables: `DMN_PORTFOLIO_LOSS=0` switches to per-trajectory minibatch training; `DMN_SOFTMIN_LAMBDA=0` disables the robust term; `DMN_PRE_LOSS_STEPS=21` enables sequence burn-in; `DMN_USE_VVSN=1`, `DMN_PRIME_HIDDEN=1`, `DMN_TEMPORAL_ATTN=1` enable optional architectures. Set them **before starting Python**.

## Layout

```text
src/dmn/
  data.py       # returns CSV validation
  features.py   # causal price / momentum feature engineering
  cpd.py        # GP kernels, analytic gradients, CPD feature extraction
  cpd_cli.py    # offline CPD feature export
  lstm.py       # models, objectives, training and inference
  signals.py    # panel assembly and expanding-window OOS signals
  cli.py        # CSV-to-signals command-line interface
examples/       # synthetic data generator
 tests/         # smoke and consistency tests
```

## Research references

- Lim, Zohren & Roberts (2019), *Enhancing Time-Series Momentum Strategies Using Deep Neural Networks*.
- Wood, Roberts & Zohren (2021), *Slow Momentum with Fast Reversion: A Trading Strategy Using Deep Learning and Changepoint Detection*.
- Wood et al. (2022), *Trading with the Momentum Transformer*.

**Attribution:** independent research implementation inspired by the cited work, not an official author release. Data and any third-party framework code are excluded.
