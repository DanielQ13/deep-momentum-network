"""Framework-free feature assembly, expanding-window training, and OOS positions."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .features import build_features, feature_subset, clean_returns, ex_ante_vol, SIG_FLOOR
from . import lstm

@dataclass
class SignalConfig:
    test_start: int = 2010
    test_end: int = 2026  # exclusive
    block_years: int = 4
    validation_fraction: float = 0.1
    reward_lag: int = 2  # matches historical research's execution assumption
    search_iterations: int = 50
    n_jobs: int = 4
    seed: int = 0
    feature_set: str = "full"
    use_cpd: bool = True
    cpd_lookbacks: tuple[int, ...] = (21, 126)
    bic_cpd: bool = False
    search: str = "random"

def make_panel(returns: pd.DataFrame, config: SignalConfig, cpd_features=None):
    feats = build_features(returns)
    names = feature_subset(config.feature_set)
    if config.use_cpd:
        if cpd_features is None:
            raise ValueError("Supply cpd_features={lookback: (nu_df, gamma_df)} or set use_cpd=False")
        from .cpd import bic_severity
        for lbw in config.cpd_lookbacks:
            if lbw not in cpd_features:
                raise ValueError(f"Missing CPD lookback {lbw}")
            nu, gamma = cpd_features[lbw]
            if config.bic_cpd:
                nu = bic_severity(nu, lbw)
            feats[f"cpd_nu_{lbw}"] = nu
            feats[f"cpd_gamma_{lbw}"] = gamma
            names += [f"cpd_nu_{lbw}", f"cpd_gamma_{lbw}"]
    x = np.stack([feats[k].reindex(index=returns.index, columns=returns.columns).to_numpy(np.float32) for k in names], axis=-1)
    return x, names

def generate_signals(returns: pd.DataFrame, config: SignalConfig | None = None, cpd_features=None):
    """Returns (positions DataFrame, training diagnostics DataFrame), without a backtest.

    Training targets are lagged by reward_lag days and purged at each train/validation
    and validation/OOS boundary. Features and GP windows use historical inputs only.
    """
    config = config or SignalConfig()
    if not 0 < config.validation_fraction < 1 or config.reward_lag < 1 or config.block_years < 1:
        raise ValueError("Invalid split, lag, or block length")
    returns = returns.sort_index()
    x, names = make_panel(returns, config, cpd_features)
    clean = clean_returns(returns)
    sig = ex_ante_vol(clean).clip(lower=SIG_FLOOR).to_numpy(np.float32)
    target = clean.shift(-config.reward_lag).to_numpy(np.float32)
    dates = returns.index
    positions = pd.DataFrame(0.0, index=dates, columns=returns.columns)
    diagnostics = []
    for year in range(config.test_start, config.test_end, config.block_years):
        t0 = pd.Timestamp(f"{year}-01-01")
        t1 = pd.Timestamp(f"{min(year + config.block_years, config.test_end)}-01-01")
        before = np.flatnonzero(dates < t0)
        oos = np.flatnonzero((dates >= t0) & (dates < t1))
        if not len(oos) or len(before) < 2 * lstm.TAU:
            continue
        split = int(len(before) * (1 - config.validation_fraction))
        # Purge last reward_lag signal days from each split, preventing future-return labels
        # from crossing the boundary. Keep contiguous calendar indexing for chunk construction.
        train_end = max(0, split - config.reward_lag)
        val_end = max(split, len(before) - config.reward_lag)
        tr = lstm.build_chunks(x[:train_end], target[:train_end], sig[:train_end])
        va = lstm.build_chunks(x[split:val_end], target[split:val_end], sig[split:val_end])
        if not len(tr[0]) or not len(va[0]):
            continue
        if config.search == "random":
            state, cfg, score = lstm.random_search(tr, va, config.search_iterations, config.n_jobs, config.seed)
        elif config.search in ("hyperband", "asha"):
            state, cfg, score = lstm.successive_halving(tr, va, config.search_iterations, config.n_jobs, config.seed, mode=config.search)
        else:
            raise ValueError("search must be random, hyperband, or asha")
        # Include up to tau-1 historical days for predictions at the first OOS day.
        start = max(0, oos[0] - (lstm.TAU - 1))
        stop = oos[-1] + 1
        pred = lstm.predict(state, cfg, x[start:stop], sig[start:stop], list(returns.columns))
        positions.iloc[oos] = pred[oos - start]
        diagnostics.append({"block": f"{year}-{min(year + config.block_years, config.test_end)}",
                            "validation_sharpe": score, "configuration": str(cfg),
                            "train_chunks": len(tr[0]), "validation_chunks": len(va[0])})
    positions.attrs["features"] = names
    return positions, pd.DataFrame(diagnostics)
