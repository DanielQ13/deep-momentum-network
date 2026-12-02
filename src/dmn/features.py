"""
dmn_features.py
===============
The configurable Deep-Momentum-Network price features per asset (Lim-Zohren-Roberts 2019,
Wood-Roberts-Zohren 2021, + DeePM Wood-Roberts-Zohren mean-reversion z-scores):

  (1-5) Normalised returns over t' in {1, 21, 63, 126, 252} days:
            r_{t-t', t} / (sigma_t * sqrt(t'))
        where sigma_t is the ex-ante daily volatility (60-day EWM std of returns).

  (6-8) Volatility-normalised MACD indicators Y_t(S, L) for the pairs
            (S, L) in {(8, 24), (16, 48), (32, 96)}   (Baz 2015 form, no response fn):
            MACD = EWMA[price | S] - EWMA[price | L]         (alpha = 1/S, 1/L)
            q    = MACD / rolling_std(price, 63)
            Y    = q    / rolling_std(q, 252)

  (9-10) Log-price z-scores over windows w in {21, 252} (DeePM mean-reversion signal):
            z_t = (log P_t - mean_w(log P)) / std_w(log P)
        *** DISABLED (ZSCORE_WINDOWS = ()) -- pure-trend feature set for now. The code
        path is intact; restore by setting ZSCORE_WINDOWS = (21, 252). ***

All features are pre-normalised (dimensionless, ~unit variance), so a single
pooled network applies across every asset.  Everything is vectorised over the
whole (dates x assets) panel with pandas -- no framework dependency here.
(CPD nu/gamma are optionally appended by dmn_alpha when dmn_use_cpd=True.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── configuration constants ──────────────────────────────────────────────────
RETURN_OFFSETS = (1, 21, 63, 126, 252)          # daily, monthly, quarterly, biannual, annual
MACD_PAIRS     = ((8, 24), (16, 48), (32, 96))   # (short, long) EWMA spans -> alpha = 1/span
# Log-price z-score (mean-reversion) windows. DISABLED for now -- () drops zprice_* from
# FEATURE_NAMES and from every FEATURE_SETS variant, leaving a pure-trend input set.
# Restore the DeePM mean-reversion features with ZSCORE_WINDOWS = (21, 252).
ZSCORE_WINDOWS = ()
VOL_SPAN       = 60                              # ex-ante daily vol: 60-day EWM std
MACD_PRICE_STD = 63                              # MACD normalisation window 1 (price std)
MACD_SIG_STD   = 252                             # MACD normalisation window 2 (signal std)
MAD_CLIP_WINDOW = 252                            # DeePM outlier control: rolling median/MAD window
MAD_CLIP_SIGMA  = 5.0                            #   clip to m_t +/- sigma * 1.4826 * MAD_t
MAD_SCALE       = 1.4826                         #   MAD -> sigma-comparable dispersion (Gaussian)

# canonical feature-column groups
_RET  = [f"ret_{k}" for k in RETURN_OFFSETS]          # 5 vol-normalised returns
_MACD = [f"macd_{s}_{l}" for (s, l) in MACD_PAIRS]    # 3 MACD trend filters
_ZS   = [f"zprice_{w}" for w in ZSCORE_WINDOWS]       # log-price z-scores (currently EMPTY: disabled)

# feature column order the LSTM expects (returns, then MACD, then z-scores if enabled).
# With z-scores off this is 8 columns: 5 vol-normalised returns + 3 MACD.
FEATURE_NAMES = _RET + _MACD + _ZS

# ── DeePM feature subsets (parsimony §3.5): don't co-feed highly-correlated inputs, so ──
# the high-capacity net learns from orthogonal signals instead of memorising redundancy.
FEATURE_SETS = {
    "full":         list(FEATURE_NAMES),   # every enabled column (8 now; 10 with z-scores on)
    "raw_momentum": _RET + _ZS,            # lagged returns {1..252} (+ z-scores when enabled)  (5 / 7)
    "signal":       ["ret_1"] + _MACD + _ZS,   # 1-day return + MACD trend filters (+ z)        (4 / 6)
    # author's DeePM-GAT feature set (deepm-gat.yaml): r1d,r1m,r3m,r1y + z21,z252 -- exactly 6,
    # NO 126-day return and NO MACD (their close-price-only parsimonious set). Derived from _ZS
    # so it degrades to the 4 pure-trend returns while the z-scores are disabled.
    "deepm6":       ["ret_1", "ret_21", "ret_63", "ret_252"] + _ZS,
}


def feature_subset(name: str = "full") -> list[str]:
    """Ordered feature-column names for a DeePM parsimony variant (see FEATURE_SETS)."""
    if name not in FEATURE_SETS:
        raise ValueError(f"unknown feature_set '{name}'; choose one of {list(FEATURE_SETS)}")
    return list(FEATURE_SETS[name])


VOL_THRESHOLD = 5.0           # winsorise price to +- 5 EWM-std of its EWM mean (Wood et al.)
HALFLIFE_WINSORISE = 252      # winsorisation EWM half-life (1 year)
SIG_FLOOR = 1e-3              # floor on ex-ante daily vol (~1.6% annual): caps the sigma_tgt/sigma
                              # leverage at 150x so stale/illiquid data (vol -> ~0, e.g. a newly
                              # listed contract's flat early prices) can't explode the Sharpe loss
                              # to NaN. Real tradable assets sit well above this; below it is spurious.


def _reconstruct_price(ret: pd.DataFrame) -> pd.DataFrame:
    """Synthetic (ratio-adjusted-like) price level from daily returns, WINSORISED.

    price_t = prod_{<=t}(1 + r). Masked to NaN ONLY before each asset's first real
    observation (interior holidays stay flat, not NaN -> feature coverage ~100%). The price
    is then WINSORISED to within VOL_THRESHOLD (=5) EWM-standard-deviations of its EWM mean
    (half-life 252d), following the authors' reference implementation, so data spikes/outliers
    don't distort the return and MACD features. All price-derived features use this series."""
    price = (1.0 + ret.fillna(0.0)).cumprod()
    started = ret.notna().cumsum() > 0            # True from each asset's first real obs onward
    price = price.where(started)
    ewm = price.ewm(halflife=HALFLIFE_WINSORISE, min_periods=HALFLIFE_WINSORISE)
    mean, std = ewm.mean(), ewm.std()
    return price.clip(lower=mean - VOL_THRESHOLD * std, upper=mean + VOL_THRESHOLD * std)


def clean_returns(ret: pd.DataFrame) -> pd.DataFrame:
    """Daily returns derived from the WINSORISED price -- what the vol estimate and the
    training/validation target use, so outliers are limited consistently everywhere."""
    return _reconstruct_price(ret).pct_change()


def ex_ante_vol(ret: pd.DataFrame, span: int = VOL_SPAN) -> pd.DataFrame:
    """sigma_t : ex-ante *daily* volatility = EWM std of daily returns (60-day span).
    Callers pass clean_returns(ret) so the vol is on winsorised returns."""
    return ret.ewm(span=span, min_periods=span // 2).std()


def normalised_returns(ret: pd.DataFrame,
                       offsets=RETURN_OFFSETS,
                       span: int = VOL_SPAN) -> dict[int, pd.DataFrame]:
    """Feature group 1-5: r_{t-k,t} / (sigma_t * sqrt(k)) for each offset k."""
    price = _reconstruct_price(ret)                              # winsorised
    sigma = ex_ante_vol(price.pct_change(), span).replace(0.0, np.nan)   # vol on winsorised returns
    out = {}
    for k in offsets:
        # cumulative simple return over the past k days
        r_k = price / price.shift(k) - 1.0
        out[k] = r_k.div(sigma * np.sqrt(k))
    return out


def _ewma(price: pd.DataFrame, span: int) -> pd.DataFrame:
    """EWMA of price with decay lambda = (span-1)/span, i.e. pandas alpha = 1/span."""
    return price.ewm(alpha=1.0 / span, min_periods=1).mean()


def macd_indicator(price: pd.DataFrame, short: int, long: int) -> pd.DataFrame:
    """One volatility-normalised MACD indicator Y_t(short, long) (Baz 2015, steps c-e)."""
    macd = _ewma(price, short) - _ewma(price, long)                       # (c)
    # guard the normalising std: a constant / stale price stretch gives std == 0, and macd/0 -> inf,
    # which would poison the network (inf feature -> NaN forward). Treat 0-std as missing (NaN).
    q = macd.div(price.rolling(MACD_PRICE_STD,
                               min_periods=MACD_PRICE_STD // 2).std().replace(0.0, np.nan))    # (d)
    y = q.div(q.rolling(MACD_SIG_STD,
                        min_periods=MACD_SIG_STD // 2).std().replace(0.0, np.nan))             # (e)
    return y


def macd_features(ret: pd.DataFrame,
                  pairs=MACD_PAIRS) -> dict[tuple[int, int], pd.DataFrame]:
    """Feature group 6-8: the three MACD indicators."""
    price = _reconstruct_price(ret)
    return {(s, l): macd_indicator(price, s, l) for (s, l) in pairs}


def zscore_features(ret: pd.DataFrame,
                    windows=ZSCORE_WINDOWS) -> dict[int, pd.DataFrame]:
    """Feature group 9-10: rolling z-score of LOG-price over each window (DeePM mean-reversion).

    z_t = (log P_t - mean_w(log P)) / std_w(log P), matching the author's build_features.py
    (_add_zscore_features: min_periods = window//2, 0-std -> NaN). Captures over-extension /
    reversion potential, orthogonal to the trend (returns/MACD) features.

    Currently a no-op: ZSCORE_WINDOWS is () (disabled), so this returns {}."""
    price = _reconstruct_price(ret)                      # winsorised, NaN before first obs
    logp = np.log(price.where(price > 0))
    out = {}
    for w in windows:
        mp = max(1, w // 2)
        roll = logp.rolling(w, min_periods=mp)
        mean, std = roll.mean(), roll.std()
        out[w] = (logp - mean).div(std.replace(0.0, np.nan))
    return out


def clip_features_mad(feats: dict[str, pd.DataFrame],
                      window: int = MAD_CLIP_WINDOW,
                      sigma: float = MAD_CLIP_SIGMA) -> dict[str, pd.DataFrame]:
    """DeePM robust outlier control: clip each feature to [m_t +- sigma*1.4826*MAD_t], using a
    rolling median m_t and Median Absolute Deviation MAD_t (no look-ahead). MAD*1.4826 is a
    heavy-tail-robust sigma estimate, so sigma=5 clips only extreme outliers while preserving the
    core distribution. Applied per-asset (per-column), matching the author's build_features.py
    ::_clip_features_mad -- prevents gradient explosions from spurious feature spikes."""
    out = {}
    for name, df in feats.items():
        med = df.rolling(window, min_periods=1).median()
        mad = (df - med).abs().rolling(window, min_periods=1).median() * MAD_SCALE
        out[name] = df.clip(lower=med - sigma * mad, upper=med + sigma * mad)
    return out


def build_features(ret: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Assemble the enabled momentum features (8: 5 returns + 3 MACD; z-scores disabled).

    Parameters
    ----------
    ret : DataFrame (dates x asset_ids) of daily simple returns.

    Returns
    -------
    dict[str, DataFrame] keyed by FEATURE_NAMES (8 columns), each (dates x asset_ids),
    pre-normalised.  (CPD's nu/gamma are added later by dmn_alpha, not here.)
    """
    feats: dict[str, pd.DataFrame] = {}
    for k, df in normalised_returns(ret).items():
        feats[f"ret_{k}"] = df
    for (s, l), df in macd_features(ret).items():
        feats[f"macd_{s}_{l}"] = df
    for w, df in zscore_features(ret).items():
        feats[f"zprice_{w}"] = df
    feats = clip_features_mad(feats)             # DeePM MAD outlier control on all features
    # keep canonical order
    return {name: feats[name] for name in FEATURE_NAMES}


def features_to_panel(feats: dict[str, pd.DataFrame],
                      asset_ids: list[str]) -> np.ndarray:
    """Stack the feature dict into a dense array of shape (n_dates, n_assets, n_feat).

    Column order follows the key order of `feats`.  NaNs are preserved (the
    caller decides masking / warm-up).  asset_ids fixes the asset axis order.
    """
    names = list(feats.keys())
    n_dates = len(next(iter(feats.values())).index)
    arr = np.full((n_dates, len(asset_ids), len(names)), np.nan, dtype=np.float32)
    for j, name in enumerate(names):
        arr[:, :, j] = feats[name].reindex(columns=asset_ids).to_numpy(dtype=np.float32)
    return arr


if __name__ == "__main__":
    # tiny self-test on random data (no framework needed)
    idx = pd.bdate_range("2000-01-01", periods=800)
    cols = ["10", "20", "30"]
    rng = np.random.default_rng(0)
    ret = pd.DataFrame(rng.normal(0, 0.01, size=(len(idx), len(cols))),
                       index=idx, columns=cols)
    f = build_features(ret)
    print("features:", list(f.keys()))
    tail = pd.DataFrame({k: v["10"] for k, v in f.items()}).tail(3)
    print(tail.round(3).to_string())
    print("panel shape:", features_to_panel(f, cols).shape)
