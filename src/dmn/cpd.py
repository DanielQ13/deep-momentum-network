"""
dmn_cpd.py
==========
Gaussian-Process CHANGEPOINT DETECTION module (Wood-Roberts-Zohren 2021), fixed
lookback l = 63.  Hand-rolled in NumPy + Numba (no GPflow / TensorFlow) because the
work is hundreds of thousands of *tiny* 63-point GP fits, for which a TF graph per
fit is pure overhead.  Same maths and same nu/gamma outputs as the paper.

Per asset, per day t, on the last l standardised returns  r_hat  (Eq. 2):
  * fit a single Matern-3/2 GP           -> negative log marginal likelihood  nlml_M
  * fit a sigmoid-blended changepoint GP -> nlml_C   (two Matern-3/2 regions, Eq. 9)
  * severity  nu_t = 1 - sigmoid(nlml_C - nlml_M)            in (0, 1)   (Eq. 10)
  * location  gamma_t = c / l  (c = changepoint offset in the window)   in (0, 1)

Matern-3/2 kernel (Eq. 4):  k(x,x') = sh^2 (1 + sqrt3 d/lam) exp(-sqrt3 d/lam),
d = |x - x'|,  plus observation noise sn^2 on the diagonal.

Call cpd_frame(returns) or use the standalone CLI.
Input is a user-supplied pandas return panel; no proprietary data interface.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize



# ── fixed configuration ──────────────────────────────────────────────────────
# CPD lookback window (LBW) l, in trading days. Read from the environment AT IMPORT so that
# joblib/loky workers -- which re-import this module in a fresh interpreter rather than inheriting
# the parent's globals -- agree with the parent. Never set this by assigning L at runtime: the
# workers would not see it and you would silently cache one lookback's output under another's name.
#   DMN_CPD_L=21  python -m dmn.dmn_cpd      # Wood 2022 short timescale  (one month)
#   DMN_CPD_L=126 python -m dmn.dmn_cpd      # Wood 2022 long timescale   (half year)
# Wood-Giegerich-Roberts-Zohren 2022 run CPD "across different timescales l in {21, 126}, of a
# month and half-year"; Wood 2021 tests l in {21, 63, 126} separately. 63 stays the default.
L = int(os.environ.get("DMN_CPD_L", "63"))
CPD_START = "1970-01-01"                # from earliest available data (nu/gamma per asset from its start)
CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
PARTS_DIR = os.path.join(CACHE_DIR, "parts")
NU_PATH = os.path.join(CACHE_DIR, f"cpd_nu_{L}.parquet")
GAMMA_PATH = os.path.join(CACHE_DIR, f"cpd_gamma_{L}.parquet")
NU_BIC_PATH = os.path.join(CACHE_DIR, f"cpd_nu_bic_{L}.parquet")   # BIC-penalised severity

# BIC complexity penalty for the severity: changepoint model has 7 hyperparams vs the
# single Matern's 3 -> Delta_k = 4 extra, charged 0.5*Delta_k*ln(n) with n = window size L.
BIC_DELTA_K = 4
BIC_PENALTY = 0.5 * BIC_DELTA_K * np.log(L)             # ~= 8.29 nats

_SQRT3 = np.sqrt(3.0)
_LOG2PI = np.log(2.0 * np.pi)
_X = np.arange(L, dtype=np.float64)                      # window time indices 0..L-1
_D = np.abs(_X.reshape(-1, 1) - _X.reshape(1, -1))       # pairwise |x-x'| (L x L)


# ══════════════════════════════════════════════════════════════════════════════
# Numba-JIT'd NLML (Eq. 7) + ANALYTIC gradients
# ──────────────────────────────────────────────────────────────────────────────
# GPflow supplies L-BFGS-B with analytic marginal-likelihood gradients (via TF
# autodiff); we replicate that here by hand so the paper's single-start init
# (c = l/2) actually converges the changepoint location, instead of the numerical-
# gradient optimizer leaving c stuck. Params are optimised in log-space (lam, sh,
# sn) so they stay positive.  grad_k = sum( G .* dV/dtheta_k ), G = 0.5(V^-1 - a a^T).
# ══════════════════════════════════════════════════════════════════════════════
@njit(cache=True, fastmath=True)
def _nlml_and_G(V, y):
    """NLML (Eq. 7) and G = 0.5(V^-1 - alpha alpha^T) for the gradient contractions."""
    n = V.shape[0]
    for i in range(n):
        V[i, i] += 1e-8                                    # jitter for PD safety
    Lc = np.linalg.cholesky(V)                             # raises if not PD (caught in python)
    logdet = 0.0
    for i in range(n):
        logdet += np.log(Lc[i, i])                         # 0.5*log|V| = sum log diag(L)
    Vinv = np.linalg.inv(V)
    alpha = Vinv @ y
    nlml = 0.5 * (y @ alpha) + logdet + 0.5 * n * _LOG2PI
    G = 0.5 * (Vinv - np.outer(alpha, alpha))
    return nlml, G


@njit(cache=True, fastmath=True)
def _single_vg(theta, D, y):
    """Single Matern-3/2 GP: NLML + grad wrt (log lam, log sh, log sn)."""
    lam = np.exp(theta[0]); sh2 = np.exp(2.0 * theta[1]); sn2 = np.exp(2.0 * theta[2])
    r = _SQRT3 * D / lam
    E = np.exp(-r)
    K = sh2 * (1.0 + r) * E
    n = D.shape[0]
    V = K.copy()
    for i in range(n):
        V[i, i] += sn2
    nlml, G = _nlml_and_G(V, y)
    dK_dloglam = sh2 * r * r * E                           # dV/d(log lam)
    g0 = np.sum(G * dK_dloglam)
    g1 = np.sum(G * (2.0 * K))                             # dV/d(log sh) = 2K
    tr = 0.0
    for i in range(n):
        tr += G[i, i]
    g2 = 2.0 * sn2 * tr                                    # dV/d(log sn) = 2 sn^2 I
    return nlml, np.array([g0, g1, g2])


@njit(cache=True, fastmath=True)
def _cp_vg(theta, D, x, y):
    """Changepoint GP (Eq. 9): NLML + grad wrt (logl1,logsh1,logl2,logsh2, c, log s, log sn)."""
    lam1 = np.exp(theta[0]); sh1_2 = np.exp(2.0 * theta[1])
    lam2 = np.exp(theta[2]); sh2_2 = np.exp(2.0 * theta[3])
    c = theta[4]; s = np.exp(theta[5]); sn2 = np.exp(2.0 * theta[6])
    r1 = _SQRT3 * D / lam1; E1 = np.exp(-r1); K1 = sh1_2 * (1.0 + r1) * E1
    r2 = _SQRT3 * D / lam2; E2 = np.exp(-r2); K2 = sh2_2 * (1.0 + r2) * E2
    sig = 1.0 / (1.0 + np.exp(-s * (x - c)))               # region-1 weight w1
    w2 = 1.0 - sig
    W1 = np.outer(sig, sig); W2 = np.outer(w2, w2)
    n = D.shape[0]
    V = K1 * W1 + K2 * W2
    for i in range(n):
        V[i, i] += sn2
    nlml, G = _nlml_and_G(V, y)
    g0 = np.sum(G * (sh1_2 * r1 * r1 * E1 * W1))           # d/d log lam1
    g1 = np.sum(G * (2.0 * K1 * W1))                       # d/d log sh1
    g2 = np.sum(G * (sh2_2 * r2 * r2 * E2 * W2))           # d/d log lam2
    g3 = np.sum(G * (2.0 * K2 * W2))                       # d/d log sh2
    p = -s * sig * w2                                      # d sig / d c
    dV_dc = K1 * (np.outer(p, sig) + np.outer(sig, p)) \
        + K2 * (np.outer(-p, w2) + np.outer(w2, -p))
    g4 = np.sum(G * dV_dc)                                 # d/d c
    q = s * sig * w2 * (x - c)                             # d sig / d log s
    dV_dls = K1 * (np.outer(q, sig) + np.outer(sig, q)) \
        + K2 * (np.outer(-q, w2) + np.outer(w2, -q))
    g5 = np.sum(G * dV_dls)                                # d/d log s
    tr = 0.0
    for i in range(n):
        tr += G[i, i]
    g6 = 2.0 * sn2 * tr                                    # d/d log sn
    return nlml, np.array([g0, g1, g2, g3, g4, g5, g6])


# ══════════════════════════════════════════════════════════════════════════════
# per-window fit
# ══════════════════════════════════════════════════════════════════════════════
_SINGLE_BOUNDS = [(-8.0, 8.0)] * 3
_CP_BOUNDS = [(-8.0, 8.0)] * 4 + [(1.0, L - 1.0)] + [(-4.0, 4.0), (-8.0, 8.0)]


def _fit_single(y):
    """Matern-3/2 fit. Per paper: REINITIALISE every timestep to all hyperparams = 1
    (log 0) -- NO warm-start ('more stable than borrowing from the previous timestep')."""
    def objgrad(t):
        try:
            v, g = _single_vg(t, _D, y)
            return float(v), np.asarray(g, dtype=np.float64)
        except Exception:
            return 1e10, np.zeros(3)
    res = minimize(objgrad, np.zeros(3), jac=True, method="L-BFGS-B",
                   bounds=_SINGLE_BOUNDS, options={"maxiter": 60})
    return res.x, float(res.fun)


def _fit_cp(y, theta_m):
    """Changepoint fit. Per paper: init c = l/2, s = 1, and both regions (k_xi1, k_xi2)
    to the just-fitted Matern params (same values). Single L-BFGS-B with analytic grad."""
    a_m, b_m, cn_m = theta_m
    x0 = np.array([a_m, b_m, a_m, b_m, L / 2.0, 0.0, cn_m])   # c=l/2, log s=0 (s=1), regions=Matern

    def objgrad(t):
        try:
            v, g = _cp_vg(t, _D, _X, y)
            return float(v), np.asarray(g, dtype=np.float64)
        except Exception:
            return 1e10, np.zeros(7)
    res = minimize(objgrad, x0, jac=True, method="L-BFGS-B",
                   bounds=_CP_BOUNDS, options={"maxiter": 100})
    return res.x, float(res.fun)


def cpd_point(window: np.ndarray):
    """nu, gamma for one length-L window of raw returns (paper-exact fit, no warm-start)."""
    w = window.astype(np.float64)
    mu, sd = w.mean(), w.std()
    if not np.isfinite(sd) or sd < 1e-12:
        return 0.0, 0.5                                    # flat window -> no changepoint
    y = (w - mu) / sd                                       # standardise (Eq. 2)

    theta_m, nlml_m = _fit_single(y)                        # Matern (reinit all-ones)
    theta_c, nlml_c = _fit_cp(y, theta_m)                  # changepoint (c=l/2, s=1, regions=Matern)

    nu = 1.0 - 1.0 / (1.0 + np.exp(-(nlml_c - nlml_m)))     # Eq. 10 severity
    gamma = float(np.clip(theta_c[4] / L, 0.0, 1.0))        # Eq. 10 location (c in local coords)
    return float(nu), gamma


def cpd_series(ret: pd.Series, start: str = CPD_START, stride: int = 1):
    """Rolling CPD over one asset's clean return series -> (nu, gamma) Series on trading dates.

    stride > 1 computes CPD every `stride` days and forward-fills between (approximation
    that trades a little location precision for a `stride`x speedup)."""
    s = ret.dropna()
    s = s[s.index >= pd.Timestamp(start) - pd.Timedelta(days=140)]   # small pre-roll buffer
    vals = s.values
    idx = s.index
    nu = np.full(len(s), np.nan)
    gm = np.full(len(s), np.nan)
    start_ts = pd.Timestamp(start)
    for i in range(L - 1, len(s)):
        if idx[i] < start_ts:
            continue
        if stride > 1 and ((i - (L - 1)) % stride) and i != len(s) - 1:
            continue
        nu[i], gm[i] = cpd_point(vals[i - L + 1: i + 1])
    nu_s = pd.Series(nu, index=idx, name=ret.name).ffill()
    gm_s = pd.Series(gm, index=idx, name=ret.name).ffill()
    keep = nu_s.notna()
    return nu_s[keep], gm_s[keep]




def cpd_frame(returns: pd.DataFrame, stride: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute causal CPD features for a supplied returns panel (no external data source)."""
    nus, gammas = {}, {}
    for asset in returns.columns:
        nus[asset], gammas[asset] = cpd_series(returns[asset], stride=stride)
    return (pd.DataFrame(nus).reindex(returns.index),
            pd.DataFrame(gammas).reindex(returns.index))

def bic_severity(nu: pd.DataFrame, lookback: int = L) -> pd.DataFrame:
    """BIC-corrected severity; original severity is unchanged."""
    penalty = 0.5 * BIC_DELTA_K * np.log(lookback)
    clipped = nu.clip(1e-12, 1 - 1e-12)
    delta = np.log(clipped / (1 - clipped))
    out = 1 / (1 + np.exp(-(delta - penalty)))
    return out.where(nu.ne(0), 0).where(nu.notna())
