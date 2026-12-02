"""
dmn_lstm.py
===========
The Deep-Momentum-Network LSTM (Lim-Zohren-Roberts 2019 / Wood et al. 2021), in
PyTorch (CPU).  The model maps a sequence of configurable input features
(8 price momentum inputs plus optional multi-timescale CPD severity/location) directly to
a position X_t in (-1, 1) via tanh, and is trained by DIRECTLY MAXIMISING the
annualised Sharpe ratio of the resulting volatility-scaled returns (no labels).

Training follows the paper: each asset's series is cut into non-overlapping
trajectories of tau = 63 steps; the LSTM is unrolled across each trajectory; the
Sharpe loss is taken over all (asset, timestep) pairs in the minibatch.  A 50-
iteration random search over the hyperparameter grid is run per expanding-window
block and the config with the best VALIDATION Sharpe is kept.  The search is
parallelised across CPU cores with joblib (each worker single-threaded to avoid
oversubscription); optional Intel AVX-512 via intel-extension-for-pytorch if present.
"""

from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn as nn

try:                                    # optional AVX-512 acceleration; harmless if absent
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except Exception:
    ipex = None
    _HAS_IPEX = False

# ── fixed training constants ─────────────────────────────────────────────────
TAU = 63                 # LSTM sequence / trajectory length tau. Wood-Giegerich-Roberts-Zohren 2022
                         # ("Trading with the Momentum Transformer"), Exhibit "Fixed Model Parameters",
                         # LSTM column: sequence length = 63 (one quarter). The paper notes a ~quarter
                         # lookback "has previously been found to be optimal for LSTM-based DMNs";
                         # only the Decoder-Only TFT benefits from tau=252. (DeePM used 84.)
SIGMA_TGT = 0.10         # annualised vol target inside the Sharpe loss (scale-invariant: Sharpe
                         #   is unchanged by it; kept equal to the engine vol_target for clarity)
MAX_EPOCHS = int(os.environ.get("DMN_MAX_EPOCHS", "300"))   # max training epochs/config (used when MAX_STEPS=0)
MAX_STEPS = int(os.environ.get("DMN_MAX_STEPS", "0"))       # >0: cap training by gradient STEPS instead of
                         #   epochs (the author's "iterations", e.g. 1000). Steps don't scale with dataset
                         #   size, so this is comparable across blocks; 0 keeps the legacy epoch cap.
PATIENCE = 25            # early-stopping patience (validation passes w/o val-Sharpe improvement).
                         # Wood 2022 Fixed Model Parameters, LSTM column: "Stopping patience" = 25,
                         # "No. epochs" = 300 -> MAX_EPOCHS above. Both already paper-exact.
N_FEATURES = 12          # 5 returns + 3 MACD + (nu,gamma) at each CPD lookback l in {21,126}
                         # (z-scores disabled in dmn_features). Only a default: the real input
                         # size is always taken from the data, tr[0].shape[-1].
ANN = float(np.sqrt(252.0))

# ── SoftMin robust objective (DeePM / Wood-Roberts-Zohren, EVaR dual) ─────────
# L = -SR_pool - lambda * SoftMin_tau({SR_b}), with SoftMin_tau = -tau*log(mean_b exp(-SR_b/tau)),
# a smooth minimum that concentrates gradient on the WORST windows. In the paper a "window" b is a
# quarter of the diversified PORTFOLIO; our loss is still channel-independent (pooled per-asset
# tau-day chunks), so here a window == one chunk (one asset's TAU=84-day trajectory). Set lambda via env
# for A/B: DMN_SOFTMIN_LAMBDA=0 reproduces the plain pooled-Sharpe loss exactly. Per-chunk windows
# are noisier than portfolio-quarters, so raise tau (0.3-0.5) if training destabilises.
#
# *** ON by default at the DeePM paper values: tau = 1/5, lambda = 0.1 ***
#     "The SoftMin loss hyperparameters tau=1/5 and lambda=0.1 were selected based on validation
#      Sharpe, which does not include the SoftMin loss term."   (DeePM, Sec. Experimental Setup)
# NOTE the paper contradicts itself once: its ablation prose instead says "(tau=0.5, lambda=1/5)".
# We follow the experimental-setup statement (tau=0.2, lambda=0.1); both lie inside the ablated
# range tau in {0.05, 1}. SR_b is ANNUALISED here (x sqrt(252)) -- required for tau=0.2 to behave
# as a smooth min at all, since un-annualised daily Sharpes are O(0.06) << tau.
# Set DMN_SOFTMIN_LAMBDA=0 to recover the plain pooled Sharpe of Lim 2019 / Wood 2021 / Wood 2022.
SOFTMIN_TAU = float(os.environ.get("DMN_SOFTMIN_TAU", "0.2"))
SOFTMIN_LAMBDA = float(os.environ.get("DMN_SOFTMIN_LAMBDA", "0.1"))

# ── portfolio-level loss (author-faithful): whole-batch Sharpe + portfolio-window SoftMin ─────
# When on (DMN_PORTFOLIO_LOSS=1), each training step is ONE gradient update over the WHOLE chunk
# set: captured returns are aggregated to a PORTFOLIO daily return series R_t (mean across assets
# active each day, via the tid day index), the pooled Sharpe is taken over ALL of {R_t}, and the
# SoftMin windows are contiguous quarters of the PORTFOLIO series (matching the author's
# per-portfolio-window SoftMin). Validation (_eval_sharpe) is already portfolio-level. Default off
# -> the channel-independent per-64-chunk minibatch loss (robust_sharpe_loss). Memory scales with
# the block's chunk count -- bound it with dmn_rolling_years (trailing train window) if it OOMs.
# *** ON by default: this is the DeePM objective. ***  The paper's windows are windows of the
# PORTFOLIO series, not of one asset's trajectory: "we partition the training sequence into B
# non-overlapping windows (e.g., quarterly blocks)" applied to R^net_{t+1} = (1/N_t) sum_i (...),
# and SR_pool "treats the entire mini-batch history as a single contiguous equity curve".
# robust_sharpe_loss's per-asset-chunk SoftMin is NOT that (see the audit's Delta-02) -- an
# adversary over single-asset 63-day windows reweights idiosyncratic noise, not regimes.
# DMN_PORTFOLIO_LOSS=0 falls back to the per-chunk minibatch loss.
PORTFOLIO_LOSS = bool(int(os.environ.get("DMN_PORTFOLIO_LOSS", "1")))
SOFTMIN_WIN = int(os.environ.get("DMN_SOFTMIN_WIN", "63"))     # portfolio SoftMin window (~quarter)

# ── sequence burn-in (DeePM pre_loss_steps) ──────────────────────────────────
# Exclude the first N timesteps of each TAU-window from the loss AND the validation metric,
# so the LSTM hidden state (which starts cold at h0=0 on every chunk) matures before it
# contributes gradients / is scored. Author uses 21 on an 84-step window. Set via env.
# This ALSO sets the ROLLING chunk stride in build_chunks (stride = tau - PRE_LOSS_STEPS), so chunks
# overlap by exactly the burn-in and the scored regions tile once -> burn-in costs NO data (matches
# the DeePM dataset: step_size = seq_len - pre_loss_steps). PRE_LOSS_STEPS=0 -> non-overlapping tiles.
# DEFAULT 0 -> Wood 2022 sampling. That paper's LSTM has NO burn-in: its "Delta train start time"
# is 63 = tau, i.e. the training set is partitioned into NON-OVERLAPPING sequences, every one of the
# 63 timesteps contributes to the Sharpe loss, and the sequence order is shuffled each epoch (which
# _train_to_budget already does via torch.randperm). With PRE_LOSS_STEPS=0 the stride below becomes
# tau - 0 = 63 = tau, reproducing that exactly. Set 21 to restore DeePM's burn-in + overlap.
PRE_LOSS_STEPS = int(os.environ.get("DMN_PRE_LOSS_STEPS", "0"))

# ── V-VSN (optional per-asset feature-selection front-end; DeePM PerVariableVSN) ──
# When on, a Vectorized Variable Selection Network with FiLM static-context (a learnable
# ticker embedding s_i) sits before the LSTM and learns a per-timestep, per-asset soft
# feature gate. Toggle via env DMN_USE_VVSN=1. Off by default (baseline unchanged).
# N_ASSETS (universe size, for the ticker embedding) is set by dmn_alpha before the search
# and BAKED INTO each cfg so loky workers get it (runtime module globals don't cross processes).
USE_VVSN = bool(int(os.environ.get("DMN_USE_VVSN", "0")))
N_ASSETS = None            # universe size; set by dmn_alpha (L.N_ASSETS = len(ids)) when USE_VVSN
VVSN_CTX = 32              # per-asset (ticker) static-context / embedding dim s_i
# V-VSN internal width. Default 32 (slim: the grouped convs cost ~F*hidden channels, so a small
# width is much cheaper than the author's full d_model=64/128 with little capacity loss on a 10-12
# feature input). Set DMN_VVSN_HIDDEN=0 for FULL width (= the LSTM hidden, author-faithful). Read
# from env at import so loky workers (which inherit env) agree.
VVSN_HIDDEN = int(os.environ.get("DMN_VVSN_HIDDEN", "32"))
# LSTM hidden-state priming (DeePM eq.20): h0,c0 = tanh(W0 s_i), so the recurrence starts from the
# asset identity instead of zeros. Optional; W0 is zero-init so it starts == the zero-state baseline.
USE_PRIME = bool(int(os.environ.get("DMN_PRIME_HIDDEN", "0")))

# ── Temporal Transformer (DeePM stage 3): ResSwiGLU adapter + causal Temporal MHA ──
# On top of the LSTM output h^lstm (channel-independent -- each asset attends only over its OWN
# history, no cross-asset mixing). Faithful to the author's TemporalBackbone/TransformerBlock
# (deepm_layers.py) as used by AdvancedTemporalBaseline (is_cross_section=False -> per-asset pooled
# loss, exactly our setup):
#     z = ResSwiGLU(h^lstm)                                  # "lstm_gate" adapter
#     a = LayerNorm(z + dropout(MHA(z, z, z; CAUSAL)))       # TransformerBlock attn (post-norm, no ReZero)
#     H = ResSwiGLU(a)                                        # TransformerBlock ffn
# and the position head reads H instead of h^lstm. This completes the paper's Temporal Backbone
# (V-VSN -> LSTM -> Attention). ResSwiGLU is a Post-Norm gated (SwiGLU) FFN with a residual
# (no zero-init, matching the author -- the residual alone lets it lean on the LSTM features).
# The cross-sectional / macro-graph stages are NOT built here. Toggle DMN_TEMPORAL_ATTN=1.
USE_TATTN = bool(int(os.environ.get("DMN_TEMPORAL_ATTN", "0")))
TATTN_HEADS = int(os.environ.get("DMN_TATTN_HEADS", "4"))     # attention heads (author=4); must divide hidden (64/128 ok)

# ── hyperparameter random-search grid ────────────────────────────────────────
# Tracks Wood 2022 "Hyperparameter Search Grid", LSTM column, trimmed at the top end:
#     paper                                   here
#     dropout        0.1,0.2,0.3,0.4,0.5      0.2,0.3,0.4,0.5      (drop 0.1)
#     lr             1e-4,1e-3,1e-2,1e-1      1e-4,1e-3,1e-2       (drop 1e-1)
#     mini-batch     64,128,256               64,128               (drop 256)
#     max grad norm  1e-2,1e0,1e2             1e-2,1e0,1e2         (exact)
#     LSTM hidden    5,10,20,40,80,160        16,32,64,128         (powers of 2)
# weight_decay is NOT searched: the papers use plain Adam with no decay, and cfg.get(
# "weight_decay", 0.0) makes its absence mean exactly that.
# OPTIMISER: torch.optim.Adam, matching all three papers (Wood 2022 Sec. "Training details":
# "minibatch Stochastic Gradient Descent (SGD), using the Adam optimiser").
# weight_decay is NOT a paper axis -- their LSTM regularises with dropout + max-norm(3) + early
# stopping only. It is kept here as a local axis, but note the semantics changed with the
# optimiser: under Adam, weight_decay is COUPLED L2 (the penalty is added to the gradient and
# then divided by Adam's per-parameter sqrt(v) denominator, so the effective decay is largest on
# rarely-updated weights) rather than AdamW's decoupled decay. Set the axis to [0.0] for a
# 4*4*2*3*3 = 288 unique configs -- see sample_configs on 50-draw coverage.
GRID = {
    "dropout":        [0.2, 0.3, 0.4, 0.5],
    "hidden":         [16, 32, 64, 128],
    "batch":          [64, 128],
    "lr":             [1e-4, 1e-3, 1e-2],
    #"weight_decay":   [1e-5, 1e-4, 1e-3],       # COUPLED L2 under Adam; not a paper axis ([0.0] = paper)
    "max_grad_norm":  [1e-2, 1.0, 1e2],
}


def sample_configs(n_iter: int, seed: int = 0):
    """Sample n_iter random configs from GRID (values are already native python types).

    Sampling is WITH REPLACEMENT, matching the paper's "random grid search" over a grid far
    larger than the search budget (Wood 2022 uses 50 iterations over a 1,080-point LSTM grid,
    i.e. ~4.6% coverage). At |GRID| = 288 and n_iter = 50, expect ~46 distinct configs
    (288*(1-(287/288)^50)) -- so duplicates are now rare, unlike the old 36-point grid where
    50 draws collapsed to 29 distinct."""
    rng = np.random.default_rng(seed)
    return [{k: v[int(rng.integers(len(v)))] for k, v in GRID.items()}
            for _ in range(n_iter)]


# ══════════════════════════════════════════════════════════════════════════════
# model + loss
# ══════════════════════════════════════════════════════════════════════════════
MAX_NORM = 3.0           # max-norm constraint on the output layer weights (author: max_norm(3))


class ResSwiGLU(nn.Module):
    """DeePM adapter A(x): Post-Norm gated (SwiGLU) FFN with a residual -- verbatim structure from
    the author's deepm_layers.ResSwiGLU:  out = LN( x + dropout(W_out( val ⊙ SiLU(gate) )) ), where
    (val, gate) = chunk(W_gate_val(x)). Both linears are bias-free; two dropouts (on the gated
    hidden and after W_out). No zero-init -- the residual alone lets the block default toward its
    input (the LSTM's local features) until the SwiGLU branch earns weight."""

    def __init__(self, hidden_size: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.w_gate_val = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.w_out = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        val, gate = self.w_gate_val(x).chunk(2, dim=-1)
        hidden = self.dropout1(val * nn.functional.silu(gate))     # SwiGLU: W1x ⊙ SiLU(Vx)
        return self.norm(x + self.dropout2(self.w_out(hidden)))    # post-norm residual


class TransformerBlock(nn.Module):
    """DeePM TransformerBlock (deepm_layers.py): post-norm self-attention + ResSwiGLU FFN.
        a = LN(x + alpha * dropout(MHA(x, k, v; attn_mask)));  out = ResSwiGLU(a)
    For the causal TEMPORAL block ReZero is off (alpha buffer = 1.0), matching the author's default
    (REZERO_DEFAULT=False); it is only turned on for the cross-sectional / graph spatial blocks."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.ffn = ResSwiGLU(hidden_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("alpha_attn", torch.tensor(1.0))     # no ReZero for the temporal block

    def forward(self, x, mask=None):
        attn_out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        x = self.norm1(x + self.alpha_attn * self.dropout(attn_out))
        return self.ffn(x)


def _causal_mask(size: int, device) -> torch.Tensor:
    """Additive float mask (0 on/below diagonal, -inf above) -> query t attends only to <= t.
    Matches deepm.TemporalBackbone._generate_causal_mask (triu(diagonal=1) filled with -inf)."""
    m = torch.triu(torch.ones(size, size, device=device), diagonal=1)
    return m.masked_fill(m == 1, float("-inf"))


class PerVariableVSN(nn.Module):
    """Vectorized per-variable Variable Selection Network with FiLM static-context
    modulation -- faithful to DeePM's PerVariableVSN (deepm_layers.py). Grouped kernel-1
    convs embed each of the F features independently (1 -> hidden); FiLM(gamma, beta),
    conditioned on the per-asset static context s_i, modulates them (initialised to
    IDENTITY: gamma=1, beta=0, so it starts as a no-op); a softmax over features gives
    per-timestep selection weights; a SiLU-GLU extracts each feature's value; the
    feature-weighted sum -> (B, T, hidden) feeds the LSTM."""

    def __init__(self, num_vars: int, hidden_dim: int, context_dim: int, dropout: float = 0.2):
        super().__init__()
        self.num_vars, self.hidden_dim = num_vars, hidden_dim
        self.feature_embedding = nn.Conv1d(num_vars, num_vars * hidden_dim, 1, groups=num_vars)
        self.feature_gate = nn.Conv1d(num_vars * hidden_dim, num_vars * hidden_dim, 1, groups=num_vars)
        self.feature_val = nn.Conv1d(num_vars * hidden_dim, num_vars * hidden_dim, 1, groups=num_vars)
        self.film = nn.Linear(context_dim, 2 * num_vars * hidden_dim)
        nn.init.constant_(self.film.weight, 0.0)                 # FiLM starts as identity ...
        mid = self.film.bias.shape[0] // 2
        nn.init.constant_(self.film.bias[:mid], 1.0)             #   gamma = 1
        nn.init.constant_(self.film.bias[mid:], 0.0)             #   beta  = 0
        self.weight_network = nn.Sequential(nn.Linear(num_vars * hidden_dim, num_vars),
                                            nn.Softmax(dim=-1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context):                              # x:(B,T,F)  context:(B,ctx)
        B, T, _ = x.shape
        embed = self.feature_embedding(x.transpose(1, 2)).transpose(1, 2)   # (B,T,F*H)
        gamma, beta = self.film(context).chunk(2, dim=-1)                   # (B,F*H) each
        mod = embed * gamma.unsqueeze(1) + beta.unsqueeze(1)               # (B,T,F*H)  FiLM
        weights = self.weight_network(mod).unsqueeze(-1)                    # (B,T,F,1) softmax over F
        mt = mod.transpose(1, 2)                                            # (B,F*H,T)
        gv = self.feature_val(mt) * nn.functional.silu(self.feature_gate(mt))   # SiLU-GLU
        proc = self.dropout(gv.transpose(1, 2)).view(B, T, self.num_vars, self.hidden_dim)
        return (proc * weights).sum(dim=2)                                  # (B,T,H)


class DMNLSTM(nn.Module):
    def __init__(self, hidden: int, dropout: float, input_size: int = N_FEATURES,
                 use_vvsn: bool = False, n_assets: int = None, use_prime: bool = False,
                 use_tattn: bool = False):
        super().__init__()
        # optional V-VSN front-end and/or hidden-state priming (both need a universe size for s_i)
        self.use_vvsn = bool(use_vvsn) and (n_assets is not None) and (n_assets > 0)
        self.use_prime = bool(use_prime) and (n_assets is not None) and (n_assets > 0)
        self.use_tattn = bool(use_tattn)                           # causal temporal transformer on LSTM out
        # author applies dropout on the LSTM INPUTS (Keras LSTM dropout=) AND again after it;
        # a single-layer nn.LSTM ignores its `dropout=` arg, so we drop the inputs explicitly.
        self.in_drop = nn.Dropout(dropout)
        if self.use_vvsn or self.use_prime:
            self.ticker_emb = nn.Embedding(n_assets, VVSN_CTX)          # static context s_i (shared)
        if self.use_vvsn:
            vh = VVSN_HIDDEN if VVSN_HIDDEN else hidden                 # slim VSN width if DMN_VVSN_HIDDEN set
            self.vvsn = PerVariableVSN(input_size, vh, VVSN_CTX, dropout)
            lstm_in = vh                                               # VSN output dim
        else:
            lstm_in = input_size
        if self.use_prime:                                             # DeePM eq.20: h0,c0 = tanh(W0 s_i)
            self.h0_proj = nn.Linear(VVSN_CTX, 2 * hidden)
            nn.init.constant_(self.h0_proj.weight, 0.0)                #   zero-init -> starts as zero state
            nn.init.constant_(self.h0_proj.bias, 0.0)
        self.lstm = nn.LSTM(lstm_in, hidden, batch_first=True)
        if self.use_tattn:                                         # DeePM temporal backbone (stage 3)
            heads = TATTN_HEADS if (hidden % TATTN_HEADS == 0) else 1
            self.lstm_gate = ResSwiGLU(hidden, dropout)            # z = A(h^lstm)
            self.temporal_attn = TransformerBlock(hidden, heads, dropout)   # causal self-attn + ffn
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, aid=None):             # x:(B,T,F)  aid:(B,) asset ids (V-VSN / priming)
        s = None
        if self.use_vvsn or self.use_prime:
            if aid is None:
                raise ValueError("V-VSN / hidden-priming model requires asset ids (aid) at forward time")
            s = self.ticker_emb(aid)                        # (B, VVSN_CTX) static context s_i
        if self.use_vvsn:
            x = self.vvsn(x, s)                             # (B,T,H) selected features
        hcn = None
        if self.use_prime:                                  # prime (h0,c0) with the asset identity
            h0, c0 = torch.tanh(self.h0_proj(s)).chunk(2, dim=-1)
            hcn = (h0.unsqueeze(0).contiguous(), c0.unsqueeze(0).contiguous())   # (1,B,hidden)
        h, _ = self.lstm(self.in_drop(x), hcn)              # (B, T, H)
        if self.use_tattn:                                  # z=A(h); H=TransformerBlock(z; causal)
            z = self.lstm_gate(h)
            h = self.temporal_attn(z, mask=_causal_mask(z.shape[1], z.device))
        return torch.tanh(self.head(self.drop(h))).squeeze(-1)   # (B, T) positions in (-1,1)


def _apply_max_norm(model, max_norm: float = MAX_NORM):
    """Renormalise the output-layer weights so their L2 norm <= max_norm, matching the
    author's Keras kernel_constraint=max_norm(3). Applied after each optimiser step."""
    with torch.no_grad():
        w = model.head.weight                   # (1, hidden)
        w.copy_(w.renorm(p=2, dim=0, maxnorm=max_norm))


def _burn_in(mask):
    """Zero the first PRE_LOSS_STEPS columns of a (B, tau) mask so those cold-start timesteps
    are excluded from the loss / selection (DeePM sequence burn-in). No-op when PRE_LOSS_STEPS=0."""
    if PRE_LOSS_STEPS <= 0:
        return mask
    keep = torch.arange(mask.shape[1], device=mask.device) >= PRE_LOSS_STEPS
    return mask & keep


def sharpe_loss(pos, r_next, sigma, mask):
    """-annualised Sharpe of R = pos * (sigma_tgt/sigma) * r_next over masked entries."""
    mask = _burn_in(mask)
    R = pos * (SIGMA_TGT / sigma) * r_next
    R = R[mask]
    if R.numel() < 2:
        return pos.sum() * 0.0                  # degenerate batch -> zero (keeps graph)
    mean = R.mean()
    std = R.std(unbiased=False) + 1e-8
    return -(mean / std) * ANN


def robust_sharpe_loss(pos, r_next, sigma, mask, lam: float = None, tau: float = None):
    """Pooled Sharpe + lambda * SoftMin over per-chunk (63-day asset-window) Sharpes.

    L = -SR_pool - lam * SoftMin_tau({SR_b}),  SoftMin_tau = -tau*log(mean_b exp(-SR_b/tau)).
    Each ROW of `pos` is one asset's tau=63-day trajectory, i.e. one window b; SR_b is that
    window's annualised Sharpe. The SoftMin is a smooth minimum (EVaR dual) that puts almost
    all gradient weight q_b ~ exp(-SR_b/tau) on the worst windows, so the model can't buy a
    good average by sacrificing bad regimes -- the paper's single largest stability driver.

    With lam <= 0 this returns exactly -SR_pool = sharpe_loss(...), so it is a drop-in that
    reproduces the current loss when SoftMin is disabled (DMN_SOFTMIN_LAMBDA=0)."""
    lam = SOFTMIN_LAMBDA if lam is None else lam
    tau = SOFTMIN_TAU if tau is None else tau
    mask = _burn_in(mask)                                  # drop cold-start steps from the loss
    R = pos * (SIGMA_TGT / sigma) * r_next                 # (B, tau) captured returns
    Rp = R[mask]
    if Rp.numel() < 2:
        return pos.sum() * 0.0                             # degenerate batch -> keep graph
    sr_pool = Rp.mean() / (Rp.std(unbiased=False) + 1e-8) * ANN
    if lam <= 0:
        return -sr_pool                                    # == sharpe_loss: exact baseline

    # per-window (per-chunk) Sharpe, masked; keep only chunks with enough valid steps
    mf = mask.float()
    cnt = mf.sum(1)                                        # (B,) valid steps per chunk
    valid = cnt >= (TAU // 2)
    if int(valid.sum()) < 2:
        return -sr_pool                                    # too few windows for a meaningful min
    Rw = R * mf                                            # zero masked steps (contribute 0 to both moments)
    n = cnt.clamp(min=1.0)
    mean_w = Rw.sum(1) / n
    var_w = (Rw.pow(2).sum(1) / n - mean_w.pow(2)).clamp(min=0.0)
    srb = (mean_w / (var_w.sqrt() + 1e-8) * ANN)[valid]    # (B',) per-window Sharpes
    # SoftMin_tau = -tau * logsumexp(-srb/tau - log B')   (numerically stable smooth min)
    softmin = -tau * torch.logsumexp(-srb / tau - float(np.log(srb.numel())), dim=0)
    return -sr_pool - lam * softmin


def portfolio_sharpe_loss(pos, r_next, sigma, mask, tid, lam: float = None, tau: float = None,
                          win: int = None):
    """Author-faithful PORTFOLIO-level robust Sharpe (requires a whole-batch / day-complete set).

    Aggregate captured returns to a PORTFOLIO daily series R_t = mean over assets active on day t,
    then  L = -SR_pool({R_t}) - lam * SoftMin over contiguous `win`-day windows of {R_t}. Unlike
    robust_sharpe_loss (per-asset-window SoftMin, per-minibatch pool), here the pool is over ALL
    days in the batch and the SoftMin "sample b" is a PORTFOLIO window (matches DeePM). `tid` gives
    each step's absolute day index so returns are grouped by day. With lam<=0 -> just -SR_pool."""
    lam = SOFTMIN_LAMBDA if lam is None else lam
    tau = SOFTMIN_TAU if tau is None else tau
    win = SOFTMIN_WIN if win is None else win
    m = _burn_in(mask)
    R = pos * (SIGMA_TGT / sigma) * r_next                 # (M, T) captured returns
    Rf = R[m]; d = tid[m]                                   # flatten masked (asset,step) -> day
    if Rf.numel() < 2:
        return pos.sum() * 0.0
    uniq, inv = torch.unique(d, return_inverse=True)        # sorted unique days
    ssum = torch.zeros(uniq.numel(), dtype=Rf.dtype).scatter_add_(0, inv, Rf)
    scnt = torch.zeros(uniq.numel(), dtype=Rf.dtype).scatter_add_(0, inv, torch.ones_like(Rf))
    Rt = ssum / scnt                                        # portfolio daily return (in day order)
    if Rt.numel() < 2 or Rt.std() == 0:
        return pos.sum() * 0.0
    sr_pool = Rt.mean() / (Rt.std(unbiased=False) + 1e-8) * ANN      # pooled over the WHOLE series
    if lam <= 0:
        return -sr_pool
    B = Rt.numel() // win                                   # contiguous portfolio windows (~quarters)
    if B < 2:
        return -sr_pool
    Rw = Rt[:B * win].reshape(B, win)
    mean_w = Rw.mean(1)
    var_w = Rw.var(1, unbiased=False)
    srb = mean_w / (var_w.sqrt() + 1e-8) * ANN             # (B,) per-portfolio-window Sharpes
    softmin = -tau * torch.logsumexp(-srb / tau - float(np.log(B)), dim=0)
    return -sr_pool - lam * softmin


# ══════════════════════════════════════════════════════════════════════════════
# data prep: per-asset non-overlapping tau-length trajectories
# ══════════════════════════════════════════════════════════════════════════════
def build_chunks(X, r_next, sig, tau: int = TAU):
    """X (T,N,F), r_next (T,N), sig (T,N) -> stacked trajectories.

    Returns float32 arrays feat (M,tau,F), ret (M,tau), sg (M,tau), msk (M,tau) bool,
    tid (M,tau) int32 = the absolute panel row (calendar-day) index of each step, and
    aid (M,) int64 = the asset-column index n each chunk came from (for the V-VSN ticker
    embedding). A timestep is valid (msk=1) where features, r_next, sig are all finite and
    sig>0. Feature NaNs are zero-filled (masked out of the loss). Chunks with <tau//3 valid
    steps are dropped. tid lets the validation metric group captured returns by DAY across
    assets (diversified-portfolio Sharpe), as in the authors' reference repo."""
    T, N, F = X.shape
    # ROLLING windows (DeePM): step by tau - PRE_LOSS_STEPS so consecutive chunks overlap by exactly
    # the burn-in; with burn-in masking (_burn_in) the SCORED regions tile contiguously -> every day
    # is scored once and the burn-in is free (warmup drawn from the prior chunk's tail). PRE_LOSS_STEPS=0
    # -> stride=tau (legacy non-overlapping tiles).
    stride = max(1, tau - PRE_LOSS_STEPS)
    feats, rets, sgs, msks, tids, aids = [], [], [], [], [], []
    for n in range(N):
        Xn, rn, sn = X[:, n, :], r_next[:, n], sig[:, n]
        finite = (np.isfinite(Xn).all(1) & np.isfinite(rn) & np.isfinite(sn) & (sn > 0))
        # trajectory start indices: from first finite row, stepping by `stride`
        valid_idx = np.where(finite)[0]
        if valid_idx.size < tau // 3:
            continue
        start = valid_idx[0]
        for s in range(start, T - tau + 1, stride):
            e = s + tau
            m = finite[s:e]
            if m.sum() < tau // 3:
                continue
            f = np.nan_to_num(Xn[s:e], nan=0.0, posinf=0.0, neginf=0.0)   # zero ALL non-finite
            r = np.nan_to_num(rn[s:e], nan=0.0, posinf=0.0, neginf=0.0)   # (inf would poison the LSTM)
            g = np.where(sn[s:e] > 0, sn[s:e], 1.0)
            feats.append(f); rets.append(r); sgs.append(g); msks.append(m)
            tids.append(np.arange(s, e, dtype=np.int32)); aids.append(n)
    if not feats:
        z = np.zeros((0, tau), np.float32)
        return (np.zeros((0, tau, F), np.float32), z, z.copy(),
                np.zeros((0, tau), bool), np.zeros((0, tau), np.int32), np.zeros((0,), np.int64))
    return (np.asarray(feats, np.float32), np.asarray(rets, np.float32),
            np.asarray(sgs, np.float32), np.asarray(msks, bool),
            np.asarray(tids, np.int32), np.asarray(aids, np.int64))


def _to_tensors(chunks):
    # copy: joblib memmaps worker arrays read-only, and torch requires writable buffers
    f, r, g, m, t, a = (np.ascontiguousarray(x) for x in chunks)
    return (torch.from_numpy(f.copy()), torch.from_numpy(r.copy()),
            torch.from_numpy(g.copy()), torch.from_numpy(m.copy()),
            torch.from_numpy(t.copy().astype(np.int64)),
            torch.from_numpy(a.copy().astype(np.int64)))


def _eval_sharpe(model, tr):
    """Validation / selection metric = annualised DIVERSIFIED-PORTFOLIO Sharpe.

    Captured returns R = pos * (sigma_tgt/sigma) * r_next are grouped by calendar DAY
    across all assets (mean across the assets active that day -> one portfolio return per
    day), and the Sharpe is taken over that daily portfolio series -- matching the authors'
    reference repo (their selection Sharpe is on the diversified portfolio, not pooled over
    asset-time). The TRAINING loss stays pooled (sharpe_loss); only selection differs."""
    model.eval()
    f, r, g, m, t, a = tr
    m = _burn_in(m)                                       # exclude cold-start steps from selection too
    with torch.no_grad():
        R = (model(f, a) * (SIGMA_TGT / g) * r)[m]       # (K,) masked captured returns
        tm = t[m]                                         # (K,) their day indices
        if R.numel() < 2:
            return float("nan")
        uniq, inv = torch.unique(tm, return_inverse=True)
        ssum = torch.zeros(uniq.numel(), dtype=R.dtype).scatter_add_(0, inv, R)
        scnt = torch.zeros(uniq.numel(), dtype=R.dtype).scatter_add_(0, inv, torch.ones_like(R))
        daily = ssum / scnt                               # portfolio return per day (mean across assets)
        if daily.numel() < 2 or daily.std() == 0:
            return float("nan")
        return float((daily.mean() / (daily.std(unbiased=False) + 1e-8) * ANN).item())


# ══════════════════════════════════════════════════════════════════════════════
# train one config / random search
# ══════════════════════════════════════════════════════════════════════════════
def _train_to_budget(model, opt, cfg, tr, va, budget, prog0=0,
                     best_val=float("-inf"), best_state=None, wait=0, seed=0):
    """Train `model` until `prog` reaches `budget`, where prog counts gradient STEPS when
    MAX_STEPS>0 else EPOCHS. Validates once per pass (full shuffle of the data), early-stops
    on PATIENCE, and supports resume (prog0/best_val/best_state/wait carried across rungs).
    Returns (prog, best_val, best_state, wait, done)."""
    f, r, g, m, t, a = tr                        # t (tid) used by the portfolio-level loss
    n = f.shape[0]
    bs = min(cfg["batch"], n)
    step_mode = (MAX_STEPS > 0) and not PORTFOLIO_LOSS    # portfolio mode is whole-batch, epoch-counted
    prog, done, pass_i = prog0, False, 0
    while prog < budget:
        model.train()
        if PORTFOLIO_LOSS:
            # ONE gradient step over the WHOLE set: aggregate to portfolio daily returns and take
            # pooled Sharpe + portfolio-window SoftMin (author-faithful). Memory ~ n chunks.
            opt.zero_grad()
            loss = portfolio_sharpe_loss(model(f, a), r, g, m, t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            opt.step()
            _apply_max_norm(model)
        else:
            # deterministic per-pass shuffle (reproducible on resume: keyed by resume point + pass)
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 99991 + prog0 + pass_i))
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                loss = robust_sharpe_loss(model(f[idx], a[idx]), r[idx], g[idx], m[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
                opt.step()
                _apply_max_norm(model)
                if step_mode:
                    prog += 1
                    if prog >= budget:
                        break
        pass_i += 1
        val = _eval_sharpe(model, va)
        if np.isfinite(val) and val > best_val:
            best_val, wait = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if not step_mode:
            prog += 1
        if wait >= PATIENCE:
            done = True
            break
    return prog, best_val, best_state, wait, done


def train_one(cfg, train_np, val_np, seed: int = 0):
    """Train a single config to the global budget (MAX_STEPS steps, or MAX_EPOCHS epochs);
    return (state_dict, best_val_sharpe)."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)                    # worker-local; avoid oversubscription
    tr = _to_tensors(train_np)
    va = _to_tensors(val_np)
    if tr[0].shape[0] == 0:
        return None, float("-inf")

    model = DMNLSTM(cfg["hidden"], cfg["dropout"], input_size=tr[0].shape[-1],
                    use_vvsn=cfg.get("use_vvsn", False), n_assets=cfg.get("n_assets"),
                    use_prime=cfg.get("use_prime", False), use_tattn=cfg.get("use_tattn", False))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg.get("weight_decay", 0.0))
    if _HAS_IPEX:
        model, opt = ipex.optimize(model, optimizer=opt)

    budget = MAX_STEPS if MAX_STEPS > 0 else MAX_EPOCHS
    _, best_val, best_state, _, _ = _train_to_budget(model, opt, cfg, tr, va, budget, seed=seed)
    return best_state, best_val


def random_search(train_np, val_np, n_iter: int = 50, n_jobs: int = 4, seed: int = 0):
    """Random-search the grid; return (best_state_dict, best_cfg, best_val_sharpe)."""
    from joblib import Parallel, delayed
    cfgs = sample_configs(n_iter, seed)
    for c in cfgs:                               # bake V-VSN / priming / temporal-attn wiring in for loky workers
        c["use_vvsn"], c["n_assets"], c["use_prime"] = USE_VVSN, N_ASSETS, USE_PRIME
        c["use_tattn"] = USE_TATTN
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
        delayed(train_one)(c, train_np, val_np, seed + i) for i, c in enumerate(cfgs)
    )
    best = max(range(len(results)),
               key=lambda i: results[i][1] if np.isfinite(results[i][1]) else -1e9)
    state, val = results[best]
    return state, cfgs[best], val


# ── Successive Halving = the fast core of Hyperband/ASHA, PROCESS-parallel (loky) ───────
# optuna's thread-based n_jobs GIL-stalls with torch (~4% CPU), so we run successive halving
# over loky processes instead (true multi-core, like random_search). Configs are trained in
# rungs of increasing epoch budget; after each rung the bottom (eta-1)/eta are dropped and the
# survivors RESUME (model + optimizer state) at eta x the budget -> compute concentrates on
# the promising configs.
def _train_budget(cfg, tr_np, va_np, budget, ckpt, seed):
    """Train cfg to `budget` TOTAL progress (steps if MAX_STEPS>0 else epochs), resuming from
    `ckpt` if given; return a new checkpoint (model/opt/best state) so it can be promoted to a
    larger budget next rung."""
    torch.set_num_threads(1)
    if ckpt is not None and ckpt.get("done"):
        return ckpt                                             # already converged
    tr = _to_tensors(tr_np); va = _to_tensors(va_np)
    if tr[0].shape[0] == 0:
        return {"best_val": float("-inf"), "best_state": None, "done": True}
    torch.manual_seed(seed)
    model = DMNLSTM(cfg["hidden"], cfg["dropout"], input_size=tr[0].shape[-1],
                    use_vvsn=cfg.get("use_vvsn", False), n_assets=cfg.get("n_assets"),
                    use_prime=cfg.get("use_prime", False), use_tattn=cfg.get("use_tattn", False))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg.get("weight_decay", 0.0))
    prog0, best_val, best_state, wait = 0, float("-inf"), None, 0
    if ckpt is not None and ckpt.get("model") is not None:
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"])
        prog0, best_val, best_state, wait = ckpt["prog"], ckpt["best_val"], ckpt["best_state"], ckpt["wait"]
    if _HAS_IPEX:
        model, opt = ipex.optimize(model, optimizer=opt)
    prog, best_val, best_state, wait, done = _train_to_budget(
        model, opt, cfg, tr, va, budget, prog0, best_val, best_state, wait, seed)
    return {"model": {k: v.detach().clone() for k, v in model.state_dict().items()},
            "opt": opt.state_dict(), "prog": prog, "best_val": best_val,
            "best_state": best_state, "wait": wait, "done": done}


def successive_halving(train_np, val_np, n_iter: int = 50, n_jobs: int = 8, seed: int = 0,
                       min_epochs: int = 15, eta: int = 3, mode: str = "hyperband"):
    """Process-parallel Successive Halving (fast core of Hyperband/ASHA).
    Returns (best_state_dict, best_cfg, best_val_sharpe)."""
    from joblib import Parallel, delayed
    cfgs = sample_configs(n_iter, seed)
    for c in cfgs:                               # bake V-VSN / priming / temporal-attn wiring in for loky workers
        c["use_vvsn"], c["n_assets"], c["use_prime"] = USE_VVSN, N_ASSETS, USE_PRIME
        c["use_tattn"] = USE_TATTN
    ckpts = {i: None for i in range(len(cfgs))}
    alive = list(range(len(cfgs)))
    # rung budgets in the ACTIVE unit: gradient steps when MAX_STEPS>0 (e.g. 1000//9,//3,cap ->
    # ~111,333,1000) else epochs (min_epochs,*eta,...,MAX_EPOCHS). Survivors RESUME each rung.
    if MAX_STEPS > 0:
        cap = MAX_STEPS; budget = max(1, MAX_STEPS // (eta * eta)); unit = "steps"
    else:
        cap = MAX_EPOCHS; budget = min_epochs; unit = "epochs"
    n_pruned = 0

    def _keyval(i):
        v = ckpts[i]["best_val"]
        return v if np.isfinite(v) else -1e9

    while True:
        res = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            delayed(_train_budget)(cfgs[i], train_np, val_np, budget, ckpts[i], seed + i)
            for i in alive)
        for i, rc in zip(alive, res):
            ckpts[i] = rc
        alive.sort(key=_keyval, reverse=True)
        if budget >= cap or len(alive) <= 1:
            break
        keep = max(1, len(alive) // eta)
        n_pruned += len(alive) - keep
        alive = alive[:keep]
        budget = min(budget * eta, cap)

    best = max(alive, key=_keyval)
    print(f"    [SHA] {n_iter} configs, {n_pruned} pruned, cap {cap} {unit}, "
          f"best val {ckpts[best]['best_val']:+.2f}", flush=True)
    return ckpts[best]["best_state"], cfgs[best], ckpts[best]["best_val"]


# ══════════════════════════════════════════════════════════════════════════════
# prediction: online final-position per asset-day over an OOS block
# ══════════════════════════════════════════════════════════════════════════════
def predict(state_dict, cfg, X_block, sig_block, asset_axis_ids, tau: int = TAU,
            batch: int = 4096):
    """X_block (T,N,F), sig_block (T,N) -> positions array (T,N) in (-1,1).

    For each (t, asset) with a full finite tau-window ending at t, run the LSTM and
    take the last-step position (online mode). Elsewhere 0."""
    T, N, F = X_block.shape
    out = np.zeros((T, N), np.float32)
    if state_dict is None:
        return out
    model = DMNLSTM(cfg["hidden"], cfg["dropout"], input_size=F,   # F inferred from X_block
                    use_vvsn=cfg.get("use_vvsn", False), n_assets=cfg.get("n_assets"),
                    use_prime=cfg.get("use_prime", False), use_tattn=cfg.get("use_tattn", False))
    model.load_state_dict(state_dict)
    model.eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    # collect windows, forward in batches. Match build_chunks' NaN handling: require the
    # CURRENT (prediction) day fully finite and >= tau//3 valid days of history, then
    # zero-fill the NaN steps. (Requiring a fully-finite 63-day window is far too strict --
    # each asset's own holidays make features NaN on scattered days, so clean windows almost
    # never exist and the model would predict 0 ~99.8% of the time.)
    wins, coords = [], []
    for n in range(N):
        Xn = X_block[:, n, :]
        finite = np.isfinite(Xn).all(1)
        for t in range(tau - 1, T):
            win = finite[t - tau + 1: t + 1]
            if finite[t] and win.sum() >= tau // 3:
                wins.append(np.nan_to_num(Xn[t - tau + 1: t + 1], nan=0.0, posinf=0.0, neginf=0.0))
                coords.append((t, n))
    if not wins:
        return out
    W = np.asarray(wins, np.float32)
    aid_all = np.asarray([c[1] for c in coords], np.int64)      # asset-column id per window (V-VSN)
    with torch.no_grad():
        for i in range(0, len(W), batch):
            xb = torch.from_numpy(W[i:i + batch].copy())
            ab = torch.from_numpy(aid_all[i:i + batch])
            pos = model(xb, ab)[:, -1].numpy()
            for j, p in enumerate(pos):
                t, n = coords[i + j]
                out[t, n] = p
    return out
