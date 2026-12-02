import numpy as np
import pandas as pd
import torch
from dmn.data import load_returns
from dmn.features import build_features, FEATURE_NAMES
from dmn.signals import SignalConfig, make_panel
from dmn.lstm import DMNLSTM, sharpe_loss, robust_sharpe_loss

def test_features_and_panel():
    rng = np.random.default_rng(3)
    ret = pd.DataFrame(rng.normal(0, .01, (650, 2)), index=pd.bdate_range("2000-01-01", periods=650), columns=["a", "b"])
    assert list(build_features(ret)) == FEATURE_NAMES
    x, names = make_panel(ret, SignalConfig(use_cpd=False))
    assert x.shape == (650, 2, 8) and len(names) == 8

def test_model_positions_and_plain_loss():
    model = DMNLSTM(hidden=16, dropout=.2, input_size=8)
    x = torch.randn(3, 63, 8)
    p = model(x)
    assert p.shape == (3, 63) and torch.all(p.abs() <= 1)
    r = torch.randn_like(p) * .01
    sigma = torch.ones_like(p) * .01
    mask = torch.ones_like(p, dtype=torch.bool)
    assert torch.allclose(sharpe_loss(p, r, sigma, mask), robust_sharpe_loss(p, r, sigma, mask, lam=0))
