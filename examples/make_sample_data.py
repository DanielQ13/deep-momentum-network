"""Synthetic data for API smoke tests only; not financial evidence."""
from pathlib import Path
import numpy as np
import pandas as pd
rng = np.random.default_rng(42)
dates = pd.bdate_range("2000-01-03", periods=1200)
returns = pd.DataFrame(rng.normal(0, 0.01, (len(dates), 3)), index=dates, columns=["asset_a", "asset_b", "asset_c"])
Path("examples").mkdir(exist_ok=True)
returns.to_csv("examples/sample_returns.csv", index_label="date")
