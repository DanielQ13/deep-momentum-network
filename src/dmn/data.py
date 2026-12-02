"""Public-data agnostic CSV ingestion. Rows are dates, columns are asset daily simple returns."""
from pathlib import Path
import numpy as np
import pandas as pd

def load_returns(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    if frame.empty or frame.columns.empty:
        raise ValueError("Expected a nonempty wide returns CSV")
    if frame.index.hasnans or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Dates must be unique, nonmissing and increasing")
    frame.columns = frame.columns.astype(str)
    frame = frame.apply(pd.to_numeric, errors="raise")
    if np.isinf(frame.to_numpy()).any() or (frame.dropna(how="all") <= -1).any().any():
        raise ValueError("Returns must be finite where present and greater than -1")
    return frame.astype(float)
