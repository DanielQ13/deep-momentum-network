"""Run the standalone signal pipeline from a returns CSV."""
import argparse
from pathlib import Path
import pandas as pd
from .data import load_returns
from .signals import SignalConfig, generate_signals

def main():
    parser = argparse.ArgumentParser(description="Generate DMN signals; no backtesting")
    parser.add_argument("--returns", required=True, help="Wide CSV: date index, one column per asset")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--cpd-dir", help="Directory containing cpd_nu_L.parquet and cpd_gamma_L.parquet")
    parser.add_argument("--no-cpd", action="store_true")
    parser.add_argument("--lookbacks", default="21,126")
    parser.add_argument("--test-start", type=int, default=2010)
    parser.add_argument("--test-end", type=int, default=2026)
    parser.add_argument("--block-years", type=int, default=4)
    parser.add_argument("--search-iterations", type=int, default=50)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()
    returns = load_returns(args.returns)
    lookbacks = tuple(int(x) for x in args.lookbacks.split(","))
    cfg = SignalConfig(test_start=args.test_start, test_end=args.test_end,
                       block_years=args.block_years, search_iterations=args.search_iterations,
                       n_jobs=args.n_jobs, use_cpd=not args.no_cpd, cpd_lookbacks=lookbacks)
    cpd = None
    if cfg.use_cpd:
        if not args.cpd_dir:
            parser.error("--cpd-dir is required unless --no-cpd")
        root = Path(args.cpd_dir)
        cpd = {l: (pd.read_parquet(root / f"cpd_nu_{l}.parquet"),
                   pd.read_parquet(root / f"cpd_gamma_{l}.parquet")) for l in lookbacks}
    pos, diag = generate_signals(returns, cfg, cpd)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    pos.to_csv(out / "signals.csv", index_label="date")
    diag.to_csv(out / "training_diagnostics.csv", index=False)
    print(f"Saved positions {pos.shape} to {out / 'signals.csv'}")

if __name__ == "__main__":
    main()
