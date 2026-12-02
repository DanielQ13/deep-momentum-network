"""Compute and cache CPD features for one lookback in a fresh process."""
import argparse
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--returns', required=True)
    parser.add_argument('--lookback', type=int, default=63)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--output', default='cache')
    args = parser.parse_args()
    if args.lookback < 3 or args.stride < 1:
        parser.error('lookback must be >=3 and stride >=1')
    os.environ['DMN_CPD_L'] = str(args.lookback)
    from .data import load_returns
    from .cpd import cpd_frame
    nu, gamma = cpd_frame(load_returns(args.returns), stride=args.stride)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    nu.to_parquet(out / f'cpd_nu_{args.lookback}.parquet')
    gamma.to_parquet(out / f'cpd_gamma_{args.lookback}.parquet')
    print(f'Saved CPD lookback={args.lookback}, shape={nu.shape}')

if __name__ == '__main__':
    main()
