# Historical experiment provenance

This standalone repository is derived from the four supplied source modules (`dmn_features.py`, `dmn_cpd.py`, `dmn_lstm.py`, `dmn_alpha.py`). `dmn_alpha.py` depended on an external backtesting framework and has been replaced with the independent `signals.py`.

The historical figures in README.md are copied from the supplied `LSTMreademe.md` Run 9 report (completed 2026-09-02). The older `DMN_README.md` describes a different configuration and should not be used as the performance provenance. No original market data, executed trade logs, benchmark series, or full run artifacts were supplied; reported metrics have not been independently verified.

Important distinctions: the experiment uses CPD (21,63), plain Sharpe, 1995 start, six seeds and top-3 selection. Current standalone defaults use CPD (21,126), portfolio SoftMin, 2010 start and one seed. The original historical framework applied 10% portfolio vol targeting and 2-day execution lag, neither of which is implemented as a backtest here. The standalone training labels use the same 2-day reward horizon.
