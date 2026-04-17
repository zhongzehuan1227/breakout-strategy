# Donchian Breakout Strategy (FinTech 533)

A self-contained homework submission for the breakout-strategy assignment.
Running the notebook regenerates every artifact the GitHub Pages site needs.

## Repository layout

```
breakout_strategy/
├── breakout_strategy.py        # Reusable detection + backtest module
├── breakout_backtest.ipynb     # Notebook that screens, backtests, and renders the site
├── requirements.txt            # Python dependencies
├── docs/                       # GitHub Pages root (publishable as-is)
│   ├── _template.html          # Web page template (filled in by the notebook)
│   ├── index.html              # Rendered page (created/updated by the notebook)
│   └── assets/
│       ├── blotter.csv
│       ├── ledger.csv
│       ├── metrics.json
│       ├── equity_curve.html
│       ├── drawdown.html
│       ├── price_breakouts.html
│       ├── trade_outcomes.html
│       ├── trade_pnl_distribution.html
│       └── summary_table.html
└── README.md
```

## Reproducing the results

```bash
cd breakout_strategy
python -m venv .venv
source .venv/bin/activate           # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab breakout_backtest.ipynb  # or: jupyter notebook
```

Run all cells in `breakout_backtest.ipynb`. Everything in `docs/` will be
regenerated with the most recent numbers. No API keys are required; data is
pulled from Yahoo Finance via `yfinance`.

## Publishing to GitHub Pages

1. Push this folder to a public GitHub repository (either at the repo root or
   inside a `docs/` folder; the provided structure is already set up for the
   "Deploy from /docs folder" option).
2. In the repo settings, go to **Pages**, pick the branch you pushed, and set
   the folder to **`/docs`**.
3. GitHub Pages will serve `docs/index.html` as the landing page, with the
   CSV blotter and all Plotly charts available under `assets/`.

## Strategy summary

- **Detection:** close above the `lookback_days`-day Donchian high (previous
  bars only, no look-ahead).
- **Risk sizing:** position size chosen so that an ATR-based stop represents
  a fixed fraction of current equity.
- **Exits (in priority order):** ATR-based stop-loss, ATR-based profit
  target, fixed-bar timeout, and a final forced flatten on the last bar.
- **Walk-forward:** grid-search the Donchian lookback on the first year of
  data, then evaluate on the remaining ~2 years strictly out of sample.

Every tunable parameter lives in the `BreakoutParams` dataclass in
`breakout_strategy.py` and is also displayed on the generated web page.
