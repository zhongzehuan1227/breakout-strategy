"""
Donchian Channel Breakout Strategy
==================================

A transparent, long-only breakout system that I use for the FinTech 533
breakout homework.

The logic is intentionally simple so it is easy to verify by hand and so the
reader can follow every number on the GitHub Pages write-up:

    1. Every trading day, compute the highest close over the last N days
       (this is the "Donchian upper channel"), excluding today.
    2. Optionally require the day's volume to exceed its own rolling average
       by a multiplier (volume confirmation).
    3. If today's close strictly exceeds that rolling high, we flag a
       breakout and enter a long position at today's close.
    4. Each open trade has three possible exits, checked in this order on
       every subsequent bar:
         a) Stop-loss: close <= entry_price - STOP_ATR_MULT * ATR_at_entry
         b) Profit-target: close >= entry_price + TAKE_ATR_MULT * ATR_at_entry
         c) Timeout: trade has been open for TIMEOUT_DAYS bars
       Whichever triggers first closes the trade at that bar's close.

All tunable parameters live in the BreakoutParams dataclass below, so you can
see and change them in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class BreakoutParams:
    """All tunable knobs for the breakout strategy.

    Defaults are intentionally conservative and easy to reason about.
    """

    lookback_days: int = 20            # N for the Donchian upper channel
    atr_window: int = 14               # ATR lookback used for risk sizing
    stop_atr_mult: float = 2.0         # stop-loss = entry - stop_atr_mult * ATR
    take_atr_mult: float = 4.0         # profit target = entry + take_atr_mult * ATR
    timeout_days: int = 20             # close with market order after N bars
    volume_confirm_mult: float = 1.0   # require vol >= mult * rolling-avg vol
    volume_window: int = 20            # rolling window for average volume
    require_volume: bool = False       # toggle volume confirmation
    risk_per_trade: float = 0.01       # fraction of equity risked per trade
    commission_bps: float = 1.0        # per-side commission in basis points
    slippage_bps: float = 2.0          # per-side slippage in basis points


# ---------------------------------------------------------------------------
# Indicator helpers
# ---------------------------------------------------------------------------

def compute_atr(df: pd.DataFrame, window: int) -> pd.Series:
    """Classic Wilder-style Average True Range on OHLC data."""
    high = df["High"]
    low = df["Low"]
    close_prev = df["Close"].shift(1)

    true_range = pd.concat(
        [
            (high - low).abs(),
            (high - close_prev).abs(),
            (low - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Wilder's smoothing is equivalent to an EMA with alpha = 1 / window.
    return true_range.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


# ---------------------------------------------------------------------------
# Breakout detection
# ---------------------------------------------------------------------------

def detect_breakouts(
    prices: pd.DataFrame,
    params: BreakoutParams,
) -> pd.DataFrame:
    """Add breakout-related columns to an OHLCV DataFrame.

    The input DataFrame must contain these columns (case-sensitive):
        Open, High, Low, Close, Volume

    The returned DataFrame keeps the original columns and adds:
        rolling_high       - highest close over prior `lookback_days` bars
        rolling_vol_avg    - rolling mean of Volume over `volume_window` bars
        atr                - Average True Range over `atr_window` bars
        breakout           - True on bars where Close breaks above rolling_high
                             (and passes the optional volume filter)
    """
    required_columns = {"Open", "High", "Low", "Close", "Volume"}
    missing = required_columns.difference(prices.columns)
    if missing:
        raise ValueError(
            f"Input prices is missing required columns: {sorted(missing)}"
        )

    data = prices.copy()

    data["rolling_high"] = (
        data["Close"].shift(1).rolling(params.lookback_days, min_periods=params.lookback_days).max()
    )
    data["rolling_vol_avg"] = (
        data["Volume"].shift(1).rolling(params.volume_window, min_periods=params.volume_window).mean()
    )
    data["atr"] = compute_atr(data, params.atr_window)

    price_breakout = data["Close"] > data["rolling_high"]

    if params.require_volume:
        volume_ok = data["Volume"] >= params.volume_confirm_mult * data["rolling_vol_avg"]
    else:
        volume_ok = pd.Series(True, index=data.index)

    data["breakout"] = price_breakout.fillna(False) & volume_ok.fillna(False)

    return data


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

def backtest_breakout(
    prices: pd.DataFrame,
    params: BreakoutParams,
    initial_capital: float = 100_000.0,
    symbol: str = "ASSET",
) -> dict:
    """Run a long-only Donchian breakout backtest.

    Returns a dict with:
        trades   - DataFrame (trade blotter)
        ledger   - DataFrame (end-of-day equity, positions, cash)
        signals  - DataFrame returned by detect_breakouts
        metrics  - dict of performance metrics
    """

    signals = detect_breakouts(prices, params)

    cash = initial_capital
    position_qty = 0
    entry_price: Optional[float] = None
    entry_date: Optional[pd.Timestamp] = None
    entry_atr: Optional[float] = None
    stop_price: Optional[float] = None
    target_price: Optional[float] = None
    bars_held = 0

    trades: List[dict] = []
    ledger_rows: List[dict] = []

    bar_commission_rate = (params.commission_bps + params.slippage_bps) / 10_000.0

    index = signals.index
    last_idx = index[-1]

    for ts in index:
        row = signals.loc[ts]
        close_price = float(row["Close"])
        atr_value = float(row["atr"]) if not np.isnan(row["atr"]) else np.nan
        breakout_today = bool(row["breakout"])

        exit_reason: Optional[str] = None

        # --- Manage open position --------------------------------------------------
        if position_qty > 0:
            bars_held += 1

            if stop_price is not None and close_price <= stop_price:
                exit_reason = "stop_loss"
            elif target_price is not None and close_price >= target_price:
                exit_reason = "profit_target"
            elif bars_held >= params.timeout_days:
                exit_reason = "timeout"
            elif ts == last_idx:
                exit_reason = "end_of_backtest"

            if exit_reason is not None:
                trade_notional = abs(position_qty) * close_price
                fees = trade_notional * bar_commission_rate
                cash += position_qty * close_price - fees

                gross_pnl = (close_price - entry_price) * position_qty
                net_pnl = gross_pnl - fees  # entry fees already netted out of cash
                trades.append(
                    {
                        "symbol": symbol,
                        "direction": "long",
                        "entry_date": entry_date,
                        "exit_date": ts,
                        "entry_price": entry_price,
                        "exit_price": close_price,
                        "quantity": position_qty,
                        "bars_held": bars_held,
                        "atr_at_entry": entry_atr,
                        "stop_price": stop_price,
                        "target_price": target_price,
                        "gross_pnl": gross_pnl,
                        "fees_exit": fees,
                        "net_pnl": net_pnl,
                        "return_pct": (close_price / entry_price) - 1.0,
                        "outcome": exit_reason,
                    }
                )

                position_qty = 0
                entry_price = None
                entry_date = None
                entry_atr = None
                stop_price = None
                target_price = None
                bars_held = 0

        # --- Consider new entry ---------------------------------------------------
        if (
            position_qty == 0
            and breakout_today
            and not np.isnan(atr_value)
            and ts != last_idx
        ):
            risk_per_share = params.stop_atr_mult * atr_value
            if risk_per_share > 0:
                equity_now = cash  # flat, so equity == cash
                dollars_to_risk = equity_now * params.risk_per_trade
                qty = int(dollars_to_risk // risk_per_share)
                max_affordable = int(cash // (close_price * (1 + bar_commission_rate)))
                qty = max(0, min(qty, max_affordable))

                if qty > 0:
                    trade_notional = qty * close_price
                    fees = trade_notional * bar_commission_rate
                    cash -= trade_notional + fees

                    position_qty = qty
                    entry_price = close_price
                    entry_date = ts
                    entry_atr = atr_value
                    stop_price = close_price - params.stop_atr_mult * atr_value
                    target_price = close_price + params.take_atr_mult * atr_value
                    bars_held = 0

                    # Record entry fee on the last trade entry in ledger context.
                    # Done indirectly: cash already decremented.

        # --- Ledger row -----------------------------------------------------------
        position_value = position_qty * close_price if position_qty > 0 else 0.0
        equity = cash + position_value
        ledger_rows.append(
            {
                "date": ts,
                "symbol": symbol,
                "close": close_price,
                "breakout": breakout_today,
                "position_qty": position_qty,
                "position_value": position_value,
                "cash": cash,
                "equity": equity,
            }
        )

    trades_df = pd.DataFrame(trades)
    ledger_df = pd.DataFrame(ledger_rows).set_index("date")
    ledger_df["daily_return"] = ledger_df["equity"].pct_change().fillna(0.0)
    ledger_df["cum_return"] = ledger_df["equity"] / initial_capital - 1.0

    metrics = compute_metrics(ledger_df, trades_df, initial_capital)

    return {
        "signals": signals,
        "trades": trades_df,
        "ledger": ledger_df,
        "metrics": metrics,
        "params": asdict(params),
        "symbol": symbol,
    }


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    ledger: pd.DataFrame,
    trades: pd.DataFrame,
    initial_capital: float,
    risk_free_rate: float = 0.04,
    trading_days_per_year: int = 252,
) -> dict:
    """Compute a small set of widely understood performance metrics."""

    equity = ledger["equity"]
    returns = ledger["daily_return"]
    excess_daily = returns - risk_free_rate / trading_days_per_year
    downside = excess_daily.clip(upper=0.0)

    years = max(len(equity) / trading_days_per_year, 1e-9)
    total_return = float(equity.iloc[-1] / initial_capital - 1.0)
    cagr = float((equity.iloc[-1] / initial_capital) ** (1.0 / years) - 1.0)

    std = returns.std(ddof=0)
    sharpe = float(
        np.sqrt(trading_days_per_year) * excess_daily.mean() / std
    ) if std > 0 else float("nan")

    downside_std = downside.std(ddof=0)
    sortino = float(
        np.sqrt(trading_days_per_year) * excess_daily.mean() / downside_std
    ) if downside_std > 0 else float("nan")

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0

    num_trades = int(len(trades))
    if num_trades > 0:
        wins = trades[trades["net_pnl"] > 0]
        losses = trades[trades["net_pnl"] <= 0]
        win_rate = len(wins) / num_trades
        avg_trade_return = float(trades["return_pct"].mean())
        avg_win = float(wins["net_pnl"].mean()) if len(wins) else 0.0
        avg_loss = float(losses["net_pnl"].mean()) if len(losses) else 0.0
        gross_profit = float(wins["net_pnl"].sum()) if len(wins) else 0.0
        gross_loss = float(-losses["net_pnl"].sum()) if len(losses) else 0.0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss
    else:
        win_rate = avg_trade_return = avg_win = avg_loss = 0.0
        profit_factor = 0.0
        expectancy = 0.0

    return {
        "final_equity": float(equity.iloc[-1]),
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "num_trades": num_trades,
        "win_rate": float(win_rate),
        "avg_trade_return": avg_trade_return,
        "avg_winning_pnl": avg_win,
        "avg_losing_pnl": avg_loss,
        "profit_factor": profit_factor,
        "expectancy_per_trade": float(expectancy),
        "risk_free_rate": risk_free_rate,
    }


# ---------------------------------------------------------------------------
# Walk-forward helper
# ---------------------------------------------------------------------------

def walk_forward_split(
    prices: pd.DataFrame,
    train_years: float = 1.0,
    trading_days_per_year: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a price DataFrame into a training chunk and an out-of-sample chunk.

    The first ``train_years`` worth of bars become the training set; everything
    after that is the test set.
    """
    split_idx = int(round(train_years * trading_days_per_year))
    if split_idx <= 0 or split_idx >= len(prices):
        raise ValueError("Not enough price history for requested walk-forward split.")
    return prices.iloc[:split_idx].copy(), prices.iloc[split_idx:].copy()


def grid_search_lookback(
    prices: pd.DataFrame,
    base_params: BreakoutParams,
    lookback_grid: Iterable[int],
    initial_capital: float = 100_000.0,
) -> pd.DataFrame:
    """Evaluate several lookback lengths on the training window.

    Returns a DataFrame sorted so the best Sharpe is on top.
    """
    rows = []
    for lookback in lookback_grid:
        params = BreakoutParams(**{**asdict(base_params), "lookback_days": int(lookback)})
        result = backtest_breakout(prices, params, initial_capital=initial_capital)
        metrics = result["metrics"]
        rows.append(
            {
                "lookback_days": params.lookback_days,
                "sharpe": metrics["sharpe"],
                "total_return": metrics["total_return"],
                "max_drawdown": metrics["max_drawdown"],
                "num_trades": metrics["num_trades"],
                "win_rate": metrics["win_rate"],
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("sharpe", ascending=False, na_position="last")
        .reset_index(drop=True)
    )
