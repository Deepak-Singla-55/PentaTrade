"""Performance, risk-adjusted return, drawdown, and trade analytics metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
DEFAULT_RISK_FREE_RATE_ANNUAL = 0.06  # 6% India T-bill / G-sec proxy


def _compute_max_drawdown_duration_sessions(drawdown_pct: pd.Series) -> int:
    """Count longest consecutive number of sessions spent below a prior equity peak."""
    underwater = drawdown_pct > 1e-9
    max_streak = 0
    current = 0
    for flag in underwater:
        if bool(flag):
            current += 1
            if current > max_streak:
                max_streak = current
        else:
            current = 0
    return int(max_streak)


def compute_monthly_returns(equity_series: pd.Series) -> pd.DataFrame:
    """Compute calendar-month percentage returns from a daily equity curve."""
    if equity_series.empty:
        return pd.DataFrame(columns=["Year", "Month", "ReturnPct"])

    month_end = equity_series.resample("ME").last().dropna()
    if month_end.empty:
        return pd.DataFrame(columns=["Year", "Month", "ReturnPct"])

    # Use initial equity as the baseline for the very first month
    first_val = float(equity_series.iloc[0])
    prev = month_end.shift(1)
    prev.iloc[0] = first_val
    returns = ((month_end / prev) - 1.0) * 100.0

    rows = [
        {
            "Year": int(dt.year),
            "Month": dt.strftime("%b"),
            "Period": dt.strftime("%Y-%m"),
            "ReturnPct": round(float(ret), 2),
        }
        for dt, ret in returns.items()
    ]
    return pd.DataFrame(rows)


def compute_performance_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_capital: float,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
) -> dict[str, Any]:
    """Compute comprehensive portfolio, risk, and trade-level performance metrics."""
    if equity_df.empty:
        raise ValueError("equity_df cannot be empty.")

    equity = equity_df["equity"].astype(float)
    final_equity = float(equity.iloc[-1])
    total_return_pct = ((final_equity / initial_capital) - 1.0) * 100.0

    n_sessions = len(equity)
    calendar_days = max((equity.index.max() - equity.index.min()).days, 1)
    years = calendar_days / 365.25
    cagr_pct = (
        (((final_equity / initial_capital) ** (1.0 / years)) - 1.0) * 100.0
        if final_equity > 0 and years > 0
        else -100.0
    )

    daily_returns = equity.pct_change().dropna()
    std_daily = float(daily_returns.std(ddof=1)) if len(daily_returns) > 1 else 0.0
    annualized_vol_pct = float(std_daily * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0)

    rf_daily = (1.0 + risk_free_rate_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess_daily = daily_returns - rf_daily
    if len(excess_daily) > 1 and std_daily > 0:
        sharpe_ratio = float(
            (excess_daily.mean() / std_daily) * np.sqrt(TRADING_DAYS_PER_YEAR)
        )
    else:
        sharpe_ratio = 0.0

    downside = excess_daily.clip(upper=0.0)
    downside_dev = float(np.sqrt((downside**2).mean())) if len(downside) > 0 else 0.0
    if len(excess_daily) > 1 and downside_dev > 0:
        sortino_ratio = float(
            (excess_daily.mean() / downside_dev) * np.sqrt(TRADING_DAYS_PER_YEAR)
        )
    else:
        sortino_ratio = 0.0

    running_peak = equity.cummax().clip(lower=initial_capital)
    drawdown_pct_series = ((running_peak - equity) / running_peak) * 100.0
    max_drawdown_pct = float(drawdown_pct_series.max())
    max_dd_duration = _compute_max_drawdown_duration_sessions(drawdown_pct_series)

    # Benchmark Buy-and-Hold comparison
    if "benchmark_equity" in equity_df.columns:
        bench_final = float(equity_df["benchmark_equity"].iloc[-1])
        benchmark_return_pct = ((bench_final / initial_capital) - 1.0) * 100.0
    else:
        benchmark_return_pct = 0.0
    excess_return_pct = total_return_pct - benchmark_return_pct

    # Closed trade metrics
    total_trades = len(trades_df)
    if total_trades > 0:
        pnl = trades_df["net_pnl_inr"].astype(float)
        ret_pct = trades_df["return_pct"].astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        breakeven = pnl[pnl == 0]

        win_rate_pct = (len(wins) / total_trades) * 100.0
        gross_profit = float(wins.sum()) if len(wins) > 0 else 0.0
        gross_loss = float(abs(losses.sum())) if len(losses) > 0 else 0.0
        profit_factor = (
            float(gross_profit / gross_loss)
            if gross_loss > 0
            else (None if gross_profit > 0 else 0.0)
        )
        avg_win_inr = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss_inr = float(losses.mean()) if len(losses) > 0 else 0.0
        avg_trade_return_pct = float(ret_pct.mean())
        expectancy_inr = float(pnl.mean())
        avg_holding_days = float(trades_df["holding_sessions"].mean())
        total_tx_costs = float(trades_df["total_fees_inr"].sum())
        total_slippage = float(trades_df["total_slippage_inr"].sum())
        exit_breakdown = (
            trades_df["exit_category"].value_counts().to_dict()
            if "exit_category" in trades_df.columns
            else {}
        )
    else:
        wins = losses = breakeven = pd.Series(dtype=float)
        win_rate_pct = 0.0
        gross_profit = 0.0
        gross_loss = 0.0
        profit_factor = 0.0
        avg_win_inr = 0.0
        avg_loss_inr = 0.0
        avg_trade_return_pct = 0.0
        expectancy_inr = 0.0
        avg_holding_days = 0.0
        total_tx_costs = 0.0
        total_slippage = 0.0
        exit_breakdown = {}

    exposure_pct = (
        float((equity_df["in_position"].astype(bool)).mean() * 100.0)
        if "in_position" in equity_df.columns
        else 0.0
    )

    return {
        "initial_capital": round(float(initial_capital), 2),
        "final_equity": round(final_equity, 2),
        "net_profit_inr": round(final_equity - initial_capital, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "benchmark_return_pct": round(benchmark_return_pct, 2),
        "excess_return_pct": round(excess_return_pct, 2),
        "annualized_volatility_pct": round(annualized_vol_pct, 2),
        "risk_free_rate_annual_pct": round(risk_free_rate_annual * 100.0, 2),
        "sharpe_ratio": round(sharpe_ratio, 2),
        "sortino_ratio": round(sortino_ratio, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "max_drawdown_duration_sessions": max_dd_duration,
        "exposure_pct": round(exposure_pct, 2),
        "sessions_evaluated": int(n_sessions),
        "total_trades": int(total_trades),
        "winning_trades": int(len(wins)),
        "losing_trades": int(len(losses)),
        "breakeven_trades": int(len(breakeven)),
        "win_rate_pct": round(win_rate_pct, 2),
        "profit_factor": None if profit_factor is None else round(profit_factor, 2),
        "gross_profit_inr": round(gross_profit, 2),
        "gross_loss_inr": round(gross_loss, 2),
        "avg_win_inr": round(avg_win_inr, 2),
        "avg_loss_inr": round(avg_loss_inr, 2),
        "avg_trade_return_pct": round(avg_trade_return_pct, 2),
        "expectancy_inr": round(expectancy_inr, 2),
        "avg_holding_sessions": round(avg_holding_days, 1),
        "total_transaction_costs_inr": round(total_tx_costs, 2),
        "total_slippage_inr": round(total_slippage, 2),
        "exit_reason_breakdown": exit_breakdown,
    }
