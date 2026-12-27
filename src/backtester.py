"""Event-safe, next-session long-only historical backtester with risk controls.

Look-ahead prevention guarantees
--------------------------------
- Signals evaluated at the close of session ``t`` are queued and executed no
  earlier than the **open of session ``t+1``**.
- Position sizing uses actual execution equity, available cash, fill price
  (including slippage), and causal ``ATR[t]`` (never ``ATR[t+1]``).
- Protective stop-loss is evaluated *before* take-profit on daily OHLC bars
  (conservative ordering).
- Final liquidation uses the observed last close with sell costs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.decision_engine import (
    DECISION_BUY,
    DECISION_SELL,
    DecisionConfig,
    generate_decisions,
)
from src.factors import validate_ohlcv_input
from src.metrics import (
    DEFAULT_RISK_FREE_RATE_ANNUAL,
    compute_monthly_returns,
    compute_performance_metrics,
)
from src.risk_manager import (
    RiskConfig,
    calculate_position_size,
    calculate_stop_loss_price,
    calculate_take_profit_price,
    check_intraday_exit,
    evaluate_portfolio_guards,
)


@dataclass
class BacktestResult:
    """Container holding backtest curves, trade history, decisions, and summary metrics."""

    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    decisions: pd.DataFrame
    metrics: dict[str, Any]
    monthly_returns: pd.DataFrame
    open_position: dict[str, Any] | None
    events: list[dict[str, Any]]
    risk_config: RiskConfig
    decision_config: DecisionConfig


def _compute_benchmark_curve(
    df: pd.DataFrame,
    initial_capital: float,
    fee_rate: float,
    slippage_rate: float,
    start_idx: int | None,
) -> pd.Series:
    """Buy-and-hold benchmark entering at the first post-warm-up execution open."""
    bench = pd.Series(initial_capital, index=df.index, dtype=float)
    if start_idx is None or start_idx >= len(df):
        return bench

    raw_open = float(df["Open"].iloc[start_idx])
    fill_price = raw_open * (1.0 + slippage_rate)
    shares = int(initial_capital // (fill_price * (1.0 + fee_rate)))
    if shares <= 0:
        return bench

    entry_cost = shares * fill_price * (1.0 + fee_rate)
    leftover_cash = initial_capital - entry_cost
    for i in range(start_idx, len(df)):
        bench.iloc[i] = leftover_cash + shares * float(df["Close"].iloc[i])
    bench.iloc[-1] = leftover_cash + shares * float(df["Close"].iloc[-1]) * (1 - slippage_rate) * (1 - fee_rate)
    return bench


def run_backtest(
    df: pd.DataFrame,
    decision_config: DecisionConfig | None = None,
    risk_config: RiskConfig | None = None,
    precomputed_decisions: pd.DataFrame | None = None,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
) -> BacktestResult:
    """Run a deterministic, leak-free long-only historical simulation."""
    d_cfg = decision_config if decision_config is not None else DecisionConfig()
    r_cfg = risk_config if risk_config is not None else RiskConfig()
    d_cfg.validate()
    r_cfg.validate()

    if df is None or df.empty:
        raise ValueError("Cannot run backtest on an empty DataFrame.")
    if not isinstance(df.index, pd.DatetimeIndex) or not df.index.is_monotonic_increasing:
        raise ValueError("Backtest input must have a chronologically sorted DatetimeIndex.")

    if not df.index.normalize().is_unique:
        raise ValueError("Expected one bar per session.")
    if precomputed_decisions is not None:
        validate_ohlcv_input(df)
        required = {"decision", "is_warmup", "composite_score", "explanation"}
        if not required.issubset(precomputed_decisions) or not precomputed_decisions.columns.is_unique:
            raise ValueError("Invalid precomputed decision columns.")
        for column in ("Open", "High", "Low", "Close", "Volume"):
            if column in precomputed_decisions and not df[column].equals(precomputed_decisions[column]):
                raise ValueError("Decision prices must match the source bars.")

    decisions_df = (
        precomputed_decisions.copy()
        if precomputed_decisions is not None
        else generate_decisions(df, config=d_cfg)
    )
    if len(decisions_df) != len(df) or not decisions_df.index.equals(df.index):
        raise ValueError("precomputed_decisions must align identically with input df index.")

    if precomputed_decisions is not None:
        if not pd.api.types.is_bool_dtype(decisions_df["is_warmup"]) or decisions_df["is_warmup"].isna().any():
            raise ValueError("Warm-up flags must be boolean.")
        if not decisions_df["decision"].isin(["BUY", "SELL", "STAY OUT"]).all():
            raise ValueError("Invalid decision.")
        active = ~decisions_df["is_warmup"]
        scores = decisions_df.loc[active, "composite_score"]
        if not scores.between(-100, 100).fillna(False).all():
            raise ValueError("Invalid active score.")
        if decisions_df["explanation"].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError("Missing decision explanation.")

    fee_rate = r_cfg.transaction_cost_pct / 100.0
    slip_rate = r_cfg.slippage_pct / 100.0

    cash = float(r_cfg.initial_capital)
    peak_equity = cash
    month_start_equity = cash
    current_month: tuple[int, int] | None = None

    drawdown_halted = False
    monthly_target_hit = False

    position: dict[str, Any] | None = None
    pending_order: dict[str, Any] | None = None

    trades: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []

    # First post-warm-up session where a signal generated on t-1 can execute at open t
    first_ready_exec_idx: int | None = None
    for i in range(1, len(decisions_df)):
        if not bool(decisions_df["is_warmup"].iloc[i - 1]):
            first_ready_exec_idx = i
            break

    def _close_position(
        exit_date: pd.Timestamp,
        raw_exit: float,
        fill_price: float,
        category: str,
        reason: str,
        exec_idx: int,
    ) -> None:
        nonlocal cash, position
        assert position is not None

        shares = int(position["shares"])
        gross_exit = shares * fill_price
        exit_fee = gross_exit * fee_rate
        exit_slippage_inr = shares * abs(raw_exit - fill_price)
        net_proceeds = gross_exit - exit_fee

        cash += net_proceeds

        gross_pnl = (fill_price - float(position["entry_fill_price"])) * shares
        total_fees = float(position["entry_fee_inr"]) + exit_fee
        total_slippage = float(position["entry_slippage_inr"]) + exit_slippage_inr
        net_pnl = net_proceeds - float(position["entry_total_cost_inr"])
        return_pct = (
            (net_pnl / float(position["entry_total_cost_inr"])) * 100.0
            if float(position["entry_total_cost_inr"]) > 0
            else 0.0
        )

        trade_record = {
            "trade_id": len(trades) + 1,
            "signal_date": position["signal_date"].strftime("%Y-%m-%d"),
            "entry_date": position["entry_date"].strftime("%Y-%m-%d"),
            "exit_date": exit_date.strftime("%Y-%m-%d"),
            "holding_sessions": int(exec_idx - position["entry_idx"]),
            "shares": shares,
            "entry_raw_open": float(position["entry_raw_open"]),
            "entry_price": float(position["entry_fill_price"]),
            "exit_raw_price": float(raw_exit),
            "exit_price": float(fill_price),
            "stop_loss_price": float(position["stop_price"]),
            "stop_loss_basis": position["stop_basis"],
            "take_profit_price": (
                None
                if position["take_profit_price"] is None
                else float(position["take_profit_price"])
            ),
            "entry_fee_inr": float(position["entry_fee_inr"]),
            "exit_fee_inr": float(exit_fee),
            "total_fees_inr": float(total_fees),
            "total_slippage_inr": float(total_slippage),
            "gross_pnl_inr": float(gross_pnl),
            "net_pnl_inr": float(net_pnl),
            "return_pct": float(return_pct),
            "size_constraint": position["size_constraint"],
            "entry_score": float(position["entry_score"]),
            "entry_reason": position["entry_reason"],
            "exit_category": category,
            "exit_reason": reason,
        }
        trades.append(trade_record)
        position = None

    for i, date in enumerate(decisions_df.index):
        bar = decisions_df.iloc[i]
        prices = df.iloc[i]
        bar_open = float(prices["Open"])
        bar_high = float(prices["High"])
        bar_low = float(prices["Low"])
        bar_close = float(prices["Close"])

        # Track calendar month rollover for monthly profit target
        ym = (int(date.year), int(date.month))
        if current_month is None:
            current_month = ym
            month_start_equity = cash
            monthly_target_hit = False
        elif ym != current_month:
            # Anchor new month's baseline to prior session's closing equity
            month_start_equity = float(equity_rows[-1]["equity"]) if equity_rows else cash
            current_month = ym
            monthly_target_hit = False

        # ------------------------------------------------------------------
        # Step 1: Execute any queued order from session t-1 at TODAY'S OPEN
        # ------------------------------------------------------------------
        if pending_order is not None:
            action = pending_order["action"]
            if action == "SELL" and position is not None:
                raw_exit = bar_open
                fill_price = raw_exit * (1.0 - slip_rate)
                _close_position(
                    exit_date=date,
                    raw_exit=raw_exit,
                    fill_price=fill_price,
                    category=pending_order["category"],
                    reason=pending_order["reason"],
                    exec_idx=i,
                )
            elif action == "BUY" and position is None:
                if drawdown_halted:
                    events.append(
                        {
                            "date": date.strftime("%Y-%m-%d"),
                            "type": "ENTRY_BLOCKED_DRAWDOWN",
                            "detail": "Skipped BUY order: max drawdown circuit breaker active.",
                        }
                    )
                elif monthly_target_hit:
                    events.append(
                        {
                            "date": date.strftime("%Y-%m-%d"),
                            "type": "ENTRY_BLOCKED_MONTHLY_TARGET",
                            "detail": "Skipped BUY order: monthly profit target already reached.",
                        }
                    )
                else:
                    fill_price = bar_open * (1.0 + slip_rate)
                    stop_price, stop_basis = calculate_stop_loss_price(
                        entry_price=fill_price,
                        atr_value=pending_order.get("atr_at_signal"),
                        config=r_cfg,
                    )
                    tp_price = calculate_take_profit_price(fill_price, r_cfg)
                    sizing = calculate_position_size(
                        equity=cash,
                        available_cash=cash,
                        entry_price=fill_price,
                        stop_price=stop_price,
                        config=r_cfg,
                    )
                    if stop_price >= bar_open:
                        events.append({"date": date.strftime("%Y-%m-%d"),
                                       "type": "ENTRY_SKIPPED_STOP",
                                       "detail": "Slippage puts the stop at or above the open."})
                    shares = sizing["shares"] if stop_price < bar_open else 0
                    if shares > 0:
                        gross_entry = shares * fill_price
                        entry_fee = gross_entry * fee_rate
                        entry_slippage_inr = shares * abs(fill_price - bar_open)
                        total_cost = gross_entry + entry_fee
                        if total_cost > cash + 1e-8:
                            raise ArithmeticError("Order exceeds available cash.")
                        cash = max(0.0, cash - total_cost)

                        position = {
                            "signal_date": pending_order["signal_date"],
                            "entry_date": date,
                            "entry_idx": i,
                            "shares": shares,
                            "entry_raw_open": bar_open,
                            "entry_fill_price": fill_price,
                            "entry_fee_inr": entry_fee,
                            "entry_slippage_inr": entry_slippage_inr,
                            "entry_total_cost_inr": total_cost,
                            "stop_price": stop_price,
                            "stop_basis": stop_basis,
                            "take_profit_price": tp_price,
                            "size_constraint": sizing["binding_constraint"],
                            "entry_score": pending_order["score"],
                            "entry_reason": pending_order["reason"],
                        }
                    elif stop_price < bar_open:
                        events.append(
                            {
                                "date": date.strftime("%Y-%m-%d"),
                                "type": "ENTRY_SKIPPED_SIZE_ZERO",
                                "detail": (
                                    f"Calculated 0 shares (constraint: {sizing['binding_constraint']})."
                                ),
                            }
                        )
            pending_order = None

        # ------------------------------------------------------------------
        # Step 2: Check intraday protective exits (stop-loss before target)
        # ------------------------------------------------------------------
        if position is not None:
            exit_hit = check_intraday_exit(
                bar_open=bar_open,
                bar_high=bar_high,
                bar_low=bar_low,
                stop_price=float(position["stop_price"]),
                take_profit_price=position["take_profit_price"],
                slippage_rate=slip_rate,
            )
            if exit_hit is not None:
                _close_position(
                    exit_date=date,
                    raw_exit=exit_hit["raw_exit_price"],
                    fill_price=exit_hit["fill_price"],
                    category=exit_hit["category"],
                    reason=exit_hit["reason"],
                    exec_idx=i,
                )

        # ------------------------------------------------------------------
        if position is not None and i == len(df) - 1:
            _close_position(date, bar_close, bar_close * (1 - slip_rate),
                            "End of Period", "Scheduled liquidation at final close", i)

        # Step 3: End-of-day mark-to-market & portfolio risk guards
        # ------------------------------------------------------------------
        position_value = float(position["shares"]) * bar_close if position is not None else 0.0
        equity = cash + position_value
        prev_dd_halted = drawdown_halted
        prev_monthly_hit = monthly_target_hit

        guards = evaluate_portfolio_guards(
            equity=equity,
            peak_equity=peak_equity,
            month_start_equity=month_start_equity,
            already_drawdown_halted=drawdown_halted,
            config=r_cfg,
        )
        peak_equity = guards["peak_equity"]
        drawdown_halted = guards["drawdown_halted"]
        if guards["monthly_target_hit"]:
            monthly_target_hit = True

        if drawdown_halted and not prev_dd_halted:
            events.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "type": "DRAWDOWN_LIMIT_TRIGGERED",
                    "detail": (
                        f"Portfolio drawdown {guards['drawdown_pct']:.2f}% reached "
                        f"limit {r_cfg.max_drawdown_pct:.2f}%. New entries halted."
                    ),
                }
            )
        if monthly_target_hit and not prev_monthly_hit:
            events.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "type": "MONTHLY_TARGET_REACHED",
                    "detail": (
                        f"Monthly return {guards['monthly_return_pct']:+.2f}% reached "
                        f"target +{r_cfg.monthly_profit_target_pct:.2f}%. Entries paused until next month."
                    ),
                }
            )

        equity_rows.append(
            {
                "Date": date,
                "cash": cash,
                "position_value": position_value,
                "equity": equity,
                "peak_equity": peak_equity,
                "drawdown_pct": guards["drawdown_pct"],
                "in_position": position is not None,
                "shares": int(position["shares"]) if position is not None else 0,
                "monthly_return_pct": guards["monthly_return_pct"],
                "drawdown_halted": drawdown_halted,
                "monthly_target_hit": monthly_target_hit,
                "decision": str(bar["decision"]),
            }
        )

        # ------------------------------------------------------------------
        # Step 4: Queue next-session order (only if there IS a next session)
        # ------------------------------------------------------------------
        if i == len(decisions_df) - 1:
            continue

        decision = str(bar["decision"])
        if drawdown_halted and position is not None:
            pending_order = {
                "action": "SELL",
                "category": "Drawdown Limit",
                "reason": (
                    f"Max drawdown limit ({r_cfg.max_drawdown_pct:.1f}%) breached on "
                    f"{date.strftime('%Y-%m-%d')} (DD {guards['drawdown_pct']:.2f}%)"
                ),
            }
        elif position is not None and decision == DECISION_SELL:
            pending_order = {
                "action": "SELL",
                "category": "Signal (SELL)",
                "reason": (
                    f"SELL signal on {date.strftime('%Y-%m-%d')}: {bar['explanation']}"
                ),
            }
        elif (
            position is None
            and decision == DECISION_BUY
            and not drawdown_halted
            and not bool(bar["is_warmup"])
        ):
            atr_val = bar.get("atr", np.nan)
            pending_order = {
                "action": "BUY",
                "signal_date": date,
                "score": float(bar["composite_score"]),
                "atr_at_signal": None if pd.isna(atr_val) else float(atr_val),
                "reason": (
                    f"BUY signal on {date.strftime('%Y-%m-%d')}: {bar['explanation']}"
                ),
            }

    equity_df = pd.DataFrame(equity_rows).set_index("Date")
    equity_df.index = pd.DatetimeIndex(equity_df.index, name="Date")
    equity_df["benchmark_equity"] = _compute_benchmark_curve(
        df=df,
        initial_capital=r_cfg.initial_capital,
        fee_rate=fee_rate,
        slippage_rate=slip_rate,
        start_idx=first_ready_exec_idx,
    )

    trades_df = pd.DataFrame(trades)
    metrics = compute_performance_metrics(
        equity_df=equity_df,
        trades_df=trades_df,
        initial_capital=r_cfg.initial_capital,
        risk_free_rate_annual=risk_free_rate_annual,
    )
    monthly_returns_df = compute_monthly_returns(equity_df["equity"])

    return BacktestResult(
        equity_curve=equity_df,
        trades=trades_df,
        decisions=decisions_df,
        metrics=metrics,
        monthly_returns=monthly_returns_df,
        open_position=None,
        events=events,
        risk_config=r_cfg,
        decision_config=d_cfg,
    )
