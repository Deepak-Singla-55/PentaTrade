"""Risk management rules, position sizing, stop-loss logic, and portfolio guards."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RiskConfig:
    """Configurable risk management and execution cost parameters."""

    initial_capital: float = 100_000.0
    max_risk_per_trade_pct: float = 2.0
    max_position_pct: float = 95.0
    stop_loss_pct: float = 5.0
    use_atr_stop: bool = True
    atr_stop_multiplier: float = 2.0
    take_profit_pct: float | None = 12.0
    max_drawdown_pct: float = 15.0
    monthly_profit_target_pct: float | None = 8.0
    transaction_cost_pct: float = 0.10  # per side (approx. NSE delivery charges)
    slippage_pct: float = 0.05  # per side

    def validate(self) -> None:
        for name, value in vars(self).items():
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be > 0.")
        if not (0.0 < self.max_risk_per_trade_pct <= 100.0):
            raise ValueError("max_risk_per_trade_pct must be in (0, 100].")
        if not (0.0 < self.max_position_pct <= 100.0):
            raise ValueError("max_position_pct must be in (0, 100].")
        if not (0.0 < self.stop_loss_pct < 100.0):
            raise ValueError("stop_loss_pct must be in (0, 100).")
        if self.atr_stop_multiplier <= 0:
            raise ValueError("atr_stop_multiplier must be > 0.")
        if self.take_profit_pct is not None and self.take_profit_pct <= 0:
            raise ValueError("take_profit_pct must be > 0 when enabled.")
        if not (0.0 < self.max_drawdown_pct < 100.0):
            raise ValueError("max_drawdown_pct must be in (0, 100).")
        if (
            self.monthly_profit_target_pct is not None
            and self.monthly_profit_target_pct <= 0
        ):
            raise ValueError("monthly_profit_target_pct must be > 0 when enabled.")
        if self.transaction_cost_pct < 0 or self.transaction_cost_pct >= 10.0:
            raise ValueError("transaction_cost_pct must be in [0, 10).")
        if self.slippage_pct < 0 or self.slippage_pct >= 10.0:
            raise ValueError("slippage_pct must be in [0, 10).")


def calculate_stop_loss_price(
    entry_price: float,
    atr_value: float | None,
    config: RiskConfig,
) -> tuple[float, str]:
    """Compute protective long stop-loss price anchored to actual execution fill.

    Uses the *tighter* (higher) of:
    - Fixed percentage ceiling: ``entry_price * (1 - stop_loss_pct / 100)``
    - Optional ATR stop: ``entry_price - atr_stop_multiplier * atr_value``
    """
    if entry_price <= 0:
        raise ValueError(f"entry_price must be > 0, got {entry_price}.")

    pct_stop = entry_price * (1.0 - config.stop_loss_pct / 100.0)
    if (
        config.use_atr_stop
        and atr_value is not None
        and np.isfinite(atr_value)
        and atr_value > 0
    ):
        atr_stop = entry_price - (config.atr_stop_multiplier * float(atr_value))
        if atr_stop > pct_stop:
            return float(atr_stop), f"ATR stop ({config.atr_stop_multiplier:.1f}x ATR)"
    return float(pct_stop), f"Fixed stop (-{config.stop_loss_pct:.1f}%)"


def calculate_take_profit_price(
    entry_price: float,
    config: RiskConfig,
) -> float | None:
    """Compute optional take-profit target price."""
    if config.take_profit_pct is None:
        return None
    return float(entry_price + entry_price * config.take_profit_pct / 100.0)


def calculate_position_size(
    equity: float,
    available_cash: float,
    entry_price: float,
    stop_price: float,
    config: RiskConfig,
) -> dict[str, Any]:
    """Determine integer share count respecting risk budget, allocation cap, and cash.

    Formula:
        risk_per_share = entry cost including fee minus net slipped stop proceeds
        risk_shares = floor((equity * max_risk_per_trade_pct / 100) / risk_per_share)
        alloc_shares = floor((equity * max_position_pct / 100) / (entry_price * (1 + fee)))
        cash_shares = floor(available_cash / (entry_price * (1 + fee)))
        shares = max(0, min(risk_shares, alloc_shares, cash_shares))
    """
    config.validate()
    if not all(map(math.isfinite, (equity, available_cash, entry_price, stop_price))):
        raise ValueError("Sizing inputs must be finite.")
    if equity <= 0 or available_cash <= 0 or entry_price <= 0:
        return {
            "shares": 0,
            "binding_constraint": "insufficient_capital",
            "risk_budget_inr": 0.0,
            "estimated_risk_inr": 0.0,
            "risk_per_share": 0.0,
            "risk_shares": 0,
            "alloc_shares": 0,
            "cash_shares": 0,
        }

    if not 0 < stop_price < entry_price:
        raise ValueError(
            f"Stop price ({stop_price:.2f}) must be strictly below entry price ({entry_price:.2f})."
        )

    fee_rate = config.transaction_cost_pct / 100.0
    unit_cost = entry_price * (1.0 + fee_rate)

    stop_fill = stop_price * (1 - config.slippage_pct / 100)
    risk_per_share = unit_cost - stop_fill * (1 - fee_rate)
    risk_budget_inr = equity * (config.max_risk_per_trade_pct / 100.0)
    risk_shares = math.floor(risk_budget_inr / risk_per_share)
    alloc_shares = math.floor((equity * (config.max_position_pct / 100.0)) / unit_cost)
    cash_shares = math.floor(available_cash / unit_cost)

    candidates = {
        "max_risk_per_trade": max(0, risk_shares),
        "max_position_allocation": max(0, alloc_shares),
        "available_cash": max(0, cash_shares),
    }
    binding = min(candidates, key=lambda k: candidates[k])
    shares = candidates[binding]

    return {
        "shares": int(shares),
        "binding_constraint": binding,
        "risk_budget_inr": round(float(risk_budget_inr), 2),
        "estimated_risk_inr": round(float(shares * risk_per_share), 2),
        "risk_per_share": round(float(risk_per_share), 4),
        "risk_shares": int(risk_shares),
        "alloc_shares": int(alloc_shares),
        "cash_shares": int(cash_shares),
    }


def evaluate_portfolio_guards(
    equity: float,
    peak_equity: float,
    month_start_equity: float,
    already_drawdown_halted: bool,
    config: RiskConfig,
) -> dict[str, Any]:
    """Evaluate portfolio-level drawdown circuit breaker and monthly profit target."""
    safe_peak = max(peak_equity, equity, 1e-9)
    drawdown_pct = ((safe_peak - equity) / safe_peak) * 100.0
    drawdown_halted = bool(already_drawdown_halted or drawdown_pct >= config.max_drawdown_pct)

    monthly_return_pct = (
        ((equity / month_start_equity) - 1.0) * 100.0
        if month_start_equity > 0
        else 0.0
    )
    monthly_target_hit = bool(
        config.monthly_profit_target_pct is not None
        and monthly_return_pct + 1e-10 >= config.monthly_profit_target_pct
    )

    return {
        "peak_equity": float(safe_peak),
        "drawdown_pct": float(drawdown_pct),
        "drawdown_halted": drawdown_halted,
        "monthly_return_pct": float(monthly_return_pct),
        "monthly_target_hit": monthly_target_hit,
    }


def check_intraday_exit(
    bar_open: float,
    bar_high: float,
    bar_low: float,
    stop_price: float,
    take_profit_price: float | None,
    slippage_rate: float,
) -> dict[str, Any] | None:
    """Check protective stop-loss and take-profit hits inside a daily OHLC bar.

    Opening gaps take priority. For ambiguous intraday touches, **stop-loss is evaluated before take-profit** so that if
    both levels are touched in the same daily bar, the simulation records the
    worse outcome rather than assuming an optimistic fill sequence.
    """
    # 1. Stop-loss (gap down through stop fills at bar open, else at stop level)
    if bar_open <= stop_price:
        raw_exit = bar_open
        fill_price = raw_exit * (1.0 - slippage_rate)
        return {
            "category": "Stop-Loss (Gap)",
            "reason": f"Gap below stop-loss ₹{stop_price:,.2f} (open ₹{bar_open:,.2f})",
            "raw_exit_price": float(raw_exit),
            "fill_price": float(fill_price),
        }
    if take_profit_price is not None and bar_open >= take_profit_price:
        raw_exit = bar_open
        fill_price = raw_exit * (1.0 - slippage_rate)
        return {
            "category": "Take-Profit (Gap)",
            "reason": (
                f"Gap above take-profit ₹{take_profit_price:,.2f} "
                f"(open ₹{bar_open:,.2f})"
            ),
            "raw_exit_price": float(raw_exit),
            "fill_price": float(fill_price),
        }
    if bar_low <= stop_price:
        raw_exit = stop_price
        fill_price = raw_exit * (1.0 - slippage_rate)
        return {
            "category": "Stop-Loss",
            "reason": f"Intraday low ₹{bar_low:,.2f} hit stop-loss ₹{stop_price:,.2f}",
            "raw_exit_price": float(raw_exit),
            "fill_price": float(fill_price),
        }

    # 2. Take-profit (gap above target fills at open, else at target level)
    if take_profit_price is not None:
        if bar_high >= take_profit_price:
            raw_exit = take_profit_price
            fill_price = raw_exit * (1.0 - slippage_rate)
            return {
                "category": "Take-Profit",
                "reason": (
                    f"Intraday high ₹{bar_high:,.2f} hit take-profit ₹{take_profit_price:,.2f}"
                ),
                "raw_exit_price": float(raw_exit),
                "fill_price": float(fill_price),
            }

    return None
