"""Automated unit & integration tests for Phase 4: risk_manager, metrics, and backtester."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtester import run_backtest
from src.data_loader import load_and_prepare_dataset
from src.decision_engine import DECISION_BUY, DECISION_SELL, DECISION_STAY_OUT
from src.risk_manager import (
    RiskConfig,
    calculate_position_size,
    calculate_stop_loss_price,
    check_intraday_exit,
)


def _synthetic_bars_and_decisions(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    decisions: list[str],
    start: str = "2024-01-01",
    atr_val: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range(start=start, periods=len(closes), name="Date")
    ohlcv = pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": np.full(len(closes), 1_000_000.0),
        },
        index=dates,
    )
    dec = ohlcv.copy()
    dec["decision"] = decisions
    dec["is_warmup"] = False
    dec["composite_score"] = [35.0 if d == DECISION_BUY else (-35.0 if d == DECISION_SELL else 0.0) for d in decisions]
    dec["atr"] = atr_val
    dec["explanation"] = [f"Test {d} explanation" for d in decisions]
    return ohlcv, dec


# ---------------------------------------------------------------------------
# Risk Manager Tests
# ---------------------------------------------------------------------------
def test_risk_config_validation():
    RiskConfig().validate()
    with pytest.raises(ValueError, match="initial_capital"):
        RiskConfig(initial_capital=0).validate()
    with pytest.raises(ValueError, match="max_drawdown_pct"):
        RiskConfig(max_drawdown_pct=100.0).validate()
    with pytest.raises(ValueError, match="transaction_cost_pct"):
        RiskConfig(transaction_cost_pct=-0.1).validate()


def test_stop_loss_uses_tighter_of_fixed_and_atr():
    cfg = RiskConfig(stop_loss_pct=5.0, use_atr_stop=True, atr_stop_multiplier=2.0)
    # Fixed stop = 950; ATR stop = 1000 - 2*15 = 970 -> tighter is 970
    stop_tight, basis_tight = calculate_stop_loss_price(1000.0, atr_value=15.0, config=cfg)
    assert np.isclose(stop_tight, 970.0)
    assert "ATR" in basis_tight

    # High ATR -> ATR stop = 1000 - 2*40 = 920 < fixed 950 -> fixed ceiling wins
    stop_fixed, basis_fixed = calculate_stop_loss_price(1000.0, atr_value=40.0, config=cfg)
    assert np.isclose(stop_fixed, 950.0)
    assert "Fixed" in basis_fixed


def test_position_sizing_respects_risk_and_cash_constraints():
    cfg = RiskConfig(max_risk_per_trade_pct=2.0, max_position_pct=95.0, transaction_cost_pct=0.10)
    # Equity 100k -> risk budget 2k; risk/share = 1001 - 900 * .9995 * .999 -> 19 shares
    s_risk = calculate_position_size(100_000, 100_000, 1000.0, 900.0, cfg)
    assert s_risk["shares"] == 19
    assert s_risk["binding_constraint"] == "max_risk_per_trade"

    # Tight stop (before costs = 10), but alloc cap 95k -> ~94 shares
    s_alloc = calculate_position_size(100_000, 100_000, 1000.0, 990.0, cfg)
    assert s_alloc["binding_constraint"] == "max_position_allocation"
    assert s_alloc["shares"] * 1000.0 * 1.001 <= 95_000.0

    # Limited cash -> cash constraint binds
    s_cash = calculate_position_size(100_000, 10_000, 1000.0, 990.0, cfg)
    assert s_cash["binding_constraint"] == "available_cash"
    assert s_cash["shares"] * 1000.0 * 1.001 <= 10_000.0


def test_intraday_exit_checks_stop_before_take_profit():
    # Bar hits BOTH stop (95) and take profit (112) -> must trigger Stop-Loss conservatively
    hit = check_intraday_exit(
        bar_open=100.0, bar_high=115.0, bar_low=94.0,
        stop_price=95.0, take_profit_price=112.0, slippage_rate=0.001,
    )
    assert hit is not None
    assert hit["category"] == "Stop-Loss"
    assert np.isclose(hit["raw_exit_price"], 95.0)
    assert np.isclose(hit["fill_price"], 95.0 * 0.999)


def test_gap_down_through_stop_fills_at_open():
    hit = check_intraday_exit(
        bar_open=90.0, bar_high=96.0, bar_low=89.0,
        stop_price=95.0, take_profit_price=112.0, slippage_rate=0.0,
    )
    assert hit is not None
    assert hit["category"] == "Stop-Loss (Gap)"
    assert np.isclose(hit["fill_price"], 90.0)


# ---------------------------------------------------------------------------
# Backtester Tests
# ---------------------------------------------------------------------------
def test_backtester_executes_on_next_session_open():
    df, dec = _synthetic_bars_and_decisions(
        opens=[100, 102, 105, 108, 110],
        highs=[101, 104, 106, 109, 111],
        lows=[99, 101, 104, 107, 109],
        closes=[100, 103, 105, 108, 110],
        decisions=[DECISION_BUY, DECISION_STAY_OUT, DECISION_SELL, DECISION_STAY_OUT, DECISION_STAY_OUT],
    )
    cfg = RiskConfig(
        initial_capital=100_000,
        stop_loss_pct=10.0,
        use_atr_stop=False,
        take_profit_pct=None,
        max_drawdown_pct=50.0,
        monthly_profit_target_pct=None,
        transaction_cost_pct=0.0,
        slippage_pct=0.10,
    )
    res = run_backtest(df, risk_config=cfg, precomputed_decisions=dec)
    assert len(res.trades) == 1
    trade = res.trades.iloc[0]
    # Signal at day 0 -> entry at day 1 open (102); SELL at day 2 -> exit at day 3 open (108)
    assert trade["signal_date"] == df.index[0].strftime("%Y-%m-%d")
    assert trade["entry_date"] == df.index[1].strftime("%Y-%m-%d")
    assert trade["exit_date"] == df.index[3].strftime("%Y-%m-%d")
    assert np.isclose(trade["entry_price"], 102.0 * 1.001, atol=0.01)
    assert np.isclose(trade["exit_price"], 108.0 * 0.999, atol=0.01)
    assert trade["exit_category"] == "Signal (SELL)"


def test_transaction_costs_and_slippage_reduce_pnl():
    df, dec = _synthetic_bars_and_decisions(
        opens=[100, 100, 110, 110],
        highs=[101, 102, 111, 111],
        lows=[99, 99, 109, 109],
        closes=[100, 101, 110, 110],
        decisions=[DECISION_BUY, DECISION_STAY_OUT, DECISION_SELL, DECISION_STAY_OUT],
    )
    zero_cost = RiskConfig(
        initial_capital=100_000, stop_loss_pct=10.0, use_atr_stop=False,
        take_profit_pct=None, monthly_profit_target_pct=None,
        transaction_cost_pct=0.0, slippage_pct=0.0,
    )
    with_cost = RiskConfig(
        initial_capital=100_000, stop_loss_pct=10.0, use_atr_stop=False,
        take_profit_pct=None, monthly_profit_target_pct=None,
        transaction_cost_pct=0.20, slippage_pct=0.10,
    )
    r_zero = run_backtest(df, risk_config=zero_cost, precomputed_decisions=dec)
    r_cost = run_backtest(df, risk_config=with_cost, precomputed_decisions=dec)
    assert r_cost.metrics["final_equity"] < r_zero.metrics["final_equity"]
    assert r_cost.metrics["total_transaction_costs_inr"] > 0
    assert r_cost.metrics["total_slippage_inr"] > 0


def test_max_drawdown_limit_halts_new_entries():
    df, dec = _synthetic_bars_and_decisions(
        opens=[100, 100, 82, 82, 82, 82],
        highs=[101, 101, 83, 83, 83, 83],
        lows=[99, 99, 81, 81, 81, 81],
        closes=[100, 100, 82, 82, 82, 82],
        decisions=[DECISION_BUY, DECISION_STAY_OUT, DECISION_STAY_OUT, DECISION_BUY, DECISION_STAY_OUT, DECISION_STAY_OUT],
    )
    cfg = RiskConfig(
        initial_capital=100_000,
        max_risk_per_trade_pct=50.0,  # large allocation so DD limit triggers cleanly
        max_position_pct=95.0,
        stop_loss_pct=30.0,
        use_atr_stop=False,
        take_profit_pct=None,
        max_drawdown_pct=10.0,
        monthly_profit_target_pct=None,
        transaction_cost_pct=0.0,
        slippage_pct=0.0,
    )
    res = run_backtest(df, risk_config=cfg, precomputed_decisions=dec)
    event_types = [e["type"] for e in res.events]
    assert "DRAWDOWN_LIMIT_TRIGGERED" in event_types
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["exit_category"] == "Drawdown Limit"
    assert res.open_position is None


def test_monthly_profit_target_pauses_same_month_and_resumes_next_month():
    # Jan 2024: gain > 8% quickly, then emit BUY again in Jan (must pause!) and Feb (must resume!)
    dates = pd.DatetimeIndex(
        [
            "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
            "2024-01-08", "2024-01-09", "2024-02-01", "2024-02-02",
        ],
        name="Date",
    )
    ohlcv = pd.DataFrame(
        {
            "Open": [100, 100, 112, 112, 112, 112, 112, 112],
            "High": [101, 102, 113, 113, 113, 113, 113, 113],
            "Low": [99, 99, 111, 111, 111, 111, 111, 111],
            "Close": [100, 101, 112, 112, 112, 112, 112, 112],
            "Volume": np.full(8, 1_000_000.0),
        },
        index=dates,
    )
    dec = ohlcv.copy()
    dec["decision"] = [
        DECISION_BUY, DECISION_STAY_OUT, DECISION_SELL, DECISION_STAY_OUT,
        DECISION_BUY, DECISION_STAY_OUT, DECISION_BUY, DECISION_STAY_OUT,
    ]
    dec["is_warmup"] = False
    dec["composite_score"] = 30.0
    dec["atr"] = 5.0
    dec["explanation"] = "Synthetic monthly target test"

    cfg = RiskConfig(
        initial_capital=100_000,
        max_risk_per_trade_pct=50.0,
        max_position_pct=95.0,
        stop_loss_pct=20.0,
        use_atr_stop=False,
        take_profit_pct=None,
        max_drawdown_pct=50.0,
        monthly_profit_target_pct=8.0,
        transaction_cost_pct=0.0,
        slippage_pct=0.0,
    )
    res = run_backtest(ohlcv, risk_config=cfg, precomputed_decisions=dec)
    assert any(e["type"] == "MONTHLY_TARGET_REACHED" for e in res.events)
    assert len(res.trades) == 2  # January exit and February terminal liquidation
    # Jan re-entry on 2024-01-09 blocked; Feb entry on 2024-02-02 succeeded!
    assert res.open_position is None
    assert res.trades.iloc[-1]["entry_date"] == "2024-02-02"


def test_real_reliance_dev_split_backtest_integrity():
    _, dev_df, _, _, _ = load_and_prepare_dataset()
    res = run_backtest(dev_df)

    assert len(res.equity_curve) == len(dev_df)
    assert (res.equity_curve["cash"] >= -1e-6).all()
    assert res.equity_curve["equity"].notna().all()
    assert (res.equity_curve["equity"] > 0).all()
    assert res.metrics["total_trades"] > 0
    assert res.trades["entry_reason"].str.len().min() > 10
    assert res.trades["exit_reason"].str.len().min() > 10
    # Entry must always be strictly after signal date (next-session execution)
    assert (pd.to_datetime(res.trades["entry_date"]) > pd.to_datetime(res.trades["signal_date"])).all()
    # Win rate and drawdown bounds
    assert 0.0 <= res.metrics["win_rate_pct"] <= 100.0
    assert 0.0 <= res.metrics["max_drawdown_pct"] <= 100.0
    assert not res.monthly_returns.empty
