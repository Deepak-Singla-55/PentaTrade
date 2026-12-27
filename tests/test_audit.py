"""Small hand-calculated fixtures. These bars never enter historical reports."""
from dataclasses import replace
from math import tanh

import numpy as np
import pandas as pd
import pytest

from src.audit import reconcile
from src.backtester import run_backtest
from src.decision_engine import DecisionConfig, generate_decisions
from src.factors import (FACTOR_KEYS, compute_atr_volatility, compute_ma_trend,
                         compute_macd_strength, compute_rsi_momentum,
                         compute_volume_trend_consistency)
from src.reporting import run_factor_ablation
from src.risk_manager import RiskConfig, calculate_position_size, check_intraday_exit


def bars(n=3):
    return pd.DataFrame({"Open": 100., "High": 101., "Low": 99., "Close": 100.,
                         "Volume": 1000.}, index=pd.bdate_range("2024-01-02", periods=n))


def signals(df):
    return df.assign(decision=["BUY"] + ["STAY OUT"] * (len(df) - 1),
                     is_warmup=False, composite_score=30., explanation="Fixture", atr=5.)


def test_wilder_means_and_gap_range():
    close = pd.Series([10., 13., 12., 14., 13.])
    # Three changes give gains 5/3 and losses 1/3, then 10/9 and 5/9.
    rsi = compute_rsi_momentum(close, 3)
    assert rsi.rsi.iloc[3] == pytest.approx(100 * 5 / 6)
    assert rsi.rsi.iloc[4] == pytest.approx(100 * 2 / 3)
    atr = compute_atr_volatility(close + 1, close - 1, close, 3, 2)
    # Ranges 2, 4, 2, 3. ATR starts at 8/3 and becomes 25/9.
    assert atr.atr.iloc[2] == pytest.approx(8 / 3)
    assert atr.atr.iloc[3] == pytest.approx(25 / 9)
    assert atr.atr_vol_ratio.iloc[3] == pytest.approx(50 / 53)


def test_other_three_factors():
    close = pd.Series([10., 12., 11.])
    ma = compute_ma_trend(close, 2, 3)
    assert ma.score_ma_trend.iloc[-1] == pytest.approx(100 * tanh(6 / 11))
    macd = compute_macd_strength(close, 1, 2, 2)
    assert macd.macd.iloc[-1] == pytest.approx(-1 / 9)
    assert macd.macd_hist.iloc[-1] == pytest.approx(-7 / 27)
    v = compute_volume_trend_consistency(close, pd.Series([1., 3., 1.]), 2)
    assert v.score_volume_trend_consistency.iloc[-1] == pytest.approx(50)  # +1.5, -0.5


@pytest.mark.parametrize("value,expected", [(20, "BUY"), (-20, "SELL"), (19.99, "STAY OUT")])
def test_boundary(monkeypatch, value, expected):
    df = bars()
    scores = pd.DataFrame({f"score_{k}": float(value) for k in FACTOR_KEYS}, index=df.index)
    scores["factors_ready"] = True
    monkeypatch.setattr("src.decision_engine.compute_all_factors", lambda df, config: scores)
    assert generate_decisions(df).decision.iloc[-1] == expected


@pytest.mark.parametrize("key,value", [("Open", np.inf), ("Volume", 0), ("High", 80), ("Low", np.nan)])
def test_invalid_bar(key, value):
    df = bars()
    df[key] = value
    with pytest.raises(ValueError):
        run_backtest(df)


def test_bad_signals_and_duplicate_sessions():
    df = bars()
    with pytest.raises(ValueError):
        run_backtest(df, precomputed_decisions=signals(df).assign(Open=90))
    with pytest.raises(ValueError):
        run_backtest(pd.concat([df, df.tail(1)]))
    with pytest.raises(ValueError):
        RiskConfig(slippage_pct=np.nan).validate()


def test_full_ledger_and_benchmark():
    df = bars()
    df.loc[df.index[-1], ["High", "Close"]] = [111., 110.]
    cfg = RiskConfig(initial_capital=1000, max_position_pct=100, max_risk_per_trade_pct=100,
                     transaction_cost_pct=1, slippage_pct=1)
    result = run_backtest(df, risk_config=cfg, precomputed_decisions=signals(df))
    # 9 shares cost 9 * 101 * 1.01. Sell 9 * 108.9 * .99.
    t = result.trades.iloc[0]
    assert t.shares == 9 and t.exit_category == "End of Period"
    assert t.total_fees_inr == pytest.approx(18.891)
    assert t.total_slippage_inr == pytest.approx(18.9)
    assert t.net_pnl_inr == pytest.approx(52.209)
    np.testing.assert_allclose(result.equity_curve.equity, [1000, 981.91, 1052.209])
    np.testing.assert_allclose(result.equity_curve.benchmark_equity, result.equity_curve.equity)
    assert result.metrics["max_drawdown_pct"] == 1.81
    assert result.metrics["win_rate_pct"] == 100
    reconcile(result)


def test_gap_order_and_risk_overshoot():
    hit = check_intraday_exit(115, 116, 90, 95, 112, .01)
    assert hit and hit["fill_price"] == pytest.approx(113.85)
    df = bars()
    df.loc[df.index[-1], ["Open", "Low", "Close"]] = [80., 79., 80.]
    cfg = RiskConfig(initial_capital=1000, transaction_cost_pct=0, slippage_pct=0)
    r = run_backtest(df, risk_config=cfg, precomputed_decisions=signals(df))
    assert r.trades.iloc[0].net_pnl_inr == -80  # planned 4 * 5, realized 4 * 20
    assert r.metrics["max_drawdown_pct"] == 8
    assert r.metrics["win_rate_pct"] == 0
    assert calculate_position_size(1000, 99, 100, 95, cfg)["shares"] == 0


def test_signal_atr_and_entry_day_stop():
    df = bars()
    df.loc[df.index[1], "Low"] = 97.
    dec = signals(df).assign(atr=[1., 30., 30.])
    r = run_backtest(df, risk_config=RiskConfig(transaction_cost_pct=0, slippage_pct=0),
                     precomputed_decisions=dec)
    trade = r.trades.iloc[0]
    assert trade.exit_price == 98 and trade.holding_sessions == 0
    assert trade.net_pnl_inr == -1900


def test_empty_and_warmup():
    df = bars()
    for dec in (None, signals(df).assign(is_warmup=True)):
        r = run_backtest(df, precomputed_decisions=dec)
        assert r.trades.empty and r.metrics["win_rate_pct"] == 0
        assert r.metrics["max_drawdown_pct"] == r.metrics["benchmark_return_pct"] == 0


def test_ablation_matches_independent_equal_weight_runs():
    df = bars(65)
    for column in ("Open", "High", "Low", "Close"):
        df[column] += np.arange(len(df))
    cfg = DecisionConfig(weights=dict.fromkeys(FACTOR_KEYS, 20.))
    risk = RiskConfig(transaction_cost_pct=.25, slippage_pct=.2)
    rows = run_factor_ablation(df, cfg, risk)
    base = run_backtest(df, cfg, risk)
    for i, key in enumerate(FACTOR_KEYS, 1):
        weights = {k: 0. if key == k else 25. for k in FACTOR_KEYS}
        r = run_backtest(df, replace(cfg, weights=weights), risk)
        assert rows.iloc[i]["Net P&L (INR)"] == r.metrics["net_profit_inr"]
        assert rows.iloc[i]["Total Fees (INR)"] == r.metrics["total_transaction_costs_inr"]
        pd.testing.assert_series_equal(base.equity_curve.benchmark_equity, r.equity_curve.benchmark_equity)


def test_equity_prefix_and_holdout_independence():
    from src.data_loader import split_time_series
    df = bars(120)
    for column in ("Open", "High", "Low", "Close"):
        df[column] += np.arange(len(df))
    dev, test, _ = split_time_series(df)
    changed = df.copy()
    changed.loc[test.index, :] *= 3.
    before = run_backtest(df)
    after = run_backtest(changed)
    pd.testing.assert_frame_equal(before.equity_curve.loc[dev.index], after.equity_curve.loc[dev.index])
    pd.testing.assert_frame_equal(before.decisions.loc[dev.index], after.decisions.loc[dev.index])


def test_exact_target_and_invalid_stop():
    df = bars()
    df.loc[df.index[-1], "High"] = 112.
    cfg = RiskConfig(slippage_pct=0, transaction_cost_pct=0)
    res = run_backtest(df, risk_config=cfg, precomputed_decisions=signals(df))
    assert res.trades.iloc[0].exit_price == 112
    cfg = replace(cfg, slippage_pct=2, stop_loss_pct=1)
    res = run_backtest(df, risk_config=cfg, precomputed_decisions=signals(df))
    assert res.trades.empty and res.events[0]["type"] == "ENTRY_SKIPPED_STOP"
