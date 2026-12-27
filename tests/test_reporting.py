"""Automated unit & integration tests for Phase 5: src/reporting.py and app.py."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.audit import reconcile
from src.backtester import run_backtest
from src.data_loader import load_and_prepare_dataset
from src.decision_engine import DecisionConfig
from src.reporting import (
    _redistribute_weights_without,
    build_html_report,
    build_markdown_report,
    compute_monthly_pnl_table,
    run_factor_ablation,
)
from src.risk_manager import RiskConfig


def test_compute_monthly_pnl_table_matches_equity_change():
    dates = pd.DatetimeIndex(["2024-01-15", "2024-01-31", "2024-02-15", "2024-02-29"])
    eq = pd.Series([100_000.0, 105_000.0, 103_000.0, 102_900.0], index=dates)
    tbl = compute_monthly_pnl_table(eq, initial_capital=100_000.0)
    assert len(tbl) == 2
    assert tbl.iloc[0]["Period"] == "2024-01"
    assert np.isclose(tbl.iloc[0]["PnL_INR"], 5_000.0)
    assert np.isclose(tbl.iloc[0]["ReturnPct"], 5.0)
    assert tbl.iloc[1]["Period"] == "2024-02"
    assert np.isclose(tbl.iloc[1]["PnL_INR"], -2_100.0)
    assert np.isclose(tbl.iloc[1]["ReturnPct"], -2.0)


def test_redistribute_weights_without_sums_to_100():
    base = {
        "ma_trend": 25.0,
        "rsi_momentum": 20.0,
        "macd_strength": 25.0,
        "atr_volatility": 10.0,
        "volume_trend_consistency": 20.0,
    }
    for key in base:
        new_w = _redistribute_weights_without(base, key)
        assert np.isclose(new_w[key], 0.0)
        assert np.isclose(sum(new_w.values()), 100.0, atol=1e-8)

    # Edge case: 100% weight on the removed factor
    concentrated = {k: (100.0 if k == "ma_trend" else 0.0) for k in base}
    fallback = _redistribute_weights_without(concentrated, "ma_trend")
    assert fallback["ma_trend"] == 0.0
    assert np.isclose(sum(fallback.values()), 100.0)


def test_factor_ablation_and_reports_on_real_dataset():
    _, dev_df, test_df, qr, si = load_and_prepare_dataset()
    d_cfg = DecisionConfig()
    r_cfg = RiskConfig()
    dev_res = run_backtest(dev_df, decision_config=d_cfg, risk_config=r_cfg)
    test_res = run_backtest(test_df, decision_config=d_cfg, risk_config=r_cfg)
    ablation = run_factor_ablation(dev_df, decision_config=d_cfg, risk_config=r_cfg)

    reconcile(dev_res)
    reconcile(test_res)
    assert len(ablation) == 6  # Baseline + 5 leave-one-out runs
    assert ablation.iloc[0]["Removed Factor"] == "None"
    assert np.isclose(ablation.iloc[0]["Delta vs Baseline (pp)"], 0.0)
    assert ablation["Total Return (%)"].notna().all()

    md = build_markdown_report(qr, si, dev_res, test_res, ablation)
    html = build_html_report(qr, si, dev_res, test_res, ablation)

    assert "Monthly target reached" in md and "PnL_INR" in html
    assert "Historical simulation only" in md
    assert "Development (70%)" in md and "Final Test (30%)" in md
    assert "Factor Ablation Analysis" in md
    assert "Assumptions & Limitations" in md
    assert "<!DOCTYPE html>" in html
    assert "PentaTrade Backtest Report" in html
